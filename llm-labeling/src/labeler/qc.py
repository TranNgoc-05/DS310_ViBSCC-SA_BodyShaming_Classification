"""Blind QC of auto-accepted rows: stratified sample -> human labels blind -> weighted accuracy."""
from __future__ import annotations

import json
import hashlib
import random
from collections import defaultdict
from typing import Any

from .config import Config
from .constraints import violations
from .io_utils import read_csv, read_jsonl, write_csv, write_jsonl
from .metrics import wilson
from .runs import RunPaths, load_run_rows
from .sampling import tuple_key


def _invalidate_report(paths: RunPaths) -> None:
    # A previously passing report must never authorize export after a new attempt.
    if paths.qc_report.exists():
        paths.qc_report.write_text(json.dumps({"verdict": "INCOMPLETE"}), encoding="utf-8")


def _sample_rows(cfg: Config, auto: list[dict], merged_sha256: str) -> list[dict[str, Any]]:
    if not auto:
        raise RuntimeError("No auto-accepted rows to sample for QC.")
    strata: dict[str, list[dict]] = defaultdict(list)
    for m in auto:
        strata[tuple_key(cfg, m["labels"])].append(m)
    rng = random.Random(cfg.seed)
    picks: list[dict[str, Any]] = []
    for key, items in sorted(strata.items()):
        items.sort(key=lambda m: m["id"])
        k = min(len(items), max(cfg.qc_min_per_stratum, round(cfg.qc_sample_size * len(items) / len(auto))))
        for m in rng.sample(items, k):
            picks.append({"id": m["id"], "labels": m["labels"], "stratum": key, "stratum_size": len(items),
                          "merged_sha256": merged_sha256})
    rng.shuffle(picks)
    return picks


def make_sample(cfg: Config, paths: RunPaths) -> None:
    _invalidate_report(paths)
    if not paths.merged.exists():
        raise RuntimeError("Run `labeler merge` first.")
    text = {r["id"]: r["text"] for r in load_run_rows(cfg, paths)}
    auto = [m for m in read_jsonl(paths.merged) if m["status"] == "auto"]
    merged_sha256 = hashlib.sha256(paths.merged.read_bytes()).hexdigest()
    picks = _sample_rows(cfg, auto, merged_sha256)
    valid = "  ".join(f"{t}: {'|'.join(cfg.allowed(t))}" for t in cfg.tasks)
    # The annotator file has NO model labels (blind). The key file stays with you.
    write_csv(paths.qc_blind,
              [{"id": p["id"], "text": text[p["id"]], "valid_labels": valid, **{f"human_{t}": "" for t in cfg.tasks}}
               for p in picks],
              ["id", "text", "valid_labels", *[f"human_{t}" for t in cfg.tasks]])
    write_jsonl(paths.qc_key, picks)
    print(f"QC sample: {len(picks)} rows from {len({p['stratum'] for p in picks})} strata (of {len(auto)} auto-accepted) -> {paths.qc_blind}")
    print("  give ONLY this file to the annotator; they fill every human_* column.")


def score(cfg: Config, paths: RunPaths, filled_csv: str) -> dict[str, Any]:
    _invalidate_report(paths)
    if not paths.merged.exists() or not paths.qc_key.exists():
        raise RuntimeError("Run `labeler merge` and `labeler qc-sample` first.")
    merged_sha256 = hashlib.sha256(paths.merged.read_bytes()).hexdigest()
    key_rows = read_jsonl(paths.qc_key)
    if not key_rows:
        raise RuntimeError("QC key is empty; run `labeler qc-sample` again.")
    key = {str(k["id"]).strip(): k for k in key_rows}
    if len(key) != len(key_rows) or "" in key:
        raise RuntimeError("QC key contains duplicate or empty IDs; generate a new sample.")
    if any(k.get("merged_sha256") != merged_sha256 for k in key_rows):
        raise RuntimeError("QC sample is stale or predates snapshot tracking; run `labeler qc-sample` again.")
    auto = [m for m in read_jsonl(paths.merged) if m["status"] == "auto"]
    expected = {str(k["id"]).strip(): k for k in _sample_rows(cfg, auto, merged_sha256)}
    if key != expected:
        raise RuntimeError("QC key does not match the current sample, labels, strata or sampling configuration; regenerate it.")
    text = {r["id"]: r["text"] for r in load_run_rows(cfg, paths)}
    # per stratum: n, joint-correct, per-task-correct
    st: dict[str, dict[str, Any]] = {}
    mism = []
    rows = read_csv(filled_csv)
    ids = [str(r.get("id") or "").strip() for r in rows]
    if len(ids) != len(set(ids)) or "" in ids:
        raise RuntimeError("QC file contains duplicate or empty IDs.")
    missing, extra = set(key) - set(ids), set(ids) - set(key)
    if missing or extra:
        raise RuntimeError(f"QC IDs do not match the sample: missing={len(missing)}, unexpected={len(extra)}.")
    for r in rows:
        rid = str(r["id"]).strip()
        k = key[rid]
        human = {t: (r.get(f"human_{t}") or "").strip() for t in cfg.tasks}
        if not all(human.values()):
            raise RuntimeError(f"QC row id={rid}: fill every human_* label.")
        bad = [f"{t}={v!r}" for t, v in human.items() if v not in cfg.tasks[t]]
        if bad:
            raise RuntimeError(f"QC row id={rid}: invalid or uncertain label(s): {', '.join(bad)}.")
        broken = violations(cfg, human)
        if broken:
            raise RuntimeError(f"QC row id={rid}: {broken[0]}.")
        s = st.setdefault(k["stratum"], {"size": k["stratum_size"], "n": 0, "joint": 0, "tasks": {t: 0 for t in cfg.tasks}})
        s["n"] += 1
        wrong = [t for t in cfg.tasks if human[t] != k["labels"][t]]
        s["joint"] += int(not wrong)
        for t in cfg.tasks:
            s["tasks"][t] += int(t not in wrong)
        if wrong:
            mism.append({"id": k["id"], "text": text.get(k["id"], ""), "wrong_axes": ",".join(wrong),
                         "auto": "|".join(k["labels"][t] for t in cfg.tasks), "human": "|".join(human[t] for t in cfg.tasks)})
    W = sum(s["size"] for s in st.values())
    weighted = {t: sum(s["size"] * s["tasks"][t] / s["n"] for s in st.values()) / W for t in cfg.tasks}
    joint = sum(s["size"] * s["joint"] / s["n"] for s in st.values()) / W
    worst = min(weighted.values())
    verdict = "PASS" if worst >= cfg.qc_min_accuracy else "FAIL"
    n_total = sum(s["n"] for s in st.values())

    print(f"\nChecked {n_total} rows in {len(st)} strata. Accuracy of auto-labels (weighted by stratum size):")
    for t in cfg.tasks:
        print(f"  {t:<10} {weighted[t]:.3f}")
    print(f"  all axes correct (joint): {joint:.3f}")
    print(f"  threshold per axis: {cfg.qc_min_accuracy:.2f}  ->  {verdict}")
    print("\n  stratum (C|S|A)          checked  joint-acc  CI95")
    report_strata = {}
    for key_, s in sorted(st.items()):
        lo, hi = wilson(s["joint"], s["n"])
        report_strata[key_] = {"checked": s["n"], "joint_acc": s["joint"] / s["n"], "ci95": [lo, hi], "size": s["size"]}
        print(f"  {key_:<24} {s['n']:>7}  {s['joint'] / s['n']:>9.3f}  ({lo:.2f}-{hi:.2f})")
    report = {"verdict": verdict, "merged_sha256": merged_sha256, "threshold": cfg.qc_min_accuracy, "weighted_accuracy": weighted,
              "joint_accuracy": joint, "strata": report_strata, "checked": n_total}
    write_csv(paths.qc_mismatch, mism, ["id", "text", "wrong_axes", "auto", "human"])
    paths.qc_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {paths.qc_report}\nmismatches to study -> {paths.qc_mismatch} ({len(mism)})")
    return report
