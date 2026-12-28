"""Assemble the final dataset: human labels if present, else auto-accepted labels."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from .config import Config
from .io_utils import read_jsonl, write_csv
from .review import load_human
from .runs import RunPaths, load_run_rows


def _require_current_qc(cfg: Config, paths: RunPaths, human: dict) -> None:
    """Only export automatically accepted labels after a passing QC of this merge."""
    try:
        report = json.loads(paths.qc_report.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError("Strict export requires a completed QC report; run qc-sample and qc-score first.") from exc
    if not isinstance(report, dict):
        raise RuntimeError("Invalid QC report; run qc-sample and qc-score again.")
    current_hash = hashlib.sha256(paths.merged.read_bytes()).hexdigest()
    if report.get("merged_sha256") != current_hash:
        raise RuntimeError("QC report does not match the current merge; run qc-sample and qc-score again.")
    if report.get("verdict") != "PASS":
        raise RuntimeError("QC did not pass; resolve the quality issue and repeat QC before strict export.")
    if report.get("threshold") != cfg.qc_min_accuracy:
        raise RuntimeError("QC threshold changed since the report; run qc-score again.")
    scores = report.get("weighted_accuracy")
    if not isinstance(scores, dict) or any(
        not isinstance(scores.get(t), (int, float)) or not 0 <= scores[t] <= 1
        or scores[t] < cfg.qc_min_accuracy for t in cfg.tasks
    ):
        raise RuntimeError("QC scores do not satisfy the current threshold; repeat QC or review the configuration.")
    try:
        with paths.qc_mismatch.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, strict=True)
            required = {"id", "text", "wrong_axes", "auto", "human"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("missing columns")
            mismatches = list(reader)
        ids = [(row.get("id") or "").strip() for row in mismatches]
        if any(not rid for rid in ids) or len(set(ids)) != len(ids) or any(None in row for row in mismatches):
            raise ValueError("invalid or duplicate IDs")
    except (OSError, ValueError, csv.Error) as exc:
        raise RuntimeError("QC mismatch file is missing or malformed; run qc-score again.") from exc
    unresolved = [rid for rid in ids if rid not in human]
    if unresolved:
        raise RuntimeError(f"{len(unresolved)} QC mismatches need human adjudication; import final labels before strict export.")


def export_final(cfg: Config, paths: RunPaths, strict: bool = False, out: str | None = None) -> Path:
    if not paths.merged.exists():
        raise RuntimeError("Run `labeler merge` first.")
    merged = {m["id"]: m for m in read_jsonl(paths.merged)}
    human = load_human(paths)
    rows_out, pending = [], 0
    for r in load_run_rows(cfg, paths):
        row = {"id": r["id"], "text": r["text"]}
        h, m = human.get(r["id"]), merged.get(r["id"])
        if h:
            row.update(h["labels"])
            row.update(source="human", ambiguous=int(h.get("ambiguous", False)))
        elif m and m["status"] == "auto":
            row.update(m["labels"])
            row.update(source="auto_agree", ambiguous=0)
        else:
            row.update({t: "" for t in cfg.tasks})
            row.update(source="pending", ambiguous=0)
            pending += 1
        rows_out.append(row)
    if pending and strict:
        raise RuntimeError(f"{pending} rows are still pending human review")
    if strict and any(r["source"] == "auto_agree" for r in rows_out):
        _require_current_qc(cfg, paths, human)
    dest = Path(out) if out else paths.final
    write_csv(dest, rows_out, ["id", "text", *cfg.tasks, "source", "ambiguous"])
    n_h = sum(r["source"] == "human" for r in rows_out)
    print(f"wrote {len(rows_out)} rows -> {dest}  (auto={len(rows_out) - n_h - pending}, human={n_h}, pending={pending})")
    return dest
