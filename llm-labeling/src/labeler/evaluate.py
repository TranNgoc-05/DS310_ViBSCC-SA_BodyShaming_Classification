"""Score both models (and their agreement / routing) against a human gold set."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import Config
from .constraints import violations
from .io_utils import latest_by, read_csv, read_jsonl
from .merge import route_row
from .metrics import accuracy, cohen_kappa, confusion, macro_f1, prf, wilson
from .runs import RunPaths
from .sampling import check_gold

ERR = "__error__"


def _label(rec: dict | None, task: str) -> str:
    p = rec.get("parsed") if rec else None
    return p[task]["label"] if p and task in p else ERR


def _fmt_cm(cm: dict[str, dict[str, int]], labels: list[str]) -> str:
    w = max(len(l) for l in labels) + 2
    head = " " * w + "".join(f"{l:>{w}}" for l in labels) + "   <- predicted"
    return "\n".join([head, *[f"{a:<{w}}" + "".join(f"{cm[a][b]:>{w}}" for b in labels) for a in labels]])


def evaluate(cfg: Config, paths: RunPaths, gold_path: str) -> dict[str, Any]:
    good, problems = check_gold(cfg, read_csv(gold_path))
    if problems:
        print(f"[warn] {len(problems)} gold rows excluded (fix them!):")
        for p in problems[:10]:
            print("   ", p)
    prompt = "\n".join(paths.system_prompt(k).read_text(encoding="utf-8") for k in cfg.models if paths.system_prompt(k).exists())
    leaked = [r for r in good if len(r[cfg.text_col].strip()) >= 8 and r[cfg.text_col].strip() in prompt]
    if leaked:
        print(f"[warn] {len(leaked)} gold rows excluded: their text appears verbatim in the prompt "
              f"(guideline/few-shot) -> would inflate the score. Remove them from gold or from the prompt.")
    leaked_ids = {r[cfg.id_col] for r in leaked}
    recs = {k: latest_by(read_jsonl(paths.raw(k)), lambda r: str(r["id"])) for k in cfg.models}
    use = [r for r in good if r[cfg.id_col] not in leaked_ids and all(str(r[cfg.id_col]).strip() in recs[k] for k in cfg.models)]
    if not use:
        raise RuntimeError("No usable gold rows: did you run the models on this gold file with this --run-id?")

    ids = [str(r[cfg.id_col]).strip() for r in use]
    gold = {t: [r[t].strip() for r in use] for t in cfg.tasks}
    n = len(ids)
    preds = {k: {t: [_label(recs[k][i], t) for i in ids] for t in cfg.tasks} for k in cfg.models}
    report: dict[str, Any] = {"n": n, "tasks": {}}
    print(f"\n##### {n} gold rows evaluated (run {paths.dir.name}) #####")

    for task in cfg.tasks:
        labels = cfg.allowed(task) + ([ERR] if any(ERR in preds[k][task] for k in cfg.models) else [])
        T: dict[str, Any] = {}
        print(f"\n=== axis {task} ===")
        for k in cfg.models:
            y, p = gold[task], preds[k][task]
            lo, hi = wilson(sum(a == b for a, b in zip(y, p)), n)
            sc = prf(y, p, labels)
            T[k] = {"accuracy": accuracy(y, p), "acc_ci95": [lo, hi], "macro_f1": macro_f1(sc),
                    "kappa_vs_gold": cohen_kappa(y, p), "per_label": sc, "confusion": confusion(y, p, labels)}
            print(f"\n[{k}] {cfg.models[k].model}: acc={T[k]['accuracy']:.3f} (95% CI {lo:.3f}-{hi:.3f})  "
                  f"macroF1={T[k]['macro_f1']:.3f}  kappa={T[k]['kappa_vs_gold']:.3f}")
            for lab, s in sc.items():
                if s["support"] or lab in p:
                    print(f"    {lab:<10} P={s['precision']:.2f} R={s['recall']:.2f} F1={s['f1']:.2f} n={s['support']}")
            print(_fmt_cm(T[k]["confusion"], labels))
        report["tasks"][task] = T

    # ---- joint view: all axes at once ----
    print("\n=== all axes together ===")
    joint_ok = {k: [all(preds[k][t][j] == gold[t][j] for t in cfg.tasks) for j in range(n)] for k in cfg.models}
    viol = {k: sum(bool(violations(cfg, {t: preds[k][t][j] for t in cfg.tasks})) for j in range(n)) for k in cfg.models}
    J: dict[str, Any] = {"models": {}}
    for k in cfg.models:
        lo, hi = wilson(sum(joint_ok[k]), n)
        J["models"][k] = {"exact_match": sum(joint_ok[k]) / n, "ci95": [lo, hi], "constraint_violations": viol[k]}
        print(f"[{k}] exact match (C,S,A all correct): {sum(joint_ok[k]) / n:.3f} (CI {lo:.3f}-{hi:.3f})  "
              f"outputs breaking constraints: {viol[k]}")

    routed = [route_row(i, recs["A"][i], recs["B"][i], cfg) for i in ids]
    auto = [j for j, m in enumerate(routed) if m["status"] == "auto"]
    agree_all = [j for j, m in enumerate(routed) if m["a"] and m["b"] and m["a"] == m["b"]]
    pa_t = [tuple(preds["A"][t][j] for t in cfg.tasks) for j in range(n)]
    pb_t = [tuple(preds["B"][t][j] for t in cfg.tasks) for j in range(n)]
    pa_s, pb_s = ["|".join(x) for x in pa_t], ["|".join(x) for x in pb_t]
    J["agreement_all_axes"] = len(agree_all) / n
    J["kappa_A_vs_B_joint"] = cohen_kappa(pa_s, pb_s)
    J["agree_subset"] = {"n": len(agree_all), "exact_match": (sum(joint_ok["A"][j] for j in agree_all) / len(agree_all)) if agree_all else float("nan")}
    J["auto_subset"] = {"n": len(auto), "share": len(auto) / n,
                        "exact_match": (sum(joint_ok["A"][j] for j in auto) / len(auto)) if auto else float("nan"),
                        "per_axis": {t: (sum(preds["A"][t][j] == gold[t][j] for j in auto) / len(auto)) if auto else float("nan")
                                     for t in cfg.tasks}}
    J["human_review_share"] = 1 - len(auto) / n
    print(f"\n[A vs B] identical on all axes: {J['agreement_all_axes']:.3f}   joint kappa: {J['kappa_A_vs_B_joint']:.3f}")
    print(f"  A==B on all axes:   n={J['agree_subset']['n']}  exact match vs gold={J['agree_subset']['exact_match']:.3f}")
    print(f"  auto-accepted rows: n={len(auto)} ({J['auto_subset']['share']:.1%})  exact match vs gold={J['auto_subset']['exact_match']:.3f}"
          f"   <- blind QC should roughly reproduce this")
    print("     per axis: " + "  ".join(f"{t}={v:.3f}" for t, v in J["auto_subset"]["per_axis"].items()))
    print(f"  to human review:    {J['human_review_share']:.1%} of rows   <- your review workload "
          f"(≈ {J['human_review_share'] * 1000:.0f} per 1,000 rows)")
    why = {}
    for m in routed:
        for f in m["why"].split(";"):
            if f != "agree":
                why[f] = why.get(f, 0) + 1
    if why:
        print("  review reasons: " + ", ".join(f"{k}={v}" for k, v in sorted(why.items(), key=lambda x: -x[1])))
    report["joint"] = J

    out = paths.dir / f"eval_{Path(gold_path).stem}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {out}")
    return report
