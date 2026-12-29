"""Compare model A and B per ROW and decide: auto-accept or send the whole row to a human.

Row-level (not per task) because the axes depend on each other (C0 forces S0/A0, ...): letting a human
change one axis while the others stay auto-accepted could create an impossible combination.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from .config import Config
from .constraints import violations
from .io_utils import latest_by, read_jsonl, write_jsonl
from .runs import RunPaths, load_run_rows


def route_row(rid: str, a_rec: dict | None, b_rec: dict | None, cfg: Config) -> dict[str, Any]:
    """THE routing rule. Edit here to change behaviour (e.g. add a third labeler later)."""
    a = a_rec.get("parsed") if a_rec else None
    b = b_rec.get("parsed") if b_rec else None
    out: dict[str, Any] = {"id": rid, "status": "review", "why": "", "labels": None,
                           "a": None, "b": None, "a_conf": None, "b_conf": None, "a_reason": None, "b_reason": None}
    flags: list[str] = []
    if a is None or b is None:
        flags.append("parse_error")
    else:
        la = {t: a[t]["label"] for t in cfg.tasks}
        lb = {t: b[t]["label"] for t in cfg.tasks}
        out.update(a=la, b=lb,
                   a_conf={t: a[t]["confidence"] for t in cfg.tasks}, b_conf={t: b[t]["confidence"] for t in cfg.tasks},
                   a_reason={t: a[t]["reason"] for t in cfg.tasks}, b_reason={t: b[t]["reason"] for t in cfg.tasks})
        for t in cfg.tasks:
            if la[t] != lb[t]:
                flags.append(f"disagree:{t}")
            elif cfg.unsure_label and la[t] == cfg.unsure_label:
                flags.append(f"unsure:{t}")
            elif any(c is not None and c < cfg.min_confidence for c in (a[t]["confidence"], b[t]["confidence"])):
                flags.append(f"low_conf:{t}")
        for name, lab in (("A", la), ("B", lb)):
            if violations(cfg, lab):
                flags.append(f"inconsistent:{name}")
        if not flags:
            out.update(status="auto", labels=la)
    out["why"] = ";".join(flags) if flags else "agree"
    return out


def merge_run(cfg: Config, paths: RunPaths) -> list[dict[str, Any]]:
    rows = load_run_rows(cfg, paths)
    recs = {k: latest_by(read_jsonl(paths.raw(k)), lambda r: str(r["id"])) for k in cfg.models}
    items = [route_row(r["id"], recs["A"].get(r["id"]), recs["B"].get(r["id"]), cfg) for r in rows]
    write_jsonl(paths.merged, items)

    n = len(items)
    auto = sum(i["status"] == "auto" for i in items)
    print(f"merged {n} rows -> {paths.merged}")
    print(f"  auto-accepted: {auto} ({auto / n:.1%})   to human review: {n - auto} ({(n - auto) / n:.1%})")
    reasons = Counter(f.split(":")[0] for i in items if i["status"] == "review" for f in i["why"].split(";"))
    axes = Counter(f for i in items if i["status"] == "review" for f in i["why"].split(";") if f.startswith("disagree:"))
    print("  reasons: " + ", ".join(f"{k}={v}" for k, v in reasons.most_common()))
    if axes:
        print("  disagreements per axis: " + ", ".join(f"{k.split(':')[1]}={v}" for k, v in axes.most_common()))
    return items
