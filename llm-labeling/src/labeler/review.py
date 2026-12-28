"""Human review queue (one row per item, human fills ALL axes). Model names are hidden, options shuffled."""
from __future__ import annotations

import hashlib
import time
from typing import Any

from .config import Config
from .constraints import violations
from .io_utils import append_jsonl, latest_by, read_csv, read_jsonl, write_csv
from .runs import RunPaths, load_run_rows

SEP = "|"


def queue_fields(cfg: Config) -> list[str]:
    return (["id", "text", "why", "option_1", "reason_1", "option_2", "reason_2", "pick"]
            + [f"final_{t}" for t in cfg.tasks] + ["ambiguous", "note", "valid_labels"])


def load_human(paths: RunPaths) -> dict[str, dict[str, Any]]:
    return latest_by(read_jsonl(paths.human), lambda r: str(r["id"]))


def _flip(seed: int, rid: str) -> bool:
    return int(hashlib.sha256(f"{seed}|{rid}".encode()).hexdigest(), 16) % 2 == 1


def export_queue(cfg: Config, paths: RunPaths) -> int:
    if not paths.merged.exists():
        raise RuntimeError("Run `labeler merge` first.")
    text = {r["id"]: r["text"] for r in load_run_rows(cfg, paths)}
    human = load_human(paths)
    valid = "  ".join(f"{t}: {SEP.join(cfg.allowed(t))}" for t in cfg.tasks)
    queue = []
    for m in read_jsonl(paths.merged):
        if m["status"] != "review" or m["id"] in human:
            continue
        opts: list[tuple[str, str]] = []
        for lab, reason in ((m["a"], m["a_reason"]), (m["b"], m["b_reason"])):
            if lab is None:
                continue
            tup = SEP.join(lab[t] for t in cfg.tasks)
            if tup not in [o[0] for o in opts]:
                opts.append((tup, "; ".join(f"{t}: {reason[t]}" for t in cfg.tasks if reason[t])))
        if len(opts) == 2 and _flip(cfg.seed, m["id"]):
            opts.reverse()
        opts += [("", "")] * (2 - len(opts))
        row = {"id": m["id"], "text": text[m["id"]], "why": m["why"], "option_1": opts[0][0], "reason_1": opts[0][1],
               "option_2": opts[1][0], "reason_2": opts[1][1], "pick": "", "ambiguous": "", "note": "",
               "valid_labels": valid}
        row.update({f"final_{t}": "" for t in cfg.tasks})
        queue.append(row)
    out = paths.review_dir / f"review_queue_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    write_csv(out, queue, queue_fields(cfg))
    print(f"{len(queue)} rows need review -> {out}")
    print("  annotator: type 1 or 2 in `pick` to accept that option, OR fill all final_* columns.")
    return len(queue)


def import_filled(cfg: Config, paths: RunPaths, csv_path: str, annotator: str) -> tuple[int, list[str]]:
    ok, errors = 0, []
    for i, r in enumerate(read_csv(csv_path), start=2):
        pick = (r.get("pick") or "").strip()
        finals = {t: (r.get(f"final_{t}") or "").strip() for t in cfg.tasks}
        if not pick and not any(finals.values()):
            continue  # not answered yet
        if pick in {"1", "2"}:
            parts = (r.get(f"option_{pick}") or "").split(SEP)
            if len(parts) != len(cfg.tasks):
                errors.append(f"row {i}: option_{pick} is empty or malformed")
                continue
            labels = dict(zip(cfg.tasks, (p.strip() for p in parts)))
        elif pick:
            errors.append(f"row {i}: `pick` must be 1 or 2 (got {pick!r}); to enter labels leave `pick` empty")
            continue
        else:
            labels = finals
        bad = [f"{t}={l!r}" for t, l in labels.items() if l not in cfg.allowed(t)]
        if bad:
            errors.append(f"row {i}: invalid label(s) {', '.join(bad)} (fill ALL final_* columns)")
        elif violations(cfg, labels):
            errors.append(f"row {i}: {violations(cfg, labels)[0]}")
        else:
            append_jsonl(paths.human, {
                "id": str(r["id"]).strip(), "labels": labels, "pick": pick or None,
                "ambiguous": (r.get("ambiguous") or "").strip().lower() in {"1", "x", "y", "yes", "true"},
                "note": r.get("note", ""), "annotator": annotator, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            ok += 1
    print(f"imported {ok} answers" + (f", {len(errors)} rejected" if errors else ""))
    for e in errors[:25]:
        print("  ", e)
    return ok, errors
