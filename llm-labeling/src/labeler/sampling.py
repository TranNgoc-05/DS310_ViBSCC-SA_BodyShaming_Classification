"""Gold set helpers: validation, candidate sampling, dev/test split."""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from .config import Config
from .constraints import violations
from .data import load_rows
from .io_utils import read_csv, write_csv


def check_gold(cfg: Config, rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    """Return (valid rows, problems). Invalid rows (bad label, broken constraint, dup id) are excluded."""
    need = [cfg.id_col, cfg.text_col, *cfg.tasks]
    if not rows:
        return [], ["gold file is empty"]
    missing = [c for c in need if c not in rows[0]]
    if missing:
        return [], [f"gold is missing columns: {missing} (found: {list(rows[0])})"]
    good, problems, seen = [], [], set()
    for i, r in enumerate(rows, start=2):
        rid = str(r[cfg.id_col]).strip()
        labels = {t: (r.get(t) or "").strip() for t in cfg.tasks}
        bad = [f"{t}={l!r}" for t, l in labels.items() if l not in cfg.tasks[t]]
        if not rid or not (r[cfg.text_col] or "").strip():
            problems.append(f"row {i}: empty id or text")
        elif rid in seen:
            problems.append(f"row {i} (id={rid}): duplicate id")
        elif bad:
            problems.append(f"row {i} (id={rid}): invalid label(s) {', '.join(bad)}")
        elif violations(cfg, labels):
            problems.append(f"row {i} (id={rid}): {violations(cfg, labels)[0]}")
        else:
            seen.add(rid)
            good.append(r)
    return good, problems


def tuple_key(cfg: Config, labels: dict[str, str], keys: list[str] | None = None) -> str:
    return "|".join(labels[t] for t in (keys or list(cfg.tasks)))


def sample_gold_candidates(cfg: Config, n: int, out: str | Path) -> Path:
    """Random sample of the raw data for humans to annotate as the gold set.

    Pure random sampling may miss rare label combinations. After a pilot run, top up with
    rows where the models predict a rare combination (e.g. S_OTH).
    """
    rows = load_rows(cfg)
    picked = random.Random(cfg.seed).sample(rows, min(n, len(rows)))
    write_csv(out, [{"id": r["id"], "text": r["text"], **{t: "" for t in cfg.tasks}} for r in picked],
              ["id", "text", *cfg.tasks])
    print(f"{len(picked)} rows to annotate -> {out}")
    for t in cfg.tasks:
        print(f"  column {t}: {' | '.join(cfg.tasks[t])}")
    return Path(out)


def split_gold(cfg: Config, gold_path: str | Path, out_dir: str | Path) -> None:
    """Stratified dev/test split. Test is touched ONCE, when the prompt is frozen."""
    good, problems = check_gold(cfg, read_csv(gold_path))
    if problems:
        raise RuntimeError("Fix the gold file first:\n  " + "\n  ".join(problems[:20])
                           + (f"\n  ... (+{len(problems) - 20} more)" if len(problems) > 20 else ""))
    strata: dict[str, list[dict]] = defaultdict(list)
    for r in good:
        strata[tuple_key(cfg, {t: r[t].strip() for t in cfg.tasks}, cfg.gold_stratify)].append(r)
    rng = random.Random(cfg.seed)
    dev, test = [], []
    for _, items in sorted(strata.items()):
        rng.shuffle(items)
        k = max(1, round(len(items) * cfg.gold_dev_ratio)) if len(items) > 1 else 1
        dev += items[:k]
        test += items[k:]
    fields = list(good[0].keys())
    write_csv(Path(out_dir) / "dev.csv", dev, fields)
    write_csv(Path(out_dir) / "test.csv", test, fields)
    thin = [k for k, v in strata.items() if len(v) < 4]
    print(f"gold: {len(dev)} dev / {len(test)} test, {len(strata)} strata (by {cfg.gold_stratify}) -> {out_dir}")
    if thin:
        print(f"  [note] {len(thin)} strata have <4 rows ({', '.join(sorted(thin)[:6])}...): too few to measure; add gold rows for them")
