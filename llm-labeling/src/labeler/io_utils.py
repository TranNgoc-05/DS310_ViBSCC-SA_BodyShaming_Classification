"""Small stdlib-only helpers for JSONL / CSV."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file. Lines starting with '#' and blank lines are ignored.

    A corrupt *last* line (e.g. process killed mid-write) is skipped with a
    warning so that a run can always be resumed; corruption elsewhere raises.
    """
    p = Path(path)
    if not p.exists():
        return []
    lines = [
        (n, ln.strip())
        for n, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if ln.strip() and not ln.strip().startswith("#")
    ]
    out: list[dict[str, Any]] = []
    for idx, (n, ln) in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError as e:
            if idx == len(lines) - 1:
                print(f"[warn] {p}:{n}: ignoring truncated last line", file=sys.stderr)
            else:
                raise ValueError(f"{p}:{n}: invalid JSON ({e})") from e
    return out


def append_jsonl(path: str | Path, rec: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def write_jsonl(path: str | Path, recs: Iterable[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write CSV as UTF-8 with BOM so Excel / Google Sheets read Vietnamese correctly."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def latest_by(recs: Iterable[dict[str, Any]], key: Callable[[dict[str, Any]], Any]) -> dict[Any, dict[str, Any]]:
    """Append-only logs: the last record for a key wins."""
    out: dict[Any, dict[str, Any]] = {}
    for r in recs:
        out[key(r)] = r
    return out
