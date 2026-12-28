"""Load the rows to be labeled."""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .io_utils import read_csv, read_jsonl


class DataError(ValueError):
    pass


def load_rows(cfg: Config, path: str | Path | None = None, limit: int | None = None) -> list[dict[str, str]]:
    """Return [{"id": str, "text": str}, ...]. CSV or JSONL. Fails loudly on bad data."""
    p = Path(path) if path else cfg.input_path
    if not p.exists():
        raise DataError(f"Input file not found: {p}")
    raw = read_jsonl(p) if p.suffix == ".jsonl" else read_csv(p)
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, r in enumerate(raw, start=1):
        rid = str(r.get(cfg.id_col, "")).strip()
        text = str(r.get(cfg.text_col, "") or "").strip()
        if not rid:
            raise DataError(f"{p} row {i}: empty `{cfg.id_col}`")
        if rid in seen:
            raise DataError(f"{p} row {i}: duplicate id {rid!r}")
        if not text:
            raise DataError(f"{p} row {i} (id={rid}): empty `{cfg.text_col}`")
        seen.add(rid)
        out.append({"id": rid, "text": text})
    return out[:limit] if limit else out
