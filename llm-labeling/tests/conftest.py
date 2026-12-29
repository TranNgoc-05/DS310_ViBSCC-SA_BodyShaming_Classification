"""Tests build their own synthetic project in a temp dir: they never depend on (or touch) data/ or runs/."""
import csv
import random
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VALID = [("C0", "S0", "A0")] + [("C1", s, a) for s in ("S_LEX", "S_FIG", "S_OTH") for a in ("A_BODY", "A_HEAD", "A_GEN")] \
        + [("C2", "S0", a) for a in ("A_BODY", "A_HEAD", "A_GEN")]


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture()
def project(tmp_path):
    shutil.copy(ROOT / "config.yaml", tmp_path / "config.yaml")
    shutil.copytree(ROOT / "prompts", tmp_path / "prompts")
    guideline = tmp_path / "guideline"
    guideline.mkdir()
    shutil.copy(ROOT / "guideline" / "guideline_public.md", guideline)
    rng = random.Random(0)
    gold = [(i, f"gold text number {i} xyz", *VALID[i % len(VALID)]) for i in range(1, 61)]
    raw = [(g[0], g[1]) for g in gold] + [(i, f"raw text number {i} abc") for i in range(1001, 1241)]
    write_csv(tmp_path / "data/gold/gold.csv", ["id", "text", "c_label", "s_label", "a_label"], gold)
    write_csv(tmp_path / "data/raw/data.csv", ["id", "text"], raw)
    return tmp_path
