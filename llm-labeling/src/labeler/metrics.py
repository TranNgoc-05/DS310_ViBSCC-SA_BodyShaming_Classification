"""Pure-python metrics (no numpy/sklearn needed)."""
from __future__ import annotations

import math
from collections import Counter


def accuracy(y: list[str], p: list[str]) -> float:
    return sum(a == b for a, b in zip(y, p)) / len(y) if y else float("nan")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def confusion(y: list[str], p: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    cm = {a: {b: 0 for b in labels} for a in labels}
    for a, b in zip(y, p):
        if a in cm and b in cm[a]:
            cm[a][b] += 1
    return cm


def prf(y: list[str], p: list[str], labels: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for lab in labels:
        tp = sum(a == lab and b == lab for a, b in zip(y, p))
        fp = sum(a != lab and b == lab for a, b in zip(y, p))
        fn = sum(a == lab and b != lab for a, b in zip(y, p))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out[lab] = {"precision": pr, "recall": rc, "f1": f1, "support": tp + fn}
    return out


def macro_f1(scores: dict[str, dict[str, float]]) -> float:
    fs = [s["f1"] for s in scores.values() if s["support"] > 0]
    return sum(fs) / len(fs) if fs else float("nan")


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] / n * cb[l] / n for l in set(ca) | set(cb))
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)
