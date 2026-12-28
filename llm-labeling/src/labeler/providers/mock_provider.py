"""Offline provider for dry runs (`labeler --mock ...`): no network, deterministic.

If the text is found in the gold file it answers with the gold labels (an "oracle"), then deliberately
flips some answers (`options.noise` = % of rows where it makes one mistake) so the two mocks disagree sometimes. Unknown text gets a
hash-based but constraint-consistent answer. Numbers from mock runs say NOTHING about real model quality.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..config import Config, ModelCfg
from ..constraints import narrow
from ..io_utils import read_csv
from .base import Completion


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


class MockProvider:
    def __init__(self, mcfg: ModelCfg, cfg: Config):
        self.m, self.cfg = mcfg, cfg
        self.noise = int(mcfg.options.get("noise", 15))
        self.oracle: dict[str, dict[str, str]] = {}
        path = mcfg.options.get("oracle_gold")
        if path and Path(path).exists():
            for r in read_csv(path):
                self.oracle[(r.get(cfg.text_col) or "").strip()] = {t: (r.get(t) or "").strip() for t in cfg.tasks}

    def _consistent(self, text: str) -> dict[str, str]:
        labels: dict[str, str] = {}
        for t in self.cfg.tasks:
            opts = narrow(self.cfg, labels, t, list(self.cfg.tasks[t]))
            labels[t] = opts[_h(f"{text}|{t}") % len(opts)]
        return labels

    def _answer(self, text: str) -> dict[str, dict]:
        base = dict(self.oracle.get(text) or self._consistent(text))
        tasks = list(self.cfg.tasks)
        h = _h(f"{self.m.key}|{text}")
        flipped_axis = None
        if h % 100 < self.noise:  # this model makes ONE mistake on this row (like a real labeler would)
            flipped_axis = tasks[(h // 100) % len(tasks)]
            other = [l for l in self.cfg.tasks[flipped_axis] if l != base[flipped_axis]]
            base[flipped_axis] = other[(h // 1000) % len(other)]
            if flipped_axis == tasks[0]:  # an error on the first axis usually drags the dependent axes along
                for t in tasks[1:]:
                    opts = narrow(self.cfg, base, t, list(self.cfg.tasks[t]))
                    if base[t] not in opts:
                        base[t] = opts[_h(f"{self.m.key}|{text}|{t}") % len(opts)]
        out = {}
        for t in tasks:
            ht = _h(f"{self.m.key}|{t}|{text}")
            conf = round((0.5 + (ht % 35) / 100) if t == flipped_axis else (0.8 + (ht % 20) / 100), 2)
            out[t] = {"label": base[t], "confidence": conf, "reason": "mock"}
        return out

    def complete(self, system: str, user: str) -> Completion:
        items = re.findall(r'<text id="(\d+)">\n(.*?)\n</text>', user, flags=re.S)
        if items:  # batch request
            results = [{"id": i, **self._answer(t.strip())} for i, t in items]
            return Completion(json.dumps({"results": results}, ensure_ascii=False), 100 * len(items), 20 * len(items))
        text = user.removeprefix("<text>\n").removesuffix("\n</text>").strip()
        return Completion(json.dumps(self._answer(text), ensure_ascii=False), 100, 20)
