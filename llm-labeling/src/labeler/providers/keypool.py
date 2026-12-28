"""Rotate several API keys while respecting each key's requests-per-minute and requests-per-day.

* RPM: each key gets at most one request every 60/rpm seconds (shared across worker threads).
* RPD: usage is counted per key and per *Pacific-time* day (Google resets at midnight Pacific) and is
  persisted on disk, so stopping and restarting the program does not forget what was already spent.
  Every attempt is counted (conservative).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from .errors import FatalProviderError, QuotaExhausted


def pacific_today() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat()
    except Exception:  # noqa: BLE001 - tzdata missing (e.g. Windows): fixed UTC-8 is off by 1h in summer only
        return (datetime.now(timezone.utc) - timedelta(hours=8)).date().isoformat()


def mask(key: str) -> str:
    return f"...{key[-4:]}"


class KeyPool:
    def __init__(self, keys: list[str], rpm: float | None, rpd: int | None, state_dir: Path,
                 tpm: float | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 today: Callable[[], str] = pacific_today):
        if not keys:
            raise FatalProviderError("no API keys configured")
        self.keys = list(dict.fromkeys(keys))  # de-duplicate, keep order
        self.interval = 60.0 / rpm if rpm else 0.0
        self.rpd = rpd
        self.tpm = tpm
        self.dir = Path(state_dir)
        self.clock, self.sleep, self.today = clock, sleep, today
        self.lock = threading.Lock()
        self.next_ok = {k: 0.0 for k in self.keys}
        self.disabled: set[str] = set()
        self.state = {k: self._load(k) for k in self.keys}

    # ---- persistence -------------------------------------------------
    def _file(self, key: str) -> Path:
        return self.dir / f"key_{hashlib.sha256(key.encode()).hexdigest()[:10]}.json"

    def _load(self, key: str) -> dict:
        try:
            return json.loads(self._file(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"date": "", "used": 0, "exhausted": False}

    def _save(self, key: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._file(key).write_text(json.dumps(self.state[key]), encoding="utf-8")

    def _roll(self, key: str, day: str) -> dict:
        st = self.state[key]
        if st["date"] != day:
            st.update(date=day, used=0, exhausted=False)
        return st

    # ---- public ------------------------------------------------------
    def usable(self, day: str) -> list[str]:
        out = []
        for k in self.keys:
            st = self._roll(k, day)
            if k in self.disabled or st["exhausted"] or (self.rpd is not None and st["used"] >= self.rpd):
                continue
            out.append(k)
        return out

    def acquire(self, tokens: int = 0) -> str:
        """Pick the key that is free soonest, reserve its slot, wait for it, return the key.

        `tokens` = estimated tokens of this request; with `tpm` set, the next request on the same key is
        delayed so that the tokens-per-minute budget is respected too.
        """
        with self.lock:
            day = self.today()
            cands = self.usable(day)
            if not cands:
                if len(self.disabled) == len(self.keys):
                    raise FatalProviderError("all API keys were rejected (invalid or forbidden)")
                raise QuotaExhausted(f"daily quota used up on all {len(self.keys)} key(s) "
                                     f"(Pacific day {day}); resume after the reset")
            k = min(cands, key=lambda c: self.next_ok[c])
            now = self.clock()
            start = max(now, self.next_ok[k])
            gap = max(self.interval, (tokens / self.tpm * 60.0) if (self.tpm and tokens) else 0.0)
            self.next_ok[k] = start + gap
            self.state[k]["used"] += 1
            self._save(k)
            wait = start - now
        if wait > 0:
            self.sleep(wait)
        return k

    def mark_exhausted(self, key: str) -> None:
        with self.lock:
            self._roll(key, self.today())["exhausted"] = True
            self._save(key)

    def disable(self, key: str) -> None:
        with self.lock:
            self.disabled.add(key)

    def remaining(self) -> int | None:
        """Requests left today across all keys (None if no rpd is configured)."""
        if self.rpd is None:
            return None
        with self.lock:
            day = self.today()
            return sum(self.rpd - self._roll(k, day)["used"] for k in self.usable(day))
