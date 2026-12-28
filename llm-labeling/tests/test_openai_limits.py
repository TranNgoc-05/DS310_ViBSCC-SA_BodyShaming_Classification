"""OpenAI provider pacing + rate-limit handling, tested without the SDK or the network."""
from dataclasses import replace

import pytest

from labeler.config import load_config
from labeler.providers import openai_provider as op
from labeler.providers.base import Completion
from labeler.providers.errors import BlockedError, FatalProviderError, ProviderError, QuotaExhausted
from labeler.providers.keypool import KeyPool
from labeler.providers.ratelimit import classify, estimate_tokens, parse_wait


class Err(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status_code, self.message = status, message


@pytest.mark.parametrize("text,expected", [
    ("Rate limit reached ... Please try again in 6.5s.", 6.5),
    ("Please try again in 120ms.", 0.12),
    ("Please try again in 1m30s.", 90.0),
    ("no hint here", None),
])
def test_parse_wait(text, expected):
    assert parse_wait(text) == expected


@pytest.mark.parametrize("status,msg,kind", [
    (429, "Rate limit reached for gpt-5.5 on requests per day (RPD): Limit 50, Used 50", "daily"),
    (429, "Rate limit reached on tokens per min (TPM): Limit 10000. Please try again in 5s", "minute"),
    (429, "You exceeded your current quota, please check your plan and billing details", "no_credit"),
    (401, "Incorrect API key provided", "auth"),
    (404, "The model `x` does not exist", "not_found"),
    (400, "Unsupported value: 'temperature' does not support 0", "bad_request"),
    (500, "server error", "other"),
])
def test_classify(status, msg, kind):
    assert classify(Err(status, msg))[0] == kind


def test_pool_tpm_pacing(tmp_path):
    t, waits = {"now": 0.0}, []
    pool = KeyPool(["k"], rpm=None, rpd=None, tpm=9000, state_dir=tmp_path, clock=lambda: t["now"],
                   sleep=waits.append, today=lambda: "d")
    pool.acquire(tokens=7000)          # first request is immediate ...
    pool.acquire(tokens=7000)          # ... the next must wait 7000/9000 of a minute
    assert abs(waits[-1] - 7000 / 9000 * 60) < 1e-6


def make(project, monkeypatch, keys=("K1",), **kw):
    monkeypatch.setenv("OPENAI_API_KEYS", ",".join(keys))
    monkeypatch.setattr(op.OpenAIProvider, "_make_client", staticmethod(lambda key: object()))
    sleeps = []
    monkeypatch.setattr(op, "_sleep", sleeps.append)
    cfg = load_config(project / "config.yaml", mock=True)
    m = replace(cfg.models["B"], provider="openai", model="gpt-test", rpm=None, rpd=kw.get("rpd"), tpm=None)
    return op.OpenAIProvider(m, cfg), sleeps


def test_minute_limit_waits_as_told_then_succeeds(project, monkeypatch):
    p, sleeps = make(project, monkeypatch)
    calls = []

    def call(key, s, u):
        calls.append(key)
        if len(calls) == 1:
            raise Err(429, "Rate limit reached on requests per min (RPM). Please try again in 8s.")
        return Completion("ok", 1, 1)

    monkeypatch.setattr(p, "_call", call)
    assert p.complete("s", "u").text == "ok" and sleeps == [9.0]  # 8s + 1s margin


def test_daily_limit_rotates_keys_and_then_stops(project, monkeypatch):
    p, _ = make(project, monkeypatch, keys=("K1", "K2"))
    used = []

    def call(key, s, u):
        used.append(key)
        if key == "K1":
            raise Err(429, "Rate limit reached on requests per day (RPD): Limit 50, Used 50")
        return Completion("ok", 1, 1)

    monkeypatch.setattr(p, "_call", call)
    p.complete("s", "u"); p.complete("s", "u")
    assert used.count("K1") == 1 and used.count("K2") == 2  # K1 is skipped for the rest of the day

    def all_daily(key, s, u):
        raise Err(429, "requests per day (RPD) exceeded")

    p2, _ = make(project, monkeypatch, keys=("A1",))
    monkeypatch.setattr(p2, "_call", all_daily)
    with pytest.raises(QuotaExhausted):
        p2.complete("s", "u")


def test_fatal_and_transient_errors(project, monkeypatch):
    p, _ = make(project, monkeypatch)
    for status, msg, exc in [(429, "You exceeded your current quota, billing", FatalProviderError),
                             (404, "model not found", FatalProviderError),
                             (400, "temperature unsupported", FatalProviderError),
                             (500, "boom", ProviderError)]:
        monkeypatch.setattr(p, "_call", lambda k, s, u, st=status, m=msg: (_ for _ in ()).throw(Err(st, m)))
        with pytest.raises(exc):
            p.complete("s", "u")
    monkeypatch.setattr(p, "_call", lambda k, s, u: (_ for _ in ()).throw(BlockedError("empty output")))
    with pytest.raises(BlockedError):  # not retried
        p.complete("s", "u")


def test_estimate_is_conservative():
    assert estimate_tokens("a" * 250) >= 100
