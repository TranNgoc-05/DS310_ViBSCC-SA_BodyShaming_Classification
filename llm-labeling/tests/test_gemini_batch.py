"""Gemini provider + key pool + batch mode + quota-aware stop/resume (no network: local fake server)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from conftest import write_csv  # noqa: F401
from labeler import runner
from labeler.cli import main
from labeler.config import load_config
from labeler.io_utils import read_jsonl
from labeler.providers import gemini_provider as gp
from labeler.providers.errors import BlockedError, FatalProviderError, QuotaExhausted
from labeler.providers.keypool import KeyPool
from labeler.providers.base import Completion
from labeler.schema import parse_batch_output

OK_ITEM = {"c_label": {"label": "C1", "confidence": 0.9}, "s_label": {"label": "S_FIG", "confidence": 0.9},
           "a_label": {"label": "A_BODY", "confidence": 0.9}}


def cfg_of(project):
    return load_config(project / "config.yaml", mock=True)


# ---------- batch parsing ----------
def test_parse_batch_partial_and_garbage(project):
    cfg = cfg_of(project)
    raw = json.dumps({"results": [
        {"id": "1", **OK_ITEM},
        {"id": "2", "c_label": {"label": "C9"}, "s_label": {"label": "S0"}, "a_label": {"label": "A0"}},  # bad label
        {"id": "1", **OK_ITEM},   # duplicate ignored
        {"id": "99", **OK_ITEM},  # unknown id ignored
    ]})
    ok, errs = parse_batch_output(raw, cfg, 4)
    assert set(ok) == {"1"} and set(errs) == {"2", "3", "4"} and "missing" in errs["3"]
    ok, errs = parse_batch_output("garbage", cfg, 2)
    assert not ok and set(errs) == {"1", "2"}
    ok, _ = parse_batch_output(json.dumps([{"id": 1, **OK_ITEM}]), cfg, 1)  # bare list + int id accepted
    assert "1" in ok


# ---------- key pool ----------
def test_keypool_rpd_persists_and_rolls_over(tmp_path):
    day = {"d": "2026-12-01"}
    mk = lambda: KeyPool(["k1"], rpm=None, rpd=2, state_dir=tmp_path, today=lambda: day["d"], sleep=lambda s: None)  # noqa: E731
    pool = mk()
    pool.acquire(); pool.acquire()
    with pytest.raises(QuotaExhausted):
        pool.acquire()
    with pytest.raises(QuotaExhausted):  # a NEW process still remembers today's usage
        mk().acquire()
    day["d"] = "2026-12-02"  # quota reset
    assert mk().acquire() == "k1"


def test_keypool_rpm_pacing_and_rotation(tmp_path):
    t = {"now": 100.0}
    waits = []
    pool = KeyPool(["k1", "k2"], rpm=5, rpd=None, state_dir=tmp_path, clock=lambda: t["now"],
                   sleep=waits.append, today=lambda: "d")
    first = [pool.acquire(), pool.acquire()]          # two keys -> no waiting
    assert sorted(first) == ["k1", "k2"] and waits == []
    pool.acquire()                                     # both used just now -> must wait 12 s (60/5)
    assert waits and abs(waits[-1] - 12.0) < 1e-6


def test_keypool_disabled_and_exhausted_errors(tmp_path):
    pool = KeyPool(["k1"], rpm=None, rpd=None, state_dir=tmp_path, today=lambda: "d", sleep=lambda s: None)
    pool.disable("k1")
    with pytest.raises(FatalProviderError):
        pool.acquire()
    pool = KeyPool(["k1"], rpm=None, rpd=None, state_dir=tmp_path / "x", today=lambda: "d", sleep=lambda s: None)
    pool.mark_exhausted("k1")
    with pytest.raises(QuotaExhausted):
        pool.acquire()


# ---------- Gemini provider against a local fake server ----------
@pytest.fixture()
def fake(monkeypatch):
    """behaviour per key: ok | perday | perminute_once | badkey | blocked"""
    state = {"behaviour": {}, "calls": {}, "bodies": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            key = self.headers["x-goog-api-key"]
            state["bodies"].append(body)
            state["calls"][key] = state["calls"].get(key, 0) + 1
            beh = state["behaviour"][key]
            code, out = 200, {"candidates": [{"content": {"parts": [{"text": '{"results": []}'}]}, "finishReason": "STOP"}],
                              "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}
            if beh == "perday":
                code, out = 429, {"error": {"message": "Quota exceeded GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}
            elif beh == "perminute_once" and state["calls"][key] == 1:
                code, out = 429, {"error": {"message": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                                            "details": [{"retryDelay": "7s"}]}}
            elif beh == "badkey":
                code, out = 400, {"error": {"message": "API key not valid. Please pass a valid API key."}}
            elif beh == "blocked":
                out = {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}
            raw = json.dumps(out).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("GEMINI_BASE_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setattr(gp, "_sleep", lambda s: state.setdefault("slept", []).append(s))
    yield state
    srv.shutdown()


def provider(project, monkeypatch, keys, **kw):
    monkeypatch.setenv("GEMINI_API_KEYS", ",".join(keys))
    cfg = cfg_of(project)
    from dataclasses import replace
    m = replace(cfg.models["A"], provider="gemini", model="gemini-test", rpm=None, rpd=kw.get("rpd"),
                options=kw.get("options", {}))
    return gp.GeminiProvider(m, cfg)


def test_provider_rotates_on_daily_limit_and_skips_bad_keys(project, fake, monkeypatch):
    fake["behaviour"] = {"K1": "perday", "K2": "badkey", "K3": "ok"}
    p = provider(project, monkeypatch, ["K1", "K2", "K3"])
    comp = p.complete("sys", "user")
    assert isinstance(comp, Completion) and comp.input_tokens == 10
    for _ in range(3):  # K1 and K2 are never used again today
        p.complete("sys", "user")
    assert fake["calls"] == {"K1": 1, "K2": 1, "K3": 4}


def test_provider_all_keys_exhausted_and_all_bad(project, fake, monkeypatch):
    fake["behaviour"] = {"K1": "perday", "K2": "perday"}
    with pytest.raises(QuotaExhausted):
        provider(project, monkeypatch, ["K1", "K2"]).complete("s", "u")
    fake["behaviour"] = {"K3": "badkey"}
    with pytest.raises(FatalProviderError):
        provider(project, monkeypatch, ["K3"]).complete("s", "u")


def test_provider_per_minute_waits_then_succeeds(project, fake, monkeypatch):
    fake["behaviour"] = {"K1": "perminute_once"}
    assert provider(project, monkeypatch, ["K1"]).complete("s", "u").text
    assert fake["slept"] == [7.0]  # honoured the retryDelay the server asked for


def test_provider_blocked_and_options(project, fake, monkeypatch):
    fake["behaviour"] = {"K1": "blocked"}
    with pytest.raises(BlockedError):
        provider(project, monkeypatch, ["K1"], options={"relax_safety": True, "thinking_budget": 0}).complete("s", "u")
    body = fake["bodies"][0]
    assert len(body["safetySettings"]) == 4 and body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert body["generationConfig"]["responseMimeType"] == "application/json"


# ---------- runner: batching, quota stop, resume ----------
def cli(project, *args):
    return main(["-c", str(project / "config.yaml"), "--mock", *args])


def test_batch_mode_end_to_end_with_mock(project):
    # config.yaml: model A batch_size=25, model B batch_size=20 -> both use the batch prompt
    assert cli(project, "run", "--run-id", "b", "--input", str(project / "data/gold/gold.csv")) == 0
    a = read_jsonl(project / "runs_mock/b/raw_A.jsonl")
    b = read_jsonl(project / "runs_mock/b/raw_B.jsonl")
    assert len(a) == len(b) == 60 and all(r["parsed"] for r in a + b)
    for k in ("A", "B"):
        assert "NHIỀU" in (project / f"runs_mock/b/system_prompt_{k}.txt").read_text(encoding="utf-8")
    assert cli(project, "eval", "--run-id", "b", "--gold", str(project / "data/gold/gold.csv")) == 0


def test_single_row_prompt_variant_has_no_batch_rule(project):
    from labeler.prompt import build_system_prompt
    cfg = cfg_of(project)
    single, batch = build_system_prompt(cfg, batch=False), build_system_prompt(cfg, batch=True)
    assert "NHIỀU" not in single and "NHIỀU" in batch and '"results"' in batch and '"results"' not in single
    assert "<<" not in single and "<<" not in batch


def test_runner_stops_cleanly_on_quota_and_resumes(project, monkeypatch, capsys):
    cfg = cfg_of(project)

    class Flaky:
        calls = 0
        allowed = 2

        def __init__(self, *a):
            pass

        def complete(self, system, user):
            Flaky.calls += 1
            if Flaky.calls > Flaky.allowed:
                raise QuotaExhausted("test: daily quota used up")
            n = user.count('<text id="')
            res = [{"id": str(i), **OK_ITEM} for i in range(1, n + 1)]
            return Completion(json.dumps({"results": res}), 10, 10)

    monkeypatch.setattr(runner, "make_provider", lambda m, c: Flaky())
    from labeler.data import load_rows
    from labeler.prompt import build_system_prompt
    from labeler.runs import init_meta, run_paths
    rows = load_rows(cfg, project / "data/raw/data.csv")[:100]
    paths = run_paths(cfg, "q")
    prompts = {k: build_system_prompt(cfg, batch=m.batch_size > 1) for k, m in cfg.models.items()}
    init_meta(cfg, paths, prompts, project / "data/raw/data.csv")
    runner.run(cfg, paths, rows, prompts, only="A")  # 100 rows / 25 = 4 requests, only 2 allowed
    done = read_jsonl(paths.raw("A"))
    assert len(done) == 50 and "STOPPED EARLY" in capsys.readouterr().out
    Flaky.calls, Flaky.allowed = 0, 10  # next day: quota is back
    runner.run(cfg, paths, rows, prompts, only="A")
    final = {r["id"]: r for r in read_jsonl(paths.raw("A"))}
    assert len(final) == 100 and all(r["parsed"] for r in final.values())
    assert len(read_jsonl(paths.raw("A"))) == 100  # nothing was re-requested or duplicated


def test_batch_partial_failure_only_retries_missing_rows(project, monkeypatch):
    cfg = cfg_of(project)

    class DropsOne:
        def complete(self, system, user):
            n = user.count('<text id="')
            res = [{"id": str(i), **OK_ITEM} for i in range(1, n + 1) if i != 3]  # never answers row 3
            return Completion(json.dumps({"results": res}), 10, 10)

    monkeypatch.setattr(runner, "make_provider", lambda m, c: DropsOne())
    from labeler.data import load_rows
    from labeler.prompt import build_system_prompt
    from labeler.runs import init_meta, run_paths
    rows = load_rows(cfg, project / "data/raw/data.csv")[:25]
    paths = run_paths(cfg, "p")
    prompts = {k: build_system_prompt(cfg, batch=m.batch_size > 1) for k, m in cfg.models.items()}
    init_meta(cfg, paths, prompts, project / "data/raw/data.csv")
    runner.run(cfg, paths, rows, prompts, only="A")
    recs = {r["id"]: r for r in read_jsonl(paths.raw("A"))}
    assert len(recs) == 25 and sum(r["parsed"] is None for r in recs.values()) == 1
    bad = next(r for r in recs.values() if r["parsed"] is None)
    assert "missing" in bad["error"] and bad["raw"]  # raw kept for debugging
