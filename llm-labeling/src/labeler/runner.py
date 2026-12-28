"""Run both models over the rows: async, append-only, resumable, quota-aware.

Batch mode (`batch_size` > 1): several rows go into ONE request, which is what makes tiny daily quotas
(e.g. 20 requests/day) workable. Results are still written per row, so merge/eval/review are unchanged.
"""
from __future__ import annotations

import asyncio
import random
import time
from pathlib import Path
from typing import Any

from .config import Config, ModelCfg
from .io_utils import append_jsonl, latest_by, read_jsonl
from .prompt import user_message, user_message_batch
from .providers import make_provider
from .providers.errors import BlockedError, FatalProviderError, QuotaExhausted
from .runs import RunPaths, load_meta, load_run_rows
from .schema import parse_batch_output, parse_output


async def _run_model(cfg: Config, mcfg: ModelCfg, rows: list[dict[str, str]], system_prompt: str,
                     out_path: Path) -> str | None:
    """Returns None if everything was attempted, or a human-readable reason why it stopped early."""
    batch = mcfg.batch_size > 1
    try:
        provider = make_provider(mcfg, cfg)
    except FatalProviderError as e:
        return f"fatal: {e}"
    existing = latest_by(read_jsonl(out_path), lambda r: str(r["id"]))
    todo = [r for r in rows if existing.get(r["id"], {}).get("parsed") is None]
    chunks = [todo[i:i + mcfg.batch_size] for i in range(0, len(todo), mcfg.batch_size)]
    total, done = len(todo), 0
    print(f"[{mcfg.key}] {mcfg.provider}:{mcfg.model}  rows to do: {total} in {len(chunks)} request(s)"
          f" (batch_size={mcfg.batch_size}; already ok: {len(rows) - total})")
    sem = asyncio.Semaphore(mcfg.concurrency)
    stop: dict[str, str | None] = {"why": None}

    async def call(chunk: list[dict[str, str]]) -> list[dict[str, Any]] | None:
        n = len(chunk)
        user = user_message_batch([r["text"] for r in chunk]) if batch else user_message(chunk[0]["text"])
        net_tries = parse_tries = in_tok = out_tok = 0
        ok: dict[str, dict] = {}
        errs: dict[str, str] = {}
        raw, err = "", None
        while True:
            if stop["why"]:
                return None
            try:
                comp = await asyncio.to_thread(provider.complete, system_prompt, user)
            except QuotaExhausted as e:
                stop["why"] = f"quota exhausted: {e}"
                return None
            except FatalProviderError as e:
                stop["why"] = f"fatal: {e}"
                return None
            except BlockedError as e:  # same input would be blocked again: do not retry
                err = f"blocked: {e}"
                break
            except Exception as e:  # noqa: BLE001 - network / 5xx / rate limit
                net_tries += 1
                err = f"{type(e).__name__}: {e}"
                if net_tries >= mcfg.max_retries:
                    break
                await asyncio.sleep(min(60.0, 2.0**net_tries + random.random()))
                continue
            in_tok += comp.input_tokens
            out_tok += comp.output_tokens
            raw = comp.text
            if batch:
                ok, errs = parse_batch_output(raw, cfg, n)
            else:
                p, e = parse_output(raw, cfg)
                ok, errs = ({"1": p}, {}) if p else ({}, {"1": e or "invalid"})
            parse_tries += 1
            if len(ok) == n or parse_tries >= 2:  # temp=0 -> same output again; retry once only
                break
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        recs = []
        for idx, row in enumerate(chunk, 1):
            p = ok.get(str(idx))
            recs.append({
                "id": row["id"], "model_key": mcfg.key, "provider": mcfg.provider, "model": mcfg.model,
                "prompt_version": cfg.prompt_version, "ts": ts, "parsed": p,
                "error": None if p else (errs.get(str(idx)) or err or "no result"),
                "raw": raw if (not batch or not p) else "",  # keep batch responses only for failures (debugging)
                "input_tokens": in_tok // n, "output_tokens": out_tok // n,
            })
        return recs

    async def one(chunk: list[dict[str, str]]) -> None:
        nonlocal done
        async with sem:
            recs = await call(chunk)
        if recs is None:
            return
        for rec in recs:
            append_jsonl(out_path, rec)  # flushed immediately -> safe to Ctrl-C and resume
        done += len(recs)
        if len(recs) and (done % 50 < len(recs) or done == total):
            print(f"[{mcfg.key}] {done}/{total} rows")

    await asyncio.gather(*(one(c) for c in chunks))
    return stop["why"]


async def _run_all(cfg: Config, paths: RunPaths, rows: list[dict[str, str]], prompts: dict[str, str],
                   only: str | None) -> None:
    keys = [only] if only else list(cfg.models)
    results = await asyncio.gather(*(_run_model(cfg, cfg.models[k], rows, prompts[k], paths.raw(k)) for k in keys))
    for k, why in zip(keys, results):
        if why:
            print(f"\n[{k}] STOPPED EARLY: {why}")
            if why.startswith("quota"):
                print(f"[{k}] Everything finished so far is saved. Re-run the SAME command after the daily quota "
                      f"resets (midnight Pacific = about 14:00-15:00 Vietnam time), or add more API keys.")


def run(cfg: Config, paths: RunPaths, rows: list[dict[str, str]], prompts: dict[str, str],
        only: str | None = None) -> None:
    try:
        asyncio.run(_run_all(cfg, paths, rows, prompts, only))
    except KeyboardInterrupt:
        print("\nInterrupted. Everything finished so far is saved; re-run the same command to resume.")


def status(cfg: Config, paths: RunPaths) -> None:
    meta = load_meta(paths)
    rows = load_run_rows(cfg, paths)
    print(f"run={paths.dir.name}  rows={len(rows)}  prompt={meta['prompt_version']}@{meta['prompt_sha']}")
    for k, m in cfg.models.items():
        allrecs = read_jsonl(paths.raw(k))
        latest = latest_by(allrecs, lambda r: str(r["id"]))
        ok = sum(1 for i in (r["id"] for r in rows) if latest.get(i, {}).get("parsed") is not None)
        failed = [latest[i] for i in (r["id"] for r in rows) if i in latest and latest[i].get("parsed") is None]
        tin = sum(r.get("input_tokens", 0) for r in allrecs)
        tout = sum(r.get("output_tokens", 0) for r in allrecs)
        cost = ""
        if m.price_in is not None and m.price_out is not None:
            cost = f"  ~${tin / 1e6 * m.price_in + tout / 1e6 * m.price_out:.2f} (approx., ignores cache discounts)"
        print(f"  [{k}] {m.model}: ok={ok} failed={len(failed)} missing={len(rows) - ok - len(failed)}  "
              f"tokens in/out={tin}/{tout}{cost}")
        reasons: dict[str, int] = {}
        for r in failed:
            key = (r.get("error") or "?").split(":")[0][:40]
            reasons[key] = reasons.get(key, 0) + 1
        if reasons:
            print("       failures: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])))
