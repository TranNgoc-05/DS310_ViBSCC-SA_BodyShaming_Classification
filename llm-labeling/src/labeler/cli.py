"""Command line entry point: `labeler <command>` (see README for the workflow)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import evaluate as evaluate_mod
from . import export as export_mod
from . import merge as merge_mod
from . import qc as qc_mod
from . import review as review_mod
from . import runner, sampling
from .config import ConfigError, load_config
from .data import DataError, load_rows
from .io_utils import read_csv
from .prompt import build_system_prompt
from .runs import RunError, init_meta, run_paths
from .sampling import check_gold, tuple_key

ENV_KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def cmd_validate(cfg, a):
    print(f"project={cfg.project}  prompt={cfg.prompt_version}  mode={'MOCK (offline)' if cfg.mock else 'real'}")
    for t, labels in cfg.tasks.items():
        print(f"  axis {t}: {', '.join(labels)}" + (f" (+{cfg.unsure_label})" if cfg.unsure_label else ""))
    for c in cfg.constraints:
        print("  rule: " + ", ".join(f"{k}={v}" for k, v in c["when"].items()) + " => "
              + "; ".join(f"{k} in {v}" for k, v in c["require"].items()))
    problems = 0
    n_rows = len(load_rows(cfg)) if cfg.input_path.exists() else 0
    for k, m in cfg.models.items():
        extra = f" batch_size={m.batch_size}" if m.batch_size > 1 else ""
        if m.provider in ("gemini", "openai"):
            if m.provider == "gemini":
                from .providers.gemini_provider import load_keys
                keys_env = str(m.options.get("keys_env", "GEMINI_API_KEYS"))
            else:
                from .providers.openai_provider import load_keys
                keys_env = str(m.options.get("keys_env", "OPENAI_API_KEYS"))
            nk = len(load_keys(keys_env))
            ok, note = nk > 0, (f"{nk} key(s)" if nk else f"MISSING keys: set {keys_env} (or the single-key variable) in .env")
            if nk and m.rpd and n_rows:
                per_day = nk * m.rpd * m.batch_size
                note += f"  | capacity ~{per_day} rows/day -> ~{-(-n_rows // per_day)} day(s) for {n_rows} rows"
                reqs = -(-n_rows // m.batch_size)
                gaps = []
                if m.rpm:
                    gaps.append(60.0 / m.rpm)
                if m.tpm:  # rough: system prompt (~chars/2.5) + rows + max_tokens per request
                    gaps.append((8000 / 2.5 + m.batch_size * 120 + m.max_tokens) / m.tpm * 60.0)
                if gaps:
                    note += f", >= {reqs * max(gaps) / nk / 60:.0f} min of pacing in total"
        else:
            env = ENV_KEYS.get(m.provider)
            ok = env is None or bool(os.environ.get(env))
            note = "OK" if ok else f"MISSING env {env}  (copy .env.example to .env)"
        print(f"  model {k}: {m.provider}:{m.model}{extra}  {note}")
        problems += not ok
    if cfg.input_path.exists():
        print(f"  raw:  {cfg.input_path.relative_to(cfg.root)}: {len(load_rows(cfg))} rows OK")
    else:
        print(f"  raw:  {cfg.input_path} NOT FOUND")
        problems += 1
    if cfg.gold_path.exists():
        good, bad = check_gold(cfg, read_csv(cfg.gold_path))
        print(f"  gold: {cfg.gold_path.relative_to(cfg.root)}: {len(good)} valid rows, {len(bad)} problems")
        for b in bad[:10]:
            print("     ", b)
        problems += bool(bad)
        if good:
            from collections import Counter
            cnt = Counter(tuple_key(cfg, {t: r[t].strip() for t in cfg.tasks}) for r in good)
            print("        label combos in gold: " + ", ".join(f"{k}={v}" for k, v in sorted(cnt.items())))
    else:
        print(f"  gold: {cfg.gold_path} not found yet")
    prompt = build_system_prompt(cfg)
    print(f"  system prompt: {len(prompt)} chars (~{len(prompt) // 3} tokens)")
    if any(m.batch_size > 1 for m in cfg.models.values()):
        build_system_prompt(cfg, batch=True)  # fail early if the batch variant cannot be built
    if "TODO" in prompt:
        print("  [warn] prompt still contains TODO placeholders")
    if a.show_prompt:
        print("\n" + "-" * 70 + "\n" + prompt + "-" * 70)
    return 1 if problems else 0


def cmd_run(cfg, a):
    paths = run_paths(cfg, a.run_id)
    input_path = Path(a.input) if a.input else cfg.input_path
    rows = load_rows(cfg, input_path, a.limit)
    prompts = {k: build_system_prompt(cfg, batch=m.batch_size > 1) for k, m in cfg.models.items()}
    init_meta(cfg, paths, prompts, input_path, force=a.force)
    runner.run(cfg, paths, rows, prompts, only=a.only)
    runner.status(cfg, paths)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="labeler", description=__doc__)
    p.add_argument("-c", "--config", default="config.yaml")
    p.add_argument("--mock", action="store_true",
                   help="offline dry run with fake models (results go to runs_mock/, no API key needed)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("validate", help="check config, keys, input, render prompt")
    s.add_argument("--show-prompt", action="store_true")

    s = sub.add_parser("sample-gold", help="random sample of raw data for annotators to build the gold set")
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--out", default="data/gold/to_annotate.csv")

    s = sub.add_parser("split-gold", help="stratified dev/test split of annotated gold")
    s.add_argument("--gold", help="default: gold.path from config")
    s.add_argument("--out-dir", default="data/gold")

    s = sub.add_parser("run", help="run both models (resumable)")
    s.add_argument("--run-id", default="main")
    s.add_argument("--input", help="override input file (e.g. data/gold/dev.csv)")
    s.add_argument("--limit", type=int, help="only the first N rows (pilot)")
    s.add_argument("--only", choices=["A", "B"], help="run a single model")
    s.add_argument("--force", action="store_true", help="ignore prompt/model change guard")

    s = sub.add_parser("status", help="progress, failures, tokens, approx cost")
    s.add_argument("--run-id", default="main")

    s = sub.add_parser("eval", help="score models vs gold")
    s.add_argument("--run-id", required=True)
    s.add_argument("--gold", required=True)

    s = sub.add_parser("merge", help="route each item: auto-accept or human review")
    s.add_argument("--run-id", default="main")

    s = sub.add_parser("review-export", help="write review queue CSV (unresolved items only)")
    s.add_argument("--run-id", default="main")

    s = sub.add_parser("review-import", help="import the filled review CSV")
    s.add_argument("--run-id", default="main")
    s.add_argument("--file", required=True)
    s.add_argument("--annotator", default="human")

    s = sub.add_parser("qc-sample", help="stratified blind QC sample of auto-accepted labels")
    s.add_argument("--run-id", default="main")

    s = sub.add_parser("qc-score", help="score the filled blind QC file")
    s.add_argument("--run-id", default="main")
    s.add_argument("--file", required=True)

    s = sub.add_parser("export", help="write final.csv")
    s.add_argument("--run-id", default="main")
    s.add_argument("--strict", action="store_true", help="require completed review and a current passing QC for auto labels")
    s.add_argument("--out")

    a = p.parse_args(argv)
    try:
        cfg = load_config(a.config, mock=a.mock)
        rp = lambda: run_paths(cfg, a.run_id)  # noqa: E731
        if a.cmd == "validate":
            return cmd_validate(cfg, a)
        if a.cmd == "sample-gold":
            sampling.sample_gold_candidates(cfg, a.n, cfg.root / a.out)
        elif a.cmd == "split-gold":
            sampling.split_gold(cfg, (cfg.root / a.gold) if a.gold else cfg.gold_path, cfg.root / a.out_dir)
        elif a.cmd == "run":
            cmd_run(cfg, a)
        elif a.cmd == "status":
            runner.status(cfg, rp())
        elif a.cmd == "eval":
            evaluate_mod.evaluate(cfg, rp(), a.gold)
        elif a.cmd == "merge":
            merge_mod.merge_run(cfg, rp())
        elif a.cmd == "review-export":
            review_mod.export_queue(cfg, rp())
        elif a.cmd == "review-import":
            _, errors = review_mod.import_filled(cfg, rp(), a.file, a.annotator)
            return 1 if errors else 0
        elif a.cmd == "qc-sample":
            qc_mod.make_sample(cfg, rp())
        elif a.cmd == "qc-score":
            qc_mod.score(cfg, rp(), a.file)
        elif a.cmd == "export":
            export_mod.export_final(cfg, rp(), a.strict, a.out)
        return 0
    except (ConfigError, DataError, RunError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
