"""Run directory layout + run metadata (guards against mixing prompts/models in one run)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .data import load_rows


class RunError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunPaths:
    dir: Path

    def raw(self, key: str) -> Path:
        return self.dir / f"raw_{key}.jsonl"

    @property
    def meta(self) -> Path:
        return self.dir / "meta.json"

    def system_prompt(self, key: str) -> Path:
        return self.dir / f"system_prompt_{key}.txt"

    @property
    def merged(self) -> Path:
        return self.dir / "merged.jsonl"

    @property
    def human(self) -> Path:
        return self.dir / "human.jsonl"

    @property
    def review_dir(self) -> Path:
        return self.dir / "review"

    @property
    def qc_blind(self) -> Path:
        return self.dir / "qc" / "qc_blind.csv"

    @property
    def qc_key(self) -> Path:
        return self.dir / "qc" / "qc_key.jsonl"

    @property
    def qc_report(self) -> Path:
        return self.dir / "qc" / "qc_report.json"

    @property
    def qc_mismatch(self) -> Path:
        return self.dir / "qc" / "qc_mismatches.csv"

    @property
    def final(self) -> Path:
        return self.dir / "final.csv"


def run_paths(cfg: Config, run_id: str) -> RunPaths:
    return RunPaths(cfg.runs_dir / run_id)


def _rel(p: Path, root: Path) -> str:
    p = p.resolve()
    try:
        return str(p.relative_to(root.resolve()))
    except ValueError:
        return str(p)


def init_meta(cfg: Config, paths: RunPaths, prompts: dict[str, str], input_path: Path, force: bool = False) -> dict:
    paths.dir.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256("\n--8<--\n".join(prompts[k] for k in sorted(prompts)).encode("utf-8")).hexdigest()[:16]
    models = {
        k: {"provider": m.provider, "model": m.model, "temperature": m.temperature, "batch_size": m.batch_size}
        for k, m in cfg.models.items()
    }
    rel = _rel(input_path, cfg.root)
    if paths.meta.exists():
        old = json.loads(paths.meta.read_text(encoding="utf-8"))
        problems = []
        if old.get("prompt_sha") != sha:
            problems.append("prompt text changed")
        if old.get("models") != models:
            problems.append("model settings changed")
        if old.get("input") != rel:
            problems.append("input file changed")
        if problems and not force:
            raise RunError(
                f"Run {paths.dir.name!r} was started with different settings ({', '.join(problems)}). "
                f"Use a new --run-id (recommended) or --force to overwrite the metadata."
            )
        if not problems:
            return old
    meta = {
        "project": cfg.project,
        "prompt_version": cfg.prompt_version,
        "prompt_sha": sha,
        "models": models,
        "input": rel,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    paths.meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, text in prompts.items():
        paths.system_prompt(k).write_text(text, encoding="utf-8")
    return meta


def load_meta(paths: RunPaths) -> dict:
    if not paths.meta.exists():
        raise RunError(f"No such run: {paths.dir} (run `labeler run` first)")
    return json.loads(paths.meta.read_text(encoding="utf-8"))


def load_run_rows(cfg: Config, paths: RunPaths) -> list[dict[str, str]]:
    meta = load_meta(paths)
    return load_rows(cfg, cfg.root / meta["input"])
