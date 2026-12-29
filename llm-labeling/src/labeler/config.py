"""Load and validate config.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constraints import validate_constraint_defs


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ModelCfg:
    key: str  # "A" or "B"
    provider: str  # anthropic | openai | mock
    model: str
    temperature: float | None = 0.0  # null -> parameter omitted (some models reject it)
    max_tokens: int = 400
    concurrency: int = 8
    max_retries: int = 5
    batch_size: int = 1  # rows per request (>1 = several comments in one call; see README)
    rpm: float | None = None  # requests/minute PER KEY (only the gemini provider paces itself)
    rpd: int | None = None  # requests/day PER KEY
    tpm: float | None = None  # tokens/minute PER KEY (paced using an estimate of input + max_tokens)
    price_in: float | None = None  # USD per 1M input tokens (optional, for cost estimate)
    price_out: float | None = None  # USD per 1M output tokens
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    root: Path
    project: str
    prompt_version: str
    prompts_dir: Path
    runs_dir: Path
    input_path: Path
    id_col: str
    text_col: str
    unsure_label: str | None
    tasks: dict[str, dict[str, str]]  # task -> {label: description}
    task_desc: dict[str, str]
    constraints: list[dict[str, Any]]
    guideline_path: Path | None
    models: dict[str, ModelCfg]
    min_confidence: float
    gold_path: Path
    gold_dev_ratio: float
    gold_stratify: list[str]
    qc_sample_size: int  # number of ROWS
    qc_min_per_stratum: int
    qc_min_accuracy: float
    seed: int
    mock: bool = False

    def allowed(self, task: str) -> list[str]:
        return list(self.tasks[task]) + ([self.unsure_label] if self.unsure_label else [])


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


def load_config(path: str | Path, mock: bool = False) -> Config:
    path = Path(path).resolve()
    if not path.exists():
        raise ConfigError(f"Config not found: {path}")
    root = path.parent
    _load_dotenv(root / ".env")
    d = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    inp = d.get("input") or {}
    unsure = d.get("unsure_label")
    unsure = str(unsure) if unsure else None

    tasks: dict[str, dict[str, str]] = {}
    task_desc: dict[str, str] = {}
    for name, t in (d.get("tasks") or {}).items():
        t = t or {}
        labels = t.get("labels") or {}
        if len(labels) < 2:
            raise ConfigError(f"Task {name!r} needs at least 2 labels")
        clean: dict[str, str] = {}
        for k, v in labels.items():
            if not isinstance(k, str):
                raise ConfigError(
                    f"Label {k!r} in task {name!r} is not a string. Quote it in YAML "
                    f"(unquoted yes/no/on/off/1 are parsed as bool/int)."
                )
            if unsure and k == unsure:
                raise ConfigError(f"Label {k!r} in task {name!r} clashes with unsure_label")
            clean[k] = str(v or "")
        tasks[str(name)] = clean
        task_desc[str(name)] = str(t.get("description", ""))
    if not tasks:
        raise ConfigError("No tasks defined")

    models: dict[str, ModelCfg] = {}
    for key, m in (d.get("models") or {}).items():
        m = dict(m or {})
        try:
            cfg = ModelCfg(
                key=str(key),
                provider=m.pop("provider"),
                model=m.pop("model"),
                temperature=m.pop("temperature", 0.0),
                max_tokens=int(m.pop("max_tokens", 400)),
                concurrency=int(m.pop("concurrency", 8)),
                max_retries=int(m.pop("max_retries", 5)),
                batch_size=int(m.pop("batch_size", 1)),
                rpm=m.pop("rpm", None),
                rpd=m.pop("rpd", None),
                tpm=m.pop("tpm", None),
                price_in=m.pop("price_in", None),
                price_out=m.pop("price_out", None),
                options=m.pop("options", None) or {},
            )
        except KeyError as e:
            raise ConfigError(f"Model {key!r} is missing {e.args[0]!r}") from e
        if m:
            raise ConfigError(f"Model {key!r}: unknown keys {sorted(m)}")
        if cfg.batch_size < 1:
            raise ConfigError(f"Model {key!r}: batch_size must be >= 1")
        models[str(key)] = cfg
    if set(models) != {"A", "B"}:
        raise ConfigError("`models` must define exactly two entries named A and B")

    constraints = d.get("constraints") or []
    validate_constraint_defs(constraints, tasks)

    routing = d.get("routing") or {}
    gold = d.get("gold") or {}
    qc = d.get("qc") or {}

    gold_path = root / str(gold.get("path", "data/gold/gold.csv"))
    runs_dir = root / str(d.get("runs_dir", "runs"))
    if mock:  # offline dry run: fake models that read the gold file as an oracle; separate runs dir
        models = {
            k: ModelCfg(key=k, provider="mock", model=f"mock-{k.lower()}", temperature=0.0, concurrency=8,
                        batch_size=models[k].batch_size, options={"noise": 12, "oracle_gold": str(gold_path)})
            for k in ("A", "B")
        }
        runs_dir = root / "runs_mock"
    stratify = list(gold.get("stratify_by") or list(tasks))
    if any(t not in tasks for t in stratify):
        raise ConfigError(f"gold.stratify_by must be task names, got {stratify}")
    gl = d.get("guideline")
    guideline_path = root / str(gl) if gl else None
    fallback = d.get("guideline_fallback")
    if guideline_path is not None and not guideline_path.exists() and fallback:
        guideline_path = root / str(fallback)

    return Config(
        root=root,
        project=str(d.get("project", "labeling")),
        prompt_version=str(d.get("prompt_version", "v1")),
        prompts_dir=root / str(d.get("prompts_dir", "prompts")),
        runs_dir=runs_dir,
        input_path=root / str(inp.get("path", "data/raw/data.csv")),
        id_col=str(inp.get("id_col", "id")),
        text_col=str(inp.get("text_col", "text")),
        unsure_label=unsure,
        tasks=tasks,
        task_desc=task_desc,
        constraints=constraints,
        guideline_path=guideline_path,
        models=models,
        min_confidence=float(routing.get("min_confidence", 0.0)),
        gold_path=gold_path,
        gold_dev_ratio=float(gold.get("dev_ratio", 0.5)),
        gold_stratify=stratify,
        qc_sample_size=int(qc.get("sample_size", 250)),
        qc_min_per_stratum=int(qc.get("min_per_stratum", 8)),
        qc_min_accuracy=float(qc.get("min_accuracy", 0.95)),
        seed=int(d.get("seed", 42)),
        mock=mock,
    )
