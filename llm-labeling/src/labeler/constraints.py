"""Cross-task constraints (e.g. C0 must come with S0 and A0)."""
from __future__ import annotations

from typing import Any


def _matches(when: dict[str, str], labels: dict[str, str]) -> bool:
    return all(labels.get(k) == v for k, v in when.items())


def violations(cfg, labels: dict[str, str]) -> list[str]:
    """Human-readable list of broken constraints for one full label tuple ([] = valid)."""
    if cfg.unsure_label and cfg.unsure_label in labels.values():
        return []  # an 'unsure' answer is routed to a human anyway
    out = []
    for c in cfg.constraints:
        if _matches(c["when"], labels):
            for task, allowed in c["require"].items():
                if labels.get(task) not in allowed:
                    cond = ", ".join(f"{k}={v}" for k, v in c["when"].items())
                    out.append(f"{cond} requires {task} in {allowed} (got {labels.get(task)!r})")
    return out


def narrow(cfg, labels_so_far: dict[str, str], task: str, options: list[str]) -> list[str]:
    """Options for `task` still allowed given labels chosen earlier (used by the mock provider)."""
    for c in cfg.constraints:
        if _matches(c["when"], labels_so_far) and task in c["require"]:
            options = [o for o in options if o in c["require"][task]] or options
    return options


def validate_constraint_defs(constraints: list[dict[str, Any]], tasks: dict[str, dict[str, str]]) -> None:
    from .config import ConfigError

    for i, c in enumerate(constraints, 1):
        if set(c) != {"when", "require"}:
            raise ConfigError(f"constraint #{i}: needs exactly `when` and `require`")
        for k, v in c["when"].items():
            if k not in tasks or v not in tasks[k]:
                raise ConfigError(f"constraint #{i}: unknown `when` {k}={v!r}")
        for k, vs in c["require"].items():
            if k not in tasks or not isinstance(vs, list) or any(v not in tasks[k] for v in vs):
                raise ConfigError(f"constraint #{i}: bad `require` for {k!r}: {vs!r}")
