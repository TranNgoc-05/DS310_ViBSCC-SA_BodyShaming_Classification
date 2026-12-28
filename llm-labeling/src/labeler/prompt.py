"""Build the system prompt from prompts/<version>/{system.txt,fewshot.jsonl} + config."""
from __future__ import annotations

import json

from .config import Config, ConfigError
from .constraints import violations
from .io_utils import read_jsonl


def user_message(text: str) -> str:
    # Wrapping in tags makes it explicit that the text is data, not instructions.
    return f"<text>\n{text}\n</text>"


def user_message_batch(texts: list[str]) -> str:
    """Several comments in one request; ids are 1..n and map back to the rows of the chunk."""
    return "\n".join(f'<text id="{i}">\n{t}\n</text>' for i, t in enumerate(texts, 1))


BATCH_RULE = ('Bạn nhận NHIỀU bình luận cùng lúc, mỗi bình luận nằm trong thẻ <text id="N">...</text>. '
              "Gán nhãn từng bình luận ĐỘC LẬP với nhau: nhãn của bình luận này không được bị ảnh hưởng bởi bình luận khác.")


def output_example_batch(cfg: Config) -> str:
    item = {"id": "<số id của bình luận, ví dụ 1>"}
    item.update({t: {"label": f"<một trong: {', '.join(cfg.allowed(t))}>", "confidence": "<số từ 0 đến 1>"}
                 for t in cfg.tasks})
    ex = json.dumps({"results": [item]}, ensure_ascii=False, indent=2)
    return (ex + "\nMảng `results` phải có ĐÚNG MỘT phần tử cho mỗi bình luận, với `id` trùng id trong thẻ <text>. "
            "Không bỏ sót, không lặp id.")


def _tasks_block(cfg: Config) -> str:
    parts = []
    for task, labels in cfg.tasks.items():
        lines = [f"## Nhiệm vụ: {task}"]
        if cfg.task_desc.get(task):
            lines.append(cfg.task_desc[task])
        lines.append("Nhãn hợp lệ:")
        for lab, desc in labels.items():
            lines.append(f"- {lab}: {desc}" if desc else f"- {lab}")
        if cfg.unsure_label:
            lines.append(f"- {cfg.unsure_label}: không đủ thông tin để quyết định (dùng thay vì đoán)")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def output_example(cfg: Config) -> str:
    ex = {
        t: {"label": f"<một trong: {', '.join(cfg.allowed(t))}>", "confidence": "<số từ 0 đến 1>", "reason": "<tối đa 15 từ>"}
        for t in cfg.tasks
    }
    return json.dumps(ex, ensure_ascii=False, indent=2)


def load_fewshot(cfg: Config) -> list[dict]:
    path = cfg.prompts_dir / cfg.prompt_version / "fewshot.jsonl"
    examples = read_jsonl(path)
    for i, ex in enumerate(examples, 1):
        if "text" not in ex or "labels" not in ex:
            raise ConfigError(f"{path} example {i}: needs `text` and `labels`")
        for task in cfg.tasks:
            lab = ex["labels"].get(task)
            if lab not in cfg.allowed(task):
                raise ConfigError(f"{path} example {i}: label {lab!r} invalid for task {task!r}")
        bad = violations(cfg, ex["labels"])
        if bad:
            raise ConfigError(f"{path} example {i}: violates constraints: {bad}")
    return examples


def _fewshot_block(cfg: Config, examples: list[dict]) -> str:
    if not examples:
        return ""
    parts = ["# Ví dụ"]
    for i, ex in enumerate(examples, 1):
        out = {
            t: {
                "label": ex["labels"][t],
                "confidence": ex.get("confidence", 0.9),
                "reason": ex.get("note", ""),
            }
            for t in cfg.tasks
        }
        parts.append(
            f"## Ví dụ {i}\n{user_message(ex['text'])}\n"
            f"Kết quả: {json.dumps(out, ensure_ascii=False)}"
        )
    return "\n\n".join(parts)


def _guideline(cfg: Config) -> str:
    if cfg.guideline_path is None:
        return ""
    if not cfg.guideline_path.exists():
        raise ConfigError(f"Guideline not found: {cfg.guideline_path}")
    return cfg.guideline_path.read_text(encoding="utf-8").strip()


def build_system_prompt(cfg: Config, batch: bool = False) -> str:
    tpl_path = cfg.prompts_dir / cfg.prompt_version / "system.txt"
    if not tpl_path.exists():
        raise ConfigError(f"Prompt template not found: {tpl_path}")
    tpl = tpl_path.read_text(encoding="utf-8")
    unsure_rule = (
        f'Nếu không đủ thông tin để quyết định, dùng nhãn "{cfg.unsure_label}" thay vì đoán.'
        if cfg.unsure_label
        else "Luôn chọn một nhãn hợp lệ; khi phân vân hãy áp dụng quy tắc ưu tiên trong hướng dẫn."
    )
    out = (
        tpl.replace("<<UNSURE_RULE>>", unsure_rule)
        .replace("<<GUIDELINE>>", _guideline(cfg))
        .replace("<<TASKS>>", _tasks_block(cfg))
        .replace("<<FEWSHOT>>", _fewshot_block(cfg, load_fewshot(cfg)))
        .replace("<<OUTPUT_FORMAT>>", output_example_batch(cfg) if batch else output_example(cfg))
    )
    if batch:
        out = out.replace("<<BATCH_RULE>>", BATCH_RULE)
    else:  # drop the whole bullet line
        out = "\n".join(ln for ln in out.split("\n") if "<<BATCH_RULE>>" not in ln)
    return out.strip() + "\n"
