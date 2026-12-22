import re
from pyvi import ViTokenizer


class DLFormatter:
    """Định dạng văn bản cho nhánh Deep Learning (ViSoBERT, PhoBERT-base, PhoBERT-large)."""

    SUPPORTED_MODELS = ("visobert", "phobert_base", "phobert_large")

    EMOJI_SEQ_PATTERN = re.compile(
        r"([\U0001F1E6-\U0001F1FF]{2}"
        r"|[\U0001F300-\U0001FAFF\u2600-\u27BF\u2934-\u2935]"
        r"(?:\u200D[\U0001F300-\U0001FAFF\u2600-\u27BF\u2640\u2642\u2695\u2696\u2708])*)"
    )

    def __init__(self, model_name: str):
        self.model_name = model_name.strip().lower()
        if self.model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model DL không hợp lệ: {model_name}. Chọn trong {self.SUPPORTED_MODELS}")

    def format_text(self, text: str) -> str:
        if not text:
            return ""
        s = " ".join(text.split()).strip()

        # ViSoBERT: giữ nguyên văn bản tự nhiên (chữ hoa/thường & dấu câu), không tách từ PyVi
        if self.model_name == "visobert":
            return s

        # PhoBERT-base & PhoBERT-large: giữ nguyên chữ hoa/thường & dấu câu, tách từ bằng PyVi
        segments = self.EMOJI_SEQ_PATTERN.split(s)
        formatted_parts = []
        for seg in segments:
            if not seg:
                continue
            if self.EMOJI_SEQ_PATTERN.fullmatch(seg):
                formatted_parts.append(seg)
            else:
                tok = ViTokenizer.tokenize(seg)
                formatted_parts.append(" ".join(tok.split()).strip())

        return " ".join(formatted_parts).strip()