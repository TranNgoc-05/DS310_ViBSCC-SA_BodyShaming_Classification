import re
import unicodedata
from pathlib import Path
import pandas as pd


class EmojiMapper:
    """Dịch Emoji Unicode sang cụm từ tiếng Việt có dấu cách tự nhiên."""

    # Tập ký tự dấu câu/ký hiệu ASCII thường tuyệt đối không map
    FORBIDDEN_ASCII_PUNCT = set(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")

    def __init__(self, emoji_dict_path: str | Path):
        self.emoji_dict_path = Path(emoji_dict_path)
        if not self.emoji_dict_path.exists():
            raise FileNotFoundError(f"Không tìm thấy từ điển Emoji: {self.emoji_dict_path}")

        self.emoji_map = self._load_dict()
        # Sắp xếp giảm dần theo độ dài để ưu tiên khớp chuỗi emoji ghép (ZWJ / màu da / cờ) trước
        self.sorted_emojis = sorted(self.emoji_map.keys(), key=len, reverse=True)

    @staticmethod
    def _clean_text(val: str) -> str:
        s = unicodedata.normalize("NFC", str(val)).strip()
        s = re.sub(r"[\uFE0E\uFE0F]", "", s)
        return " ".join(s.split()).strip()

    def _load_dict(self) -> dict[str, str]:
        df = pd.read_csv(self.emoji_dict_path, dtype="string").fillna("")
        cols_lower = {c.lower().strip(): c for c in df.columns}
        src_col = cols_lower.get("emoji") or df.columns[0]
        dst_col = cols_lower.get("vi_meaning") or cols_lower.get("meaning") or df.columns[1]

        mapping: dict[str, str] = {}
        for _, row in df.iterrows():
            k = self._clean_text(row[src_col])
            v = self._clean_text(row[dst_col]).lower()
            if not k or not v or k == "#ERROR!":
                continue
            # Bỏ qua nếu key chỉ gồm ký tự ASCII thường hoặc dấu câu
            if all(ch in self.FORBIDDEN_ASCII_PUNCT or ch.isascii() for ch in k):
                continue
            mapping[k] = v

        print(f"[EmojiMapper] Đã nạp {len(mapping):,} Emoji Unicode từ '{self.emoji_dict_path.name}'.")
        return mapping

    def map_emojis(self, text: str) -> str:
        """Thay thế toàn bộ Emoji Unicode trong câu bằng nghĩa tiếng Việt có dấu cách."""
        if not text:
            return ""
        s = text
        for emo in self.sorted_emojis:
            if emo in s:
                s = s.replace(emo, f" {self.emoji_map[emo]} ")
        return " ".join(s.split()).strip()

