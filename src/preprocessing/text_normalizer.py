import re
import unicodedata
from pathlib import Path
import pandas as pd
import torch


class TextNormalizer:
    """Chuẩn hóa từ điển Teencode thủ công và mô hình Neural ViSoLex (visonorm)."""

    def __init__(
        self,
        teencode_csv_path: str | Path | None = None,
        use_visolex: bool = True,
        max_visolex_chars: int = 500,
    ):
        self.max_visolex_chars = max_visolex_chars
        self.teencode_map: dict[str, str] = {}
        self.teencode_pattern = None
        self.visolex_normalizer = None

        if teencode_csv_path is not None:
            self._load_teencode_csv(Path(teencode_csv_path))

        if use_visolex:
            self._init_visolex()

    @staticmethod
    def _clean_text(val: str) -> str:
        s = unicodedata.normalize("NFC", str(val)).strip()
        return " ".join(s.split()).strip()

    def _load_teencode_csv(self, csv_path: Path) -> None:
        if not csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp teencode: {csv_path}")

        df = pd.read_csv(csv_path, dtype="string").fillna("")
        src_col = df.columns[0]
        dst_col = df.columns[1]

        mapping: dict[str, str] = {}
        for _, row in df.iterrows():
            k = self._clean_text(row[src_col]).lower()
            v = self._clean_text(row[dst_col]).lower()
            if k and v:
                mapping[k] = v

        self.teencode_map = mapping
        if self.teencode_map:
            # Sắp xếp từ dài -> ngắn và khớp theo ranh giới từ để tránh thay thế nhầm bên trong từ khác
            sorted_keys = sorted(self.teencode_map.keys(), key=len, reverse=True)
            escaped = [re.escape(k) for k in sorted_keys]
            self.teencode_pattern = re.compile(
                r"(?<!\w)(" + "|".join(escaped) + r")(?!\w)",
                flags=re.IGNORECASE | re.UNICODE,
            )
        print(f"[TextNormalizer] Đã nạp {len(self.teencode_map):,} từ từ '{csv_path.name}'.")

    def _init_visolex(self) -> None:
        try:
            from visonorm.lexnorm.normalize import ViSoLexNormalizer
        except ImportError as exc:
            raise ImportError(
                "Không thể import 'visonorm'. Hãy chạy: pip install visonorm attridict"
            ) from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.visolex_normalizer = ViSoLexNormalizer()
        if hasattr(self.visolex_normalizer, "device"):
            self.visolex_normalizer.device = device
        print(f"[TextNormalizer] Đã khởi tạo ViSoLexNormalizer (Neural) trên thiết bị: {device}.")

    def apply_teencode(self, text: str) -> str:
        """Thay thế các từ trong từ điển teencode.csv theo đúng ranh giới từ."""
        if not text or not self.teencode_pattern:
            return text

        def _replace_match(match: re.Match) -> str:
            token = match.group(0)
            replacement = self.teencode_map.get(token.lower(), token)
            # Giữ chữ hoa đầu từ nếu từ gốc viết hoa chữ cái đầu
            if token[0].isupper() and replacement:
                return replacement[0].upper() + replacement[1:]
            return replacement

        s = self.teencode_pattern.sub(_replace_match, text)
        return " ".join(s.split()).strip()

    def _split_long_sentence(self, text: str) -> list[str]:
        """Tách an toàn các bình luận vượt quá max_visolex_chars (tránh IndexError ở visonorm)."""
        if len(text) <= self.max_visolex_chars:
            return [text]

        chunks = []
        current = ""
        # Tách ưu tiên theo dấu chấm, chấm hỏi, chấm than hoặc xuống dòng
        sentences = re.split(r"(?<=[.!?\n])\s+", text)
        for sent in sentences:
            if len(sent) > self.max_visolex_chars:
                # Nếu 1 câu đơn vẫn quá dài thì cắt theo khoảng trắng
                words = sent.split(" ")
                for w in words:
                    if len(current) + len(w) + 1 <= self.max_visolex_chars:
                        current = f"{current} {w}".strip()
                    else:
                        if current:
                            chunks.append(current)
                        current = w
            else:
                if len(current) + len(sent) + 1 <= self.max_visolex_chars:
                    current = f"{current} {sent}".strip()
                else:
                    if current:
                        chunks.append(current)
                    current = sent
        if current:
            chunks.append(current)
        return chunks

    def normalize_with_visolex(self, text: str) -> str:
        """Gọi mô hình Neural ViSoLex để chuẩn hóa văn bản."""
        if not text:
            return ""
        if self.visolex_normalizer is None:
            self._init_visolex()

        chunks = self._split_long_sentence(text)
        normalized_chunks = []
        for chunk in chunks:
            try:
                res = self.visolex_normalizer.normalize_sentence(chunk)
                out = " ".join(map(str, res)) if isinstance(res, list) else str(res)
                normalized_chunks.append(" ".join(out.split()).strip())
            except Exception:
                normalized_chunks.append(chunk)

        return " ".join(normalized_chunks).strip()