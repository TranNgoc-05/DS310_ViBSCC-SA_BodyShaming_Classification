import re
import unicodedata
import pandas as pd

class QualityGate:
    """Lớp xử lý bước nền chung: chuẩn hóa NFC, xóa URL, tag tên, tiếng cười/khóc và ký tự kéo dài."""

    # Bắt các biến thể tiếng cười phổ biến trên MXH (cho phép dính liền chữ phía trước như ấy:)))))
    LAUGHTER_PATTERN = re.compile(
        r"(?:(?<![:/=])(?:=+\)+|:+\)+|;+\)+)|(?<!\w)(?:x+d+|k{3,}|(?:ha){2,}h?|(?:hi){2,}h?|(?:he){2,}h?|(?:hô){2,}h?|(?:ka){2,}k?)(?!\w))",
        flags=re.IGNORECASE | re.UNICODE,
    )

    # Bắt các biến thể tiếng khóc / emoticon buồn (huhu, hic, hix, :((, ;_;, ;-;, T_T)
    CRYING_PATTERN = re.compile(
        r"(?:(?<![:/=])(?::+\(+|;+\(+|;[-_]+;|t_+t)|(?<!\w)(?:(?:hu){2,}h?|hic+|hix+)(?!\w))",
        flags=re.IGNORECASE | re.UNICODE,
    )

    # Bắt ký tự chữ cái lặp liên tiếp >= 3 lần (VD: okeeee, đẹpppp, xấUUUU)
    ELONGATION_PATTERN = re.compile(r"([a-zA-ZÀ-ỹ])\1{2,}", flags=re.UNICODE)

    # Bắt dấu câu lặp liên tiếp >= 3 lần (VD: ????, !!!!, ......)
    PUNCT_REPEAT_PATTERN = re.compile(r"([!?.,])\1{2,}")

    # Bắt đường dẫn URL và tag tên người dùng (@mention)
    URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
    MENTION_PATTERN = re.compile(r"(?<!\w)@[a-zA-Z0-9_.-]+", flags=re.UNICODE)

    @staticmethod
    def normalize_unicode(text) -> str:
        """Chuẩn hóa Unicode NFC, xóa variation selector (\uFE0E, \uFE0F) và gom khoảng trắng."""
        if text is None or pd.isna(text):
            return ""
        s = unicodedata.normalize("NFC", str(text))
        s = re.sub(r"[\uFE0E\uFE0F]", "", s)
        return " ".join(s.split()).strip()

    def process_base(self, text: str) -> tuple[str, int]:
        s = self.normalize_unicode(text)
        if not s:
            return "", 0

        # 1. Xóa URL và tag tên (@mention)
        s = self.URL_PATTERN.sub(" ", s)
        s = self.MENTION_PATTERN.sub(" ", s)
        s = self.normalize_unicode(s)

        # 2. Ghi nhận cờ xuất hiện kéo dài (tiếng cười/khóc kéo dài hoặc chữ cái lặp >= 3)
        has_laughter = bool(self.LAUGHTER_PATTERN.search(s))
        has_crying = bool(self.CRYING_PATTERN.search(s))
        has_char_elong = bool(self.ELONGATION_PATTERN.search(s))
        has_elongation = 1 if (has_laughter or has_crying or has_char_elong) else 0

        # 3. Map tiếng cười -> "cười" và tiếng khóc -> "khóc" TRƯỚC khi rút gọn ký tự lặp
        s = self.LAUGHTER_PATTERN.sub(" cười ", s)
        s = self.CRYING_PATTERN.sub(" khóc ", s)

        # 4. Rút gọn ký tự chữ cái lặp >= 3 ký tự về 1 ký tự (VD: okeeee -> oke)
        s = self.ELONGATION_PATTERN.sub(r"\1", s)

        # 5. Rút gọn dấu câu lặp >= 3 ký tự về 1 ký tự chuẩn (VD: ???? -> ?)
        s = self.PUNCT_REPEAT_PATTERN.sub(r"\1", s)

        return self.normalize_unicode(s), has_elongation
