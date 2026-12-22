import re
from pathlib import Path
from pyvi import ViTokenizer


class MLFormatter:
    """Định dạng văn bản cho nhánh Machine Learning truyền thống (MNB, LR, SVM)."""

    # Các từ phủ định & chỉ mức độ cảm xúc quan trọng KHÔNG ĐƯỢC XÓA dù có trong file stopwords
    PRESERVED_WORDS = {
        # 1. Phủ định
        "không", "chẳng", "chả", "chưa", "đừng", "đéo", "đếch", "cóc", "khỏi",
        # 2. Mức độ, so sánh & mỉa mai
        "rất", "quá", "lắm", "cực", "cực_kỳ", "vô_cùng", "hơi", "khá",
        "nhất", "hơn", "như", "giống", "bằng", "thật", "nhưng", "mà", "tuy",
        # 3. Bộ phận cơ thể & tính chất ngoại hình (tránh bị xóa nhầm bởi vietnamese-stopwords.txt)
        "mũi", "răng", "tay", "chân", "mặt", "da", "tóc", "mắt", "miệng", "bụng", "eo", "người",
        "cao", "thấp", "lớn", "nhỏ", "nặng", "dài", "ngắn", "to", "bé", "gầy", "mập", "béo", "lùn"
    }

    # Bắt chuỗi Emoji Unicode để giữ nguyên vị trí trong SC1 (khi emoji chưa được dịch)
    EMOJI_SEQ_PATTERN = re.compile(
        r"([\U0001F1E6-\U0001F1FF]{2}"
        r"|[\U0001F300-\U0001FAFF\u2600-\u27BF\u2934-\u2935]"
        r"(?:\u200D[\U0001F300-\U0001FAFF\u2600-\u27BF\u2640\u2642\u2695\u2696\u2708])*)"
    )

    def __init__(self, stopwords_path: str | Path | None = None):
        self.stopwords: set[str] = set()
        if stopwords_path is not None and Path(stopwords_path).exists():
            self._load_stopwords(Path(stopwords_path))

    def _load_stopwords(self, path: Path) -> None:
        raw_words = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip().lower()
                if w and not w.startswith("#"):
                    # Chuẩn hóa dạng từ ghép có dấu gạch dưới của PyVi
                    w_tok = ViTokenizer.tokenize(w)
                    raw_words.add(w)
                    raw_words.add(w_tok)

        self.stopwords = raw_words - self.PRESERVED_WORDS
        print(f"[MLFormatter] Đã nạp {len(self.stopwords):,} stopwords (đã bảo toàn từ phủ định/mức độ).")

    def format_text(self, text: str) -> str:
        if not text:
            return ""

        segments = self.EMOJI_SEQ_PATTERN.split(text)
        formatted_parts = []

        for seg in segments:
            if not seg:
                continue
            if self.EMOJI_SEQ_PATTERN.fullmatch(seg):
                # Nếu là SC1 còn emoji gốc thì giữ lại token emoji
                formatted_parts.append(seg)
            else:
                # 1. Chuyển chữ thường
                txt = seg.lower()
                # 2. Xóa dấu câu & ký tự đặc biệt nhiễu bằng regex
                txt = re.sub(r"[^\wÀ-ỹ\s]", " ", txt, flags=re.UNICODE)
                txt = " ".join(txt.split()).strip()
                if not txt:
                    continue
                # 3. Tách từ tiếng Việt bằng PyVi
                tokenized = ViTokenizer.tokenize(txt)
                # 4. Lọc stopwords
                if self.stopwords:
                    tokens = [t for t in tokenized.split() if t not in self.stopwords]
                    tokenized = " ".join(tokens)
                if tokenized:
                    formatted_parts.append(tokenized)

        return " ".join(formatted_parts).strip()
