from pathlib import Path
import pandas as pd
from tqdm.auto import tqdm

from .quality_gate import QualityGate
from .emoji_mapper import EmojiMapper
from .text_normalizer import TextNormalizer
from .ml_formatter import MLFormatter
from .dl_formatter import DLFormatter


class ViBSCCPreprocessingPipeline:
    """Pipeline điều phối tiền xử lý 3 kịch bản và xuất dữ liệu cho 6 mô hình (3 ML + 3 DL)."""

    SCENARIOS = (
        "sc1_baseline",
        "sc2_emoji_visolex",
        "sc3_emoji_teencode_visolex",
    )
    ML_MODELS = ("mnb", "lr", "svm")
    DL_MODELS = ("visobert", "phobert_base", "phobert_large")

    def __init__(
        self,
        project_root: str | Path,
        emoji_dict_rel: str = "data/dictionaries/emoji_vi_dict.csv",
        teencode_rel: str = "data/dictionaries/teencode.csv",
        stopwords_rel: str = "data/dictionaries/vietnamese-stopwords.txt",
        use_visolex: bool = True,
    ):
        self.project_root = Path(project_root)
        if not self.project_root.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục dự án: {self.project_root}")

        self.quality_gate = QualityGate()
        self.emoji_mapper = EmojiMapper(self.project_root / emoji_dict_rel)
        self.normalizer = TextNormalizer(
            teencode_csv_path=self.project_root / teencode_rel,
            use_visolex=use_visolex,
        )
        self.ml_formatter = MLFormatter(self.project_root / stopwords_rel)
        self.dl_formatters = {m: DLFormatter(m) for m in self.DL_MODELS}

    def preprocess_single_text(self, text: str, scenario: str) -> tuple[str, int]:
        """Chạy tiền xử lý cơ sở cho 1 bình luận theo kịch bản chỉ định."""
        if scenario not in self.SCENARIOS:
            raise ValueError(f"Kịch bản không hợp lệ: {scenario}. Chọn trong {self.SCENARIOS}")

        # Bước nền chung: Unicode NFC, xóa URL, tiếng cười -> cười, rút gọn kéo dài
        base_text, has_elongation = self.quality_gate.process_base(text)
        if not base_text:
            return "", has_elongation

        # SC1: Chỉ dừng ở bước nền chung
        if scenario == "sc1_baseline":
            return base_text, has_elongation

        # SC2: Dịch Emoji sang tiếng Việt -> ViSoLex
        if scenario == "sc2_emoji_visolex":
            emo_text = self.emoji_mapper.map_emojis(base_text)
            norm_text = self.normalizer.normalize_with_visolex(emo_text)
            return norm_text, has_elongation

        # SC3: Dịch Emoji sang tiếng Việt -> Teencode thủ công -> ViSoLex
        emo_text = self.emoji_mapper.map_emojis(base_text)
        teen_text = self.normalizer.apply_teencode(emo_text)
        norm_text = self.normalizer.normalize_with_visolex(teen_text)
        return norm_text, has_elongation

    def run_and_export_scenario(
        self,
        df: pd.DataFrame,
        scenario: str,
        processed_root: str | Path | None = None,
        text_col: str = "text",
    ) -> dict[str, Path]:
        """Chạy toàn bộ 1 kịch bản trên DataFrame và xuất 6 file CSV (3 ML + 3 DL)."""
        if scenario not in self.SCENARIOS:
            raise ValueError(f"Kịch bản không hợp lệ: {scenario}")

        out_base = Path(processed_root) if processed_root else (self.project_root / "data" / "03_processed")
        ml_dir = out_base / scenario / "ml_branch"
        dl_dir = out_base / scenario / "dl_branch"
        ml_dir.mkdir(parents=True, exist_ok=True)
        dl_dir.mkdir(parents=True, exist_ok=True)

        tqdm.pandas(desc=f"[{scenario}] Bước 1: Chuẩn hóa nền")
        results = df[text_col].progress_apply(lambda x: self.preprocess_single_text(x, scenario))
        norm_texts = results.apply(lambda r: r[0])
        has_elong_series = results.apply(lambda r: r[1])

        exported_files: dict[str, Path] = {}

        # --- 1. Xuất 3 file cho nhánh Traditional ML (kèm has_elongation) ---
        tqdm.pandas(desc=f"[{scenario}] Bước 2: Format ML")
        ml_texts = norm_texts.progress_apply(self.ml_formatter.format_text)

        for model_name in self.ML_MODELS:
            df_ml = df.copy()
            df_ml["preprocess_scenario"] = scenario
            df_ml["model_target"] = model_name
            df_ml["text_processed"] = ml_texts
            df_ml["has_elongation"] = has_elong_series

            file_path = ml_dir / f"{scenario}_{model_name}.csv"
            df_ml.to_csv(file_path, index=False, encoding="utf-8-sig")
            exported_files[model_name] = file_path
            print(f"  [ML] -> Đã xuất: {file_path}")

        # --- 2. Xuất 3 file cho nhánh Deep Learning (không có has_elongation) ---
        for model_name in self.DL_MODELS:
            tqdm.pandas(desc=f"[{scenario}] Bước 3: Format {model_name}")
            dl_texts = norm_texts.progress_apply(self.dl_formatters[model_name].format_text)

            df_dl = df.copy()
            df_dl["preprocess_scenario"] = scenario
            df_dl["model_target"] = model_name
            df_dl["text_processed"] = dl_texts

            file_path = dl_dir / f"{scenario}_{model_name}.csv"
            df_dl.to_csv(file_path, index=False, encoding="utf-8-sig")
            exported_files[model_name] = file_path
            print(f"  [DL] -> Đã xuất: {file_path}")

        return exported_files
