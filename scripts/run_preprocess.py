import argparse
import sys
from pathlib import Path
import yaml
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import ViBSCCPreprocessingPipeline


def main():
    parser = argparse.ArgumentParser(description="Chạy pipeline tiền xử lý 3 kịch bản ViBSCC-SA")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Đường dẫn file config.yaml")
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        choices=["all", "sc1_baseline", "sc2_emoji_visolex", "sc3_emoji_teencode_visolex"],
        help="Chọn kịch bản cần chạy (mặc định: all)",
    )
    args = parser.parse_args()

    config_path = PROJECT_ROOT / args.config
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    df = pd.read_csv(PROJECT_ROOT / paths["raw_final_dataset"])
    print(f"Đã nạp dữ liệu gốc: {len(df):,} dòng.")

    pipeline = ViBSCCPreprocessingPipeline(
        project_root=PROJECT_ROOT,
        emoji_dict_rel=paths["emoji_vi_csv"],
        teencode_rel=paths["teencode_dict"],
        stopwords_rel=paths["stopwords_txt"],
        use_visolex=True,
    )

    scenarios_to_run = (
        [s["name"] for s in cfg["preprocessing_scenarios"]]
        if args.scenario == "all"
        else [args.scenario]
    )

    for sc in scenarios_to_run:
        print(f"\n{'='*70}\nĐANG CHẠY KỊCH BẢN: {sc}\n{'='*70}")
        pipeline.run_and_export_scenario(
            df=df,
            scenario=sc,
            processed_root=PROJECT_ROOT / paths["processed_dir"],
        )


if __name__ == "__main__":
    main()
