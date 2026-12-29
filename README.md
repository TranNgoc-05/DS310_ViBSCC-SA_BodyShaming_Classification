# ViBSCC-SA

ViBSCC-SA phân loại bình luận tiếng Việt về ngoại hình theo ba trục phân cấp **C → S → A**, dựa trên 6.594 bình luận của Vietnamese Body-Shaming Comment Corpus (ViBSCC v2.0). Quy trình gán nhãn kết hợp đồng thuận giữa hai LLM, phân xử của người gán nhãn và kiểm tra chất lượng trên gold set. Mỗi bình luận được đánh giá dựa trên nội dung của chính nó.

| Trục | Nhãn |
| --- | --- |
| C · Loại biểu đạt | `C0` không xúc phạm, `C1` mỉa mai hoặc chế giễu gián tiếp, `C2` xúc phạm trực diện |
| S · Cơ chế mỉa mai, áp dụng với `C1` | `S_LEX` từ ngữ, `S_FIG` ngôn ngữ hình tượng, `S_OTH` tín hiệu khác hoặc hỗn hợp |
| A · Khía cạnh bị công kích, áp dụng với `C1` và `C2` | `A_BODY` hình thể, `A_HEAD` đầu và khuôn mặt, `A_GEN` tổng thể hoặc nhiều khía cạnh |

Trên 656 mẫu test, điểm Mean Macro-F1 cao nhất là **0,5542**, thuộc PhoBERT-base với kịch bản SC2. Kết quả của cả 15 cấu hình và chênh lệch ablation nằm trong [báo cáo thực nghiệm](docs/results.md).

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| [`llm-labeling/`](llm-labeling/) | Pipeline gán nhãn, hướng dẫn C/S/A, kiểm tra chất lượng và test của pipeline |
| [`src/preprocessing/`](src/preprocessing/) | Làm sạch, ánh xạ emoji, chuẩn hóa teencode và định dạng theo mô hình |
| [`configs/`](configs/) và [`scripts/`](scripts/) | Cấu hình và CLI tiền xử lý |
| [`notebooks/`](notebooks/) | Hợp nhất dữ liệu, EDA, tiền xử lý, huấn luyện và đánh giá |
| [`docs/`](docs/) | Kết quả thực nghiệm tổng hợp |
| `data/` và `outputs/` | Dữ liệu đầu vào và kết quả làm việc cục bộ |

## Gán nhãn và tiền xử lý

1. Pipeline gán nhãn dùng hai LLM chấm độc lập, chuyển trường hợp bất đồng cho người duyệt và lấy mẫu kiểm tra mù. [Tài liệu gán nhãn](llm-labeling/README.md)
2. Notebook hợp nhất đọc hai CSV gán nhãn theo mẫu `Final_label - *.csv`, cùng `gold_set.csv` và `consensus.csv` trong `data/01_raw/`. Kết quả được ghi vào `data/02_interim/05_final_dataset/final_dataset.csv`. [Notebook hợp nhất](notebooks/02_dataset_merging_and_validation.ipynb)
3. Pipeline tiền xử lý dùng `emoji_vi_dict.csv`, `teencode.csv` và `vietnamese-stopwords.txt` trong `data/dictionaries/`. Cấu hình đường dẫn nằm trong [`configs/config.yaml`](configs/config.yaml).

Chạy CLI từ thư mục gốc với Python 3.10 trở lên. Các biến thể đầu ra nằm trong `data/03_processed/`.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps visonorm
python scripts/run_preprocess.py --config configs/config.yaml
```

Notebook [`01`](notebooks/01_iaa.ipynb) tính độ đồng thuận người gán nhãn từ các lượt gán thủ công. Notebook [`03`](notebooks/03_eda_and_emoji_lexicon.ipynb) phân tích dữ liệu và độ phủ từ điển emoji. Notebook [`04`](notebooks/04_preprocessing_experiment.ipynb) chạy tiền xử lý tương tác.

## Huấn luyện và đánh giá trên Kaggle

| Notebook | Đầu vào và đầu ra |
| --- | --- |
| [`07` · Chuẩn bị assets](notebooks/07_kaggle_prepare_assets.ipynb) | Gom các CSV tiền xử lý, snapshot mô hình và thư viện tokenizer vào `vibscc_assets/` |
| [`06` · Huấn luyện baseline](notebooks/06_kaggle_training.ipynb) | Đọc `vibscc_assets/` và xuất kết quả baseline vào `vibscc_runs/` |
| [`08` · Tuning và refit](notebooks/08_kaggle_tuning.ipynb) | Đọc `vibscc_assets/`, chạy CV, chọn siêu tham số và xuất checkpoint cùng manifest vào `vibscc_tuning/` |
| [`09` · Đánh giá test](notebooks/09_kaggle_test_and_report.ipynb) | Đọc `vibscc_assets/` và output hoàn chỉnh của `08`, xuất chỉ số, dự đoán và báo cáo vào `vibscc_test/` |

Mỗi mô hình được kiểm tra qua ba kịch bản tiền xử lý. SC1 là bước làm sạch chung. SC2 thêm dịch emoji và ViSoLex. SC3 chèn từ điển teencode sau bước dịch emoji và trước ViSoLex. So sánh trong từng mô hình dùng cùng tập test và bộ siêu tham số.

CSV bình luận, nhãn theo từng mẫu, thông tin xác thực và checkpoint được lưu cục bộ hoặc trong nguồn dữ liệu có quyền truy cập. Repo chia sẻ mã nguồn, notebook và kết quả tổng hợp. [Quy ước đóng góp](CONTRIBUTING.md)
