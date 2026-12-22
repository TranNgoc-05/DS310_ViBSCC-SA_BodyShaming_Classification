# Quy ước Đóng góp và Làm việc Nhóm (CONTRIBUTING)

Tài liệu này quy định các nguyên tắc làm việc chung cho nhóm nghiên cứu nhằm đảm bảo tính đồng bộ, khả năng tái lập thực nghiệm (*reproducibility*) và chất lượng mã nguồn của dự án **ViBSCC**.

---

## 1. Quy định về Cấu trúc Lưu trữ
Các thành viên vui lòng tuân thủ tuyệt đối vị trí lưu trữ tệp tin theo vòng đời dữ liệu (*Data Lifecycle*):

* `data/01_raw/`: Chỉ chứa các tệp CSV gốc ban đầu. **[LƯU Ý]: Tuyệt đối không chỉnh sửa hoặc ghi đè trực tiếp tệp tại đây.**
* `data/02_interim/`: Nơi lưu dữ liệu trung gian sau bước gộp nhãn (`final_dataset.csv`) và sau bước tiền xử lý lõi (`vibscc_core_extracted.csv`).
* `data/03_processed/`: Nơi lưu dữ liệu sạch đã chia tập Train/Val/Test phân tách cho nhánh ML (`ml_branch/`) và nhánh Deep Learning (`dl_branch/`).
* `data/dictionaries/`: Nơi lưu trữ các từ điển tham chiếu ngoài (`emoji_sentiment_processed.csv`, `emoji_vi_dict.csv`, `vietnamese_stopwords.txt`).
* `configs/`: Chứa các tệp cấu hình tham số (`config.yaml`) và từ điển miền dữ liệu (`vibscc_lexicons.json`, `emoji_override.json`).
* `src/preprocessing/`: Chứa các module tiền xử lý (`quality_gate.py`, `paralinguistic.py`, `visolex_normalizer.py`, `ml_formatter.py`, `dl_formatter.py`).
* `src/models/` & `src/training/`: Chứa mã nguồn kiến trúc mô hình, hàm mất mát có mặt nạ (*Masked Loss*) và quy trình huấn luyện.
* `scripts/`: Chứa các tệp thực thi chính thức qua dòng lệnh (`run_preprocess.py`, `train_ml.py`, `train_dl.py`).
* `notebooks/`: Nơi khám phá dữ liệu và thử nghiệm nhanh. Đặt tên tệp theo định dạng số thứ tự hai chữ số: `01_dataset_merging_and_validation.ipynb`, `02_eda_and_emoji_lexicon.ipynb`...

---

## 2. Quy ước Đặt tên (Naming Conventions)
Thống nhất sử dụng tiếng Anh chuẩn xác cho toàn bộ định danh trong mã nguồn:

* **Biến (Variables):** Sử dụng `snake_case` (chữ thường, ngăn cách bằng gạch dưới).
  * `[ĐÚNG]`: `raw_comment`, `normalized_text`, `emoji_score`
  * `[SAI]`: `rawComment`, `NormalizedText`
* **Hàm (Functions):** Sử dụng `snake_case`. Tên hàm bắt buộc phải bắt đầu bằng một động từ thể hiện rõ hành động.
  * `[ĐÚNG]`: `def normalize_slang(text):`, `def validate_label_constraints(df):`
  * `[SAI]`: `def SlangNormalizer(text):`, `def label_constraints(df):`
* **Lớp (Classes):** Sử dụng `PascalCase` (Viết hoa chữ cái đầu mỗi từ).
  * `[ĐÚNG]`: `class ViSoLexNormalizer:`, `class ParalinguisticExtractor:`
* **Hằng số (Constants):** Sử dụng `UPPER_CASE`.
  * `[ĐÚNG]`: `MAX_SEQ_LENGTH = 128`, `RANDOM_SEED = 42`

---

## 3. Quy chuẩn Tài liệu hóa (Documentation)
Mỗi hàm chức năng và lớp xử lý trong thư mục `src/` bắt buộc phải có **Docstring** mô tả đầy đủ 3 thành phần: **Nhiệm vụ**, **Đầu vào (Input)**, và **Đầu ra (Output)**.

```python
def extract_paralinguistic_features(text: str, emoji_dict: dict) -> dict:
    """
    Nhiệm vụ: Trích xuất các tín hiệu phi ngôn ngữ (số lượng emoji theo nhóm cảm xúc,
              điểm cực tính trung bình, dấu ba chấm, câu hỏi tu từ và từ kéo dài).
    Input:
        text (str): Chuỗi bình luận văn bản đầu vào.
        emoji_dict (dict): Từ điển ánh xạ emoji sang điểm cực tính và nhóm chức năng.
    Output:
        dict: Từ điển chứa các đặc trưng phi ngôn ngữ đã trích xuất.
    """
    # Mã xử lý...
```

---

## 4. Quy tắc Bảo toàn Dữ liệu & Kiểm tra Ràng buộc
1. **Encoding chuẩn:** Mọi thao tác đọc/ghi tệp CSV bằng `pandas` bắt buộc phải dùng `encoding="utf-8-sig"` để không làm lỗi hiển thị ký tự tiếng Việt và emoji.
2. **Kiểm tra ràng buộc nhãn:** Trước khi đưa dữ liệu vào huấn luyện hoặc sau khi xuất dự đoán của mô hình, bắt buộc gọi hàm kiểm tra trong `src/utils/constraint_checker.py` để đảm bảo tỷ lệ vi phạm tổ hợp `(C, S, A)` bằng `0%`.

---

## 5. Quy trình Kiểm soát Phiên bản (Git Workflow)
* **Không commit trực tiếp lên nhánh `main`:** Nhánh `main` chỉ chứa mã nguồn ổn định đã được kiểm thử.
* **Tạo nhánh tính năng riêng:** Mỗi thành viên tạo nhánh mới theo cú pháp `feature/<ten-tinh-nang>` hoặc `fix/<ten-loi>` (ví dụ: `git checkout -b feature/visolex-normalizer`).
* **Thông điệp Commit rõ ràng:** Sử dụng tiền tố chuẩn (`feat:`, `fix:`, `docs:`, `refactor:`) kèm mô tả ngắn gọn nội dung thay đổi (ví dụ: `feat: add Laplace smoothing score calculation for Novak emoji lexicon`).
* **Không đẩy dữ liệu nặng lên Git:** Kiểm tra `.gitignore` để đảm bảo không commit các tệp trong `data/01_raw/`, `data/02_interim/`, `outputs/checkpoints/` lên kho lưu trữ chung.
