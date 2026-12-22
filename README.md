# ViBSCC-SA: Phân loại Bình luận Xúc phạm Ngoại hình Tiếng Việt theo Cấu trúc Phân cấp (C → S → A)

## 1. Tổng quan Dự án
Dự án xây dựng hệ thống nhận diện và phân tích đa chiều hành vi xúc phạm ngoại hình (*Body Shaming*) trên mạng xã hội tiếng Việt dựa trên bộ dữ liệu **Vietnamese Body-Shaming Comment Corpus (ViBSCC v2.0)** gồm **6.594 bình luận** đã qua quy trình kiểm định chất lượng (Gold Set, phân xử bất đồng bởi con người và đồng thuận LLM).

Khác với các bài toán phân loại nhị phân truyền thống, hệ thống phân tích bình luận theo **3 trục phân tầng (Hierarchical Classification)** tuân thủ nguyên tắc *Zero-Context*:
* **Trục C (Loại biểu đạt):** `C0` (Không xúc phạm / nhận xét nhẹ / tự chê), `C1` (Mỉa mai / chế giễu gián tiếp), `C2` (Xúc phạm trực diện).
* **Trục S (Cơ chế mỉa mai — chỉ áp dụng khi `C1`):** `S_LEX` (Khen đểu, từ lóng, meme), `S_FIG` (Ẩn dụ, ví von, câu hỏi tu từ), `S_OTH` (Tín hiệu phi ngôn ngữ đảo nghĩa như emoji/dấu câu hoặc hỗn hợp).
* **Trục A (Khía cạnh bị công kích — áp dụng khi `C1` hoặc `C2`):** `A_BODY` (Hình thể, cân nặng, chiều cao), `A_HEAD` (Khuôn mặt, làn da, tóc), `A_GEN` (Ngoại hình tổng thể hoặc nhiều khía cạnh).

**Điểm nổi bật về kỹ thuật:**
* **Tiền xử lý thực nghiệm 3 kịch bản (Ablation Preprocessing):**
  * **Bước nền chung:** Chuẩn hóa Unicode NFC, xóa URL/khoảng trắng thừa, chuẩn hóa các biến thể tiếng cười (`=)))`, `:))`, `kkk`, `haha`, `hihi` → `cười`), rút gọn ký tự chữ kéo dài (`okeeee` → `oke`) và ghi nhận đặc trưng `has_elongation`.
  * **SC1 (`sc1_baseline`):** Dừng ở bước nền chung (giữ nguyên emoji và teencode gốc).
  * **SC2 (`sc2_emoji_visolex`):** Bước nền chung → Dịch Emoji Unicode sang tiếng Việt có dấu cách (`emoji_vi_dict.csv`) → Chuẩn hóa văn bản mạng xã hội bằng mô hình Neural **ViSoLex (`visonorm`)**.
  * **SC3 (`sc3_emoji_teencode_visolex`):** Bước nền chung → Dịch Emoji Unicode sang tiếng Việt → Áp dụng từ điển Teencode thủ công → Chuẩn hóa bằng **ViSoLex (`visonorm`)**.
* **Kiến trúc mô hình song song (2 Tracks):**
  * **Traditional Machine Learning Track:** Multinomial Naive Bayes, Logistic Regression, Support Vector Machine (sử dụng văn bản lowercase, xóa dấu câu, tách từ `PyVi`, lọc stopwords chọn lọc và đặc trưng `has_elongation`).
  * **Pretrained Language Model Track:** PhoBERT-base, PhoBERT-large (tách từ `PyVi`, giữ chữ hoa/thường & dấu câu tự nhiên) và ViSoBERT (giữ nguyên văn bản tự nhiên, không tách từ).

---

## 2. Cấu trúc Thư mục

```text
DS310_BodyShaming_ViBSCC-SA/
│
├── configs/                                  # Cấu hình tham số dự án
│   └── config.yaml                           # Đường dẫn (Local & Google Drive), seed, tham số mô hình
│
├── data/                                     # Quản lý dữ liệu
│   ├── 01_raw/                               # Dữ liệu gốc chưa chỉnh sửa (Ngọc, Nga, gold_set, consensus)
│   ├── 02_interim/                           # Dữ liệu trung gian sau khi gộp nhãn
│   │   ├── 01_adjudicated_formatted/         # Kết quả chuẩn hóa file phân xử bất đồng LLM
│   │   ├── 02_gold_set_formatted/            # Kết quả chuẩn hóa tập Gold Set
│   │   ├── 03_llm_consensus_formatted/       # Kết quả chuẩn hóa tập đồng thuận LLM
│   │   ├── 04_final_gold_set/                # Hợp nhất Gold Set & Human Adjudicated
│   │   └── 05_final_dataset/                 # Bộ dữ liệu gốc 6.594 dòng đã chốt nhãn (final_dataset.csv)
│   ├── 03_processed/                         # Dữ liệu đầu ra theo từng kịch bản & từng mô hình
│   │   ├── sc1_baseline/                     # Kịch bản 1: Làm sạch cơ bản
│   │   │   ├── ml_branch/                    # sc1_baseline_mnb.csv, sc1_baseline_lr.csv, sc1_baseline_svm.csv
│   │   │   └── dl_branch/                    # sc1_baseline_visobert.csv, sc1_baseline_phobert_base.csv, sc1_baseline_phobert_large.csv
│   │   ├── sc2_emoji_visolex/                # Kịch bản 2: Emoji (tiếng Việt) -> ViSoLex
│   │   │   ├── ml_branch/                    # sc2_emoji_visolex_mnb.csv, sc2_emoji_visolex_lr.csv, sc2_emoji_visolex_svm.csv
│   │   │   └── dl_branch/                    # sc2_emoji_visolex_visobert.csv, sc2_emoji_visolex_phobert_base.csv,  sc2_emoji_visolex_phobert_large.csv
│   │   └── sc3_emoji_teencode_visolex/       # Kịch bản 3: Emoji -> Teencode thủ công -> ViSoLex
│   │       ├── ml_branch/                    # sc3_emoji_teencode_visolex_mnb.csv, sc3_emoji_teencode_visolex_lr.csv, sc3_emoji_teencode_visolex_svm.csv
│   │       └── dl_branch/                    # sc3_emoji_teencode_visolex_visobert.csv, sc3_emoji_teencode_visolex_phobert_base.csv, sc3_emoji_teencode_visolex_phobert_large.csv
│   └── dictionaries/
│       ├── emoji_vi_dict.csv                 # Từ điển dịch Emoji Unicode -> tiếng Việt (emoji, vi_meaning)
│       ├── teencode.csv                      # Từ điển chuẩn hóa teencode thủ công
│       └── vietnamese-stopwords.txt          # Danh sách stopwords tiếng Việt (đã loại bỏ từ phủ định/cảm thán)
│
├── notebooks/                                # Các notebook khám phá & chạy thử nghiệm
│   ├── 01_iaaa.ipynb                         # Tính độ đồng thuận giữa 2 annotator & hợp nhất file goldset (300 mẫu)
│   ├── 02_dataset_merging_and_validation.ipynb  # Hợp nhất đa nguồn dữ liệu & kiểm tra ràng buộc C/S/A
│   ├── 03_eda_and_emoji_lexicon.ipynb        # Thống kê phân bố nhãn, độ dài câu, tần suất & độ phủ Emoji
│   ├── 04_preprocessing_experiment.ipynb     # Chạy thử nghiệm pipeline preprocessing 3 kịch bản (Local & Colab)
│   └── 05_error_analysis.ipynb               # Phân tích ma trận nhầm lẫn & các ca dự đoán sai
│
├── src/                                      # Mã nguồn chính (Modular Python Package)
│   ├── preprocessing/                        # Pipeline tiền xử lý đa kịch bản & đa nhánh
│   │   ├── __init__.py
│   │   ├── quality_gate.py                   # Chuẩn hóa Unicode NFC, xóa URL, map tiếng cười, rút gọn ký tự lặp
│   │   ├── emoji_mapper.py                   # Dịch Emoji Unicode sang tiếng Việt có dấu cách
│   │   ├── text_normalizer.py                # Map từ điển Teencode thủ công + mô hình ViSoLex (visonorm)
│   │   ├── ml_formatter.py                   # Định dạng nhánh ML: lowercase, xóa dấu câu, ViTokenizer, lọc stopwords
│   │   ├── dl_formatter.py                   # Định dạng nhánh DL: giữ hoa/thường & dấu câu; ViTokenizer riêng cho PhoBERT
│   │   └── pipeline.py                       # Điều phối toàn bộ quy trình 3 kịch bản & xuất file theo từng model
│   ├── models/                               # Kiến trúc phân cấp ML & Multi-task Transformer (Masked Loss)
│   ├── training/                             # Vòng lặp huấn luyện & hàm đánh giá (Macro-F1, Exact Match)
│   └── utils/                                # Đọc/ghi dữ liệu & kiểm tra ràng buộc tổ hợp nhãn
│
├── scripts/                                  # Script thực thi toàn bộ quy trình qua dòng lệnh
│   ├── run_preprocess.py                     # Chạy pipeline tiền xử lý và xuất dữ liệu ra 03_processed/
│   ├── train_ml.py                           # Huấn luyện và đánh giá các mô hình ML (MNB, LR, SVM)
│   ├── train_dl.py                           # Fine-tune PhoBERT-base, PhoBERT-large, ViSoBERT
│   └── run_ablation.py                       # Chạy thực nghiệm đối chứng (Ablation Study)
│
├── outputs/                                  # Lưu trữ checkpoints, logs, predictions và biểu đồ
├── requirements.txt                          # Danh sách thư viện phụ thuộc
├── CONTRIBUTING.md                           # Quy ước làm việc nhóm và chuẩn code
└── README.md
```

---

## 3. Hướng dẫn Cài đặt và Triển khai

### Bước 1: Cài đặt môi trường
Yêu cầu **Python 3.9+**. Mở Terminal (hoặc chạy trực tiếp trên Google Colab) và cài đặt các thư viện cần thiết:

```bash
git clone https://github.com
cd DS310_ViBSCC-SA_BodyShaming_Classification

# Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
pip install --no-deps visonorm
```


### Bước 2: Chuẩn bị dữ liệu đầu vào
Đặt 4 tệp dữ liệu gốc vào thư mục `data/01_raw/`:
* `Final_label - Ngọc.csv`
* `Final_label - Nga.csv`
* `gold_set.csv`
* `consensus.csv`

*(Nếu chạy trên Google Colab, chọn chế độ Google Drive trong Cell 0 của notebook trỏ tới: `/content/drive/MyDrive/DS207+DS310/[NỘP BÀI]DS310.R11_Nhom1`).*

### Bước 3: Hợp nhất dữ liệu & Tiền xử lý
1. Chạy notebook `notebooks/02_dataset_merging_and_validation.ipynb` để hợp nhất dữ liệu, kiểm tra tính hợp lệ ràng buộc nhãn và xuất ra `data/02_interim/05_final_dataset/final_dataset.csv`.
2. Chạy notebook `notebooks/03_eda_and_emoji_lexicon.ipynb` để kiểm tra EDA và độ phủ từ điển `emoji_vi_dict.csv`.
3. Chạy notebook `notebooks/04_preprocessing_experiment.ipynb` hoặc script dòng lệnh để tạo tập dữ liệu đầu vào cho cả 2 nhánh mô hình:
```bash
python scripts/run_preprocess.py --config configs/config.yaml
```

### Bước 4: Huấn luyện và Đánh giá Mô hình *(Đang triển khai — In Progress)*
Dữ liệu đầu ra tại `data/03_processed/` được chia sẵn theo 3 kịch bản (`sc1_baseline`, `sc2_emoji_visolex`, `sc3_emoji_teencode_visolex`) và 2 nhánh kiến trúc để phục vụ giai đoạn huấn luyện & đánh giá đối chứng (*Ablation Study*):

* **Nhánh 1 — Traditional Machine Learning (`ml_branch/`):** Huấn luyện các mô hình **Multinomial Naive Bayes (`mnb`)**, **Logistic Regression (`lr`)**, và **Support Vector Machine (`svm`)** kết hợp vector TF-IDF và đặc trưng `has_elongation`.
* **Nhánh 2 — Pretrained Language Models (`dl_branch/`):** Fine-tune các mô hình **ViSoBERT (`visobert`)**, **PhoBERT-base (`phobert_base`)**, và **PhoBERT-large (`phobert_large`)** theo kiến trúc phân cấp có ràng buộc logic `C → S → A`.

*(Hướng dẫn dòng lệnh thực thi huấn luyện sẽ được cập nhật sau khi hoàn thiện mã nguồn tại `src/models/`, `src/training/` và `scripts/`).*

