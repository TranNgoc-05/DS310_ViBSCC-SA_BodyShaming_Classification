# Kết quả thực nghiệm ViBSCC-SA

PhoBERT-base với SC2 đạt **0,5542 Mean Macro-F1**, cao nhất trong 15 cấu hình trên cùng 656 mẫu test.

## Thiết lập

- Tập dữ liệu có 5.278 mẫu train, 660 mẫu validation và 656 mẫu test giữ riêng.
- Notebook `08` chọn một bộ siêu tham số mỗi mô hình bằng CV 5 fold trên train và validation gộp lại. Mỗi điểm fold lấy trung bình qua ba kịch bản để xếp hạng ứng viên. Transformer dùng validation để chọn epoch khi refit. Notebook `09` đánh giá các checkpoint đã chốt trên test. [Notebook tuning](../notebooks/08_kaggle_tuning.ipynb) · [Notebook test](../notebooks/09_kaggle_test_and_report.ipynb)
- Mean Macro-F1 là trung bình ba Macro-F1 của C, S và A trong mỗi cấu hình. Chấm C trên toàn bộ mẫu, S trên mẫu có nhãn thật `C1` và A trên mẫu có nhãn thật `C1` hoặc `C2`. Exact Match tính tỷ lệ dự đoán đúng đồng thời cả ba nhãn.

## Kết quả CV và test

| Mô hình | CV Mean Macro-F1 ± độ lệch chuẩn qua 5 fold | Test SC1 | Test SC2 | Test SC3 |
| --- | ---: | ---: | ---: | ---: |
| PhoBERT-base | **0,5323 ± 0,0337** | **0,5398** | **0,5542** | 0,4473 |
| Logistic Regression | 0,5199 ± 0,0160 | 0,5327 | 0,5408 | **0,5211** |
| Multinomial Naive Bayes | 0,4903 ± 0,0052 | 0,4719 | 0,4800 | 0,4660 |
| SVM | 0,4673 ± 0,0228 | 0,4913 | 0,4498 | 0,4568 |
| ViSoBERT | 0,4645 ± 0,0310 | 0,4413 | 0,4130 | 0,4524 |

PhoBERT-base dẫn đầu CV gộp và đạt điểm test cao nhất ở SC1, SC2. Logistic Regression dẫn đầu test ở SC3 và đạt điểm validation cao nhất với SC1 (0,5950). Trên test, điểm cao nhất của trục C và A thuộc PhoBERT-base + SC1 (0,6432 và 0,6791). Logistic Regression + SC2 dẫn đầu trục S (0,4609). PhoBERT-base + SC3 có Exact Match cao nhất (80,49%), với Mean Macro-F1 0,4473.

## Ablation tiền xử lý

SC1 dùng các bước làm sạch chung. SC2 thêm đồng thời dịch emoji và ViSoLex. SC3 thêm từ điển teencode sau bước dịch emoji và trước ViSoLex. So sánh SC2 với SC1 phản ánh tác động của hai bước bổ sung. So sánh SC3 với SC2 phản ánh việc thêm teencode trong pipeline đó. [Mã tiền xử lý](../src/preprocessing/pipeline.py)

| Mô hình | SC2 − SC1 | SC3 − SC2 |
| --- | ---: | ---: |
| Multinomial Naive Bayes | +0,82 | −1,40 |
| Logistic Regression | +0,82 | −1,97 |
| SVM | −4,15 | +0,70 |
| PhoBERT-base | +1,44 | −10,70 |
| ViSoBERT | −2,83 | +3,94 |

Chênh lệch tính bằng điểm phần trăm Mean Macro-F1 trên test. Với PhoBERT-base, SC2 cao hơn SC1 1,44 điểm và SC3 thấp hơn SC2 10,70 điểm. ViSoBERT tăng 3,94 điểm khi chuyển từ SC2 sang SC3. Các kết quả này mô tả tác động theo mô hình trên tập test của thực nghiệm.
