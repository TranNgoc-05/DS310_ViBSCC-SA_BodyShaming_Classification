# Gán nhãn ViBSCC-SA bằng LLM

Pipeline tạo nhãn cho dữ liệu của [dự án ViBSCC-SA](../README.md). Hai mô hình gán nhãn độc lập theo ba trục C, S và A. Hệ thống nhận tự động các dòng đồng thuận, hợp lệ và đạt ngưỡng độ tin cậy. Người gán xử lý phần còn lại và kiểm tra mù một mẫu trong tập nhận tự động.

## Cài đặt và kiểm thử

Từ thư mục `llm-labeling/`, dùng Python 3.10 trở lên.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
labeler --help
```

Các bài kiểm thử tự tạo dữ liệu tổng hợp. `make demo` dùng dữ liệu CSV cục bộ và mô hình mô phỏng, lưu kết quả trong `runs_mock/`. Cờ `--mock` đứng trước tên lệnh, ví dụ `labeler --mock validate`.

## Nguồn dữ liệu và cấu hình

| Đường dẫn | Nội dung |
| --- | --- |
| `data/raw/data.csv` | Văn bản cần gán nhãn, gồm `id` và `text`. |
| `data/gold/gold.csv` | Tập chuẩn do người gán, gồm `id`, `text`, `c_label`, `s_label` và `a_label`. |
| `config.yaml` | Đường dẫn đầu vào, định nghĩa nhãn, ràng buộc, hai mô hình và ngưỡng kiểm soát chất lượng. |
| `guideline/guideline_public.md` | Hướng dẫn công khai về hệ nhãn. Pipeline ưu tiên hướng dẫn cục bộ ở `guideline/guideline_v1.md` khi file đó có mặt. |
| `prompts/v1/` | Mẫu system prompt và file ví dụ bổ sung. |
| `.env.example` | Tên biến môi trường cho thông tin xác thực của nhà cung cấp. |

Dữ liệu và kết quả theo từng dòng nằm cục bộ. Bản công khai gồm mã nguồn, định nghĩa nhãn và kiểm thử bằng dữ liệu tổng hợp.

Đối với lượt gán nhãn dùng API, tạo `.env` từ `.env.example` và chọn hai mô hình trong `config.yaml`. Cài thêm `.[openai]` hoặc `.[anthropic]` khi dùng SDK tương ứng, hoặc `.[all]` cho cả hai. Provider Gemini dùng HTTP. `rpm`, `tpm` và `rpd` được cấu hình theo hạn mức của tài khoản sử dụng.

## Luồng gán nhãn

| Bước | Lệnh |
| --- | --- |
| Kiểm tra đầu vào, nhãn gold và prompt | `labeler validate` |
| Chia gold thành dev và test | `labeler split-gold` |
| Gán nhãn và đánh giá trên dev | `labeler run --run-id dev_v1 --input data/gold/dev.csv`, sau đó `labeler eval --run-id dev_v1 --gold data/gold/dev.csv` |
| Đánh giá prompt đã chốt | `labeler run --run-id test_final --input data/gold/test.csv`, sau đó `labeler eval --run-id test_final --gold data/gold/test.csv` |
| Gán nhãn và hợp nhất kết quả | `labeler run --run-id main`, sau đó `labeler merge --run-id main` |
| Duyệt các trường hợp cần phân xử | `labeler review-export`, sau đó điền kết quả và dùng `labeler review-import --file <csv>` |
| Kiểm tra mù tập nhận tự động | `labeler qc-sample`, sau đó điền các cột `human_*` rồi dùng `labeler qc-score --file <csv>` |
| Xuất dữ liệu cuối | Phân xử bất đồng QC qua `review-import`, rồi chạy `labeler export --strict`. |

Mỗi lượt lưu cấu hình mô hình và dấu vết phiên bản prompt. Lượt chạy bị gián đoạn có thể tiếp tục bằng cùng `run-id` khi cấu hình và prompt khớp. Kết quả cuối nằm ở `runs/<run-id>/final.csv`.

`eval` loại các mẫu gold xuất hiện nguyên văn trong prompt. `export --strict` kiểm tra nhãn còn chờ duyệt, kết quả QC của bản hợp nhất hiện tại và các trường hợp bất đồng đã được phân xử. Nhãn người duyệt được ưu tiên trong bản xuất.

## Mã nguồn và tài liệu

- `src/labeler/` triển khai CLI, gọi mô hình, hợp nhất, phân xử, QC và xuất dữ liệu.
- `tests/` kiểm tra luồng chạy, parser, ràng buộc nhãn và điều kiện để xuất dữ liệu.
- `analyze_dev_report.ipynb` phân tích kết quả gán nhãn trên tập dev.
- `diagrams/` mô tả quy trình gán nhãn và thiết kế thực nghiệm.
