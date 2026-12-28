# Đóng góp

## Mã nguồn và thực nghiệm

- Dùng `snake_case` cho biến và hàm, `PascalCase` cho lớp và `UPPER_CASE` cho hằng số. Mô tả chức năng và hợp đồng đầu vào, đầu ra khi cần.
- Tiền xử lý nằm trong `src/preprocessing/`. Pipeline gán nhãn có phụ thuộc, cấu hình và test riêng trong [`llm-labeling/`](llm-labeling/).
- Khi thay đổi thực nghiệm, ghi lại cấu hình, seed, bộ chia tập và chỉ số. So sánh các kịch bản tiền xử lý trên cùng mô hình và cùng tập test.
- Đọc CSV tiếng Việt bằng UTF-8, với `utf-8-sig` ở nơi đầu vào có BOM. Kiểm tra các tổ hợp nhãn C/S/A ở bước hợp nhất và đánh giá.

## Dữ liệu và Git

- Giữ bản gốc trong `data/01_raw/`. Kết quả hợp nhất nằm trong `data/02_interim/`, CSV tiền xử lý nằm trong `data/03_processed/` và checkpoint nằm trong `outputs/` hoặc output Kaggle.
- Đưa vào Git mã nguồn, cấu hình mẫu, notebook đã xóa output thực thi và chỉ số tổng hợp. Giữ dữ liệu theo từng mẫu, log gán nhãn, checkpoint và khóa API trong môi trường làm việc.
- Tạo nhánh tính năng hoặc sửa lỗi và mở pull request vào `main`. Dùng thông điệp commit ngắn mô tả thay đổi.
