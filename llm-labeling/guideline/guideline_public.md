# Hướng dẫn gán nhãn ViBSCC-SA

## Ngữ cảnh đánh giá

Áp dụng nguyên tắc Zero-Context. Chấm từng bình luận dựa trên nội dung xuất hiện trong văn bản, gồm từ ngữ, dấu câu và emoji. Một lời chê thuộc bài toán khi hướng tới ngoại hình của người được nhắc đến. Nhận xét trung tính, lời khen, tự trêu và các công kích ngoài phạm vi ngoại hình thuộc C0.

## Trục C — Loại biểu đạt

| Nhãn | Tiêu chí |
| --- | --- |
| `C0` | Nhận xét không mang tính công kích ngoại hình trong phạm vi của bộ nhãn. |
| `C1` | Công kích ngoại hình gián tiếp qua lời mỉa mai, ám chỉ hoặc chế giễu. |
| `C2` | Công kích ngoại hình bằng lời chê trực diện. |

Khi lời chê ngoại hình đã rõ ngay trong câu, ưu tiên C2. C1 đòi hỏi dấu hiệu để suy ra ý công kích gián tiếp từ chính bình luận.

## Trục S — Cơ chế mỉa mai

Trục này áp dụng cho C1. Gán S0 cho C0 và C2.

| Nhãn | Tiêu chí |
| --- | --- |
| `S_LEX` | Dùng từ lóng, meme, cấu trúc khen đểu hoặc nghĩa quy ước của một cụm từ để mỉa mai. |
| `S_FIG` | Dùng phép so sánh, ẩn dụ, ví von hoặc câu hỏi tu từ để hạ thấp ngoại hình. |
| `S_OTH` | Chủ yếu dựa vào emoji, dấu câu hoặc tín hiệu hỗn hợp để thể hiện ý mỉa mai. |

### Danh sách ưu tiên S_LEX

Ưu tiên S_LEX khi cụm từ hoặc mẫu diễn đạt mang nghĩa mỉa mai theo quy ước. Chọn S_FIG khi trọng tâm là hình ảnh so sánh hoặc phép tu từ. Chọn S_OTH khi emoji, dấu câu hoặc tổ hợp tín hiệu còn lại đóng vai trò chính.

## Trục A — Khía cạnh bị công kích

Trục này áp dụng cho C1 và C2. Gán A0 cho C0.

| Nhãn | Tiêu chí |
| --- | --- |
| `A_BODY` | Hình thể, vóc dáng, cân nặng hoặc chiều cao. |
| `A_HEAD` | Khuôn mặt, tóc, da mặt hoặc các chi tiết vùng đầu. |
| `A_GEN` | Ngoại hình tổng thể hoặc nhiều vùng ngoại hình. |

Gán theo bộ phận ngoại hình thực sự bị nhắm tới. Chọn A_GEN khi câu công kích chung hoặc nhắm vào nhiều vùng.

## Tổ hợp hợp lệ

| C | S | A |
| --- | --- | --- |
| `C0` | `S0` | `A0` |
| `C1` | `S_LEX`, `S_FIG`, `S_OTH` | `A_BODY`, `A_HEAD`, `A_GEN` |
| `C2` | `S0` | `A_BODY`, `A_HEAD`, `A_GEN` |
