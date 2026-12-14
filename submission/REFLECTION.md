# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Trợ lý AI dòng lệnh (Antigravity CLI / Gemini).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Hỗ trợ rà soát yêu cầu bài lab, triển khai các hàm xử lý ma trận NumPy trong `starter/`, thiết kế thử thách mở `build_v2_recipe` và kiểm tra chéo với bộ kiểm thử.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. Đã tự chạy toàn bộ 25 bài kiểm thử công khai (`python run.py test`: `25 passed`) và bộ chấm công khai `python evaluate.py` trên hai fixture `P1`, `P2` (đạt `70.0/70.0`, không vi phạm `FROZEN.sha256`).
  2. Tự kiểm chứng hàm `build_v2_recipe` bằng một kịch bản mô phỏng khắc nghiệt (60% nhãn ảo giác, lệch lớp 90/10 ở `gen_pool`/`sim_pool`, dropout 45%, `sim_exaggerate = 7.5` và nhiễu ±60) đánh giá trên tập kiểm tra ẩn tách biệt: đạt `night_rain` F1 = `0.880`, `day_clear` F1 = `0.958` (so với baseline `0.979`), `ECE = 0.0237`.
  3. Chạy `python run.py all` trên gói dữ liệu riêng `2A202604019` và kiểm tra tính nhất quán bằng `python run.py submit-check` (`SẴN SÀNG NỘP`).
