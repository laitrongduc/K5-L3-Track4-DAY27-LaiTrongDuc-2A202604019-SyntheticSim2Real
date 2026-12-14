# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604019
- **Họ và tên:** Lại Trọng Đức
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall `night_rain` trên tập kiểm định sẽ bị thổi phồng (tăng giả tạo) vì các khung hình liền kề cùng một cảnh `scene_id` có nền và đối tượng gần như giống hệt nhau bị chia sang cả train và val, làm mô hình học thuộc bối cảnh thay vì tổng quát hóa sang cảnh mới. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall `night_rain` có thể tăng nhẹ hoặc không ổn định nhưng chất lượng thật kém (dễ dự đoán sai), còn `day_clear` có nguy cơ giảm Precision/Recall do nhãn ảo giác (thiếu vật, lệch hộp, vật ma) làm nhiễu biên quyết định của bộ phân loại. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại 24 khung hình lên 15 lần không tạo thêm biến thiên độc lập mới về góc nhìn, ánh sáng hay bối cảnh; cỡ mẫu hiệu dụng (`ESS`) bị chặn trên bởi số mẫu gốc nên mô hình dễ quá khớp (overfit) vào đúng 24 khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn (`Targeted DR`) sẽ tốt hơn, vì vừa thu hẹp khoảng cách Sim-to-Real vừa giữ được cấu trúc đặc trưng có ích; ngược lại nhiễu quá rộng (dropout 78%, ±340%) phá hỏng tín hiệu đặc trưng làm mô hình khó học. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Các chỉ số trên nhóm bảo vệ ban ngày (`day_clear`), đặc biệt là `day_clear` F1 (hoặc Recall/Precision của `day_clear`) trên tập kiểm định thật, sẽ giảm mạnh và cảnh báo hiện tượng quên nhóm cũ. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0.9833 (98.33%), đêm mưa `night_rain` = 0.7667 (76.67%), `macro_recall` = 0.9236 (92.36%).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0.9545 (95.45%), độ thổi phồng `optimism_gap` = +0.1879 (+18.79 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Trong `honest_split`, nhóm `day_clear` chiếm 360/612 mẫu kiểm định (58.8%) với Recall 98.33% nên kéo điểm `overall` lên 93.79%, che lấp điểm rơi ở `night_rain` (chỉ 76.67% trên 120 mẫu). Khi chia sai theo khung (`leaky_split`), toàn bộ 216 cảnh bị xẻ đôi sang cả train lẫn val (`leaked_val_ratio = 1.0`), khiến mô hình nhớ đặc trưng bối cảnh tĩnh của từng cảnh video (`scene_id`) và thổi phồng Recall `night_rain` lên 95.45% (`+18.79` điểm % so với thực tế).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 còn lại / 0 bị loại | Gồm hỗn hợp mẫu sạch, mẫu lỗi nhãn ẩn, gần trùng lặp và rò rỉ tập val |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 439 còn lại / 201 bị loại (67 thiếu vật, 67 lệch hộp, 67 vật ma) | Precision mẫu sạch trên tập kiểm tay = 1.0000 (`dirty_rejection_recall = 1.0000`, `residual_noise_rate = 0.0`) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | 310 còn lại / 129 bị loại (21 rò rỉ val, 108 trùng lặp) | Loại sạch mẫu có cosine ≥ 0.95 với tập val và các mẫu gần trùng; còn lại 140 mẫu sau bước chọn theo ngân sách bất định |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `ESS` = 215.27 (trên 684 mẫu gốc trọng số danh nghĩa 852.0) | So với số lượt danh nghĩa = 852.0 (chỉ đạt 25.27% cỡ mẫu độc lập tương đương vì các bản sao có trọng số lớn làm `Σ w_i²` tăng mạnh theo công thức Kish) |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0.170982 (17.10%), khoảng cách chuẩn L2 `mean_l2_gap` = 10.489407.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain` Recall = 0.7667, `day_clear` Recall = 0.9833 (`day_clear` F1 = 0.9779, `macro_recall` = 0.9236).
  - `raw_sim`: `night_rain` Recall tụt còn 0.5333, `day_clear` Recall sập xuống 0.5111 (`day_clear` F1 = 0.5768) vì 3D Simulator bị lệch tâm (`mean_l2_gap = 10.49`), phóng đại biên độ kênh và thiếu dropout 17.10%, làm lệch hoàn toàn trọng số và ngưỡng đầu ra trên dữ liệu thật.
  - `wide_dr`: `night_rain` Recall = 0.8167, `day_clear` Recall = 0.9667 (`day_clear` F1 = 0.9613); nhiễu quá rộng (dropout 78%, jitter 340%) phá hỏng phần lớn cấu trúc đặc trưng có ích nên cải thiện yếu hơn hẳn `targeted_dr`.
  - `targeted_dr`: `night_rain` Recall tăng vọt lên 0.9833 (`+21.67` điểm % so với `real_only`, `+45.00` điểm % so với `raw_sim`), `day_clear` Recall = 0.9389 (`day_clear` F1 = 0.9415), `macro_recall` đạt cao nhất 0.9444 nhờ căn chỉnh phân phối theo từng kênh hoạt động của log thật và mô phỏng đúng `dropout_p = 17.10%`.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0.20; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): `0.45`, `0.65`, `0.85` (do `day_clear_f1` tụt xuống 0.9307, 0.9130, 0.8480, thấp hơn mức sàn `0.937901`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0.50 (FPR ban ngày = 0.0500 / 5.0%), sai số hiệu chuẩn `ECE` = 0.034012.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0.7667, F1 ban ngày = 0.9779.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0.5167, F1 ban ngày = 0.7793 (kém hơn cả `v1` do nhãn ảo giác và sim lệch thang đo).
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0.9833, F1 ban ngày = 0.9500 (tăng `+21.67` điểm % Recall đêm mưa, F1 đêm mưa đạt 0.9916, Precision đêm mưa 1.0000; đối chiếu thêm với `real_oversample_15x` chỉ đạt đêm mưa 0.8667).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì đường này tăng đơn điệu theo `α` (0.9096 ở `α=0.1` lên 0.9699 ở `α=0.85`) do phần lớn mẫu kiểm tra có cùng phân phối với dữ liệu sinh trong tập train, che khuất hoàn toàn sự sụp đổ của nhóm thật `day_clear` (`F1` tụt từ 0.9779 xuống 0.8480 ở `α=0.85`).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`starter/audit.py::optimism_gap`): tính ngược dấu `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`, làm độ thổi phồng rò rỉ cảnh bị báo âm thay vì dương.
  - `B2` (`starter/label_trust.py::box_area`): không chặn âm chiều rộng/chiều cao (`np.maximum(0.0, ...)`), khiến hộp rỗng hoặc `x2 < x1, y2 < y1` nhân hai số âm thành diện tích dương và làm sai IoU.
  - `B3` (`starter/sim_adapt.py::channel_mean_std`): tính gộp `X.mean()` và `X.std()` trên toàn ma trận thay vì theo `axis=0`, làm mất toàn bộ thống kê riêng từng kênh đặc trưng khi chuẩn hóa Sim-to-Real.
  - `B4` (`starter/mixing.py::expected_calibration_error`): lấy trung bình cộng đều qua các bin có mẫu thay vì nhân trọng số `n_b / N`, khiến một bin rất thưa có sai số lớn bóp méo chỉ số `ECE`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 (Đúng):** Recall `night_rain` bị thổi phồng từ 0.7667 (`honest_split`) lên 0.9545 (`leaky_split`, `optimism_gap = +0.1879`) vì 100% khung kiểm định chia sẻ `scene_id` với tập train (`shared_scene_count = 216`).
  2. **Dự đoán 2 (Đúng):** Khi trộn bừa dữ liệu chưa lọc ở `α = 0.30`, cả Recall `night_rain` (tụt từ 0.7667 xuống 0.5167) lẫn `day_clear` F1 (tụt từ 0.9779 xuống 0.7793) đều giảm mạnh vì 201/640 mẫu `gen_pool` chứa nhãn sai ngược dấu cùng 407 mẫu `sim_pool` lệch thang đo.
  3. **Dự đoán 3 (Đúng):** Oversample `night_rain` ×15 lần tạo 852 lượt danh nghĩa nhưng cỡ mẫu hiệu dụng `ESS` chỉ đạt 215.27 (`real_oversample_15x` chỉ đạt Recall đêm mưa 0.8667 so với 0.9833 của `det-v2`).
  4. **Dự đoán 4 (Đúng):** `targeted_dr` đạt Recall `night_rain` = 0.9833 (`macro_recall = 0.9444`), vượt xa `wide_dr` (0.8167) và `raw_sim` (0.5333) nhờ giữ cấu trúc kênh và khớp `dropout_p = 17.10%`.
  5. **Dự đoán 5 (Đúng):** Ở `α = 0.85`, `day_clear_f1` sập từ 0.9779 xuống 0.8480 (`day_clear_recall` tụt còn 0.8833, `day_occluded_recall` còn 0.8056), cho thấy hiện tượng quên nhóm cũ và kích hoạt cơ chế loại `α ∈ {0.45, 0.65, 0.85}`.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Đưa `results/candidate_v2.json` (`α* = 0.20`, `threshold = 0.50`) qua quy trình phát lại nhật ký vận hành thật (closed-loop replay) trên các cảnh `day_clear` và `night_rain` chưa từng xuất hiện; kiểm tra cổng phát hành với ràng buộc chặt về `day_clear` FPR (`≤ 5%`), `day_clear` F1, độ trễ suy luận trên robot và theo dõi `ECE` (`0.0340`) dưới điều kiện mưa nặng hơn.
