# Phần mở rộng (Stretch · ST1 & ST2) · Lab Day 27

## ST1 · Hiệu chỉnh ngưỡng lọc Label Trust (`stretch/tune_trust.py`)

Quét lưới `min_iou`, `min_score` trong `[0.45, 0.80]` (bước `0.05`, `max_ghosts = 0`) trên 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) với điều kiện `clean_precision_kept >= 0.98` và tối đa hóa số mẫu giữ lại:

| Cấu hình (`min_iou`, `min_score`) | Số mẫu giữ (`kept`) | `clean_precision_kept` | `α*` | `night_rain` Recall | `day_clear` F1 |
|---|---|---|---|---|---|
| Mặc định `(0.60, 0.55)` | 439 | 1.0000 | 0.20 | 0.9833 | 0.9500 |
| Hiệu chỉnh `(0.45, 0.45)` | 439 | 1.0000 | 0.20 | 0.9833 | 0.9500 |

Nhận xét: Trên gói dữ liệu `2A202604019`, các mẫu lỗi nhãn (`missing`, `low_iou`, `ghost`) tách biệt rõ khỏi mẫu sạch nên từ `(0.45, 0.45)` đến `(0.60, 0.55)` giữ đúng cùng tập `439` mẫu và cho kết quả CP5 giống nhau.

## ST2 · Tuyển chọn mẫu khó (`stretch/hard_mining.py`)

Từ `717` mẫu tổng hợp đã làm sạch (`gen` + `sim` Targeted DR), giữ `50 %` (`358` mẫu) theo hai cách: gần biên quyết định `|p_v1 - 0.5|` nhỏ nhất (Hard-mining) so với chọn ngẫu nhiên `50 %` (trung bình 5 seed) ở cùng ngân sách trọng số:

| `alpha` | Hard `night_rain` Recall | Random `night_rain` Recall | Hard `day_clear` F1 | Random `day_clear` F1 |
|---|---|---|---|---|
| 0.00 | 0.7667 | 0.7667 | 0.9779 | 0.9779 |
| 0.10 | 0.9167 | 0.9233 | 0.9611 | 0.9627 |
| 0.20 | 0.9500 | 0.9733 | 0.9529 | 0.9533 |
| 0.30 | 0.9833 | 0.9833 | 0.9471 | 0.9440 |
| 0.45 | 0.9833 | 0.9933 | 0.9415 | 0.9312 |
| 0.65 | 0.9833 | 1.0000 | 0.9337 | 0.9086 |
| 0.85 | 1.0000 | 1.0000 | 0.9022 | 0.8508 |

Nhận xét: Khi `alpha >= 0.30`, Hard-mining giữ `day_clear` F1 cao hơn rõ rệt so với chọn ngẫu nhiên (chênh `+0.0251` tại `alpha = 0.65` và `+0.0514` tại `alpha = 0.85`) trong khi vẫn đạt `0.9833` Recall `night_rain` từ `alpha = 0.30`.
