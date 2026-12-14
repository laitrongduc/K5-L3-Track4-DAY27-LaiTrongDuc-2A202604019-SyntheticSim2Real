"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    a = float(alpha)
    if not (0.0 <= a <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")
    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y).ravel()
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y).ravel()
    if a <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(len(ry), dtype=float)

    budget = float(len(ry))
    w_r = np.full(len(ry), (1.0 - a) * budget / len(ry), dtype=float)
    w_s = np.full(len(sy), a * budget / len(sy), dtype=float)
    return np.vstack([rX, sX]), np.concatenate([ry, sy]), np.concatenate([w_r, w_s])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    base = min(sweep_rows, key=lambda r: float(r["alpha"]))

    def _guard(row: dict) -> float:
        return float(row.get("day_clear_f1", row["day_clear_recall"]))

    base_f1 = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_f1 = base_f1 - max_day_drop
    min_rec = base_rec - max_day_drop

    eligible: list[dict] = []
    rejected_alphas: list[float] = []
    for row in sweep_rows:
        if _guard(row) + 1e-12 >= min_f1 and float(row["day_clear_recall"]) + 1e-12 >= min_rec:
            eligible.append(row)
        else:
            rejected_alphas.append(float(row["alpha"]))

    pool = eligible if eligible else [base]
    max_nr = max(float(r["night_rain_recall"]) for r in pool)
    best = min(
        (r for r in pool if float(r["night_rain_recall"]) >= max_nr - 1e-9),
        key=lambda r: float(r["alpha"]),
    )
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_f1,
        "min_allowed_day_clear_f1": float(min_f1),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": rejected_alphas,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()
    grid = [round(0.15 + 0.05 * i, 2) for i in range(15)]

    dc_neg = (sl == 0) & (y == 0)
    dc_neg_n = int(np.sum(dc_neg))
    nr_mask = sl == 3
    y_nr = y[nr_mask]
    p_nr = p[nr_mask]

    candidates = []
    for th in grid:
        fpr = float(np.sum(p[dc_neg] >= th) / dc_neg_n) if dc_neg_n > 0 else 0.0
        pred_nr = (p_nr >= th).astype(int)
        tp = int(np.sum((y_nr == 1) & (pred_nr == 1)))
        fp = int(np.sum((y_nr == 0) & (pred_nr == 1)))
        fn = int(np.sum((y_nr == 1) & (pred_nr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        candidates.append({"threshold": th, "night_rain_f1": float(f1), "night_rain_recall": float(rec), "day_clear_fpr": fpr})

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        best_f1 = max(c["night_rain_f1"] for c in feasible)
        return min(
            (c for c in feasible if c["night_rain_f1"] >= best_f1 - 1e-9),
            key=lambda c: abs(c["threshold"] - 0.50),
        )
    min_fpr = min(c["day_clear_fpr"] for c in candidates)
    low_fpr = [c for c in candidates if c["day_clear_fpr"] <= min_fpr + 1e-12]
    best_f1 = max(c["night_rain_f1"] for c in low_fpr)
    return min(
        (c for c in low_fpr if c["night_rain_f1"] >= best_f1 - 1e-9),
        key=lambda c: abs(c["threshold"] - 0.50),
    )


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))


def _temp_scale(w: np.ndarray, b: float, X_val: np.ndarray, y_val: np.ndarray) -> tuple[np.ndarray, float]:
    logits = np.asarray(X_val, dtype=float) @ w + b
    y = np.asarray(y_val, dtype=float).ravel()
    if len(y) == 0:
        return w, b
    best_t, best_nll = 1.0, float("inf")
    for temp in np.linspace(0.5, 2.5, 41):
        p = np.clip(_sigmoid(logits / temp), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll, best_t = nll, float(temp)
    return w / best_t, float(b / best_t)


def _balanced_unit_weights(y: np.ndarray, target_pos: float) -> np.ndarray:
    y = np.asarray(y, dtype=int).ravel()
    n = len(y)
    if n == 0:
        return np.zeros(0, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return np.full(n, 1.0 / n, dtype=float)
    w = np.empty(n, dtype=float)
    w[y == 1] = target_pos / n_pos
    w[y == 0] = (1.0 - target_pos) / n_neg
    return w


def _clean_gen_for_recipe(gen_pack: dict, real_val_X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from starter import curation, label_trust

    best_params = (0.60, 0.55)
    if "audit_mask" in gen_pack and "audit_is_clean" in gen_pack and np.any(gen_pack["audit_mask"]):
        best_ok: tuple[int, float] | None = None
        best_fb: tuple[float, int] | None = None
        for m_iou in (0.55, 0.60, 0.65, 0.70, 0.75):
            for m_sc in (0.50, 0.55, 0.60, 0.65, 0.70):
                km, rep = label_trust.filter_label_trust(gen_pack, min_iou=m_iou, min_score=m_sc, max_ghosts=0)
                aq = label_trust.audit_filter_quality(km, gen_pack["audit_mask"], gen_pack["audit_is_clean"])
                prec, kept = aq["clean_precision_kept"], rep["kept"]
                if prec >= 0.98:
                    key = (kept, prec)
                    if best_ok is None or key > best_ok:
                        best_ok, best_params = key, (m_iou, m_sc)
                elif best_ok is None:
                    key_fb = (prec, kept)
                    if best_fb is None or key_fb > best_fb:
                        best_fb, best_params = key_fb, (m_iou, m_sc)

    keep_trust, _ = label_trust.filter_label_trust(
        gen_pack, min_iou=best_params[0], min_score=best_params[1], max_ghosts=0
    )
    gen_X = np.asarray(gen_pack["emb"], dtype=float)
    gen_y = np.asarray(gen_pack["label"], dtype=int).ravel()
    keep_trust = keep_trust & np.all(np.isfinite(gen_X), axis=1)
    keep_final, _ = curation.dedup_and_decontaminate(gen_X, keep_trust, real_val_X, dup_thresh=0.95, leak_thresh=0.95)
    return gen_X[keep_final], gen_y[keep_final]


def _clean_sim_for_recipe(sim_embs: np.ndarray, sim_labels: np.ndarray, real_unlabeled_nr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from starter import sim_adapt

    sX = np.asarray(sim_embs, dtype=float)
    sy = np.asarray(sim_labels, dtype=int).ravel()
    fin = np.all(np.isfinite(sX), axis=1)
    sX_fin, sy_fin = sX[fin], sy[fin]
    if len(sy_fin) == 0:
        return sX_fin, sy_fin

    csX, csy, _ = sim_adapt.sanitize_sim_pool(sX_fin, sy_fin, max_abs=20.0)
    if len(csy) < max(10, int(0.5 * len(sy_fin))):
        med = np.median(sX_fin, axis=0)
        mad = 1.4826 * np.median(np.abs(sX_fin - med), axis=0) + 1e-6
        ok = np.all(np.abs(sX_fin - med) <= 8.0 * mad, axis=1)
        if np.any(ok):
            csX, csy = sX_fin[ok], sy_fin[ok]
        else:
            csX, csy = sX_fin, sy_fin

    unlab = np.asarray(real_unlabeled_nr, dtype=float)
    unlab = unlab[np.all(np.isfinite(unlab), axis=1)]
    if len(unlab) == 0:
        return csX, csy

    gap_stats = sim_adapt.estimate_real_gap(csX, unlab)
    dr_parts = [sim_adapt.apply_targeted_dr(csX, gap_stats, seed=sd, jitter_range=0.15) for sd in (11, 22, 33)]
    return np.vstack(dr_parts), np.tile(csy, 3)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head

    rX_tr = np.asarray(real_train_X, dtype=float)
    ry_tr = np.asarray(real_train_y, dtype=int).ravel()
    rX_va = np.asarray(real_val_X, dtype=float)
    ry_va = np.asarray(real_val_y, dtype=int).ravel()
    sl_va = np.asarray(real_val_slices, dtype=int).ravel()

    gen_X, gen_y = _clean_gen_for_recipe(gen_pack, rX_va)
    sim_X, sim_y = _clean_sim_for_recipe(sim_embs, sim_labels, real_unlabeled_nr)

    nr_val_mask = sl_va == 3
    p_nr = float(np.clip(np.mean(ry_va[nr_val_mask]), 0.25, 0.75)) if int(np.sum(nr_val_mask)) >= 10 else 0.5
    dc_mask = sl_va == 0

    m_base = train_detector_head(rX_tr, ry_tr)
    p_base = m_base.predict_proba(rX_va)
    base_dc_f1 = _binary_f1(ry_va[dc_mask], (p_base[dc_mask] >= 0.5).astype(int)) if np.any(dc_mask) else 1.0

    pools: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    has_gen = len(gen_y) >= 10 and int(np.sum(gen_y == 1)) > 0 and int(np.sum(gen_y == 0)) > 0
    has_sim = len(sim_y) >= 10 and int(np.sum(sim_y == 1)) > 0 and int(np.sum(sim_y == 0)) > 0
    if has_gen and has_sim:
        w_g = 0.5 * _balanced_unit_weights(gen_y, p_nr)
        w_s = 0.5 * _balanced_unit_weights(sim_y, p_nr)
        pools.append(("both", np.vstack([gen_X, sim_X]), np.concatenate([gen_y, sim_y]), np.concatenate([w_g, w_s])))
    if has_sim:
        pools.append(("sim", sim_X, sim_y, _balanced_unit_weights(sim_y, p_nr)))
    if has_gen:
        pools.append(("gen", gen_X, gen_y, _balanced_unit_weights(gen_y, p_nr)))

    budget = float(len(ry_tr))
    th_grid = [round(0.20 + 0.025 * i, 4) for i in range(25)]
    best_score = -float("inf")
    w_fb, b_fb = _temp_scale(m_base.w, m_base.b, rX_va, ry_va)
    best_out = {"w": w_fb, "b": b_fb, "threshold": 0.5}

    tried_zero = False
    for _, sX, sy, w_unit in (pools if pools else [("none", np.empty((0, rX_tr.shape[1])), np.empty(0, dtype=int), np.empty(0))]):
        for alpha in (0.0, 0.15, 0.25, 0.35, 0.45, 0.60):
            if alpha == 0.0:
                if tried_zero:
                    continue
                tried_zero = True
                Xm, ym, wm = rX_tr, ry_tr, np.ones(len(ry_tr), dtype=float)
            else:
                if len(sy) == 0:
                    continue
                Xm = np.vstack([rX_tr, sX])
                ym = np.concatenate([ry_tr, sy])
                wm = np.concatenate([
                    np.full(len(ry_tr), 1.0 - alpha, dtype=float),
                    w_unit * (alpha * budget),
                ])

            for l2_reg in (3.5, 8.0):
                head = train_detector_head(Xm, ym, wm, l2_reg=l2_reg)
                w_cal, b_cal = _temp_scale(head.w, head.b, rX_va, ry_va)
                p_va = _sigmoid(rX_va @ w_cal + b_cal)
                ece = expected_calibration_error(ry_va, p_va)
                ece_pen = max(0.0, ece - 0.05) * 6.0

                for th in th_grid:
                    dc_f1 = _binary_f1(ry_va[dc_mask], (p_va[dc_mask] >= th).astype(int)) if np.any(dc_mask) else 1.0
                    nr_f1 = _binary_f1(ry_va[nr_val_mask], (p_va[nr_val_mask] >= th).astype(int)) if np.any(nr_val_mask) else 0.0
                    nr_score = float(np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0))
                    dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 14.0
                    tie = 0.005 * abs(th - 0.50) + 0.005 * alpha
                    score = nr_score - dc_pen - ece_pen - tie
                    if score > best_score:
                        best_score = score
                        best_out = {"w": w_cal.copy(), "b": float(b_cal), "threshold": float(th)}

    return best_out
