"""ST1: Auto-tune Label Trust thresholds on the 60-sample human audit subset."""
from pathlib import Path
import sys
import numpy as np

LAB = Path(__file__).resolve().parent.parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    best_key = None
    best_cfg = None
    for m_iou in np.round(np.arange(0.45, 0.81, 0.05), 2):
        for m_score in np.round(np.arange(0.45, 0.81, 0.05), 2):
            km, rep = label_trust.filter_label_trust(G, min_iou=float(m_iou), min_score=float(m_score), max_ghosts=0)
            aq = label_trust.audit_filter_quality(km, G["audit_mask"], G["audit_is_clean"])
            if aq["clean_precision_kept"] >= 0.98:
                key = (rep["kept"], aq["clean_precision_kept"], -float(m_iou), -float(m_score))
                if best_key is None or key > best_key:
                    best_key = key
                    best_cfg = (float(m_iou), float(m_score), rep, aq)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    def _run_cp5(min_iou: float, min_score: float) -> tuple[dict, dict, dict]:
        tk, rep = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score, max_ghosts=0)
        aq = label_trust.audit_filter_quality(tk, G["audit_mask"], G["audit_is_clean"])
        gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
        cur_X = np.vstack([G["emb"][gk], sim_dr])
        cur_y = np.concatenate([G["label"][gk], csy])
        rows = []
        for a in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
            Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
            mh = train_detector_head(Xm, ym, wm)
            sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
            rows.append({
                "alpha": a,
                "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
                "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
                "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            })
        return rep, aq, mixing.select_mix_ratio(rows, max_day_drop=0.04)

    def_rep, def_aq, def_sel = _run_cp5(0.60, 0.55)
    t_iou, t_score = (best_cfg[0], best_cfg[1]) if best_cfg else (0.60, 0.55)
    tun_rep, tun_aq, tun_sel = _run_cp5(t_iou, t_score)

    print(f"Default (0.60, 0.55): kept={def_rep['kept']}, audit_prec={def_aq['clean_precision_kept']:.4f}, "
          f"alpha*={def_sel['selected_alpha']:.2f}, NR_recall={def_sel['selected_night_rain_recall']:.4f}, "
          f"DC_f1={def_sel['selected_day_clear_f1']:.4f}")
    print(f"Tuned   ({t_iou:.2f}, {t_score:.2f}): kept={tun_rep['kept']}, audit_prec={tun_aq['clean_precision_kept']:.4f}, "
          f"alpha*={tun_sel['selected_alpha']:.2f}, NR_recall={tun_sel['selected_night_rain_recall']:.4f}, "
          f"DC_f1={tun_sel['selected_day_clear_f1']:.4f}")


if __name__ == "__main__":
    main()
