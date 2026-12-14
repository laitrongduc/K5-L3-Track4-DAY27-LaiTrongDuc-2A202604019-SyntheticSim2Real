"""ST2: Compare 50% hard-example curation vs 50% random sampling at the same budget."""
from pathlib import Path
import sys
import numpy as np

LAB = Path(__file__).resolve().parent.parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


def _eval_curve(X_tr, y_tr, X_va, y_va, sl_va, sX, sy):
    out = {}
    for a in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sX, sy, a)
        mh = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        out[a] = (sm["per_slice"]["night_rain"]["recall"], sm["per_slice"]["day_clear"]["f1"])
    return out


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    tk, _ = label_trust.filter_label_trust(G)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][gk], sim_dr])
    cur_y = np.concatenate([G["label"][gk], csy])
    n_half = len(cur_y) // 2

    m_v1 = train_detector_head(X_tr, y_tr)
    p_v1 = m_v1.predict_proba(cur_X)
    hard_idx = np.argsort(np.abs(p_v1 - 0.5))[:n_half]
    hard_curve = _eval_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[hard_idx], cur_y[hard_idx])

    rand_curves = []
    for sd in range(5):
        rng = np.random.default_rng(100 + sd)
        r_idx = rng.choice(len(cur_y), size=n_half, replace=False)
        rand_curves.append(_eval_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[r_idx], cur_y[r_idx]))

    print(f"Cleaned synthetic pool: {len(cur_y)} -> 50% subset = {n_half}")
    print(f"{'alpha':>6s} | {'Hard NR':>8s} {'Rand NR':>8s} | {'Hard DC_F1':>10s} {'Rand DC_F1':>10s}")
    for a in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
        h_nr, h_dc = hard_curve[a]
        r_nr = float(np.mean([c[a][0] for c in rand_curves]))
        r_dc = float(np.mean([c[a][1] for c in rand_curves]))
        print(f"{a:6.2f} | {h_nr:8.4f} {r_nr:8.4f} | {h_dc:10.4f} {r_dc:10.4f}")


if __name__ == "__main__":
    main()
