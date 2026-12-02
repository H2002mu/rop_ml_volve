"""
04_hybrid_tuning.py - Improving the hybrid model with nested, leak-free well-wise validation.

Outer loop : All-for-One (each well held out once), leak-free (wells 1 and 6 never together).
Inner loop : leave-one-well-out over the remaining training wells (same leak-free rule).
             The variant with the lowest pooled inner MAE is chosen per outer fold,
             refitted on all outer-training wells and applied to the held-out well.
             The held-out well is never used for any choice.

Variants (all use Histogram Gradient Boosting as the learner):
  Hybrid (physics = simplified Bourgoyne & Young):
    H1 residual, additive                 ROP = BY + f(x)
    H2 H1 + monotonic constraints         f non-decreasing in WOB and RPM
    H3 log-ratio residual + monotonic     ROP = BY * exp(f(x))
    H4 H3 without absolute depth inputs (MD, TVD)
    H5 H3 with stronger regularisation
    H6 H4 with stronger regularisation
  Data-driven only (for a fair comparison):
    M1 HGB plain
    M2 HGB + monotonic
    M3 M2 without MD, TVD
    M4 M3 with stronger regularisation

Usage: python 04_hybrid_tuning.py <usrop_csv_folder> <out_folder>
"""
import sys
import os
import glob
import time
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.optimize import lsq_linear

DATA_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42
TWINS = {1: 6, 6: 1}

RENAME = {
    "Measured Depth m": "MD", "Weight on Bit kkgf": "WOB",
    "Average Standpipe Pressure kPa": "SPP", "Average Surface Torque kN.m": "Torque",
    "Rate of Penetration m/h": "ROP", "Average Rotary Speed rpm": "RPM",
    "Mud Flow In L/min": "Flow", "Mud Density In g/cm3": "MW", "Diameter mm": "BitDia",
    "Average Hookload kkgf": "Hookload", "Hole Depth (TVD) m": "TVD", "USROP Gamma gAPI": "Gamma",
}
ALL_F = ["MD", "TVD", "WOB", "RPM", "Torque", "SPP", "Flow", "MW", "BitDia", "Hookload", "Gamma"]
NO_DEPTH_F = [f for f in ALL_F if f not in ("MD", "TVD")]

wells = []
for i, f in enumerate(sorted(glob.glob(os.path.join(DATA_DIR, "USROP_A *.csv")))):
    w = pd.read_csv(f).drop(columns=["Unnamed: 0"]).rename(columns=RENAME)
    w.loc[w["MW"] > 5, "MW"] /= 8.345          # well 3: ppg -> g/cm3
    w["Well"] = i
    wells.append(w)
N = len(wells)

# ---------- simplified Bourgoyne & Young (same as 02_models_afo.py) ----------
GP_PPG = 8.6


def by_design(d):
    tvd_ft = d["TVD"].values * 3.2808
    mw_ppg = d["MW"].values * 8.345
    wd = np.clip(d["WOB"].values * 2.2046 / (d["BitDia"].values / 25.4), 0.05, None)
    n = np.clip(d["RPM"].values, 1, None)
    q = d["Flow"].values * 0.264172
    return np.column_stack([np.ones(len(d)), 10000.0 - tvd_ft, tvd_ft ** 0.69 * (GP_PPG - 9.0),
                            tvd_ft * (GP_PPG - mw_ppg), np.log(wd / 4.0), np.log(n / 60.0),
                            np.log(mw_ppg * q / 10000.0)])


def by_fit(tr):
    return lsq_linear(by_design(tr), np.log(tr["ROP"].values * 3.2808),
                      bounds=([-np.inf, 0, 0, 0, 0, 0, 0], [np.inf] * 7)).x


def by_pred(a, d):
    return np.exp(by_design(d) @ a) / 3.2808


# ---------- variants ----------
BASE = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=30, random_state=SEED)
STRONG = dict(BASE, max_iter=300, max_leaf_nodes=15, min_samples_leaf=300, l2_regularization=5.0)


def mono(features):
    return [1 if f in ("WOB", "RPM") else 0 for f in features]


VARIANTS = {
    "H1": dict(kind="add", feats=ALL_F, params=BASE, mono=False),
    "H2": dict(kind="add", feats=ALL_F, params=BASE, mono=True),
    "H3": dict(kind="log", feats=ALL_F, params=BASE, mono=True),
    "H4": dict(kind="log", feats=NO_DEPTH_F, params=BASE, mono=True),
    "H5": dict(kind="log", feats=ALL_F, params=STRONG, mono=True),
    "H6": dict(kind="log", feats=NO_DEPTH_F, params=STRONG, mono=True),
    "M1": dict(kind="ml", feats=ALL_F, params=BASE, mono=False),
    "M2": dict(kind="ml", feats=ALL_F, params=BASE, mono=True),
    "M3": dict(kind="ml", feats=NO_DEPTH_F, params=BASE, mono=True),
    "M4": dict(kind="ml", feats=NO_DEPTH_F, params=STRONG, mono=True),
}


def fit_predict(v, tr, te):
    cfg = VARIANTS[v]
    params = dict(cfg["params"])
    if cfg["mono"]:
        params["monotonic_cst"] = mono(cfg["feats"])
    est = HistGradientBoostingRegressor(**params)
    Xtr, Xte = tr[cfg["feats"]], te[cfg["feats"]]
    if cfg["kind"] == "ml":
        return est.fit(Xtr, tr["ROP"]).predict(Xte)
    a = by_fit(tr)
    btr, bte = by_pred(a, tr), by_pred(a, te)
    if cfg["kind"] == "add":
        return bte + est.fit(Xtr, tr["ROP"].values - btr).predict(Xte)
    return bte * np.exp(est.fit(Xtr, np.log(tr["ROP"].values / btr)).predict(Xte))


def train_frame(ids):
    tr = pd.concat([wells[k] for k in ids])
    return tr[(tr["WOB"] >= 0.5) & (tr["RPM"] >= 20)]


def leakfree_train_ids(test_id, pool):
    ids = [k for k in pool if k != test_id]
    if test_id in TWINS and TWINS[test_id] in ids:
        ids.remove(TWINS[test_id])
    return ids


# ---------- nested evaluation ----------
t0 = time.time()
outer_pred = {v: [None] * N for v in VARIANTS}
inner_mae = {}
chosen = {"H": {}, "M": {}}
for j in range(N):
    outer_ids = leakfree_train_ids(j, range(N))
    tr_out, te_out = train_frame(outer_ids), wells[j]
    inner_mae[j] = {}
    for v in VARIANTS:
        errs = []
        for i in outer_ids:
            in_ids = leakfree_train_ids(i, outer_ids)
            p = np.clip(fit_predict(v, train_frame(in_ids), wells[i]), 0, None)
            errs.append(np.abs(wells[i]["ROP"].values - p))
        inner_mae[j][v] = float(np.concatenate(errs).mean())
        outer_pred[v][j] = np.clip(fit_predict(v, tr_out, te_out), 0, None)
        print(f"outer well {j} | {v}: inner MAE {inner_mae[j][v]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    for fam in ("H", "M"):
        cands = {v: m for v, m in inner_mae[j].items() if v.startswith(fam)}
        chosen[fam][j] = min(cands, key=cands.get)

y = np.concatenate([w["ROP"].values for w in wells])
wid = np.concatenate([w["Well"].values for w in wells])
for v in VARIANTS:
    np.save(os.path.join(OUT_DIR, f"pred_{v}.npy"), np.concatenate(outer_pred[v]))
for fam, name in (("H", "hyb_nested"), ("M", "ml_nested")):
    np.save(os.path.join(OUT_DIR, f"pred_{name}.npy"),
            np.concatenate([outer_pred[chosen[fam][j]][j] for j in range(N)]))
np.save(os.path.join(OUT_DIR, "y_true.npy"), y)
np.save(os.path.join(OUT_DIR, "well_id.npy"), wid)
json.dump({"chosen": chosen, "inner_mae": inner_mae}, open(os.path.join(OUT_DIR, "nested_selection.json"), "w"), indent=1)
print("chosen:", chosen)
print("done")
