"""
02_models_afo.py - ROP models evaluated with the USROP "All-for-One" scenario
(train on six wells, test on the seventh, repeated for all seven wells).

Preprocessing decisions
  * Mud density of well 3 is logged in ppg, not g/cm3 -> divided by 8.345 (all rows).
  * Suspect samples are removed from TRAINING data only (WOB < 0.5 kkgf or RPM < 20).
    Test wells are kept complete, so MAE stays comparable with Tunkiel et al. (2020).

Models
  ref_gbr   : exact reproduction of the USROP reference (GradientBoostingRegressor,
              defaults, raw data, same columns as the original code incl. row index)
  bingham   : Bingham (1964), ROP = K*N*(WOB/D)^a, fitted by least squares (as USROP)
  by        : simplified Bourgoyne & Young (1974), constrained multiple regression on ln(ROP)
  rf        : Random Forest
  hgb       : Histogram Gradient Boosting (stand-in for XGBoost, not installed here)
  mlp       : Multilayer perceptron (ANN)
  hyb_res   : hybrid, residual modelling  -> ROP = ROP_BY + HGB(residual)
  hyb_cpl   : hybrid, integrated coupling -> HGB with ROP_BY as an extra input

Usage: python 02_models_afo.py <usrop_csv_folder> <out_folder> model1 [model2 ...]
Saves one prediction vector per model (aligned with the concatenated test wells).
"""
import sys
import os
import glob
import time
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, lsq_linear
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor

DATA_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
# LEAKFREE=1: wells 1 (F-7) and 6 (F-9) share ~97% identical samples (301-634 m MD),
# so when one of them is the test well the other is removed from training.
LEAKFREE = os.environ.get("LEAKFREE", "0") == "1"
TWINS = {1: 6, 6: 1}
MODELS = sys.argv[3:]
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42

RENAME = {
    "Measured Depth m": "MD", "Weight on Bit kkgf": "WOB",
    "Average Standpipe Pressure kPa": "SPP", "Average Surface Torque kN.m": "Torque",
    "Rate of Penetration m/h": "ROP", "Average Rotary Speed rpm": "RPM",
    "Mud Flow In L/min": "Flow", "Mud Density In g/cm3": "MW", "Diameter mm": "BitDia",
    "Average Hookload kkgf": "Hookload", "Hole Depth (TVD) m": "TVD", "USROP Gamma gAPI": "Gamma",
}
FEATURES = ["MD", "TVD", "WOB", "RPM", "Torque", "SPP", "Flow", "MW", "BitDia", "Hookload", "Gamma"]

# ---------------- data ----------------
raw = []
for f in sorted(glob.glob(os.path.join(DATA_DIR, "USROP_A *.csv"))):
    raw.append(pd.read_csv(f))          # original column names, original row order (as USROP code)

wells = []
for i, d in enumerate(raw):
    w = d.rename(columns=RENAME).copy()
    w["Well"] = i
    w.loc[w["MW"] > 5, "MW"] = w.loc[w["MW"] > 5, "MW"] / 8.345   # ppg -> g/cm3 (well 3)
    wells.append(w)


def train_mask(d):
    return (d["WOB"] >= 0.5) & (d["RPM"] >= 20)


# ---------------- physics models ----------------
def bingham_fit(tr):
    def res(p):
        return tr["RPM"] * p[0] * (tr["WOB"] / tr["BitDia"]) ** p[1] - tr["ROP"]
    return least_squares(res, np.ones(2)).x


def bingham_pred(p, te):
    return te["RPM"] * p[0] * (te["WOB"] / te["BitDia"]) ** p[1]


GP_PPG = 8.6  # assumed normal pore-pressure gradient (no pore-pressure log in USROP)


def by_design(d):
    """Simplified Bourgoyne & Young drilling functions (field units).
    x7 (bit wear) omitted: not logged. x8 uses rho*Q as a hydraulics proxy (no nozzle data)."""
    tvd_ft = d["TVD"].values * 3.2808
    mw_ppg = d["MW"].values * 8.345
    wd = np.clip(d["WOB"].values * 2.2046 / (d["BitDia"].values / 25.4), 0.05, None)  # klbf/in
    n = np.clip(d["RPM"].values, 1, None)
    q_gpm = d["Flow"].values * 0.264172
    X = np.column_stack([
        np.ones(len(d)),                       # a1
        10000.0 - tvd_ft,                      # a2 normal compaction
        tvd_ft ** 0.69 * (GP_PPG - 9.0),       # a3 under-compaction (constant gp)
        tvd_ft * (GP_PPG - mw_ppg),            # a4 differential pressure
        np.log(wd / 4.0),                      # a5 bit weight
        np.log(n / 60.0),                      # a6 rotary speed
        np.log(mw_ppg * q_gpm / 10000.0),      # a8 hydraulics proxy
    ])
    return X


def by_fit(tr):
    X = by_design(tr)
    y = np.log(tr["ROP"].values * 3.2808)
    lb = [-np.inf, 0, 0, 0, 0, 0, 0]          # a2..a8 >= 0 as in Bourgoyne & Young
    ub = [np.inf] * 7
    return lsq_linear(X, y, bounds=(lb, ub)).x


def by_pred(a, te):
    return np.exp(by_design(te) @ a) / 3.2808


# ---------------- ML models ----------------
def make_rf():
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.5,
                                 n_jobs=2, random_state=SEED)


def make_hgb():
    return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=50, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=30, random_state=SEED)


def make_mlp():
    net = make_pipeline(StandardScaler(),
                        MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                     alpha=1e-3, batch_size=512, learning_rate_init=1e-3,
                                     max_iter=200, early_stopping=True, n_iter_no_change=10,
                                     random_state=SEED))
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())


def train_ids(j):
    ids = [k for k in range(len(wells)) if k != j]
    if LEAKFREE and j in TWINS:
        ids.remove(TWINS[j])
    return ids


# ---------------- All-for-One loop ----------------
for model in MODELS:
    t0 = time.time()
    preds = []
    for j in range(len(wells)):
        te = wells[j]
        if model == "ref_gbr":
            # exact replication of USROP basics.py (raw data, all columns incl. 'Unnamed: 0')
            tr_raw = pd.concat([raw[k] for k in train_ids(j)])
            Xtr = tr_raw.drop(columns=["Rate of Penetration m/h"]).to_numpy()
            ytr = tr_raw["Rate of Penetration m/h"].to_numpy()
            Xte = raw[j].drop(columns=["Rate of Penetration m/h"]).to_numpy()
            p = GradientBoostingRegressor(random_state=SEED).fit(Xtr, ytr).predict(Xte)
        else:
            tr = pd.concat([wells[k] for k in train_ids(j)])
            tr = tr[train_mask(tr)]
            if model == "bingham":
                p = bingham_pred(bingham_fit(tr), te).values
            elif model == "by":
                p = by_pred(by_fit(tr), te)
            elif model in ("rf", "hgb", "mlp"):
                est = {"rf": make_rf, "hgb": make_hgb, "mlp": make_mlp}[model]()
                p = est.fit(tr[FEATURES], tr["ROP"]).predict(te[FEATURES])
            elif model == "hyb_res":
                a = by_fit(tr)
                r = tr["ROP"].values - by_pred(a, tr)
                est = make_hgb().fit(tr[FEATURES], r)
                p = by_pred(a, te) + est.predict(te[FEATURES])
            elif model == "hyb_cpl":
                a = by_fit(tr)
                Xtr = tr[FEATURES].assign(ROP_BY=by_pred(a, tr))
                Xte = te[FEATURES].assign(ROP_BY=by_pred(a, te))
                p = make_hgb().fit(Xtr, tr["ROP"]).predict(Xte)
            else:
                raise ValueError(model)
        preds.append(np.clip(np.asarray(p, dtype=float), 0, None))
        print(f"{model}: well {j} done ({time.time() - t0:.0f}s)", flush=True)
    np.save(os.path.join(OUT_DIR, f"pred_{model}.npy"), np.concatenate(preds))

# true values and well ids (same order)
np.save(os.path.join(OUT_DIR, "y_true.npy"), np.concatenate([w["ROP"].values for w in wells]))
np.save(os.path.join(OUT_DIR, "well_id.npy"), np.concatenate([w["Well"].values for w in wells]))
print("done")
