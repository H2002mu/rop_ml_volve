"""
06_interpret.py - Interpretation of the physics-guided model (stand-in for SHAP, which is
not installed in this workspace; a SHAP version is provided separately for Colab).

1. Permutation importance, computed on each HELD-OUT well (leak-free All-for-One),
   for the plain model (M1) and the physics-guided model (M4: monotonic WOB/RPM,
   no absolute depth, stronger regularisation - the configuration chosen most often
   by the nested selection).
2. Partial dependence of ROP on the main controllable parameters, M1 vs M4,
   fitted on all seven wells, to check physical consistency.

Usage: python 06_interpret.py <usrop_csv_folder> <out_folder>
"""
import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance, partial_dependence

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_hybrid_tuning.py")).read()
DATA_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
sys.argv = ["x", DATA_DIR, OUT_DIR]
exec(src.split("# ---------- nested evaluation ----------")[0])   # data, variants, helpers
os.makedirs(OUT_DIR, exist_ok=True)


def make(v):
    cfg = VARIANTS[v]
    params = dict(cfg["params"])
    if cfg["mono"]:
        params["monotonic_cst"] = mono(cfg["feats"])
    return HistGradientBoostingRegressor(**params), cfg["feats"]


# ---------- 1. permutation importance on held-out wells ----------
imp_rows = []
for v in ("M1", "M4"):
    for j in range(N):
        est, feats = make(v)
        tr = train_frame(leakfree_train_ids(j, range(N)))
        est.fit(tr[feats], tr["ROP"])
        te = wells[j]
        r = permutation_importance(est, te[feats], te["ROP"], scoring="neg_mean_absolute_error",
                                   n_repeats=3, random_state=SEED, max_samples=min(len(te), 15000))
        for f, m in zip(feats, r.importances_mean):
            imp_rows.append({"Model": v, "Well": j, "Feature": f, "MAE_increase": m, "n": len(te)})
        print(f"importance {v} well {j} done", flush=True)
imp = pd.DataFrame(imp_rows)
imp.to_csv(os.path.join(OUT_DIR, "permutation_importance_per_well.csv"), index=False)
# sample-weighted mean over wells
agg = (imp.assign(w=imp["MAE_increase"] * imp["n"]).groupby(["Model", "Feature"])
       .apply(lambda g: g["w"].sum() / g["n"].sum()).unstack(0))
agg.to_csv(os.path.join(OUT_DIR, "permutation_importance_mean.csv"))
print(agg.round(3).sort_values("M4", ascending=False))

fig, ax = plt.subplots(figsize=(7, 4.5))
order = agg["M4"].dropna().sort_values().index
ax.barh(order, agg.loc[order, "M4"], color="#2a6f97")
ax.set_xlabel("Increase in MAE when feature is permuted (m/h)")
ax.set_title("Permutation importance on held-out wells\nphysics-guided HGB (monotonic, no MD/TVD)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_permutation_importance.png"), dpi=160)
plt.close(fig)

# ---------- 2. partial dependence, M1 vs M4, fitted on all wells ----------
full = train_frame(range(N))
models = {}
for v in ("M1", "M4"):
    est, feats = make(v)
    models[v] = (est.fit(full[feats], full["ROP"]), feats)

pd_feats = ["WOB", "RPM", "Torque", "Flow", "SPP", "MW"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
sample = full.sample(20000, random_state=SEED)
for ax, f in zip(axes.ravel(), pd_feats):
    for v, style in (("M1", dict(color="#c44e52", ls="--", label="HGB plain (M1)")),
                     ("M4", dict(color="#2a6f97", ls="-", label="Physics-guided HGB (M4)"))):
        est, feats = models[v]
        r = partial_dependence(est, sample[feats], [feats.index(f)], grid_resolution=40,
                               percentiles=(0.02, 0.98))
        ax.plot(r["grid_values"][0], r["average"][0], **style)
    ax.set_xlabel(f)
    ax.set_ylabel("Partial dependence of ROP (m/h)")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Partial dependence: plain vs physics-guided model (all wells)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_partial_dependence.png"), dpi=160)
plt.close(fig)
print("done")
