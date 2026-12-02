"""
07_stats_figures.py - Uncertainty of the MAE differences and paper figures.

* Moving-block bootstrap (blocks of 200 consecutive samples, resampled within each well,
  2000 replicates) for the 95% CI of the MAE difference between the final model and the others.
  Blocks keep the depth autocorrelation of the logs.
* Predicted vs actual ROP along depth for each held-out well.

Usage: python 07_stats_figures.py <usrop_csv_folder> <tune_out_folder> <out_folder>
"""
import sys
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR, PRED_DIR, OUT_DIR = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(42)

y = np.load(os.path.join(PRED_DIR, "y_true.npy"))
wid = np.load(os.path.join(PRED_DIR, "well_id.npy"))
P = {k: np.load(os.path.join(PRED_DIR, f"pred_{k}.npy"))
     for k in ["ml_nested", "ref_gbr", "by", "rf", "M1", "H1", "hyb_nested"]}
LABEL = {"ml_nested": "Physics-guided HGB (final)", "ref_gbr": "USROP reference GBR",
         "by": "Bourgoyne & Young (simplified)", "rf": "Random Forest", "M1": "HGB plain",
         "H1": "Hybrid B&Y + HGB (residual)", "hyb_nested": "Hybrid (nested-selected)"}

# ---------- block bootstrap ----------
BLOCK, B = 200, 2000
blocks = []
for w in range(7):
    idx = np.where(wid == w)[0]
    blocks.append([idx[i:i + BLOCK] for i in range(0, len(idx), BLOCK)])

E = {k: np.abs(y - p) for k, p in P.items()}
base = "ml_nested"
rows = []
boot = {k: np.empty(B) for k in P if k != base}
for b in range(B):
    sel = np.concatenate([np.concatenate([bl[i] for i in rng.integers(0, len(bl), len(bl))])
                          for bl in blocks])
    for k in boot:
        boot[k][b] = E[k][sel].mean() - E[base][sel].mean()
for k, d in boot.items():
    diff = E[k].mean() - E[base].mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append({"Compared model": LABEL[k], "MAE compared": round(E[k].mean(), 3),
                 "MAE final": round(E[base].mean(), 3), "Difference (m/h)": round(diff, 3),
                 "95% CI low": round(lo, 3), "95% CI high": round(hi, 3),
                 "Final better (CI > 0)": bool(lo > 0),
                 "Wells where final is better": int(sum(E[base][wid == w].mean() < E[k][wid == w].mean()
                                                        for w in range(7)))})
ci = pd.DataFrame(rows)
ci.to_csv(os.path.join(OUT_DIR, "bootstrap_mae_differences.csv"), index=False)
print(ci.to_string(index=False))

# ---------- depth plots ----------
md = []
for f in sorted(glob.glob(os.path.join(DATA_DIR, "USROP_A *.csv"))):
    md.append(pd.read_csv(f)["Measured Depth m"].values)
md = np.concatenate(md)

fig, axes = plt.subplots(1, 7, figsize=(20, 8))
for w, ax in enumerate(axes):
    m = wid == w
    o = np.argsort(md[m])
    d = md[m][o]

    def smooth(v):
        return pd.Series(v[m][o]).rolling(50, center=True, min_periods=1).mean().values
    ax.plot(smooth(y), d, color="black", lw=0.8, label="Actual")
    ax.plot(smooth(P["by"]), d, color="#55a868", lw=0.8, label="B&Y")
    ax.plot(smooth(P["ref_gbr"]), d, color="#c44e52", lw=0.8, label="USROP GBR")
    ax.plot(smooth(P["ml_nested"]), d, color="#2a6f97", lw=0.9, label="Final model")
    ax.invert_yaxis()
    ax.set_title(f"Well {w}", fontsize=10)
    ax.set_xlabel("ROP (m/h)")
axes[0].set_ylabel("Measured depth (m)")
axes[0].legend(fontsize=7, loc="lower right")
fig.suptitle("Held-out wells (leak-free All-for-One), 50-sample moving average")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig_depth_predictions.png"), dpi=150)
print("done")
