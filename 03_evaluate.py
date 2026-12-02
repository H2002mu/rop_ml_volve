"""
03_evaluate.py - Metrics for the All-for-One results.
MAE is pooled over all test samples of all seven wells (as recommended by
Tunkiel et al., 2020: store per-sample errors, average at the end). WMAPE = sum|e| / sum|y|.

Usage: python 03_evaluate.py <afo_out_folder>
"""
import sys
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
y = np.load(os.path.join(OUT, "y_true.npy"))
wid = np.load(os.path.join(OUT, "well_id.npy"))

NAMES = {
    "ref_gbr": "USROP reference GBR (reproduced)",
    "bingham": "Bingham (physics)",
    "by": "Bourgoyne & Young, simplified (physics)",
    "rf": "Random Forest",
    "hgb": "Hist. Gradient Boosting",
    "mlp": "ANN (MLP)",
    "hyb_res": "Hybrid B&Y + HGB (residual)",
    "hyb_cpl": "Hybrid B&Y + HGB (coupled)",
    "H1": "H1 hybrid residual (additive)",
    "H2": "H2 = H1 + monotonic WOB/RPM",
    "H3": "H3 log-ratio residual + monotonic",
    "H4": "H4 = H3 without MD/TVD",
    "H5": "H5 = H3 + strong regularisation",
    "H6": "H6 = H4 + strong regularisation",
    "M1": "M1 HGB plain",
    "M2": "M2 HGB + monotonic",
    "M3": "M3 = M2 without MD/TVD",
    "M4": "M4 = M3 + strong regularisation",
    "hyb_nested": "Hybrid, nested-selected (final)",
    "ml_nested": "HGB only, nested-selected (final)",
}
ORDER = list(NAMES)

rows, per_well = [], {}
for key in ORDER:
    f = os.path.join(OUT, f"pred_{key}.npy")
    if not os.path.exists(f):
        continue
    p = np.load(f)
    e = np.abs(y - p)
    rows.append({
        "Model": NAMES[key],
        "MAE (m/h)": e.mean(),
        "WMAPE (%)": 100 * e.sum() / np.abs(y).sum(),
        "RMSE (m/h)": np.sqrt(((y - p) ** 2).mean()),
        "R2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
    })
    per_well[NAMES[key]] = [e[wid == w].mean() for w in range(7)]

res = pd.DataFrame(rows).round(3)
pw = pd.DataFrame(per_well, index=[f"Well {w}" for w in range(7)]).T.round(2)
res.to_csv(os.path.join(OUT, "afo_metrics_overall.csv"), index=False)
pw.to_csv(os.path.join(OUT, "afo_mae_per_well.csv"))
print(res.to_string(index=False))
print("\nMAE per test well (m/h):\n", pw.to_string())

# heatmap of per-well MAE
fig, ax = plt.subplots(figsize=(10, 0.6 * len(pw) + 1.5))
im = ax.imshow(pw.values, cmap="YlOrRd")
ax.set_xticks(range(7), pw.columns)
ax.set_yticks(range(len(pw)), pw.index)
for i in range(pw.shape[0]):
    for j in range(7):
        ax.text(j, i, f"{pw.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="MAE (m/h)")
ax.set_title("All-for-One: MAE per held-out well")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_afo_mae_heatmap.png"), dpi=150)
