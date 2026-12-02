"""
01_eda.py - Exploratory data analysis of the USROP dataset (Volve, 7 wells).

Data: Tunkiel, Sui & Wiktorski (2020), https://github.com/AndrzejTunkiel/USROP
Usage: python 01_eda.py <path_to_usrop_csv_folder> <output_folder>
"""
import sys
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "usrop_data"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "eda_out"
os.makedirs(OUT_DIR, exist_ok=True)

RENAME = {
    "Measured Depth m": "MD",
    "Weight on Bit kkgf": "WOB",
    "Average Standpipe Pressure kPa": "SPP",
    "Average Surface Torque kN.m": "Torque",
    "Rate of Penetration m/h": "ROP",
    "Average Rotary Speed rpm": "RPM",
    "Mud Flow In L/min": "Flow",
    "Mud Density In g/cm3": "MW",
    "Diameter mm": "BitDia",
    "Average Hookload kkgf": "Hookload",
    "Hole Depth (TVD) m": "TVD",
    "USROP Gamma gAPI": "Gamma",
}
FEATURES = ["MD", "TVD", "WOB", "RPM", "Torque", "SPP", "Flow", "MW", "BitDia", "Hookload", "Gamma"]


def load_all(data_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, "USROP_A *.csv"))):
        well_id = int(os.path.basename(f).split()[1])
        d = pd.read_csv(f).drop(columns=["Unnamed: 0"]).rename(columns=RENAME)
        d["Well"] = well_id
        d["WellName"] = os.path.basename(f).split()[2].replace(".csv", "")
        frames.append(d.sort_values("MD").reset_index(drop=True))
    return pd.concat(frames, ignore_index=True)


df = load_all(DATA_DIR)
df.to_csv(os.path.join(OUT_DIR, "usrop_all_wells.csv"), index=False)

# ---------- 1. Per-well summary ----------
rows = []
for w, g in df.groupby("Well"):
    rows.append({
        "Well": w,
        "Name": g["WellName"].iloc[0],
        "Samples": len(g),
        "MD_start_m": round(g["MD"].min(), 0),
        "MD_end_m": round(g["MD"].max(), 0),
        "Length_m": round(g["MD"].max() - g["MD"].min(), 0),
        "Max_MD_minus_TVD_m": round((g["MD"] - g["TVD"]).max(), 0),
        "Bit_sizes_mm": ", ".join(f"{v:.1f}" for v in sorted(g["BitDia"].unique())),
        "ROP_mean": round(g["ROP"].mean(), 1),
        "ROP_median": round(g["ROP"].median(), 1),
        "ROP_min": round(g["ROP"].min(), 2),
        "ROP_max": round(g["ROP"].max(), 1),
        "WOB_mean": round(g["WOB"].mean(), 1),
        "RPM_mean": round(g["RPM"].mean(), 0),
        "MW_range": f"{g['MW'].min():.2f}-{g['MW'].max():.2f}",
        "Duplicate_rows": int(g.duplicated(subset=FEATURES + ["ROP"]).sum()),
        "ROP_below_1": int((g["ROP"] < 1).sum()),
        "WOB_below_0.5": int((g["WOB"] < 0.5).sum()),
    })
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT_DIR, "per_well_summary.csv"), index=False)
print(summary.to_string(index=False))

# ---------- 2. Overall descriptive statistics ----------
desc = df[FEATURES + ["ROP"]].describe().T
desc.to_csv(os.path.join(OUT_DIR, "descriptive_stats.csv"))
print("\n", desc.round(2).to_string())

# ---------- 3. Correlations with ROP (Pearson & Spearman) ----------
corr = pd.DataFrame({
    "Pearson_all": df[FEATURES].corrwith(df["ROP"]),
    "Spearman_all": df[FEATURES].corrwith(df["ROP"], method="spearman"),
})
for w, g in df.groupby("Well"):
    corr[f"Spearman_well{w}"] = g[FEATURES].corrwith(g["ROP"], method="spearman")
corr.round(3).to_csv(os.path.join(OUT_DIR, "correlation_with_ROP.csv"))
print("\n", corr.round(2).to_string())

# ---------- 4. Figures ----------
# 4a. ROP vs depth per well
fig, axes = plt.subplots(1, 7, figsize=(18, 7), sharey=False)
for ax, (w, g) in zip(axes, df.groupby("Well")):
    ax.plot(g["ROP"], g["MD"], lw=0.3, color="#2a6f97")
    ax.invert_yaxis()
    ax.set_title(f"Well {w}\n{g['WellName'].iloc[0]}", fontsize=9)
    ax.set_xlabel("ROP (m/h)")
axes[0].set_ylabel("Measured depth (m)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_rop_vs_depth.png"), dpi=150)
plt.close(fig)

# 4b. ROP distribution per well (box plot)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.boxplot([g["ROP"].values for _, g in df.groupby("Well")], showfliers=False)
ax.set_xticks(range(1, 8), [f"Well {w}" for w in range(7)])
ax.set_ylabel("ROP (m/h)")
ax.set_title("ROP distribution per well (outliers hidden)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_rop_boxplot.png"), dpi=150)
plt.close(fig)

# 4c. Correlation heatmap (Spearman, all wells)
cm = df[FEATURES + ["ROP"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm)), cm.columns, rotation=45, ha="right")
ax.set_yticks(range(len(cm)), cm.columns)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Spearman correlation matrix (all wells)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig3_correlation_heatmap.png"), dpi=150)
plt.close(fig)

# 4d. Histograms of all variables
cols = FEATURES + ["ROP"]
fig, axes = plt.subplots(3, 4, figsize=(14, 9))
for ax, c in zip(axes.ravel(), cols):
    ax.hist(df[c], bins=60, color="#2a6f97")
    ax.set_title(c)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig4_histograms.png"), dpi=130)
plt.close(fig)

# 4e. ROP vs WOB and RPM (physics sanity check), coloured by bit size
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sample = df.sample(20000, random_state=0)
for ax, x in zip(axes, ["WOB", "RPM"]):
    sc = ax.scatter(sample[x], sample["ROP"], c=sample["BitDia"], s=2, cmap="viridis", alpha=0.5)
    ax.set_xlabel(x)
    ax.set_ylabel("ROP (m/h)")
fig.colorbar(sc, ax=axes, label="Bit diameter (mm)")
fig.savefig(os.path.join(OUT_DIR, "fig5_rop_vs_wob_rpm.png"), dpi=130)
plt.close(fig)

print("\nOutputs written to", OUT_DIR)
