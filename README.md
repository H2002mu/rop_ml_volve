# Physics-guided ML for ROP prediction: a leak-free blind-well benchmark on the Volve (USROP) dataset

Code accompanying the paper *"Physics-guided machine learning for rate of penetration prediction:
a leak-free blind-well benchmark on the Volve (USROP) dataset"*.

It audits the public USROP dataset (Tunkiel et al., 2020), corrects two data problems, and compares
physics models, data-driven models, hybrid physics-ML models and physics-guided gradient boosting
under a leak-free All-for-One (leave-one-well-out) protocol with nested, well-wise model selection.

## Main findings

- Wells F-7 and F-9 share ~97% identical samples (301-634 m MD): a train/test leak in the
  original All-for-One scenario.
- Mud density of well F-15 is logged in ppg, not g/cm3 (converted by dividing by 8.345).
- Leak-free, nested results (pooled MAE over all wells): physics-guided HGB 11.07 m/h vs
  reproduced USROP reference 11.19 m/h (difference not significant), plain HGB 12.91 m/h,
  random forest 11.64 m/h, simplified Bourgoyne & Young 11.90 m/h.
- Monotonic constraints on WOB and RPM remove non-physical learned responses at no loss of accuracy.

## Data

The data are **not** included in this repository. Download the USROP dataset from its original source:

```bash
git clone https://github.com/AndrzejTunkiel/USROP.git data/USROP
```

USROP is released under CC BY-NC-SA 4.0 and is derived from the Equinor Volve dataset
(Equinor Open Data Licence). Please cite Tunkiel, Sui & Wiktorski (2020) when using it.

## Requirements

Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## How to run

From the repository root (runtime on a 2-core machine: about 1 hour in total; `04` is the longest, ~30 min):

```bash
python 01_eda.py data/USROP outputs/eda                         # data audit and EDA figures
python 02_models_afo.py data/USROP outputs/afo_original bingham by rf hgb mlp hyb_res hyb_cpl ref_gbr
LEAKFREE=1 python 02_models_afo.py data/USROP outputs/afo_leakfree bingham by rf hgb mlp hyb_res hyb_cpl ref_gbr
python 03_evaluate.py outputs/afo_original                      # metrics, original protocol
python 03_evaluate.py outputs/afo_leakfree                      # metrics, leak-free protocol
python 04_hybrid_tuning.py data/USROP outputs/tuning            # nested selection of H1-H6 and M1-M4
cp outputs/afo_leakfree/pred_ref_gbr.npy outputs/afo_leakfree/pred_by.npy outputs/afo_leakfree/pred_rf.npy outputs/tuning/
python 03_evaluate.py outputs/tuning                            # final comparison table
python 05_by_per_section_check.py data/USROP                    # B&Y per hole section (sensitivity)
python 06_interpret.py data/USROP outputs/interpretation        # permutation importance, partial dependence
python 07_stats_figures.py data/USROP outputs/tuning outputs/final   # block bootstrap, depth plots
```

On Windows, set the environment variable instead of the `LEAKFREE=1` prefix: `set LEAKFREE=1` (cmd) or
`$env:LEAKFREE=1` (PowerShell), then run the command.

## Scripts

| Script | Purpose |
| --- | --- |
| `01_eda.py` | Per-well summary, correlations, histograms, ROP-vs-depth plots |
| `02_models_afo.py` | Physics, ML and hybrid models under All-for-One (original or leak-free) |
| `03_evaluate.py` | Pooled MAE, WMAPE, RMSE, R2 and per-well MAE |
| `04_hybrid_tuning.py` | Nested leak-free selection of hybrid (H1-H6) and physics-guided ML (M1-M4) variants |
| `05_by_per_section_check.py` | Bourgoyne & Young calibrated per bit size |
| `06_interpret.py` | Permutation importance on held-out wells; partial dependence (M1 vs M4) |
| `07_stats_figures.py` | Moving-block bootstrap CIs of MAE differences; predictions along depth |

The CSV and JSON files (`leakfree_*`, `original_protocol_*`, `bootstrap_mae_differences.csv`, `permutation_importance_mean.csv`, `nested_selection.json`) hold the result tables reported in the paper.
## XGBoost and SHAP notebooks

| Notebook | Where to run |
| --- | --- |
| `rop_xgboost_shap_colab.ipynb` | Google Colab (Runtime > Run all); installs packages and downloads the data itself |
| `rop_xgboost_shap_local.ipynb` | Anaconda / Jupyter; needs the USROP CSV files in `data/USROP` |

Both repeat the leak-free All-for-One comparison with XGBoost (unconstrained vs physics-guided)
and compute SHAP values on held-out wells only.

## Reference

Tunkiel, A. T., Sui, D., & Wiktorski, T. (2020). Reference dataset for rate of penetration benchmarking.
*Journal of Petroleum Science and Engineering, 196*, 108069. https://doi.org/10.1016/j.petrol.2020.108069

## Citation

If you use this code, please cite the paper (citation to be added after publication).
