# protein-qsar-ml-pipeline

**Author:** Kamyar Entezari ([@kamyar-entezari](https://github.com/kamyar-entezari)) · **Version:** `v0.4.9`

**Author:** Kamyar Entezari ([@kamyar-entezari](https://github.com/kamyar-entezari)) · **Version:** `v0.4.9`

A modular, leakage-audited machine learning pipeline for predicting **EGFR protein binder activity** from amino acid sequences (`data/raw/egfr_binders.csv`).

> **TL;DR — Why the Headline Score Dropped from `0.9301` to `~0.65–0.66`:**
> This project deliberately prioritizes **unbiased generalization estimates** over inflated leaderboard numbers. Across systematic audits, removing three distinct sources of evaluation bias exposed how far naive CV scores drift from reality on small, imbalanced protein datasets (**376 cleaned sequences, 55 positives [14.6%]**):
>
> | Inflation Source Removed | Apparent AUROC | Unbiased / Next AUROC | Drop |
> | :--- | :---: | :---: | :---: |
> | Sequence homology leakage (Random → Cluster CV) | `0.9301` | `0.7622` | `-0.1679` |
> | Early-stopping leakage on `x_val` (CatBoost default, 5-fold cluster CV) | `0.7622` | `0.6519` | `-0.1103` |
> | Tuning selection bias (`8,800` configs in `v0.4.8` → Nested CV, `5,000`/fold) | `0.7943` | `0.6518` (CB) / `0.6644` (LGBM) | `-0.1425` / `-0.1299` |
>
> **Current honest estimate (5×3 Nested Cluster CV, 28 sequence-only features):** **LightGBM `0.6644 ± 0.1062` AUROC**, **CatBoost `0.6518 ± 0.1917` AUROC**, **XGBoost `0.5774 ± 0.1545` AUROC**. The dominant bottleneck is now **feature signal ceiling and cluster-level fold variance**, not tree hyperparameters.

---

## 1. Problem & Dataset

- **Task:** Binary classification (`binding`: `1` = binder, `0` = non-binder) on engineered EGFR protein sequences.
- **Cleaned dataset scale:** **376** unique sequences — **55 positives** (`14.6%`) and **321 negatives** (`85.4%`), roughly a **5.8:1** class imbalance (~11 positives per outer fold in 5-fold CV).
- **Random-chance baselines:** `AUROC = 0.500`, `AUPRC ≈ 0.146` (positive prevalence).
- **Raw data path:** `data/raw/egfr_binders.csv` *(local / gitignored; not redistributed — sourced from Adaptyv Bio EGFR Binder Design Competition 2)*
- **Cleaning (`src/clean.py`):**
  1. `basic_clean`: Drop missing `sequence`/`binding`, strip & uppercase sequences, map `'true'/'false'` → `1/0`, cast `binding` to `int` and `similarity_check` to `float`.
  2. `advanced_clean`: Keep canonical 20 amino acids (`^[ACDEFGHIKLMNPQRSTVWY]+$`), filter sequence-length outliers outside the 1st–99th percentiles, drop sequences with conflicting labels, and deduplicate on `(sequence, binding)` keeping first.

---

## 2. Features (`src/features.py`)

All **28** active features are computed independently per sequence (row-wise, zero cross-sample leakage):

| Group | Count | Features |
| :--- | :---: | :--- |
| Sequence counts & ratios | 3 | `seq_len`, `kr_count`, `kr_ratio` |
| Biophysical properties (`Bio.SeqUtils.ProtParam`) | 5 | `mw`, `charge_pH74`, `pI`, `gravy`, `aromaticity` |
| Amino acid composition | 20 | `aa_A` … `aa_Y` (fractions in `[0, 1]`) |

*Planned (currently commented out as `TODO`):* `pae_interaction`, `esm_pll`, `iptm`, `plddt`. These contain `NaN`s and will require strictly train-fold imputation (and scaling for non-tree models such as Logistic Regression, SVM, or PyTorch MLP).

---

## 3. Validation Architecture & Leakage Prevention

To measure generalization to **unseen sequence families** rather than memorization of point mutants or tuning noise, evaluation uses a cluster-aware Nested CV hierarchy across `CatBoostClassifier`, `LGBMClassifier`, and `XGBClassifier`:

```text
Full Cleaned Dataset (100% | 376 seqs, ~55 pos | 217 3-mer clusters)
│
├── Outer 5-Fold StratifiedGroupKFold (src/split.py)
│   ├── Outer Val   (20% | ~75 seqs, ~11 pos)  ──► Held out; scored EXACTLY ONCE per fold
│   └── Outer Train (80% | ~301 seqs, ~44 pos)
│       │
│       ├── Inner 3-Fold StratifiedGroupKFold (run_nested_cv)  ──► Hyperparameter selection
│       │   ├── Inner Val   (26.7% | ~100 seqs, ~15 pos)
│       │   └── Inner Train (53.3% | ~201 seqs, ~29 pos)
│       │       │
│       │       └── Inner 4-Fold StratifiedGroupKFold (src/train.py) ──► Early stopping only
│       │           ├── ES Val   (13.3% | ~50 seqs, ~7 pos)
│       │           └── ES Train (40.0% | ~150 seqs, ~22 pos)
│       │
│       └── Final Outer Refit (using inner-winning params, src/train.py)
│           ├── ES Val   (20% | ~75 seqs, ~11 pos)
│           └── ES Train (60% | ~226 seqs, ~33 pos)
```

### How Each Leakage Vector Was Closed

1. **Sequence Homology Leakage (`v0.4`, `src/split.py`)**
   - *Problem:* Random 80/20 splits distributed closely related variants and point mutants across both train and validation sets (`0.9301` AUROC).
   - *Fix:* Built binary 3-mer character vectors (`CountVectorizer(analyzer='char', ngram_range=(3, 3), binary=True, lowercase=False)`), computed pairwise cosine similarity, linked pairs with `sim >= 0.5` via `scipy.sparse.csgraph.connected_components(directed=False)` (**217 clusters**), and split with `StratifiedGroupKFold`.

2. **Early-Stopping Validation Leakage (`v0.4.9`, `src/train.py`)**
   - *Problem:* Passing `(x_val, y_val)` directly as `eval_set` with `early_stopping_rounds=50` selected the best boosting iteration using validation AUC, then reported final metrics on the same fold.
   - *Fix:* Added mandatory `groups_train` to `train_eval()`. Inside each call, an inner 4-fold `StratifiedGroupKFold` is built strictly inside `(x_train, y_train, groups_train)` with an explicit disjointness assertion (`assert set(groups_train[inner_train_idx]).isdisjoint(set(groups_train[inner_val_idx]))`). Single-class inner splits are skipped (`nunique() < 2`), and the outer `(x_val, y_val)` is never passed to `.fit()`.

3. **Class-Weight Leakage into Inner Splits (`v0.4.9`, `src/train.py`)**
   - *Problem:* Computing `scale_pos_weight` globally on `y_train` leaked the `inner_val` class ratio and overwrote the caller's parameter across folds.
   - *Fix:* Computed a local `fold_spw` inside the inner loop strictly from `y_inner_train` only when `scale_pos_weight is None`.

4. **Hyperparameter Selection Bias (`v0.4.9`, `run_pipeline.py` & `src/tune.py`)**
   - *Problem:* Tuning `8,800` hyperparameter combinations directly on the same 5 folds reported an optimistic `0.7943` AUROC with no held-out evaluation.
   - *Fix:* Added `run_nested_cv()` to `run_pipeline.py` and forwarded `groups` through `test_hyperparams()` / `_eval_single_config()` in `src/tune.py`. Each outer fold runs inner 3-fold cluster-disjoint tuning strictly inside `outer_train`, filters out any single-class inner splits, picks the top inner config, and evaluates it **once** on the untouched `outer_val`.

---

## 4. Experiment Log

| Version | Split / Eval Strategy | Model & Key Changes | Val / Outer AUROC | Status & Notes |
| :--- | :--- | :--- | :---: | :--- |
| **v0.1 – v0.2** | Random Split (80/20) | Baseline CatBoost + basic cleaning | `~0.9200` | Initial setup; *inflated* |
| **v0.3** | Random Split (80/20) | Advanced cleaning + 28 sequence/ProtParam features | `0.9301` | *Inflated* — sequence homology leakage |
| **v0.4** | 5-Fold `StratifiedGroupKFold` (217 clusters) | CatBoost (`depth=6, lr=0.1, l2_leaf_reg=3`) | `0.7622 ± 0.0903` | Removed homology leakage (`-0.1679`); *retrospective audit: still had ES leakage on `x_val`* |
| **v0.4.5** | 5-Fold `StratifiedGroupKFold` (same clusters) | CatBoost strong reg (`depth=4, lr=0.03, l2_leaf_reg=10`) | `0.7185 ± 0.1104` | Iterations controlled (`6–62`), underfit (`-0.0437` vs `v0.4`); *retrospective audit: ES leakage remained* |
| **v0.4.8** | 5-Fold `StratifiedGroupKFold` (same clusters) | Grid search across CB / LGBM / XGB (`8,800` configs) | `0.7943` | *Inflated* — ES leakage on `x_val` + severe selection bias across 5 folds |
| **v0.4.9 (Baseline)** | 5-Fold Cluster CV + **inner 4-fold ES** | Default CB / LGBM / XGB (leak-free ES) | **CB `0.6519 ± 0.1600`** | Honest baseline after closing ES leakage (`-0.1103` vs `v0.4`) |
| **v0.4.9 (Nested CV)** | **5×3 Nested Cluster CV** + inner 4-fold ES | `5,000` configs/fold (`1,200` CB / `2,600` LGBM / `1,200` XGB) | **LGBM `0.6644 ± 0.1062`** | Unbiased estimate of the tuned pipeline (`-0.1299` vs `v0.4.8`) |

---

## 5. Latest Results (Leak-Free Baseline vs. Nested CV)

### Model Summary

*All models used balanced class weighting (`auto_class_weights="Balanced"` for CatBoost, `class_weight="balanced"` for LightGBM, fold-local `scale_pos_weight` for XGBoost), `eval_metric="auc"`, `early_stopping_rounds=50`, and fixed threshold `0.5` for MCC.*

| Model | Baseline AUROC (No Tuning) | Nested CV `inner_best` AUROC | Nested CV **Outer AUROC** | Tuning Δ AUROC | Baseline AUPRC | Nested CV Outer AUPRC | Baseline MCC | Nested CV Outer MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost** | `0.6519 ± 0.1600` | `0.6837 ± 0.0834` | `0.6518 ± 0.1917` | `-0.0001` | `0.2801 ± 0.1262` | **`0.3101 ± 0.2455`** | `0.0940 ± 0.1742` | **`0.1649 ± 0.2997`** |
| **LightGBM** | `0.5722 ± 0.2063` | `0.6367 ± 0.0828` | **`0.6644 ± 0.1062`** | **`+0.0922`** | `0.2607 ± 0.1621` | `0.2567 ± 0.0896` | `0.1133 ± 0.2805` | `0.0824 ± 0.1984` |
| **XGBoost** | `0.6017 ± 0.1794` | `0.6258 ± 0.0921` | `0.5774 ± 0.1545` | `-0.0243` | **`0.2935 ± 0.1765`** | `0.2020 ± 0.0556` | **`0.1569 ± 0.1668`** | `0.0435 ± 0.1946` |

*Observed wall-clock speed per outer fold (`n_jobs=8` workers × `1` thread/model):* CatBoost `~2.5–4.5 min/fold` (`1,200` configs), LightGBM `~40 s/fold` (`2,600` configs), XGBoost `~30–38 s/fold` (`1,200` configs).

<details>
<summary><b>Full Nested CV Per-Fold Breakdown & Selected Hyperparameters (15 outer fits)</b></summary>

| Model | Outer Fold | `inner_best` AUROC | Outer AUROC | Outer AUPRC | Outer MCC | Selected Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| catboost | 0 | `0.7754` | `0.5123` | `0.1438` | `-0.1109` | `depth=4, iterations=1000, l2_leaf_reg=10, lr=0.01, rsm=1.0` |
| catboost | 1 | `0.6139` | `0.4983` | `0.1468` | `-0.0693` | `depth=8, iterations=1000, l2_leaf_reg=20, lr=0.052, rsm=0.8` |
| catboost | 2 | `0.7710` | `0.7376` | `0.4076` | `0.2986` | `depth=7, iterations=1000, l2_leaf_reg=10, lr=0.158, rsm=1.0` |
| catboost | 3 | `0.6513` | `0.5616` | `0.1521` | `0.0886` | `depth=8, iterations=1000, l2_leaf_reg=1, lr=0.073, rsm=1.0` |
| catboost | 4 | `0.6071` | `0.9492` | `0.7003` | `0.6174` | `depth=7, iterations=1000, l2_leaf_reg=1, lr=0.073, rsm=0.8` |
| lightgbm | 0 | `0.7516` | `0.5785` | `0.1944` | `0.0289` | `colsample=1.0, lr=0.2, max_depth=4, min_child=3, leaves=12, subsample=1.0, freq=1` |
| lightgbm | 1 | `0.5680` | `0.7795` | `0.4001` | `0.1609` | `colsample=1.0, lr=0.158, max_depth=3, min_child=5, leaves=7, subsample=0.8, freq=1` |
| lightgbm | 2 | `0.6930` | `0.5957` | `0.2408` | `-0.1025` | `colsample=0.8, lr=0.116, max_depth=3, min_child=5, leaves=7, subsample=0.8, freq=1` |
| lightgbm | 3 | `0.6086` | `0.5868` | `0.1727` | `-0.0629` | `colsample=0.8, lr=0.137, max_depth=8, min_child=3, leaves=63, subsample=0.8, freq=1` |
| lightgbm | 4 | `0.5622` | `0.7815` | `0.2756` | `0.3876` | `colsample=0.8, lr=0.137, max_depth=4, min_child=3, leaves=15, subsample=1.0, freq=1` |
| xgboost | 0 | `0.7521` | `0.5246` | `0.1574` | `-0.0931` | `colsample=1.0, lr=0.158, max_depth=5, reg_lambda=1, subsample=0.8` |
| xgboost | 1 | `0.5668` | `0.7170` | `0.2692` | `0.3700` | `colsample=1.0, lr=0.2, max_depth=6, reg_lambda=1, subsample=0.8` |
| xgboost | 2 | `0.6893` | `0.3595` | `0.1745` | `-0.0584` | `colsample=1.0, lr=0.137, max_depth=5, reg_lambda=1, subsample=0.8` |
| xgboost | 3 | `0.5297` | `0.5503` | `0.1538` | `-0.0776` | `colsample=0.8, lr=0.031, max_depth=7, reg_lambda=1, subsample=0.8` |
| xgboost | 4 | `0.5910` | `0.7354` | `0.2548` | `0.0769` | `colsample=1.0, lr=0.137, max_depth=8, reg_lambda=1, subsample=0.8` |

</details>

### Key Takeaways from the Numbers

1. **Hyperparameter tuning only helped LightGBM — because its default is unconstrained.**
   - LightGBM's default `max_depth=-1` overfits ~226 training samples severely. In 4 of 5 outer folds, Nested CV constrained it to shallow trees (`max_depth=3–4`, `num_leaves=7–15`), driving `+0.0922` AUROC and halving fold std (`0.2063 → 0.1062`).
   - CatBoost tuning produced essentially zero gain (`0.6519 → 0.6518`, wider std).
   - XGBoost tuning actively degraded generalization (`-0.0243` AUROC, `-0.0915` AUPRC) and repeatedly selected the weakest L2 penalty (`reg_lambda=1` on all 5 folds) — a textbook sign of fitting inner-fold noise.
2. **Cluster-level fold variance dwarfs model differences.**
   - On **Fold 4**, every model performs strongly (CatBoost `0.9492`, LightGBM `0.7815`, XGBoost `0.7354`).
   - On **Fold 0** and **Fold 3**, every model struggles near chance (AUROC `0.51–0.59`).
   - CatBoost's AUPRC on Folds 0, 1, and 3 (`0.1438`, `0.1468`, `0.1521`) sits right on the random baseline (`~0.146`), while its mean (`0.3101`) is carried primarily by Fold 4 (`0.7003`) and Fold 2 (`0.4076`).
3. **Triple splitting creates extreme variance during inner tuning.**
   - Because `5 × 3 × 4` splits shrink inner training to `~150` rows (`~22` positives) and ES validation to `~50` rows (**~7 positives**), single-fold `inner_best` vs `outer` AUROC can invert wildly (e.g., CatBoost Fold 0: `0.7754 → 0.5123`; Fold 4: `0.6071 → 0.9492`).
   - Bottom line: **more grid search on 28 sequence-composition features will likely produce noise, not signal.**

---

## 6. Engineering Post-Mortem: Bugs Caught & Fixed

| Area | Issue Encountered | Root Cause | Resolution |
| :--- | :--- | :--- | :--- |
| `src/train.py` | **Early-stopping leakage** | `eval_set=(x_val, y_val)` tuned tree count directly on the validation fold | Built inner 4-fold `StratifiedGroupKFold` strictly inside `x_train, y_train, groups_train` with disjointness assertion |
| `src/train.py` | **Silent LightGBM `eval_metric` bug** | `"eval_metric": "auc"` was placed in `LGBMClassifier.__init__()`, where sklearn API ignores it; LightGBM silently stopped on `binary_logloss` while CB/XGB stopped on `AUC` | Moved `eval_metric="auc"` into `.fit()` with `early_stopping(..., first_metric_only=True)` |
| `src/train.py` | **XGBoost ES lock-in & `scale_pos_weight` error** | Hardcoded `"early_stopping_rounds": 50` in `get_model` defaults broke future `eval_set`-free training; computing `spw` outside the loop ignored `inner_train` and overwrote caller args | Made `early_stopping_rounds` an explicit argument; computed local `fold_spw` inside the inner loop from `y_inner_train` |
| `src/train.py` | **CPU thread oversubscription** | `thread_count=2` / `n_jobs=2` inside `joblib.Parallel(n_jobs=8)` spawned 16 contending threads | Set `thread_count=1` (CatBoost) and `n_jobs=1` (LightGBM, XGBoost) |
| `src/train.py` | **Disk clutter & wasted compute** | CatBoost wrote `catboost_info/` logs into both repo root and `src/`; `feature_importances_` ran even when `verbose=False` | Added `"allow_writing_files": False`; gated `feature_importances_` behind `if verbose:` |
| `src/train.py` | **Minor syntax/logic bugs during refactor** | `groups_train` placed after defaulted args (`SyntaxError`); missing comma in LightGBM `.fit()`; bare `from split import ...`; overwriting `x_train` inside loop; `&` precedence bug (`TypeError`); missing `break` on first valid inner split | Reordered args, fixed imports/comma, renamed to `x_inner_train`, switched `&` → `and` and `== None` → `is None`, skipped single-class splits, broke after first valid fold with `trained` guard |
| `run_pipeline.py` | **`ParameterGrid` crash** | `"early_stopping_rounds": 50` (non-iterable `int`) placed in `param_grids["xgboost"]` | Removed from grid; passed via `train_eval(..., early_stopping_rounds=50)` |
| `run_pipeline.py` | **`groups` length mismatch** | Passed full `groups` array instead of `groups[train_idx]` in baseline loop | Sliced to `groups[train_idx]` |
| `run_pipeline.py` & `src/tune.py` | **Disconnected tuning API & selection bias** | `test_hyperparams` had no `groups` parameter and ran directly on outer 5 folds | Forwarded `groups` through `tune.py` and added `run_nested_cv()` |

---

## 7. Known Limitations & Technical Debt

- **Outlier filtering order (`src/clean.py`):** 1st–99th percentile sequence-length cutoffs are computed globally across the entire dataset *before* splitting and *before* deduplication, introducing minor distributional leakage and letting duplicate sequences skew quantiles.
- **Clustering approximation (`src/split.py`):** Binary 3-mer cosine similarity at `threshold=0.5` is not equivalent to pairwise alignment sequence identity, and single-linkage `connected_components` can transitively chain weakly similar sequences (`A–B–C`) into oversized clusters. `random_state=42` is also hardcoded.
- **No full-`x_train` refit & single inner ES fold (`src/train.py`):** `train_eval` stops and breaks on the first valid inner fold, so outer models currently train on only **75%** of `x_train` (`60%` of total data). Also, passing `early_stopping_rounds=None` still triggers the inner split path (`early_stopping(stopping_rounds=None)` would error in LightGBM), so callers must pass an integer.
- **Slightly distorted `overfit_gap` (`src/tune.py`):** `model.predict_proba(x_train)` evaluates across both `x_inner_train` and `x_inner_val` combined (does not affect `val_auroc` or config selection).
- **Uncalibrated MCC threshold (`0.5`):** Class-balanced weighting shifts predicted probabilities upward (e.g., inflating recall and false positives at `0.5`). Rely on threshold-independent metrics (`AUROC`, `AUPRC`) until threshold tuning is fit strictly inside inner folds.
- **Noisy LightGBM warning:** Recent LightGBM emits `LGBMDeprecationWarning` on `eval_set` (prefers `eval_X` / `eval_y`). Functionality and metrics are unaffected.
- **Asymmetric tuning grid & feature collinearity:** `lgbm_common` lacks L1/L2 regularization (`reg_lambda` / `reg_alpha`) present in CatBoost/XGBoost; high-capacity configs (`max_depth=7–8`, `num_leaves=63–127`, `min_child_samples=3`) remain oversized for ~150 inner samples. In `src/features.py`, `kr_ratio` is collinear with `aa_K + aa_R`, and `mw` correlates heavily with `seq_len`.
- **Repo hygiene:** `src/main.py` (outdated imports/signatures) and `src/test_kmer.py` (bare imports + `test_` prefix inside `src/` confuses `pytest`) need removal/relocation; empty scaffolding files (`configs/config.yaml`, `src/explain.py`, `notebooks/01_error_analysis.ipynb`, `tests/test_pipeline.py`) remain; `BASELINE BENCHMARK` prints after tuning finishes and still shows the legacy `v0.4` header. (`catboost_info/` and `__pycache__/` were untracked from Git in commit `2a7778f`.)

---

## 8. Repository Structure

*Note: Gitignored local files are marked below and are not stored in the repository.*

```text
protein-qsar-ml-pipeline/
├── run_pipeline.py            # Entry point: baseline 5-fold CV + run_nested_cv()
├── requirements.txt           # Python dependencies
├── data/
│   └── raw/egfr_binders.csv   # Local / gitignored (not redistributed)
├── outputs/
│   ├── nested_cv_results.csv  # Per-fold Nested CV metrics & winning params
│   └── hparam_experiments.csv # Local / gitignored legacy v0.4.8 sweep archive
├── src/
│   ├── clean.py               # Sequence validation, outlier filter, dedup
│   ├── features.py            # 28 ProtParam + AAC features (PLM/struct TODOs)
│   ├── split.py               # 3-mer cosine clustering + StratifiedGroupKFold
│   ├── train.py               # Leak-free inner ES, uniform AUC, model factory
│   ├── tune.py                # Parallel hyperparameter evaluation (groups-aware)
│   ├── explain.py             # Placeholder (SHAP planned)
│   ├── main.py                # Legacy entry point (deprecated)
│   └── test_kmer.py           # Legacy similarity script (move out of src/)
├── configs/config.yaml        # Placeholder
├── notebooks/
│   └── 01_error_analysis.ipynb # Placeholder (next: Fold 4 vs Fold 0/3)
└── tests/
    └── test_pipeline.py       # Placeholder (pytest suite planned)
```

---

## 9. Quickstart

1. Download the dataset locally and place it at `data/raw/egfr_binders.csv` (not redistributed in Git; see `data/README.md` if present).
2. Install dependencies and run from the repository root (so `src.*` imports and relative paths resolve cleanly):

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Outputs:
- Console tables for `NESTED CV PER FOLD`, `NESTED CV SUMMARY`, and `BASELINE BENCHMARK`.
- Saved CSV: `outputs/nested_cv_results.csv`.

---

## 10. Roadmap (Prioritized by Expected Signal Gain)

1. **Fold error analysis (`notebooks/01_error_analysis.ipynb`):** Inspect cluster sizes, positive rates, sequence lengths, and train-to-val similarity distributions in **Fold 4** (`0.9492` CB) vs **Fold 0/3** (`0.51–0.56` CB).
2. **Add high-signal structural & PLM features (`src/features.py`):** Enable `pae_interaction`, `esm_pll`, `iptm`, and `plddt` with strictly train-only imputation and scaling, and benchmark against a heavily regularized linear baseline (`LogisticRegression` / `Ridge`).
3. **Stabilize CV & stop triple-splitting data:** Switch from 1-seed `5×3×4` sweeps to **`RepeatedStratifiedGroupKFold`** over a compact, heavily regularized grid, plus **best-iteration refit** on 100% of `x_train` (no inner split discarded at test time).
<<<<<<< HEAD
4. **Repository cleanup & hygiene:** Move percentile filtering after dedup (or inside train folds), migrate LightGBM `eval_set` → `eval_X`/`eval_y`, archive/delete `src/main.py`, move `src/test_kmer.py` out of `src/`, move baseline printing above tuning, replace `v0.4` header, serialize `best_params` as JSON, and add regression/leakage tests in `tests/test_pipeline.py`.

---

## 11. License & Contact

Released under the **MIT License**.  
Built by **Kamyar Entezari** — open to Bio-AI collaborations and select ML projects.  
[GitHub](https://github.com/kamyar-entezari) · [ORCID](https://orcid.org/0009-0008-0516-0376) · [LinkedIn](https://www.linkedin.com/in/kamyar-entezari) · [X](https://x.com/Kamyar_Entezari) · [Email](mailto:k.entezari22@gmail.com)
