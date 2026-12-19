# protein-qsar-ml-pipeline

**Author:** Kamyar Entezari ([@kamyar-entezari](https://github.com/kamyar-entezari)) · **Version:** `v0.5`

A modular, leakage-audited machine learning pipeline for predicting **EGFR protein binder activity** from amino acid sequences and structural/PLM descriptors (`data/raw/egfr_binders.csv`).

> **TL;DR — Summary of Results (`v0.1` → `v0.5`):**
> This project prioritizes **unbiased generalization estimates** over inflated CV scores on a small, imbalanced protein dataset (**376 cleaned sequences, 55 positives [14.6%]**).
>
> **Phase 1 — Leakage Audit (`v0.1` → `v0.4.9`):** Removing three sources of evaluation bias showed how much naive CV scores overestimate generalization:
>
> | Inflation Source Removed | Apparent AUROC | Unbiased / Next AUROC | Drop |
> | :--- | :---: | :---: | :---: |
> | Sequence homology leakage (Random → Cluster CV) | `0.9301` | `0.7622` | `-0.1679` |
> | Early-stopping leakage on `x_val` (CatBoost default, 5-fold cluster CV) | `0.7622` | `0.6519` | `-0.1103` |
> | Tuning selection bias (`8,800` configs in `v0.4.8` → Nested CV, `5,000`/fold) | `0.7943` | `0.6518` (CB) / `0.6644` (LGBM) | `-0.1425` / `-0.1299` |
>
> **v0.4.9 honest GBDT benchmark (5×3 Nested Cluster CV, 28 sequence-only features):** **LightGBM `0.6644 ± 0.1062` AUROC**, **CatBoost `0.6518 ± 0.1917` AUROC**, **XGBoost `0.5774 ± 0.1545` AUROC**.
>
> **Phase 2 — Error Analysis, Feature Normalization & `v0.5` Update:** Instead of running more hyperparameter tuning (Optuna) on noisy 28-feature tree splits, error analysis (`notebooks/01_error_analysis.ipynb`) led to three changes now integrated into `src/` and `run_pipeline.py`:
> 1. **Length-normalized PLM feature (`esm_pll_per_res = esm_pll / seq_len`):** Raw `esm_pll` is summed over residues (`Spearman = -0.851` vs. `seq_len`), masking its signal (`0.553` AUROC). Length normalization drops length correlation to `+0.121` and raises standalone AUROC by **`+0.174`** to **`0.727`** (the strongest single feature in the dataset, nearly orthogonal to AlphaFold interface metrics).
> 2. **Model choice for small-N tabular protein data:** Under a fair `100% x_train` **5×5 Repeated Cluster CV (25 folds)**, heavily regularized **`LogisticRegression(C=0.05)`** outperforms all shallow GBDTs by **`~+0.10` AUROC**.
> 3. **Different feature sets perform best depending on the evaluation regime:**
>    - **Best in-distribution (5×5 Repeated Cluster CV):** `all_pllpr_no_mw_31` + `LogReg(C=0.05)` → **`0.7736 ± 0.0760` AUROC** | **`0.4192 ± 0.0887` AUPRC** (~2.9× random baseline) | **`0.2872` MCC**.
>    - **Best out-of-distribution (Unseen Teams / Unseen Length Regimes):** `struct_pllpr_4` (only **4 features**: `esm_pll_per_res`, `plddt`, `iptm`, `pae_interaction`) + `LogReg(C=0.05)` → **`0.7504 ± 0.0922` AUROC** (`0.3975` AUPRC) on unseen submitters and **`0.731` mean AUROC** across unseen scaffold length regimes (no OOD drop vs. `-0.0555` drop for the 31-feature model).

---
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/leakage_audit_progression_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/leakage_audit_progression_light.png">
    <img alt="Leakage audit waterfall and v0.5 recovery" src="assets/leakage_audit_progression_light.png" width="96%">
  </picture>
</p>

## 1. Problem & Dataset

- **Task:** Binary classification (`binding`: `1` = binder, `0` = non-binder) on engineered EGFR protein sequences.
- **Cleaned dataset scale:** **376** unique sequences — **55 positives** (`14.6%`) and **321 negatives** (`85.4%`), roughly a **5.8:1** class imbalance (~11 positives per outer fold in 5-fold CV).
- **Random-chance baselines:** `AUROC = 0.500`, `AUPRC ≈ 0.146` (positive prevalence).
- **Raw data path:** `data/raw/egfr_binders.csv` *(local / gitignored; not redistributed — sourced from [Adaptyv EGFR Binder Design Competition 2](https://proteinbase.com/competitions/adaptyv-egfr-binder2) on Proteinbase)*
- **Raw columns & leakage boundary:**
  - `['username', 'name', 'kd', 'binding_strength', 'binding', 'expression', 'sequence', 'dna', 'pae_interaction', 'esm_pll', 'iptm', 'plddt', 'similarity_check', 'design_models']`
  - **Excluded target/wet-lab leakage columns:** `kd` and `binding_strength` are direct binding readouts; `expression` is a post-synthesis experimental measurement and is excluded from pre-synthesis sequence/structure modeling.
  - **Diagnostic-only metadata columns:** `username` (110 unique submitters) and `design_models` (20 unique design pipelines) are never fed as model features; they are used only for confounding audits and out-of-distribution (OOD) validation splits.
- **Cleaning (`src/clean.py`):**
  1. `basic_clean`: Drop missing `sequence`/`binding`, strip & uppercase sequences, map `'true'/'false'` → `1/0`, cast `binding` to `int` and `similarity_check` to `float`.
  2. `advanced_clean`: Keep canonical 20 amino acids (`^[ACDEFGHIKLMNPQRSTVWY]+$`), filter sequence-length outliers outside the 1st–99th percentiles, drop sequences with conflicting labels, and deduplicate on `(sequence, binding)` keeping first.

---

## 2. Features (`src/features.py`)

### Sequence-Only Feature Set (`seq_only_28`, 28 features)

All **28** sequence features are computed independently per sequence (row-wise, zero cross-sample leakage):

| Group | Count | Features |
| :--- | :---: | :--- |
| Sequence counts & ratios | 3 | `seq_len`, `kr_count`, `kr_ratio` |
| Biophysical properties (`Bio.SeqUtils.ProtParam`) | 5 | `mw`, `charge_pH74`, `pI`, `gravy`, `aromaticity` |
| Amino acid composition | 20 | `aa_A` … `aa_Y` (fractions in `[0, 1]`) |

### Structural & PLM Feature Sets (Active in `v0.5`)

In `v0.5`, the structural and PLM columns (`pae_interaction`, `esm_pll`, `iptm`, `plddt`) are integrated directly into `src/features.py` (only `2 / 376 = 0.532%` missing values; handled via native NaN splits in GBDTs or train-fold-only `SimpleImputer(strategy="median")` + `StandardScaler()` inside `sklearn.pipeline.Pipeline` for linear models):

- **Length-normalized PLM score (`esm_pll_per_res = esm_pll / seq_len`):** Replaces raw `esm_pll`, removing `-0.851` length confounding and raising standalone AUROC from `0.553` → `0.727`.
- **In-distribution 31-feature set (`all_pllpr_no_mw_31`):** Combines sequence features with the 4 normalized structural/PLM descriptors while dropping redundant `mw` (`Spearman(seq_len, mw) = 0.993`, `Pearson = 0.996`).
- **4-feature OOD set (`struct_pllpr_4`):** Uses only `pae_interaction`, `iptm`, `plddt`, and `esm_pll_per_res` to avoid overfitting to submitter-specific amino acid composition and length signatures.

---

## 3. Validation Architecture & Leakage Prevention

To measure generalization to **unseen sequence families** rather than memorization of point mutants or tuning noise, `v0.4.9` introduced a cluster-aware Nested CV hierarchy across `CatBoostClassifier`, `LGBMClassifier`, and `XGBClassifier`:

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
   - *Fix:* Added `groups_train` to `train_eval()` (required whenever early stopping is enabled). Inside each call, an inner 4-fold `StratifiedGroupKFold` is built strictly inside `(x_train, y_train, groups_train)` with an explicit disjointness assertion (`assert set(groups_train[inner_train_idx]).isdisjoint(set(groups_train[inner_val_idx]))`). Single-class inner splits are skipped (`nunique() < 2`), and the outer `(x_val, y_val)` is never passed to `.fit()`.

3. **Class-Weight Leakage into Inner Splits (`v0.4.9`, `src/train.py`)**
   - *Problem:* Computing `scale_pos_weight` globally on `y_train` leaked the `inner_val` class ratio and overwrote the caller's parameter across folds.
   - *Fix:* Computed a local `fold_spw` inside the inner loop strictly from `y_inner_train` only when `scale_pos_weight is None`.

4. **Hyperparameter Selection Bias (`v0.4.9`, `run_pipeline.py` & `src/tune.py`)**
   - *Problem:* Tuning `8,800` hyperparameter combinations directly on the same 5 folds reported an optimistic `0.7943` AUROC with no held-out evaluation.
   - *Fix:* Added `run_nested_cv()` to `run_pipeline.py` and forwarded `groups` through `test_hyperparams()` / `_eval_single_config()` in `src/tune.py`. Each outer fold runs inner 3-fold cluster-disjoint tuning strictly inside `outer_train`, filters out any single-class inner splits, picks the top inner config, and evaluates it **once** on the untouched `outer_val`.

5. **Multi-Axis Validation & OOD Checks (`v0.5`, `run_pipeline.py` & `notebooks/01_error_analysis.ipynb`)**
   To reduce single-split variance and test generalization beyond 3-mer clusters, `v0.5` evaluates feature sets and model families under:
   - **5×5 Repeated Cluster CV (25 folds):** 5 seeds (`[42, 7, 123, 2024, 999]`) × 5 cluster-disjoint folds, with **100% `x_train`** parity across `LogisticRegression` and shallow GBDTs (no 25% ES split handicap).
   - **Username-Grouped 5-Fold CV:** Zero overlap of `username` between train and validation (generalization to unseen research teams/design pipelines).
   - **Leave-One-Length-Regime-Out:** Holding out entire scaffold length regimes (`short_<=80`, `med_81-160`, `long_>160`) to test cross-scaffold generalization.

---

## 4. Experiment Log

| Version | Split / Eval Strategy | Model & Key Changes | Val / Outer AUROC | Status & Notes |
| :--- | :--- | :--- | :---: | :--- |
| **v0.1 – v0.2** | Random Split (80/20) | Baseline CatBoost + basic cleaning | `~0.9200` | Initial setup; *inflated* |
| **v0.3** | Random Split (80/20) | Advanced cleaning + 28 sequence/ProtParam features | `0.9301` | *Inflated* — sequence homology leakage |
| **v0.4** | 5-Fold `StratifiedGroupKFold` (217 clusters) | CatBoost (`depth=6, lr=0.1, l2_leaf_reg=3`) | `0.7622 ± 0.0903` | Removed homology leakage (`-0.1679`); *retrospective audit: still had ES leakage on `x_val`* |
| **v0.4.5** | 5-Fold `StratifiedGroupKFold` (same clusters) | CatBoost strong reg (`depth=4, lr=0.03, l2_leaf_reg=10`) | `0.7185 ± 0.1104` | Iterations controlled (`6–62`), underfit (`-0.0437` vs `v0.4`); *retrospective audit: ES leakage remained* |
| **v0.4.8** | 5-Fold `StratifiedGroupKFold` (same clusters) | Grid search across CB / LGBM / XGB (`8,800` configs) | `0.7943` | *Inflated* — ES leakage on `x_val` + selection bias across 5 folds |
| **v0.4.9 (Baseline)** | 5-Fold Cluster CV + **inner 4-fold ES** | Default CB / LGBM / XGB (leak-free ES, 28 seq feats) | **CB `0.6519 ± 0.1600`** | Honest baseline after closing ES leakage (`-0.1103` vs `v0.4`) |
| **v0.4.9 (Nested CV)** | **5×3 Nested Cluster CV** + inner 4-fold ES | `5,000` configs/fold (`1,200` CB / `2,600` LGBM / `1,200` XGB) | **LGBM `0.6644 ± 0.1062`** | Unbiased estimate of the tuned GBDT pipeline (`-0.1299` vs `v0.4.8`) |
| **v0.5 (5×5 Cluster CV)** | **5×5 Repeated Cluster CV** (`100% x_train`, 25 folds) | `LogReg(C=0.05)` vs shallow GBDTs on `seq_only_28` | **LR `0.7320 ± 0.0659`** | Linear model beats shallow CatBoost (`0.6650`), LGBM (`0.6302`), XGB (`0.6283`) on exact same `100% x_train` |
| **v0.5 (5×5 Cluster CV)** | **5×5 Repeated Cluster CV** (`100% x_train`, 25 folds) | `LogReg(C=0.05)` on **`all_pllpr_no_mw_31`** (`esm_pll_per_res`, no `mw`) | **LR `0.7736 ± 0.0760`** | **Best in-distribution:** `AUPRC 0.4192 ± 0.0887`, `MCC 0.2872`, `seed_std 0.0136` (`+0.1092` vs v0.4.9 best GBDT) |
| **v0.5 (5×5 Cluster CV)** | **5×5 Repeated Cluster CV** (`100% x_train`, 25 folds) | `LogReg(C=0.05)` on **`struct_pllpr_4`** (4 feats only) | **LR `0.7410 ± 0.1141`** | 4-feature baseline (`seed_std 0.0061`, `AUPRC 0.3915`); outperforms `all_32` GBDTs by `+0.08` with 8× fewer features |
| **v0.5 (OOD Audit)** | **Username-Grouped 5-Fold CV** (unseen teams) | `LogReg(C=0.05)`: **`struct_pllpr_4`** vs `all_pllpr_no_mw_31` | **4-feat `0.7504 ± 0.0922`** | **Best OOD (unseen teams):** `AUPRC 0.3975`; no drop vs Cluster CV, while 31-feat drops to `0.7181` (`-0.0555`) |
| **v0.5 (OOD Audit)** | **Leave-One-Length-Regime-Out** (3 regimes) | `LogReg(C=0.05)`: **`struct_pllpr_4`** vs `all_pllpr_no_mw_31` | **4-feat `0.731` mean** | **Best cross-scaffold:** `short 0.802`, `med 0.698`, `long 0.694` vs 31-feat `0.677` mean |

---

## 5. v0.4.9 Results (Leak-Free Baseline vs. Nested CV — 28 Sequence Features)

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

### Key Takeaways from the v0.4.9 Numbers

1. **Hyperparameter tuning only helped LightGBM (unconstrained default).**
   - LightGBM's default `max_depth=-1` overfits ~226 training samples heavily. In 4 of 5 outer folds, Nested CV constrained it to shallow trees (`max_depth=3–4`, `num_leaves=7–15`), driving `+0.0922` AUROC and halving fold std (`0.2063 → 0.1062`).
   - CatBoost tuning produced essentially zero gain (`0.6519 → 0.6518`, wider std).
   - XGBoost tuning degraded generalization (`-0.0243` AUROC, `-0.0915` AUPRC) and selected the weakest L2 penalty (`reg_lambda=1` on all 5 folds), suggesting it fit inner-fold noise.
2. **Cluster-level fold variance is larger than differences between tree models.**
   - On **Fold 4**, every model performs strongly (CatBoost `0.9492`, LightGBM `0.7815`, XGBoost `0.7354`).
   - On **Fold 0** and **Fold 3**, every model sits near chance (AUROC `0.51–0.59`).
   - CatBoost's AUPRC on Folds 0, 1, and 3 (`0.1438`, `0.1468`, `0.1521`) sits right on the random baseline (`~0.146`), while its mean (`0.3101`) is carried primarily by Fold 4 (`0.7003`) and Fold 2 (`0.4076`).
3. **Triple splitting creates high variance during inner tuning.**
   - Because `5 × 3 × 4` splits shrink inner training to `~150` rows (`~22` positives) and ES validation to `~50` rows (**~7 positives**), single-fold `inner_best` vs `outer` AUROC can invert sharply (e.g., CatBoost Fold 0: `0.7754 → 0.5123`; Fold 4: `0.6071 → 0.9492`).
   - Overall, **more grid search on 28 sequence-composition features mostly fits noise rather than signal.**

---

## 6. v0.5 Error Analysis, Feature Normalization & OOD Audit

### 6.1 Why Hyperparameter Tuning (Optuna) Was Deferred

The original pre-`v0.4.9` roadmap planned to run Optuna around the winning `v0.4.8` grid ranges directly on the 5 outer folds. This step was deferred for two reasons:
1. **Leakage prevention:** Constraining Optuna bounds around `v0.4.8` winners (which were selected with ES leakage and outer-fold selection bias) would bring validation information back into model selection.
2. **Signal-to-noise ceiling:** With only `376` sequences (`~55` positives), `v0.4.9` showed that fold variance (`0.50` vs. `0.95`) dominates tree hyperparameter sensitivity.

Instead, a diagnostic pass was run in `notebooks/01_error_analysis.ipynb` to understand **why Fold 4 vs. Folds 0/3 diverge**, audit the 4 structural/PLM columns, and compare linear vs. tree models fairly, and the resulting changes were integrated into `v0.5`.

---

### 6.2 Fold-Level & Cluster Post-Mortem (Fold 4 vs. Folds 0 & 3)

| Fold | `n_val` | `n_pos` (Rate) | `n_clusters` | `max_cluster_sz` | Mean Max Sim to Train | Median Len (Pos / Neg) | CB Baseline AUROC | CB Baseline AUPRC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 75 | 10 (`13.3%`) | 36 | **`39`** (`52.0%` of fold) | `0.298` | `125.5` / `121.0` | `0.438` | `0.128` |
| **1** | 73 | 9 (`12.3%`) | 45 | `12` | `0.282` | `241.0` / `60.5` | `0.792` | `0.330` |
| **2** | 80 | 17 (`21.3%`) | 36 | **`30`** (`37.5%` of fold) | **`0.312`** (`p90=0.479`) | `56.0` / `75.0` | `0.683` | `0.315` |
| **3** | 73 | 9 (`12.3%`) | 49 | `7` | `0.272` | `50.0` / `55.5` | `0.540` | `0.182` |
| **4** | 75 | 10 (`13.3%`) | 51 | `7` | **`0.231`** *(lowest)* | `213.5` / `63.0` | **`0.806`** | **`0.445`** |

Four factors explained the fold-to-fold variance:

1. **Near-threshold homology leakage in Fold 4 was ruled out:** Fold 4 actually has the **lowest** mean max 3-mer similarity to `train` (`0.231`), whereas Fold 2 has the highest (`0.312`, `p90 = 0.479`).
2. **Single-linkage `connected_components` causes transitive chaining (`Cluster 5`):**
   - `Cluster 5` (30 sequences in Fold 2, 16 positives [`53.3%`]) spans lengths from **`27` aa to `250` aa** and accounts for 4 of the 5 hardest False Negatives (`prob_cb = 0.017–0.054`).
   - Direct proof of chaining: `idx 145` (`len=27`, `y=0`) and `idx 18` (`len=250`, `y=1`) have a direct 3-mer cosine similarity of only **`0.0445`** (not a substring; 3-mer containment `0.1429`), yet were merged via a 4-hop bridge (`145 [27] --[0.798]--> 236 [38] --[0.517]--> 27 [53] --[0.521]--> 11 [203] --[0.667]--> 18 [250]`). Likewise, `idx 17` (`len=56`) and `idx 20` (`len=236`) have direct similarity `0.0203` (3-hop path).
3. **`Cluster 1` (Fold 0) is a 39-sequence VHH/nanobody group:**
   - `39 / 75` sequences (`52%` of Fold 0) belong to `Cluster 1` (lengths `117–132`, 11 submitters, low hit rate `4/39 = 10.3%`, low `iptm = 0.25–0.39`).
   - It produces 4 of the 5 hardest False Positives (`idx 179, 101, 371, 181`, `prob_cb = 0.731–0.746`); `idx 179` and `101` differ by a single point mutation (`sim = 0.9739`) and fell into identical tree leaves (`prob = 0.746025`).
4. **Scaffold-length and design-pipeline confounding drives feature sign flips:**
   - On Folds 1 and 4, positives are 3.4–4× longer than negatives (`241 vs 60.5` and `213.5 vs 63.0`), whereas Folds 0 and 3 have near-equal lengths (`125.5 vs 121.0`, `50.0 vs 55.5`). Consequently, univariate feature AUROC reverses sharply across folds (e.g., `aa_E`: Fold 0 `0.652` → Fold 4 `0.227`, Δ = `-0.425`; `seq_len`: Fold 3 `0.438` → Fold 4 `0.718`).
   - Binder hit rates also differ widely by `design_models`: standalone `ProteinMPNN/LigandMPNN` **`43.3%`** (`13/30`, short 31–60 aa scaffolds, e.g. `Aurelia Bustos` 8/8), `Custom PLM` **`26.4%`** (`14/53`), `BindCraft` **`12.2%`** (`6/49`), and de novo `RFdiffusion + ProteinMPNN` **`7.2%`** (`6/83`).

---

### 6.3 Structural/PLM Feature Audit & Length Normalization of `esm_pll`

Before adding `pae_interaction`, `esm_pll`, `iptm`, and `plddt`, missingness (to rule out missingness confounding) and length correlation were audited:

- **Missingness audit:** Only **`2 / 376` (`0.532%`)** rows are `NaN` across all four columns (both positive = `3.636%` of positives, `0%` of negatives), which is too rare to create serious missingness leakage.
- **Length confounding in raw `esm_pll`:** Because `esm_pll` is a **sum** of per-residue log-likelihoods, longer proteins accumulate more negative terms (`Spearman = -0.851`, `Pearson = -0.853` vs. `seq_len`), masking its predictive signal (`0.553` AUROC). Dividing by sequence length (`esm_pll_per_res = esm_pll / seq_len`) removes length confounding (`Spearman = +0.121`), raises standalone AUROC by **`+0.174`** to **`0.727`**, and adds a signal mostly orthogonal to AlphaFold interface metrics (`pae_interaction` and `iptm` are `-0.93` collinear, while `esm_pll_per_res` correlates only `-0.17` with `pae_interaction` and `+0.14` with `iptm`):

| Feature | Missing (%) | Spearman vs. `seq_len` | Median (Pos / Neg) | Standalone AUROC (non-NaN) | Directional Strength |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pae_interaction` | `0.532%` | `+0.556` | `13.73` / `16.52` | `0.389` *(lower = better)* | `0.611` |
| `iptm` | `0.532%` | `-0.465` | `0.910` / `0.860` | `0.634` | `0.634` |
| `plddt` | `0.532%` | `-0.089` | `86.67` / `82.24` | `0.652` | `0.652` |
| `esm_pll` *(raw)* | `0.532%` | **`-0.851`** | `-105.15` / `-142.78` | `0.553` *(confounded)* | `0.553` |
| **`esm_pll_per_res`** *(`esm_pll / seq_len`)* | `0.532%` | **`+0.121`** | — | **`0.727`** *(+0.174)* | **`0.727`** |

---

### 6.4 Linear vs. Tree Models on Fair `100% x_train` 5×5 Repeated Cluster CV (25 Folds)

An initial single-split ablation showed `LogisticRegression(C=0.1)` jumping to `0.7395` (`seq_only_28`) and `0.7547` (`seq_plus_struct_32`), outperforming all `v0.4.9` GBDTs (`0.57–0.65`). Because `train_eval` held out 25% of `x_train` for GBDT early stopping (~226 rows vs. ~301 rows for `LogReg`), a **fair 100% `x_train` benchmark** was run across **25 cluster-disjoint folds** (`5 seeds × 5 folds`) comparing `LogisticRegression` (`Pipeline` with train-only median imputation + standardization) against regularized fixed-iteration shallow GBDTs (`depth=3–4`, `iterations=150`, `l2=10`):

| Feature Set | # Feats | Model | 5×5 Cluster AUROC | `seed_std` | 5×5 Cluster AUPRC | 5×5 Cluster MCC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `seq_only_28` | 28 | `logreg_c0.05` | `0.7320 ± 0.0659` | `0.0174` | `0.3312 ± 0.0769` | `0.2637 ± 0.0860` |
| `seq_only_28` | 28 | `catboost_shallow` | `0.6650 ± 0.0848` | `0.0286` | `0.2736 ± 0.1006` | `0.1004 ± 0.1264` |
| `seq_only_28` | 28 | `lgbm_shallow` | `0.6302 ± 0.0760` | `0.0316` | `0.2533 ± 0.0815` | `0.0689 ± 0.1075` |
| `seq_only_28` | 28 | `xgb_shallow` | `0.6283 ± 0.0916` | `0.0286` | `0.2514 ± 0.0873` | `0.0681 ± 0.1549` |
| `size_only_3` (`seq_len, mw, kr_count`) | 3 | `catboost_shallow` | `0.6680 ± 0.0797` | `0.0176` | `0.2671 ± 0.0632` | `0.1531 ± 0.1286` |
| `struct_only_4` *(raw `esm_pll`)* | 4 | `logreg_c0.05` | `0.6045 ± 0.0746` | `0.0139` | `0.2476 ± 0.0918` | `0.1467 ± 0.1462` |
| `struct_only_4` *(raw `esm_pll`)* | 4 | `catboost_shallow` | `0.6054 ± 0.1143` | `0.0149` | `0.2495 ± 0.0838` | `0.0710 ± 0.1844` |
| **`struct_pllpr_4`** *(`esm_pll_per_res`)* | **4** | **`logreg_c0.05`** | **`0.7410 ± 0.1141`** | **`0.0061`** | **`0.3915 ± 0.1405`** | `0.2244 ± 0.1043` |
| `struct_pllpr_4` *(`esm_pll_per_res`)* | 4 | `catboost_shallow` | `0.6713 ± 0.1348` | `0.0210` | `0.3387 ± 0.1567` | `0.2354 ± 0.1465` |
| `all_32` *(raw `esm_pll` + `mw`)* | 32 | `logreg_c0.05` | `0.7602 ± 0.0705` | `0.0119` | `0.3814 ± 0.0940` | `0.2527 ± 0.1068` |
| `all_32` *(raw `esm_pll` + `mw`)* | 32 | `catboost_shallow` | `0.6618 ± 0.0895` | `0.0157` | `0.2825 ± 0.0818` | `0.0914 ± 0.1350` |
| `all_no_size_pllpr_29` *(no size cols)* | 29 | `logreg_c0.05` | `0.7472 ± 0.0860` | `0.0167` | `0.3884 ± 0.0988` | `0.2735 ± 0.1378` |
| **`all_pllpr_no_mw_31`** *(no `mw`)* | **31** | **`logreg_c0.05`** | **`0.7736 ± 0.0760`** | `0.0136` | **`0.4192 ± 0.0887`** | **`0.2872 ± 0.1179`** |

*Note: `run_pipeline.py` reproduces the three primary feature sets (`seq_only_28`, `struct_pllpr_4`, `all_pllpr_no_mw_31`); intermediate ablation sets (`size_only_3`, `struct_only_4`, `all_32`, `all_no_size_pllpr_29`) are logged in `notebooks/01_error_analysis.ipynb`.*

Key takeaways:
- **Linear regularization outperforms GBDTs at `N=376` (~55 positives):** Even with identical `100% x_train` access, `LogReg(C=0.05)` beats shallow GBDTs by **`+0.07` to `+0.11` AUROC** and reduces cross-seed variance.
- **GBDTs on 32 features were mostly riding protein length:** `catboost_shallow` scored `0.6680` using *only* `[seq_len, mw, kr_count]` vs. `0.6618` on all 32 features, because axis-aligned splits do not easily construct `esm_pll / seq_len`. Once given `esm_pll_per_res` (`struct_pllpr_4`), CatBoost's AUPRC jumped `0.2495 → 0.3387` and MCC tripled (`0.0710 → 0.2354`).
- **Why `all_32` (`LogReg`) initially hid `esm_pll`'s length bias:** Standardized coefficients across 25 folds showed `LogReg` assigning large positive weights to `seq_len` (`+0.4815`), `mw` (`+0.4200`), and `esm_pll` (`+0.2771`) simultaneously, implicitly approximating length-normalized `esm_pll`. Making `esm_pll_per_res` explicit let `all_no_size_pllpr_29` (`0.7472` AUROC, `0.3884` AUPRC) outperform `all_no_size_29` (`0.7125` AUROC, `0.3033` AUPRC) with **zero size features**.

---

### 6.5 Out-of-Distribution (OOD) Stress Tests & Nanobody Regime Audit

Testing `logreg_c0.05` on **unseen submitters/teams** (`Username`-grouped 5-fold CV) and **unseen length regimes** (`Leave-One-Length-Regime-Out`) showed a clear tradeoff between in-distribution accuracy and OOD generalization:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ood_nanobody_audit_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/ood_nanobody_audit_light.png">
    <img alt="In-distribution vs OOD crossover and length-regime heatmap" src="assets/ood_nanobody_audit_light.png" width="98%">
  </picture>
</p>

#### A. Unseen Teams (`Username`-Grouped 5-Fold CV) & Unseen Length Regimes (`logreg_c0.05`)

| Feature Set | # Feats | 5×5 Cluster AUROC | **Unseen Teams AUROC** | **Unseen Teams AUPRC** | Length OOD: `short_<=80` | Length OOD: `med_81-160` | Length OOD: `long_>160` | **Length OOD Mean** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_32_raw_ref` | 32 | `0.7602` | `0.6983 ± 0.1426` | `0.3093 ± 0.0957` | `0.709` | `0.571` | `0.726` | `0.669` |
| `all_no_size_pllpr_29` | 29 | `0.7472` | `0.7106 ± 0.1045` | `0.2900 ± 0.0969` | `0.694` | `0.667` | `0.669` | `0.677` |
| `all_pllpr_no_mw_31` | 31 | **`0.7736`** | `0.7181 ± 0.1312` *(Δ `-0.0555`)* | `0.3422 ± 0.1158` | `0.720` | `0.621` | `0.690` | `0.677` |
| **`struct_pllpr_4`** | **4** | `0.7410` | **`0.7504 ± 0.0922`** *(Δ `+0.0094`)* | **`0.3975 ± 0.1867`** | **`0.802`** | **`0.698`** | **`0.694`** | **`0.731`** |

- **Why the 31-feature model drops `-0.0555` on unseen teams while the 4-feature model holds steady:** The 27 sequence-composition/length descriptors partly capture submitter- and scaffold-specific stylistic patterns shared across clusters from the same lab. When evaluated on completely unseen teams (notably Username Fold 3: 31-feat `0.540` vs. 4-feat **`0.854`**) or unseen length regimes, those 27 features add stylistic overfitting, whereas the 4 biophysical/PLM descriptors (`esm_pll_per_res`, `plddt`, `iptm`, `pae_interaction`) transfer cleanly.

#### B. Per-Regime Breakdown: AlphaFold Metrics on `med_81-160` (Nanobody/VHH Regime)

Standalone non-NaN AUROC of each structural/PLM feature *within* each scaffold length bucket:

| Length Regime | `n` (`n_pos`) | `pae_interaction` *(lower=better)* | `iptm` | `plddt` | `esm_pll` *(raw)* | **`esm_pll_per_res`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `short_<=80` *(miniproteins)* | 189 (28) | `0.247` *(inv `0.753`)* | `0.732` | `0.721` | `0.681` | **`0.805`** |
| `med_81-160` *(nanobody/VHH)* | 120 (**8**) | `0.599` *(inv `0.401` — inverted)* | **`0.506`** *(chance)* | **`0.517`** *(chance)* | `0.579` | **`0.636`** |
| `long_>160` *(large/multi-domain)* | 67 (19) | `0.350` *(inv `0.650`)* | `0.662` | `0.589` | `0.627` | **`0.678`** |

- On miniproteins (`<=80` aa) and large constructs (`>160` aa), AlphaFold interface metrics (`pae_interaction`, `iptm`, `plddt`) and `esm_pll_per_res` all agree strongly.
- On the `81–160` aa nanobody/VHH regime, **AlphaFold interface metrics drop to near-random performance (`iptm = 0.506`, `plddt = 0.517`, `pae_interaction` slightly inverted)**, consistent with the known weakness of AlphaFold2-style co-folding on antibody/nanobody CDR3–antigen interfaces lacking inter-chain MSA co-evolution. Only **`esm_pll_per_res` (`0.636`)** retains meaningful signal *(caveat: this bucket has only `8` positives, so confidence intervals are wide)*.

---

### 6.6 Modeling Setup in `v0.5`

Because in-distribution and OOD evaluations favor different feature sets, `v0.5` includes **both** validated `LogisticRegression(C=0.05)` feature tiers in `src/` and `run_pipeline.py` alongside 5×5 Repeated Cluster CV, Username-Grouped OOD CV, and Leave-One-Length-Regime-Out evaluation:
- **In-distribution ranking model (`all_pllpr_no_mw_31`):** Maximizes cluster-disjoint ranking within familiar design regimes (`0.7736` AUROC, `0.4192` AUPRC).
- **OOD / cross-scaffold model (`struct_pllpr_4`):** Maximizes robustness on unseen teams (`0.7504` AUROC, `0.3975` AUPRC) and unseen scaffold lengths (`0.731` mean AUROC) using only 4 interpretable physical/PLM descriptors.
- **Optuna remains deferred to `v0.6`**, where it will tune higher-dimensional representations (e.g., frozen ESM-2 sequence embeddings + linear/MLP probes) rather than tree hyperparameters on 28 basic descriptors.

---

## 7. Engineering Post-Mortem: Bugs Caught & Fixed

| Area | Issue Encountered | Root Cause | Resolution |
| :--- | :--- | :--- | :--- |
| `src/train.py` | **Early-stopping leakage** | `eval_set=(x_val, y_val)` tuned tree count directly on the validation fold | Built inner 4-fold `StratifiedGroupKFold` strictly inside `x_train, y_train, groups_train` with disjointness assertion |
| `src/train.py` | **Silent LightGBM `eval_metric` bug** | `"eval_metric": "auc"` was placed in `LGBMClassifier.__init__()`, where sklearn API ignores it; LightGBM silently stopped on `binary_logloss` while CB/XGB stopped on `AUC` | Moved `eval_metric="auc"` into `.fit()` with `early_stopping(..., first_metric_only=True)` |
| `src/train.py` | **XGBoost ES lock-in & `scale_pos_weight` error** | Hardcoded `"early_stopping_rounds": 50` in `get_model` defaults broke future `eval_set`-free training; computing `spw` outside the loop ignored `inner_train` and overwrote caller args | Made `early_stopping_rounds` an explicit argument; computed local `fold_spw` inside the inner loop from `y_inner_train` |
| `src/train.py` | **CPU thread oversubscription** | `thread_count=2` / `n_jobs=2` inside `joblib.Parallel(n_jobs=8)` spawned 16 contending threads | Set `thread_count=1` (CatBoost) and `n_jobs=1` (LightGBM, XGBoost) |
| `src/train.py` | **Disk clutter & wasted compute** | CatBoost wrote `catboost_info/` logs into both repo root and `src/`; `feature_importances_` ran even when `verbose=False` | Added `"allow_writing_files": False`; gated `feature_importances_` behind `if verbose:` |
| `src/train.py` | **Refactor bugs during ES rewrite** | `groups_train` placed after defaulted args (`SyntaxError`); missing comma in LightGBM `.fit()`; bare `from split import ...`; overwriting `x_train` inside loop; `&` precedence bug (`TypeError`); missing `break` on first valid inner split | Reordered args, fixed imports/comma, renamed to `x_inner_train`, switched `&` → `and` and `== None` → `is None`, skipped single-class splits, broke after first valid fold with `trained` guard |
| `run_pipeline.py` | **`ParameterGrid` crash** | `"early_stopping_rounds": 50` (non-iterable `int`) placed in `param_grids["xgboost"]` | Removed from grid; passed via `train_eval(..., early_stopping_rounds=50)` |
| `run_pipeline.py` | **`groups` length mismatch** | Passed full `groups` array instead of `groups[train_idx]` in baseline loop | Sliced to `groups[train_idx]` |
| `run_pipeline.py` & `src/tune.py` | **Disconnected tuning API & selection bias** | `test_hyperparams` had no `groups` parameter and ran directly on outer 5 folds | Forwarded `groups` through `tune.py` and added `run_nested_cv()` |
| `src/features.py` & `notebooks/01_error_analysis.ipynb` | **Raw `esm_pll` length confounding (`-0.851`)** | `esm_pll` is summed over sequence length, penalizing longer binders and hiding signal (`0.553` AUROC) | Normalized to `esm_pll_per_res = esm_pll / seq_len` (`+0.121` vs. length, `0.727` standalone AUROC; shipped in `v0.5`) |

---

## 8. Known Limitations & Technical Debt

- **Confirmed single-linkage transitive chaining (`src/split.py`):** Binary 3-mer cosine similarity at `threshold=0.5` with `connected_components` is now **proven** to chain unrelated lengths (`Cluster 5`: 27 aa → 250 aa via 4 hops with `0.0445` direct similarity) and bundle 39 VHH sequences into `Cluster 1` (`52%` of Fold 0). Needs replacement with alignment-based clustering (e.g., MMseqs2 / CD-HIT) or complete-linkage / length-ratio-guarded clustering.
- **Small sample size in sub-regime audits:** The `med_81-160` nanobody bucket contains only **`8` positives** (`120` sequences), so per-bucket AUROC estimates carry high variance.
- **Outlier filtering order (`src/clean.py`):** 1st–99th percentile sequence-length cutoffs are computed globally across the entire dataset *before* splitting and *before* deduplication, introducing minor distributional leakage and letting duplicate sequences skew quantiles.
- **No full-`x_train` refit on ES-based GBDT path (`src/train.py`):** When early stopping is enabled (`v0.4.9` path), `train_eval` stops and breaks on the first valid inner fold, training outer GBDTs on **75%** of `x_train` (`60%` of total data). In `v0.5`, fair comparisons use `100% x_train` across `LogisticRegression` and fixed-iteration shallow GBDTs.
- **Slightly distorted `overfit_gap` (`src/tune.py`):** `model.predict_proba(x_train)` evaluates across both `x_inner_train` and `x_inner_val` combined (does not affect `val_auroc` or config selection).
- **Uncalibrated MCC threshold (`0.5`):** Class-balanced weighting shifts predicted probabilities upward (e.g., inflating recall and false positives at `0.5`). Rely on threshold-independent metrics (`AUROC`, `AUPRC`) until threshold tuning is fit strictly inside inner folds.
- **LightGBM early-stopping API (`src/train.py`):** The legacy early-stopping path was updated from `eval_set` to `eval_X`/`eval_y` to address recent `LGBMDeprecationWarning` notices; verify compatibility with the installed LightGBM version if `RUN_LEGACY_NESTED_CV = True` is enabled.
- **Asymmetric legacy tuning grid & feature collinearity:** In `v0.4.9`'s `lgbm_common`, L1/L2 regularization (`reg_lambda` / `reg_alpha`) was absent compared to CatBoost/XGBoost; high-capacity configs (`max_depth=7–8`, `num_leaves=63–127`, `min_child_samples=3`) remain oversized for ~150 inner samples. In `seq_only_28`, `kr_ratio` is collinear with `aa_K + aa_R`, and `mw` correlates at `0.993` with `seq_len` (dropped in `v0.5`'s `all_pllpr_no_mw_31` set).
- **Repo hygiene:** `configs/config.yaml` remains as a placeholder file. (Legacy/empty files `src/main.py`, `src/test_kmer.py`, `src/explain.py`, and `tests/test_pipeline.py` were removed; `catboost_info/` and `__pycache__/` were untracked from Git in commit `2a7778f`.)

---

## 9. Repository Structure

*Note: Gitignored local files are marked below and are not stored in the repository.*

```text
protein-qsar-ml-pipeline/
├── run_pipeline.py                 # Entry point: v0.5 Repeated Cluster & OOD benchmarks (+ Nested CV)
├── requirements.txt                # Python dependencies
├── LICENSE                         # MIT License
├── .gitattributes
├── .gitignore
├── assets/                         # README figures (dark & light themes)
│   ├── leakage_audit_progression_dark.png
│   ├── leakage_audit_progression_light.png
│   ├── ood_nanobody_audit_dark.png
│   └── ood_nanobody_audit_light.png
├── configs/
│   └── config.yaml                 # Placeholder config
├── data/
│   ├── README.md                   # Dataset placement & leakage policy
│   ├── processed/                  # Local / gitignored
│   └── raw/egfr_binders.csv        # Local / gitignored (not redistributed)
├── notebooks/
│   └── 01_error_analysis.ipynb     # Fold/cluster audit, esm_pll_per_res discovery, 5x5 & OOD benchmarks
├── outputs/
│   ├── v0.5_benchmark_results.csv  # v0.5 5x5 Cluster, Username & Length-OOD summary
│   ├── nested_cv_results.csv       # Per-fold v0.4.9 Nested CV metrics & winning params
│   └── old/                        # Local / gitignored archive of legacy outputs
├── scripts/
│   └── make_figures.py             # Generates README figures (dark & light themes)
└── src/
    ├── __init__.py
    ├── clean.py                    # Sequence validation, outlier filter, dedup
    ├── features.py                 # ProtParam + AAC + structural/PLM features (esm_pll_per_res, v0.5)
    ├── split.py                    # 3-mer cosine clustering + StratifiedGroupKFold
    ├── train.py                    # LogReg Pipeline, leak-free GBDT training & model factory
    └── tune.py                     # Parallel hyperparameter evaluation (groups-aware)
```

---

## 10. Quickstart

1. Download the dataset from [Proteinbase](https://proteinbase.com/competitions/adaptyv-egfr-binder2) and place it locally at `data/raw/egfr_binders.csv` (not redistributed in Git; see [`data/README.md`](data/README.md)).
2. Install dependencies and run the `v0.5` pipeline from the repository root (so `src.*` imports and relative paths resolve cleanly):

```bash
pip install -r requirements.txt
python run_pipeline.py
```

Outputs:
- Console benchmark tables for **5×5 Repeated Cluster CV**, **Username-Grouped OOD CV**, and **Leave-One-Length-Regime-Out**, plus the summary CSV saved to `outputs/v0.5_benchmark_results.csv`.
- Full fold-level diagnostics, cluster bridge analysis, and feature-reversal walkthroughs are preserved in `notebooks/01_error_analysis.ipynb`.

---

## 11. Roadmap (Prioritized by Expected Signal Gain)

1. ~~**Fold error analysis (`notebooks/01_error_analysis.ipynb`):**~~ **Completed.** Diagnosed Cluster 5 transitive chaining, Cluster 1 VHH concentration, length/design-method confounding, and the AlphaFold drop on `med_81-160` nanobodies.
2. ~~**Audit & engineer structural/PLM features + linear baseline (`v0.5`):**~~ **Completed.** Engineered `esm_pll_per_res` (`0.553 → 0.727` standalone AUROC), showed `LogisticRegression(C=0.05)` beats shallow GBDTs on fair `100% x_train` 5×5 Repeated Cluster CV (`0.7736` in-distribution / `0.7504` unseen-team OOD), and shipped both `all_pllpr_no_mw_31` and `struct_pllpr_4` tiers in `src/` and `run_pipeline.py`.
3. **Fix sequence clustering & add PLM embeddings (`v0.6`, Next):** Replace single-linkage 3-mer `connected_components` with length-guarded / alignment-based clustering (e.g., MMseqs2), extract frozen **ESM-2** residue embeddings (mean-pooled) with regularized linear/MLP probes, and revisit Nested Optuna tuning once higher-signal representations are in place.
4. **Repository cleanup & hygiene:** Move percentile filtering after dedup (or inside train folds), verify LightGBM `eval_X`/`eval_y` compatibility on the legacy ES path, populate or remove `configs/config.yaml`, serialize `best_params` as JSON, and add a `pytest` regression/leakage test suite.

---

## 12. License & Contact

Released under the **MIT License**.  
Built by **Kamyar Entezari** — open to Bio-AI collaborations and select ML projects.  
[GitHub](https://github.com/kamyar-entezari) · [ORCID](https://orcid.org/0009-0008-0516-0376) · [LinkedIn](https://www.linkedin.com/in/kamyar-entezari) · [X](https://x.com/Kamyar_Entezari) · [Email](mailto:k.entezari22@gmail.com)