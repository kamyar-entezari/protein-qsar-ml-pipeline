# protein-qsar-ml-pipline

## Experiment Log

| Version | Split Strategy | Model / Key Changes | Validation AUROC | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **v0.1 – v0.2** | Random Split (80/20) | Baseline CatBoost + basic sequence cleaning | ~0.9200 | Initial pipeline setup |
| **v0.3** | Random Split (80/20) | Advanced cleaning + physicochemical features | 0.9301 | Inflated due to sequence homology leakage |
| **v0.4** | 5-Fold `StratifiedGroupKFold` (`3-mer`, `thr=0.5`, 217 clusters) | CatBoost (`depth=6, lr=0.1, l2_leaf_reg=3`) | **0.7622 ± 0.0903** | Eliminated homology leakage (-0.1679 drop); best generalizable baseline |
| **v0.4.5** | 5-Fold `StratifiedGroupKFold` (same clusters) | Strong regularization (`depth=4, lr=0.03, l2_leaf_reg=10`) | 0.7185 ± 0.1104 | Controlled early iterations (`6–62`) but caused underfitting (-0.0437 vs v0.4); reverted to v0.4 params |

### Why AUROC Dropped from `v0.3` (0.9301) to `v0.4` (0.7622 ± 0.0903)
In `v0.3`, random splitting distributed closely related sequence variants and point mutants of EGFR binders across both training and validation sets, causing sequence homology leakage and an overly optimistic AUROC. Grouping sequences by 3-mer cosine similarity (`threshold=0.5`) and evaluating via 5-fold `StratifiedGroupKFold` in `v0.4` removed this leakage, providing a realistic benchmark of generalization to unseen sequence families.