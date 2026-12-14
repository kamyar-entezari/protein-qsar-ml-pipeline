# protein-qsar-ml-pipline

## Experiment Tracking

| Version | Description | Samples | Features | Validation AUROC |
| :--- | :--- | :---: | :---: | :---: |
| **v0.1** | Initial baseline pipeline (`basic_clean` + basic sequence & structural features) | 380 | 8 | `[v0.1_AUROC]` |
| **v0.2** | Added `advanced_clean` (noise, length outliers & conflicting labels removal) | 376 | 8 | `[v0.2_AUROC]` |
| **v0.3** | Replaced structural metadata with 25 `ProtParam` biophysical & AA features (sequence-only) | 376 | 28 | **0.9301** |