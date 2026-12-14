# protein-qsar-ml-pipline

## Experiment Tracking

## Experiment Tracking

| Version | Description | Samples | Features | Validation AUROC |
| :--- | :--- | :---: | :---: | :---: |
| **v0.1** | Initial baseline pipeline (`basic_clean` + sequence length & K/R features) | 380 | 3 *(or 8)* | `[v0.1_AUROC]` |
| **v0.2** | Added `advanced_clean` (noise, length outliers & conflicting labels removal) | 376 | 3 *(or 8)* | `[v0.2_AUROC]` |
| **v0.3** | Biophysical & AA composition features via `ProtParam` (`sequence-only`) | 376 | 28 | **0.9301** |
| **v0.3+** | `ProtParam` + precomputed AlphaFold/ESM metrics (`include_structural=True`) | 376 | 32 | **0.9343** |