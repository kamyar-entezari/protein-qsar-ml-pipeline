# Dataset Placement

Raw data is not redistributed in this repository.

1. Download the **Adaptyv EGFR Binder Design Competition 2** CSV dataset from Proteinbase: https://proteinbase.com/competitions/adaptyv-egfr-binder2
2. Save it locally as `data/raw/egfr_binders.csv`.

## Source Summary

- **Competition:** Adaptyv EGFR Binder Design Competition 2 (organized by Adaptyv Bio)
- **Target:** EGFR (`EGFR_HUMAN`, PDB: `1IVO`)
- **Experimental scale:** 400 experimentally validated proteins (results released Jan 14, 2025; cleaned to 376 unique sequences in `src/clean.py`)

## Expected Columns

`username`, `name`, `kd`, `binding_strength`, `binding`, `expression`, `sequence`, `dna`, `pae_interaction`, `esm_pll`, `iptm`, `plddt`, `similarity_check`, `design_models`

## Leakage Policy

- **Target:** `binding`
- **Excluded experimental outputs:** `kd`, `binding_strength`, `expression`
- **Metadata (audit/OOD splits only, never model features):** `username`, `design_models`