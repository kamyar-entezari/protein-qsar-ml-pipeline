import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"





def extract_features(dataframe, feature_set: str = "seq_only_28"):
    """
    Extract row-wise protein features for each sequence (zero cross-sample leakage).

    Supported feature sets:
    - "seq_only_28": 3 counts/ratios + 5 ProtParam + 20 AA composition (28 cols)
    - "struct_pllpr_4": pae_interaction, iptm, plddt, esm_pll_per_res (4 cols)
    - "all_pllpr_no_mw_31": seq_only_28 minus mw + struct_pllpr_4 (31 cols)

    Note: structural/PLM columns may contain NaNs; handle via train-only imputation
    inside the model Pipeline (e.g., LogisticRegression) or native GBDT NaN handling.
    """
    valid_sets = ("seq_only_28", "struct_pllpr_4", "all_pllpr_no_mw_31")
    if feature_set not in valid_sets:
        raise ValueError(f"Unsupported feature_set: {feature_set}. Choose from {valid_sets}.")

    struct_df = None
    if feature_set in ("struct_pllpr_4", "all_pllpr_no_mw_31"):
        required_cols = ["pae_interaction", "esm_pll", "iptm", "plddt"]
        missing = [c for c in required_cols if c not in dataframe.columns]
        if missing:
            raise ValueError(f"Missing required structural/PLM columns: {missing}")

        seq_len_safe = dataframe["sequence"].str.len().replace(0, float("nan"))
        esm_pll = pd.to_numeric(dataframe["esm_pll"], errors="coerce")

        struct_df = pd.DataFrame(index=dataframe.index)
        struct_df["pae_interaction"] = pd.to_numeric(dataframe["pae_interaction"], errors="coerce")
        struct_df["iptm"] = pd.to_numeric(dataframe["iptm"], errors="coerce")
        struct_df["plddt"] = pd.to_numeric(dataframe["plddt"], errors="coerce")
        struct_df["esm_pll_per_res"] = esm_pll / seq_len_safe

        if feature_set == "struct_pllpr_4":
            return struct_df

    # Create a new DataFrame to hold sequence-based features
    X = pd.DataFrame(index=dataframe.index)

    # Extract sequence length
    X["seq_len"] = dataframe["sequence"].str.len()

    # Extract K and R counts
    X["kr_count"] = dataframe["sequence"].str.count("K") + dataframe["sequence"].str.count("R")

    # Calculate K and R ratio
    X["kr_ratio"] = X["kr_count"] / X["seq_len"]

    # Compute ProtParam features for each sequence
    rows = [compute_protparam_features(seq) for seq in dataframe["sequence"]]
    row_df = pd.DataFrame(rows, index=dataframe.index)
    X = pd.concat([X, row_df], axis=1)

    if feature_set == "all_pllpr_no_mw_31":
        X = pd.concat([X.drop(columns=["mw"]), struct_df], axis=1)

    return X


def compute_protparam_features(seq):
    
    """Compute 5 biophysical properties and 20 amino acid fractions for a single sequence."""
    
    pa = ProteinAnalysis(seq)
    
    
    features = {
        "mw": pa.molecular_weight(),
        "charge_pH74": pa.charge_at_pH(7.4),
        "pI": pa.isoelectric_point(),
        "gravy": pa.gravy(),
        "aromaticity": pa.aromaticity(),
    }
    
    # Compute amino acid composition
    aa_percent = pa.amino_acids_percent
    for aa in AA_LIST:
        features[f"aa_{aa}"] = aa_percent.get(aa, 0)
        
        
    return features