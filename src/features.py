import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"





def extract_features(dataframe):
    
    """
    Extract 28 sequence-based and biophysical features for each protein sequence.

    Output columns (28 total):
        - Sequence counts & ratios (3): seq_len, kr_count, kr_ratio
        - Biophysical properties (5): mw, charge_pH74, pI, gravy, aromaticity
        - Amino acid composition (20): aa_A through aa_Y (fraction in [0, 1])
    """
    
    # Create a new DataFrame to hold the features
    X = pd.DataFrame(index=dataframe.index)
    
    # Extract sequence length
    X["seq_len"] = dataframe["sequence"].str.len()
    
    # Extract K and R counts
    X["kr_count"] = dataframe["sequence"].str.count("K") + dataframe["sequence"].str.count("R")
    
    # Calculate K and R ratio
    X["kr_ratio"] = X["kr_count"] / X["seq_len"]
    
    
    # TODO: Contains missing values (NaNs) and requires train-only imputation + scaling before passing to non-tree models (e.g., PyTorch MLP, SVM, LogisticRegression).
    #X[['pae_interaction', 'esm_pll', 'iptm', 'plddt']] = dataframe[['pae_interaction', 'esm_pll', 'iptm', 'plddt']]

    
    # Compute ProtParam features for each sequence
    row = []
    for seq in dataframe["sequence"]:
        features = compute_protparam_features(seq)
        row.append(features)
    row_df = pd.DataFrame(row, index=dataframe.index)
    X = pd.concat([X, row_df], axis=1)
    
    
    return X




def compute_protparam_features(seq):
    
    """Compute 5 biophysical properties and 20 amino acid fractions for a single sequence."""
    
    pa = ProteinAnalysis(seq)
    
    # Compute molecular weight, charge at pH 7.4, isoelectric point, gravy, and aromaticity
    mw = pa.molecular_weight() 
    charge_pH74 = pa.charge_at_pH(7.4)
    pI = pa.isoelectric_point()
    gravy = pa.gravy()
    aromaticity = pa.aromaticity()
    
    features = {
        "mw": mw,
        "charge_pH74": charge_pH74,
        "pI": pI,
        "gravy": gravy,
        "aromaticity": aromaticity
    }
    
    # Compute amino acid composition
    aa_percent = pa.amino_acids_percent
    for aa in AA_LIST:
        features[f"aa_{aa}"] = aa_percent.get(aa, 0)
        
    
    
    return features