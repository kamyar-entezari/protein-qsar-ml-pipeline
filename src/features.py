import pandas as pd

def extract_features(dataframe):
    # Create a new DataFrame to hold the features
    X = pd.DataFrame(index=dataframe.index)
    
    # Extract sequence length
    X["seq_len"] = dataframe["sequence"].str.len()
    
    # Extract K and R counts
    X["kr_count"] = dataframe["sequence"].str.count("K") + dataframe["sequence"].str.count("R")
    
    # Calculate K and R ratio
    X["kr_ratio"] = X["kr_count"] / X["seq_len"]
    
    X[['pae_interaction', 'esm_pll', 'iptm', 'plddt','similarity_check']] = dataframe[['pae_interaction', 'esm_pll', 'iptm', 'plddt','similarity_check']]
    
    return X