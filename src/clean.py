import pandas as pd

def basic_clean(df):
    dataframe = df.copy()
    
    # drop rows with missing values in the 'sequence' and 'binding' columns
    dataframe.dropna(subset=['sequence',
                             'binding'], inplace=True)
    
    # convert the 'sequence' column to uppercase and remove leading/trailing whitespace
    dataframe['sequence'] = dataframe['sequence'].str.strip().str.upper()
    
    
    # convert the 'binding' column to integer type
    dataframe['binding'] = dataframe['binding'].astype("str").str.strip().str.lower().map({'true': 1, 'false': 0})
    
    # drop rows with missing values in the 'binding' column
    dataframe.dropna(subset=['binding'], inplace=True)
    dataframe['binding'] = dataframe['binding'].astype(int)
    
    # convert the 'similarity_check' column to float type
    dataframe["similarity_check"] = dataframe["similarity_check"].astype("float")
    
    
    return dataframe
    
    
def advanced_clean(df):
    dataframe = df.copy()

    # drop rows with missing values in the 'sequence' and 'binding' columns
    #prev_len = len(dataframe)
    mask_seq = dataframe['sequence'].str.match(r'^[ACDEFGHIKLMNPQRSTVWY]+$', na=False)
    dataframe = dataframe[mask_seq]
    #print(f"Removed {prev_len - len(dataframe)} rows with invalid sequences.")
    
    # drop outliers based on sequence length (1st and 99th percentiles)
    #prev_len = len(dataframe)
    s = dataframe["sequence"].str.len()
    lower_bound, upper_bound = s.quantile(0.01), s.quantile(0.99)
    mask = s.between(lower_bound, upper_bound)
    dataframe = dataframe[mask] 
    #print(f"Removed {prev_len - len(dataframe)} outliers based on sequence length.")
    #print(f"Lower bound: {lower_bound}, Upper bound: {upper_bound}")
    
    # drop rows with conflicting binding labels for the same sequence
    conflict_mask = dataframe.groupby("sequence")["binding"].transform("nunique") > 1
    #print(f"Removed {conflict_mask.sum()} rows with conflicting binding labels for the same sequence.")
    dataframe = dataframe[~conflict_mask]
    
    # drop duplicate rows based on 'sequence' and 'binding' columns, keeping the first occurrence
    dataframe = dataframe.drop_duplicates(subset=["sequence", "binding"], keep="first")

    return dataframe