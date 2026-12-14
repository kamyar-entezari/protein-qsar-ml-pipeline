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
    
    # convert the 'similarity_check' column to float type
    dataframe["similarity_check"] = dataframe["similarity_check"].astype("float")
    
    
    return dataframe
    
    
def advanced_clean(df):
    dataframe = df.copy()

    # drop rows with missing values in the 'sequence' and 'binding' columns
    mask_seq = dataframe['sequence'].str.match(r'^[ACDEFGHIKLMNPQRSTVWY]+$', na=False)
    dataframe = dataframe[mask_seq]
    

    return dataframe