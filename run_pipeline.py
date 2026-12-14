import pandas as pd
import numpy as np

from src.clean import basic_clean, advanced_clean
from src.features import extract_features
from src.split import make_split
from src.train import train_eval


# Load the raw data
df = pd.read_csv('./data/raw/egfr_binders.csv')

# Clean the data
df_clean = basic_clean(df)
#print(f"After basic cleaning: {df_clean.shape}")
df_advanced_clean = advanced_clean(df_clean)
# print(f"After advanced cleaning: {df_advanced_clean.shape}")

# Extract features and target variable
X = extract_features(df_advanced_clean)
#print(f"After feature extraction: {X.shape}")
#print(f"Features: {X.isna().sum().sum()} missing values")
#print(f"Features: {np.isinf(X.to_numpy()).sum()} infinite values")
#print(f"Features with missing values:\n{X.isna().sum()[X.isna().sum() > 0]}")
y = df_advanced_clean['binding']

# Split the data into training and validation sets
x_train, x_val, y_train, y_val = make_split(X, y)


# Train and evaluate the model
auc_score, model = train_eval(x_train, y_train, 
                              x_val, y_val, 
                              iterations=1000, 
                              lr=0.1, 
                              depth=6, 
                              l2_leaf_reg=3, 
                              auto_class_weights='Balanced')

from Bio.SeqUtils.ProtParam import ProteinAnalysis
