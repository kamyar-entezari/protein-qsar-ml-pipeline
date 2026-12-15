import pandas as pd
import numpy as np

from src.clean import basic_clean, advanced_clean
from src.features import extract_features
from src.split import make_cluster_splits, cluster_sequences
from src.train import train_eval


# Load the raw data
df = pd.read_csv('./data/raw/egfr_binders.csv')

# Clean the data
df_clean = basic_clean(df)
df_advanced_clean = advanced_clean(df_clean)
print("--------------------------------")





# Extract features, target and groups variable
X = extract_features(df_advanced_clean)
y = df_advanced_clean['binding']
groups = cluster_sequences(sequences=df_advanced_clean["sequence"], threshold=0.5)


# Split the data into training and validation sets
splits = make_cluster_splits(X, y, groups, n_splits=5)


fold_auc = []


for fold, (train_idx, val_idx) in enumerate(splits):
    x_train, x_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
    
    print(f"Fold: {fold}\ny_train_mean: {y_train.mean()}\ny_val_mean: {y_val.mean()}")
    # Train and evaluate the model
    model, auc_score = train_eval(x_train, y_train, 
                                  x_val, y_val, 
                                  iterations=1000, 
                                  lr=0.02, 
                                  depth=4, 
                                  l2_leaf_reg=10,
                                  auto_class_weights='Balanced')
    
    fold_auc.append(auc_score)


print("-------------------------")

print(f"mean: {np.mean(fold_auc)} +- {np.std(fold_auc)}")
