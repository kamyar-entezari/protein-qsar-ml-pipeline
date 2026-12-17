import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from src.train import train_eval
from src.features import extract_features
from sklearn.model_selection import ParameterGrid
from src.clean import basic_clean, advanced_clean
from src.split import make_cluster_splits, cluster_sequences
from src.tune import test_hyperparams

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


# Store metrics across all folds
benchmark_results = []
for model_name in ["catboost", "lightgbm", "xgboost"]:


    all_metrics = []
    for fold, (train_idx, val_idx) in enumerate(splits):
        x_train, x_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))

        print(f"Fold: {fold}\ny_train_mean: {y_train.mean():.3f}\ny_val_mean: {y_val.mean():.3f}")
        # Train and evaluate the model
        model, metrics = train_eval(model_name = model_name,
                                    x_train = x_train, 
                                    y_train = y_train, 
                                    x_val = x_val, 
                                    y_val = y_val,
                                    params = None,
                                    verbose=False,
                                    scale_pos_weight = None)

        all_metrics.append(metrics)
        

    print("-------------------------")

    results_df = pd.DataFrame(all_metrics)
    benchmark_results.append({
        "Model": model_name,
        "AUROC": f"{results_df['auroc'].mean():.4f} ± {results_df['auroc'].std():.4f}|",
        "AUPRC": f"{results_df['auprc'].mean():.4f} ± {results_df['auprc'].std():.4f}|",
        "MCC":   f"{results_df['mcc'].mean():.4f} ± {results_df['mcc'].std():.4f}",
    })



# 20 learning rates from 0.01 to 0.20 (step = 0.01)
lrs = np.round(np.linspace(0.01, 0.20, 20), 3).tolist()

lgbm_common = {
    "learning_rate": lrs,
    "n_estimators": [1000],
    "min_child_samples": [3, 5, 10, 15, 20],
    "subsample": [0.8, 1.0],
    "subsample_freq": [1],
    "colsample_bytree": [0.8, 1.0],
}

param_grids = {
    "catboost": {
        "depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": lrs,
        "iterations": [1000],
        "l2_leaf_reg": [1, 3, 5, 10, 20],
        "rsm": [0.8, 1.0],  # feature subsampling in CatBoost
    },
    "xgboost": {
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": lrs,
        "n_estimators": [1000],
        "reg_lambda": [1, 3, 5, 10, 20],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },
    "lightgbm": [
        {"max_depth": [3], "num_leaves": [7], **lgbm_common},
        {"max_depth": [4], "num_leaves": [12, 15], **lgbm_common},
        {"max_depth": [5], "num_leaves": [15, 25, 31], **lgbm_common},
        {"max_depth": [6], "num_leaves": [31, 45, 63], **lgbm_common},
        {"max_depth": [7], "num_leaves": [31, 63], **lgbm_common},
        {"max_depth": [8], "num_leaves": [63, 127], **lgbm_common},
    ],
}

all_experiments = []

for model_name in ["catboost", "lightgbm", "xgboost"]:
    configs = list(ParameterGrid(param_grids[model_name]))
    print(f"{model_name} : len_config{len(configs)}")
    model_exp_df = test_hyperparams(model_name, configs, X, y, splits)
    all_experiments.append(model_exp_df)
    
df_results = pd.concat(all_experiments, ignore_index=True).sort_values(by="val_auroc", ascending=False)

print(df_results.groupby("model").head(3).to_string())
os.makedirs("outputs", exist_ok=True)
df_results.to_csv("outputs/hparam_experiments.csv", index=False)








    
print("\n==================== BASELINE BENCHMARK (v0.4) ====================")
summary_df = pd.DataFrame(benchmark_results)
print(summary_df.to_string(index=False))