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
                                    groups_train= groups[train_idx],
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
lrs = np.round(np.linspace(0.01, 0.20, 10), 3).tolist()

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
        "colsample_bytree": [0.8, 1.0]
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



def run_nested_cv(model_name, configs, X, y, groups, outer_splits, n_inner_splits=3, n_jobs=8):
    outer_records = []

    for outer_fold, (outer_train_idx, outer_val_idx) in enumerate(outer_splits):
        x_outer_train, x_outer_val = X.iloc[outer_train_idx], X.iloc[outer_val_idx]
        y_outer_train, y_outer_val = y.iloc[outer_train_idx], y.iloc[outer_val_idx]
        groups_outer_train = groups[outer_train_idx]
        groups_outer_val = groups[outer_val_idx]

        assert set(groups_outer_train).isdisjoint(set(groups_outer_val))

        raw_inner_splits = make_cluster_splits(
            x_outer_train, y_outer_train, groups_outer_train, n_splits=n_inner_splits
        )
        # Keep only inner folds where both train and val contain both classes
        inner_splits = [
            (in_tr, in_va)
            for in_tr, in_va in raw_inner_splits
            if y_outer_train.iloc[in_tr].nunique() == 2
            and y_outer_train.iloc[in_va].nunique() == 2
        ]
        if not inner_splits:
            raise ValueError(f"No valid inner split found for {model_name} on outer fold {outer_fold}.")

        inner_exp_df = test_hyperparams(
            model_name=model_name,
            param_configs=configs,
            X=x_outer_train,
            y=y_outer_train,
            splits=inner_splits,
            groups=groups_outer_train,
            n_jobs=n_jobs,
        )

        best_row = inner_exp_df.iloc[0]
        best_params = dict(best_row["hyperparams"])

        _, outer_metrics = train_eval(
            model_name=model_name,
            x_train=x_outer_train,
            y_train=y_outer_train,
            x_val=x_outer_val,
            y_val=y_outer_val,
            groups_train=groups_outer_train,
            params=best_params,
            verbose=False,
            early_stopping_rounds=50,
        )

        print(
            f"[{model_name}] Outer fold {outer_fold}: "
            f"inner_best_auroc={best_row['val_auroc']:.4f} | "
            f"outer_auroc={outer_metrics['auroc']:.4f}"
        )

        outer_records.append({
            "model": model_name,
            "outer_fold": outer_fold,
            "inner_best_auroc": best_row["val_auroc"],
            "outer_auroc": outer_metrics["auroc"],
            "outer_auprc": outer_metrics["auprc"],
            "outer_mcc": outer_metrics["mcc"],
            "best_params": best_params,
        })

    return pd.DataFrame(outer_records)



nested_records = []

for model_name in ["catboost", "lightgbm", "xgboost"]:
    configs = list(ParameterGrid(param_grids[model_name]))
    print(f"{model_name} : len_config {len(configs)}")
    model_nested_df = run_nested_cv(
        model_name=model_name,
        configs=configs,
        X=X,
        y=y,
        groups=groups,
        outer_splits=splits,
        n_inner_splits=3,
        n_jobs=8,
    )
    nested_records.append(model_nested_df)

df_nested = pd.concat(nested_records, ignore_index=True)

print("\n==================== NESTED CV PER FOLD ====================")
print(df_nested.to_string(index=False))

print("\n==================== NESTED CV SUMMARY ====================")
nested_summary = (
    df_nested.groupby("model")[["inner_best_auroc", "outer_auroc", "outer_auprc", "outer_mcc"]]
    .agg(["mean", "std"])
)
print(nested_summary.to_string())

os.makedirs("outputs", exist_ok=True)
df_nested.to_csv("outputs/nested_cv_results.csv", index=False)




    
print("\n==================== BASELINE BENCHMARK (v0.4) ====================")
summary_df = pd.DataFrame(benchmark_results)
print(summary_df.to_string(index=False))