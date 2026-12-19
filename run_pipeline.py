import os
import numpy as np
import pandas as pd
from src.train import train_eval
from src.features import extract_features
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from src.clean import basic_clean, advanced_clean
from src.split import make_cluster_splits, cluster_sequences
from src.tune import test_hyperparams


def main():

    # Load the raw data
    df = pd.read_csv('./data/raw/egfr_binders.csv')

    # Clean the data
    df_clean = basic_clean(df)
    df_advanced_clean = advanced_clean(df_clean).reset_index(drop=True)
    print("--------------------------------")



    # Extract features, target and groups variable
    y = df_advanced_clean['binding']
    groups = cluster_sequences(sequences=df_advanced_clean["sequence"], threshold=0.5)




    # ==================== v0.5 BENCHMARK (FAIR 100% x_train) ====================
    RUN_LEGACY_NESTED_CV = False

    FEATURE_SETS = ["seq_only_28", "struct_pllpr_4", "all_pllpr_no_mw_31"]
    X_sets = {
        name: extract_features(df_advanced_clean, feature_set=name).astype(float)
        for name in FEATURE_SETS
    }

    # All models fit on 100% of x_train (early_stopping_rounds=None) for fair comparison
    V05_MODELS = {
        "logreg": None,  # uses src/train.py defaults: C=0.05, class_weight="balanced"
        "catboost": {
            "iterations": 150,
            "depth": 4,
            "learning_rate": 0.05,
            "l2_leaf_reg": 10,
        },
        "lightgbm": {
            "n_estimators": 150,
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 10,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 10.0,
        },
        "xgboost": {
            "n_estimators": 150,
            "max_depth": 3,
            "learning_rate": 0.05,
            "reg_lambda": 10.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
        },
    }

    SEEDS = [42, 7, 123, 2024, 999]
    repeated_splits = []
    for sd in SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=sd)
        for f, (tr_idx, va_idx) in enumerate(sgkf.split(X_sets["seq_only_28"], y, groups)):
            assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))
            if y.iloc[tr_idx].nunique() < 2 or y.iloc[va_idx].nunique() < 2:
                continue
            repeated_splits.append((sd, f, tr_idx, va_idx))

    v05_summary_rows = []

    # 1) 5x5 Repeated Cluster CV (25 cluster-disjoint folds)
    for set_name in FEATURE_SETS:
        X_cur = X_sets[set_name]
        for model_name, model_params in V05_MODELS.items():
            recs = []
            for sd, f, tr_idx, va_idx in repeated_splits:
                _, m = train_eval(
                    model_name=model_name,
                    x_train=X_cur.iloc[tr_idx],
                    y_train=y.iloc[tr_idx],
                    x_val=X_cur.iloc[va_idx],
                    y_val=y.iloc[va_idx],
                    params=model_params,
                    verbose=False,
                    early_stopping_rounds=None,
                )
                m["seed"] = sd
                recs.append(m)

            mdf = pd.DataFrame(recs)
            v05_summary_rows.append({
                "eval_regime": "repeated_cluster_5x5",
                "feature_set": set_name,
                "model": model_name,
                "n_folds": len(mdf),
                "auroc_mean": mdf["auroc"].mean(),
                "auroc_std": mdf["auroc"].std(),
                "seed_std": mdf.groupby("seed")["auroc"].mean().std(),
                "auprc_mean": mdf["auprc"].mean(),
                "auprc_std": mdf["auprc"].std(),
                "mcc_mean": mdf["mcc"].mean(),
                "mcc_std": mdf["mcc"].std(),
            })

    # 2) Controlled Username-Grouped 5-Fold CV (unseen submitters/teams)
    if "username" in df_advanced_clean.columns:
        user_groups = df_advanced_clean["username"].fillna("__MISSING__").astype(str).to_numpy()
        if len(np.unique(user_groups)) >= 5:
            user_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            user_splits = []
            for f, (tr_idx, va_idx) in enumerate(user_sgkf.split(X_sets["seq_only_28"], y, user_groups)):
                assert set(user_groups[tr_idx]).isdisjoint(set(user_groups[va_idx]))
                if y.iloc[tr_idx].nunique() == 2 and y.iloc[va_idx].nunique() == 2:
                    user_splits.append((f, tr_idx, va_idx))

            for set_name in FEATURE_SETS:
                X_cur = X_sets[set_name]
                for model_name in ["logreg", "catboost"]:
                    recs = []
                    for f, tr_idx, va_idx in user_splits:
                        _, m = train_eval(
                            model_name=model_name,
                            x_train=X_cur.iloc[tr_idx],
                            y_train=y.iloc[tr_idx],
                            x_val=X_cur.iloc[va_idx],
                            y_val=y.iloc[va_idx],
                            params=V05_MODELS[model_name],
                            verbose=False,
                            early_stopping_rounds=None,
                        )
                        recs.append(m)

                    mdf = pd.DataFrame(recs)
                    v05_summary_rows.append({
                        "eval_regime": "username_5fold",
                        "feature_set": set_name,
                        "model": model_name,
                        "n_folds": len(mdf),
                        "auroc_mean": mdf["auroc"].mean(),
                        "auroc_std": mdf["auroc"].std(),
                        "seed_std": np.nan,
                        "auprc_mean": mdf["auprc"].mean(),
                        "auprc_std": mdf["auprc"].std(),
                        "mcc_mean": mdf["mcc"].mean(),
                        "mcc_std": mdf["mcc"].std(),
                    })

    # 3) Leave-One-Length-Regime-Out (unseen scaffold length ranges)
    seq_lens = df_advanced_clean["sequence"].str.len()
    len_bucket = pd.cut(
        seq_lens,
        bins=[0, 80, 160, np.inf],
        labels=["short_<=80", "med_81-160", "long_>160"],
    ).astype(str)

    ood_rows = []
    for set_name in FEATURE_SETS:
        X_cur = X_sets[set_name]
        for model_name in ["logreg", "catboost"]:
            recs = []
            for hold_bucket in ["short_<=80", "med_81-160", "long_>160"]:
                va_mask = (len_bucket == hold_bucket).to_numpy()
                tr_idx, va_idx = np.where(~va_mask)[0], np.where(va_mask)[0]
                if y.iloc[tr_idx].nunique() < 2 or y.iloc[va_idx].nunique() < 2:
                    continue
                _, m = train_eval(
                    model_name=model_name,
                    x_train=X_cur.iloc[tr_idx],
                    y_train=y.iloc[tr_idx],
                    x_val=X_cur.iloc[va_idx],
                    y_val=y.iloc[va_idx],
                    params=V05_MODELS[model_name],
                    verbose=False,
                    early_stopping_rounds=None,
                )
                recs.append(m)
                ood_rows.append({
                    "feature_set": set_name,
                    "model": model_name,
                    "holdout": hold_bucket,
                    "n_val": len(va_idx),
                    "n_pos": int(y.iloc[va_idx].sum()),
                    "auroc": round(m["auroc"], 4),
                    "auprc": round(m["auprc"], 4),
                    "mcc": round(m["mcc"], 4),
                })

            mdf = pd.DataFrame(recs)
            v05_summary_rows.append({
                "eval_regime": "length_regime_ood",
                "feature_set": set_name,
                "model": model_name,
                "n_folds": len(mdf),
                "auroc_mean": mdf["auroc"].mean(),
                "auroc_std": mdf["auroc"].std(),
                "seed_std": np.nan,
                "auprc_mean": mdf["auprc"].mean(),
                "auprc_std": mdf["auprc"].std(),
                "mcc_mean": mdf["mcc"].mean(),
                "mcc_std": mdf["mcc"].std(),
            })

    df_v05_summary = pd.DataFrame(v05_summary_rows).round(4)
    print("\n==================== v0.5 BENCHMARK SUMMARY ====================")
    print(df_v05_summary.to_string(index=False))

    print("\n==================== v0.5 LENGTH REGIME OOD PER BUCKET ====================")
    print(pd.DataFrame(ood_rows).to_string(index=False))

    os.makedirs("outputs", exist_ok=True)
    df_v05_summary.to_csv("outputs/v0.5_benchmark_results.csv", index=False)




    if RUN_LEGACY_NESTED_CV:
        X = X_sets["seq_only_28"]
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



        # 10 learning rates from 0.01 to 0.20 (step ≈ 0.021)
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
        
        
        
if __name__ == "__main__":
    main()