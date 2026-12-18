import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.train import train_eval
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed


#def test_hyperparams(model_name, param_configs, X, y, splits):
#    records = []
#    for config in tqdm(param_configs, desc=f"Tuning {model_name}"):
#
#        train_aurocs = []
#        val_aurocs = []
#        val_auprcs = []
#        val_mccs = []
#        for fold, (train_idx, val_idx) in enumerate(splits):
#            x_train, x_val = X.iloc[train_idx], X.iloc[val_idx]
#            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
#            
#
#            model, val_metrics = train_eval(model_name = model_name,
#                                                x_train = x_train, 
#                                                y_train = y_train, 
#                                                x_val = x_val, 
#                                                y_val = y_val,
#                                                params = config,
#                                                verbose=False)
#            
#            train_probs = model.predict_proba(x_train)[:, 1]
#            train_aurocs.append(roc_auc_score(y_train, train_probs))
#            val_aurocs.append(val_metrics["auroc"])
#            val_auprcs.append(val_metrics["auprc"])
#            val_mccs.append(val_metrics["mcc"])
#            
#        config_metrics = {
#            "model" : model_name,
#            "hyperparams" : config,
#            "train_auroc" : np.mean(train_aurocs),
#            "val_auroc" : np.mean(val_aurocs),
#            "overfit_gap" : np.mean(train_aurocs) - np.mean(val_aurocs),
#            "val_auprc" : np.mean(val_auprcs),
#            "val_mcc" : np.mean(val_mccs),
#        }
#        
#        records.append(config_metrics)
#    df_results = pd.DataFrame(records).sort_values(by="val_auroc", ascending=False)
#    return df_results
#            
            


def _eval_single_config(config, model_name, X, y, splits, groups):
    train_aurocs = []
    val_aurocs = []
    val_auprcs = []
    val_mccs = []

    for train_idx, val_idx in splits:
        x_train, x_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model, val_metrics = train_eval(
            model_name=model_name,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            groups_train=groups[train_idx],
            params=config,
            verbose=False,
            early_stopping_rounds=50
        )

        train_probs = model.predict_proba(x_train)[:, 1]
        train_aurocs.append(roc_auc_score(y_train, train_probs))
        val_aurocs.append(val_metrics["auroc"])
        val_auprcs.append(val_metrics["auprc"])
        val_mccs.append(val_metrics["mcc"])

    return {
        "model": model_name,
        "hyperparams": config,
        "train_auroc": np.mean(train_aurocs),
        "val_auroc": np.mean(val_aurocs),
        "overfit_gap": np.mean(train_aurocs) - np.mean(val_aurocs),
        "val_auprc": np.mean(val_auprcs),
        "val_mcc": np.mean(val_mccs),
    }


def test_hyperparams(model_name, param_configs, X, y, splits, groups, n_jobs=8):
    tasks = (
        delayed(_eval_single_config)(config, model_name, X, y, splits, groups)
        for config in param_configs
    )

    records = list(
        tqdm(
            Parallel(n_jobs=n_jobs, return_as="generator")(tasks),
            total=len(param_configs),
            desc=f"Tuning {model_name}",
        )
    )

    df_results = pd.DataFrame(records).sort_values(by="val_auroc", ascending=False)
    return df_results        