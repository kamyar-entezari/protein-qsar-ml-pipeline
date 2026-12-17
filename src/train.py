import pandas as pd
from joblib import Parallel, delayed
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef


def train_eval(model_name:str, x_train, y_train, x_val, y_val, params = None, scale_pos_weight = None, verbose: bool = True):
    name = model_name.lower()
    if scale_pos_weight == None:
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    # Initialize CatBoostClassifier with specified hyperparameters
    model = get_model(model_name, params, scale_pos_weight)
    
    
    if name == "catboost":
        model.fit(x_train, y_train, eval_set=(x_val, y_val), early_stopping_rounds=50)

    elif name == "lightgbm":
        model.fit(
            x_train, y_train,
            eval_set=[(x_val, y_val)],
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)]
            )

    elif name == "xgboost":
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)



    # Evaluate the model on the validation set    
    y_pred_proba = model.predict_proba(x_val)[:, 1]
    metrics = evaluate_predictions(y_val, y_pred_proba)

    # Print the validation AUC score
    
    # Print feature importances
    important_features = model.feature_importances_
    importance_df = pd.Series(important_features, index=x_train.columns)
    
    
    if verbose:
        print(f"Validation -> AUROC: {metrics['auroc']:.4f} | AUPRC: {metrics['auprc']:.4f} | MCC: {metrics['mcc']:.4f}")
        print(f"Feature importances:\n\n{importance_df.sort_values(ascending=False).head(10)}\n")
    
    
    return model, metrics




def evaluate_predictions(y_true, probs):
    
    preds = (probs >= 0.5).astype(int)
    
    auroc_score = roc_auc_score(y_true, probs)
    auprc_score = average_precision_score(y_true, probs)
    mcc_score = matthews_corrcoef(y_true, preds)
    
    metrics = {
    "auroc": auroc_score,
    "auprc": auprc_score,
    "mcc": mcc_score,
    }
    
    return metrics


def get_model(model_name: str, params: dict = None, scale_pos_weight: float = 1):
    params = params.copy() if params else {}
    name = model_name.lower()
    
    if name == "catboost":
        default_params = {
            "iterations": 1000,
            "learning_rate": 0.1,
            "depth": 6,
            "l2_leaf_reg": 3,
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "random_seed": 42,
            "verbose": 0,
            "auto_class_weights": "Balanced",
            "thread_count": 2,
        }
        default_params.update(params)
        return CatBoostClassifier(**default_params)
    
    elif name == "lightgbm":
        default_params = {
            "n_estimators": 1000,
            "learning_rate": 0.1,
            "max_depth": -1,
            "class_weight": "balanced",
            "random_state": 42,
            "verbose": -1,
            "n_jobs": 2,
            "eval_metric" : "auc"
        }
        default_params.update(params)
        return LGBMClassifier(**default_params)
    
    elif name == "xgboost":
        default_params = {
            "n_estimators": 1000,
            "learning_rate": 0.1,
            "max_depth": 6,
            "eval_metric": "auc",
            "scale_pos_weight": scale_pos_weight,
            "random_state": 42,
            "verbosity": 0,
            "n_jobs": 2,
            "early_stopping_rounds" : 50
        }
        default_params.update(params)
        return XGBClassifier(**default_params)
    
    
    else:
        raise ValueError(f"Unsupported model_name: {model_name}. Choose from 'catboost', 'lightgbm', 'xgboost'.")