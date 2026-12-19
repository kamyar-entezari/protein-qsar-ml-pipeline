import pandas as pd
from xgboost import XGBClassifier
from src.split import make_cluster_splits
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression



def train_eval(model_name:str, 
               x_train, 
               y_train, 
               x_val, 
               y_val, 
               groups_train = None,
               scale_pos_weight = None,
               params = None,
               verbose: bool = True,
               early_stopping_rounds: int = 50):
    
    
    name = model_name.lower()

    if name == "logreg" or early_stopping_rounds is None:
        fold_spw = scale_pos_weight
        if name == "xgboost" and fold_spw is None:
            fold_spw = (y_train == 0).sum() / (y_train == 1).sum()

        model = get_model(model_name, params, fold_spw, early_stopping_rounds=None)
        model.fit(x_train, y_train)
    else:
        if groups_train is None:
            raise ValueError("groups_train is required when early_stopping_rounds is set.")

        inner_splits = make_cluster_splits(x_train, y_train, groups_train, 4)

        trained = False
        
        for fold, (inner_train_idx, inner_val_idx) in enumerate(inner_splits):
            x_inner_train, x_inner_val = x_train.iloc[inner_train_idx], x_train.iloc[inner_val_idx]
            y_inner_train, y_inner_val = y_train.iloc[inner_train_idx], y_train.iloc[inner_val_idx]

            assert set(groups_train[inner_train_idx]).isdisjoint(set(groups_train[inner_val_idx]))

            if y_inner_train.nunique() < 2 or y_inner_val.nunique() < 2:
                continue

            fold_spw = scale_pos_weight
            if name == "xgboost" and fold_spw is None:
                fold_spw = (y_inner_train == 0).sum() / (y_inner_train == 1).sum()

            model = get_model(model_name, params, fold_spw, early_stopping_rounds)

            if name == "catboost":
                model.fit(
                    x_inner_train,
                    y_inner_train,
                    eval_set=(x_inner_val, y_inner_val),
                )

            elif name == "lightgbm":
                model.fit(
                    x_inner_train,
                    y_inner_train,
                    eval_metric="auc",
                    eval_X=x_inner_val, 
                    eval_y=y_inner_val,
                    callbacks=[early_stopping(stopping_rounds=early_stopping_rounds, verbose=False, first_metric_only=True)],
                )

            elif name == "xgboost":
                model.fit(
                    x_inner_train,
                    y_inner_train,
                    eval_set=[(x_inner_val, y_inner_val)],
                    verbose=False,
                )

            trained = True
            break

        if not trained:
            raise ValueError("No valid inner split containing both classes was found.")

    # Evaluate the model on the validation set    
    y_pred_proba = model.predict_proba(x_val)[:, 1]
    metrics = evaluate_predictions(y_val, y_pred_proba)

    # Print the validation AUC score
    
    # Print feature importances
    
    
    if verbose:
        print(f"Validation -> AUROC: {metrics['auroc']:.4f} | AUPRC: {metrics['auprc']:.4f} | MCC: {metrics['mcc']:.4f}")
        if name == "logreg":
            coefs = pd.Series(model.named_steps["clf"].coef_[0], index=x_train.columns)
            top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(10)
            print(f"Top coefficients:\n\n{top_coefs}\n")
        else:
            important_features = model.feature_importances_
            importance_df = pd.Series(important_features, index=x_train.columns)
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


def get_model(model_name: str, 
              params: dict = None, 
              scale_pos_weight: float = 1, 
              early_stopping_rounds : int = None):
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
            "thread_count": 1,
            "allow_writing_files": False
        }
        default_params.update(params)
        
        if early_stopping_rounds is None:
            default_params["early_stopping_rounds"] = None
        else:
            default_params["early_stopping_rounds"] = early_stopping_rounds
        return CatBoostClassifier(**default_params)
    
    
    
    elif name == "lightgbm":
        default_params = {
            "n_estimators": 1000,
            "learning_rate": 0.1,
            "max_depth": -1,
            "class_weight": "balanced",
            "random_state": 42,
            "verbose": -1,
            "n_jobs": 1,
            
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
            "n_jobs": 1,
            
        }
        default_params.update(params)
        
        if early_stopping_rounds is None:
            default_params["early_stopping_rounds"] = None
        else:
            default_params["early_stopping_rounds"] = early_stopping_rounds
        
        return XGBClassifier(**default_params)
    
    
    elif name == "logreg":
        default_params = {
            "C": 0.05,
            "class_weight": "balanced",
            "max_iter": 2000,
            "random_state": 42,
        }
        default_params.update(params)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**default_params)),
        ])

    else:
        raise ValueError(f"Unsupported model_name: {model_name}. Choose from 'catboost', 'lightgbm', 'xgboost', 'logreg'.")
    
