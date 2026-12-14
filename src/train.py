from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
import pandas as pd


def train_eval(x_train, y_train, x_val, y_val, iterations=1000, lr=0.1, depth=6, l2_leaf_reg=3, auto_class_weights='Balanced'):
    # Initialize CatBoostClassifier with specified hyperparameters
    model = CatBoostClassifier(iterations = iterations, 
                               learning_rate = lr, 
                               depth = depth, 
                               l2_leaf_reg = l2_leaf_reg, 
                               loss_function = 'Logloss', 
                               eval_metric = 'AUC', 
                               random_seed = 42,
                               verbose = 50,
                               auto_class_weights=auto_class_weights,
                               thread_count=-1)  
    
    
    # Train the model with early stopping
    model.fit(x_train, y_train, eval_set=(x_val, y_val), early_stopping_rounds=50)

    # Evaluate the model on the validation set    
    y_pred_proba = model.predict_proba(x_val)[:, 1]
    auc_score = roc_auc_score(y_val, y_pred_proba)
    
    # Print the validation AUC score
    print(f"Validation roc_auc: {auc_score:.4f}")
    
    # Print feature importances
    important_features = model.feature_importances_
    importance_df = pd.Series(important_features, index=x_train.columns)
    print(f"Feature importances:\n\n{importance_df.sort_values(ascending=False).head(10)}\n")
    
    
    return model, auc_score