import pandas as pd

from src.clean import basic_clean, advanced_clean
from src.features import extract_features
from src.split import make_split
from src.train import train_eval


# Load the raw data
df = pd.read_csv('./data/raw/egfr_binders.csv')

# Clean the data
df_clean = basic_clean(df)
df_advanced_clean = advanced_clean(df_clean)

# Extract features and target variable
X = extract_features(df_advanced_clean)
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