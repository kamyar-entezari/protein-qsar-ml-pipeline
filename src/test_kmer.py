import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from clean import basic_clean, advanced_clean



df = pd.read_csv("../data/raw/egfr_binders.csv")
#print(f"Raw data shape: {df.shape}")

df_clean = basic_clean(df)
#print(f"After basic cleaning: {df_clean.shape}")

df_advanced_clean = advanced_clean(df_clean)
#print(f"After advanced cleaning: {df_advanced_clean.shape}")


sequences = df_advanced_clean['sequence']

count_vectorizer = CountVectorizer(analyzer='char', 
                                   ngram_range=(3, 3),
                                   binary=True, 
                                   lowercase=False)


X = count_vectorizer.fit_transform(sequences)
print(f"Feature matrix shape: {X.shape}")


t0 = time.perf_counter()

sim_matrix = cosine_similarity(X)

t1 = time.perf_counter()
print(f"Time taken to compute similarity matrix: {t1 - t0} seconds")


np.fill_diagonal(sim_matrix, 0)

mean_similarities = np.mean(sim_matrix)
max_similarities = np.max(sim_matrix)
percentile_99_similarities = np.percentile(sim_matrix, 99)

print(f"Mean similarity: {mean_similarities}")
print(f"Max similarity: {max_similarities}")
print(f"99th percentile similarity: {percentile_99_similarities}")