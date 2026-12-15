from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold


def make_cluster_splits(X, y, groups, n_splits=5):
    sgkf = StratifiedGroupKFold(n_splits=n_splits,
                                            shuffle=True,
                                            random_state=42)

    return list(sgkf.split(X, y, groups))



def cluster_sequences(sequences, threshold=0.5):
    count_vectorizer = CountVectorizer(analyzer='char',
                                       ngram_range=(3, 3),
                                        binary=True,
                                        lowercase=False)
    
    
    
    X = count_vectorizer.fit_transform(sequences)
    
    
    sim_matrix = cosine_similarity(X)
    
    adj = sim_matrix >= threshold
    
    n_clusters, cluster_ids = connected_components(adj, directed=False)

    return cluster_ids

