"""Base clustering dan metrik evaluasi (Bab 4.4).

Langkah 10: evaluasi metrik dan K-Means. Gower K-Medoids dan K-Prototypes menyusul.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

RANDOM_STATE = 42
K_RANGE = range(2, 11)


def evaluate_labels(X, labels):
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return {"Silhouette": np.nan, "DBI": np.nan, "CHI": np.nan}
    return {
        "Silhouette": silhouette_score(X, labels),
        "DBI": davies_bouldin_score(X, labels),
        "CHI": calinski_harabasz_score(X, labels),
    }


def jalankan_kmeans_baseline(X_encoded, k_range=K_RANGE):
    """K-Means pada X_encoded (19 kolom). Mengembalikan (tabel evaluasi, dict label per K)."""
    hasil, labels_k = [], {}
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(X_encoded)
        labels_k[k] = labels
        hasil.append({"K": k, **evaluate_labels(X_encoded, labels)})
    return pd.DataFrame(hasil), labels_k