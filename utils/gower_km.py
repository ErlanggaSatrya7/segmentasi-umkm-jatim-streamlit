"""Gower K-Medoids (Bab 4.4), disalin dari notebook V27b (Bab 5, helper Gower)."""
import gower
import numpy as np
import pandas as pd

from utils.clustering import RANDOM_STATE, K_RANGE, evaluate_labels


def prepare_gower_data(X):
    """Numerik -> float64, kategorikal -> object, missing ditangani."""
    X_gower = X.reset_index(drop=True).copy()
    for col in X_gower.columns:
        if pd.api.types.is_numeric_dtype(X_gower[col].dtype):
            X_gower[col] = pd.to_numeric(X_gower[col], errors="coerce").astype(np.float64)
            if X_gower[col].isna().any():
                med = X_gower[col].median()
                if pd.isna(med):
                    med = 0.0
                X_gower[col] = X_gower[col].fillna(float(med))
            X_gower[col] = X_gower[col].astype(np.float64)
        else:
            X_gower[col] = (X_gower[col].astype("object")
                            .where(X_gower[col].notna(), "Tidak Diketahui"))
    return X_gower


def gower_kmedoids(X, k, max_iter=50, random_state=RANDOM_STATE, D=None):
    """K-Medoids berbasis jarak Gower. Mengembalikan (labels, medoids, D)."""
    X_df = prepare_gower_data(X)
    n = len(X_df)
    if n == 0:
        raise ValueError("Data Gower kosong.")
    if k < 2:
        raise ValueError("K minimal adalah 2.")
    if k >= n:
        raise ValueError(f"K={k} tidak valid. Jumlah data = {n}.")

    if D is None:
        cat_features = [not pd.api.types.is_numeric_dtype(X_df[c].dtype) for c in X_df.columns]
        D = np.asarray(gower.gower_matrix(X_df, cat_features=np.asarray(cat_features, dtype=bool)),
                       dtype=np.float64)
    if D.shape != (n, n):
        raise ValueError(f"Ukuran Gower distance {D.shape} tidak sesuai ({n}, {n}).")

    rng = np.random.default_rng(random_state)
    DIST_EPS = 1e-12
    unique_profile_idx = np.flatnonzero(~X_df.duplicated().to_numpy())
    if len(unique_profile_idx) < k:
        raise ValueError(f"K={k} tidak valid: hanya ada {len(unique_profile_idx)} profil unik.")

    medoids = np.sort(rng.choice(unique_profile_idx, size=k, replace=False))

    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)
        new_medoids = medoids.copy()
        for cid in range(k):
            members = np.where(labels == cid)[0]
            if len(members) == 0:
                continue
            costs = D[np.ix_(members, members)].sum(axis=1)
            new_medoids[cid] = members[np.argmin(costs)]
        new_medoids = np.unique(new_medoids)
        if len(new_medoids) < k:
            candidates = np.setdiff1d(np.arange(n), new_medoids)
            candidates = candidates[D[np.ix_(candidates, new_medoids)].min(axis=1) > DIST_EPS]
            extra = rng.choice(candidates, size=k - len(new_medoids), replace=False)
            new_medoids = np.sort(np.concatenate([new_medoids, extra]))
        else:
            new_medoids = np.sort(new_medoids)
        if np.array_equal(medoids, new_medoids):
            medoids = new_medoids
            break
        medoids = new_medoids

    labels = np.argmin(D[:, medoids], axis=1).astype(int)
    return labels, medoids, D


def jalankan_gower_baseline(X_raw, X_encoded, k_range=K_RANGE):
    """Gower K-Medoids pada X_raw (13 fitur). Matriks Gower dihitung sekali untuk semua K."""
    X_in = prepare_gower_data(X_raw)
    hasil, labels_k, D = [], {}, None
    for k in k_range:
        labels, medoids, D = gower_kmedoids(X_in, k, random_state=RANDOM_STATE, D=D)
        labels_k[k] = labels
        hasil.append({"K": k, **evaluate_labels(X_encoded, labels)})
    return pd.DataFrame(hasil), labels_k