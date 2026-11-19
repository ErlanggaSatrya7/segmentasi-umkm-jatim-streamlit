"""K-Prototypes baseline (Bab 4.4), disalin dari notebook V27b (Bab 5)."""
import numpy as np
import pandas as pd
from kmodes.kprototypes import KPrototypes

from utils.clustering import RANDOM_STATE, K_RANGE, evaluate_labels

# Urutan percobaan inisialisasi, sama dengan notebook
PERCOBAAN_INIT = [
    ("Cao", 5, RANDOM_STATE),
    ("random", 10, RANDOM_STATE),
    ("random", 15, RANDOM_STATE + 1),
    ("random", 20, RANDOM_STATE + 2),
]


def siapkan_kproto(X_raw, num_cols, cat_cols):
    """Numerik apa adanya (setelah log1p, tanpa scaling), kategorikal sebagai kategori."""
    X = X_raw.copy()
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float64)
        if X[c].isna().any():
            med = X[c].median()
            X[c] = X[c].fillna(0.0 if pd.isna(med) else float(med))
    for c in cat_cols:
        X[c] = X[c].astype("object").where(X[c].notna(), "Tidak Diketahui")
    cat_idx = [X.columns.get_loc(c) for c in cat_cols]
    return X.to_numpy(dtype=object), cat_idx


def jalankan_kproto(X_array, cat_idx, k):
    """Satu K. Mengembalikan label, atau None bila semua percobaan inisialisasi gagal."""
    for init, n_init, seed in PERCOBAAN_INIT:
        try:
            model = KPrototypes(n_clusters=k, init=init, n_init=n_init,
                                max_iter=100, random_state=seed, verbose=0)
            return model.fit_predict(X_array, categorical=cat_idx)
        except ValueError:
            continue
    return None


def jalankan_kproto_baseline(X_raw, X_encoded, num_cols, cat_cols, k_range=K_RANGE):
    X_array, cat_idx = siapkan_kproto(X_raw, num_cols, cat_cols)
    hasil, labels_k = [], {}
    for k in k_range:
        labels = jalankan_kproto(X_array, cat_idx, k)
        if labels is None:
            hasil.append({"K": k, "Silhouette": np.nan, "DBI": np.nan, "CHI": np.nan})
            continue
        labels_k[k] = labels
        hasil.append({"K": k, **evaluate_labels(X_encoded, labels)})
    return pd.DataFrame(hasil), labels_k