"""Transformasi, standarisasi, one-hot, dan Hopkins (Bab 4.3.5 - 4.3.7).

Mengikuti notebook V27b, sel 'Pembentukan Data Clustering' sampai 'Hopkins'.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.cleaning import CLUSTER_TARGETS, NUMERIC_TARGETS

RANDOM_STATE = 42
ENCODED_NUMERIC_TARGETS = ["usia_usaha", "status_usaha", "wilayah_pemasaran"]


def siapkan_data_clustering(df, log):
    """Mengembalikan dict berisi X_raw, X_encoded, num_cols, cat_cols, nama fitur, skewness."""
    R = dict(log["kolom"])
    R["usia_usaha"] = "usia_usaha"

    cols = [R[t] for t in CLUSTER_TARGETS if R.get(t) in df.columns]
    num_cols = [R[t] for t in CLUSTER_TARGETS
                if (t in NUMERIC_TARGETS or t in ENCODED_NUMERIC_TARGETS)
                and R.get(t) in cols]
    cat_cols = [c for c in cols if c not in num_cols]

    X_raw = df[cols].copy()

    fin_cols = [c for c in num_cols if any(k in c for k in ["omset", "biaya", "gaji"])]
    skew_sebelum = X_raw[fin_cols].astype(float).skew()
    for c in fin_cols:
        X_raw[c] = np.log1p(X_raw[c].astype(float).clip(lower=0))
    skew_sesudah = X_raw[fin_cols].astype(float).skew()

    ohe = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    pre = ColumnTransformer(
        [("num", StandardScaler(), num_cols), ("cat", ohe, cat_cols)],
        remainder="drop",
    )
    X_encoded = np.asarray(pre.fit_transform(X_raw))
    nama = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]

    scaler = pre.named_transformers_["num"]
    param = pd.DataFrame({"Variabel": num_cols,
                          "Rata-rata": scaler.mean_,
                          "Simpangan baku": scaler.scale_})

    return {
        "X_raw": X_raw, "X_encoded": X_encoded, "num_cols": num_cols,
        "cat_cols": cat_cols, "nama_fitur": nama, "fin_cols": fin_cols,
        "skew_sebelum": skew_sebelum, "skew_sesudah": skew_sesudah,
        "parameter_standarisasi": param,
    }


def hopkins_statistic(X, sample_ratio=0.1, random_state=RANDOM_STATE):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    m = min(max(1, int(sample_ratio * n)), n - 1)
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(n, size=m, replace=False)
    X_sample = X[sample_idx]
    X_uniform = rng.uniform(X.min(axis=0), X.max(axis=0), size=(m, d))
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    u = nn.kneighbors(X_uniform, n_neighbors=1)[0][:, 0]
    w = nn.kneighbors(X_sample, n_neighbors=2)[0][:, 1]
    return float(u.sum() / (u.sum() + w.sum()))


def hitung_hopkins(X, sample_ratio=0.1, n_ulang=10):
    skor = [hopkins_statistic(X, sample_ratio, RANDOM_STATE + i) for i in range(n_ulang)]
    return {"skor": skor, "rata": float(np.mean(skor)), "std": float(np.std(skor)),
            "m": max(1, int(sample_ratio * len(X)))}