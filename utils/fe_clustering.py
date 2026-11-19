"""Base clustering setelah Fuzzy Entropy (Bab 4.5), dari notebook V27b bab 15."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from utils.clustering import RANDOM_STATE, K_RANGE, evaluate_labels
from utils.gower_km import jalankan_gower_baseline
from utils.kproto import jalankan_kproto_baseline


def siapkan_representasi_fe(X_fe_raw, num_cols_all):
    """X_fe_encoded (untuk K-Means) dan X_eval_fe (representasi evaluasi bersama)."""
    fe_num = [c for c in X_fe_raw.columns if c in num_cols_all]
    fe_cat = [c for c in X_fe_raw.columns if c not in fe_num]

    enc = pd.DataFrame(index=X_fe_raw.index)
    for c in fe_num:
        s = pd.to_numeric(X_fe_raw[c], errors="coerce").astype(float)
        med = s.median()
        enc[c] = s.fillna(0.0 if pd.isna(med) else float(med))
    for c in fe_cat:
        s = X_fe_raw[c].astype("string").fillna("Tidak Diketahui")
        codes, _ = pd.factorize(s.astype(str), sort=True)
        enc[c] = codes.astype(float)
    X_fe_encoded = MinMaxScaler().fit_transform(enc)

    ohe = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    pre = ColumnTransformer([("num", StandardScaler(), fe_num), ("cat", ohe, fe_cat)],
                            remainder="drop")
    X_eval_fe = np.asarray(pre.fit_transform(X_fe_raw))
    return {"fe_num_cols": fe_num, "fe_cat_cols": fe_cat,
            "X_fe_encoded": X_fe_encoded, "X_eval_fe": X_eval_fe,
            "nama_eval": [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]}


def jalankan_kmeans_fe(X_fe_encoded, X_eval_fe, k_range=K_RANGE):
    """K-Means pada X_fe_encoded, dievaluasi pada X_eval_fe."""
    hasil, labels_k = [], {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit_predict(X_fe_encoded)
        labels_k[k] = labels
        hasil.append({"K": k, **evaluate_labels(X_eval_fe, labels)})
    return pd.DataFrame(hasil), labels_k


def jalankan_base_fe(X_fe_raw, rep):
    """Tiga base clustering FE pada K = 2..10. Mengembalikan dict {model: (eval, labels_k)}."""
    X_eval = rep["X_eval_fe"]
    return {
        "K-Means": jalankan_kmeans_fe(rep["X_fe_encoded"], X_eval),
        "Gower K-Medoids": jalankan_gower_baseline(X_fe_raw, X_eval),
        "K-Prototypes": jalankan_kproto_baseline(X_fe_raw, X_eval,
                                                 rep["fe_num_cols"], rep["fe_cat_cols"]),
    }