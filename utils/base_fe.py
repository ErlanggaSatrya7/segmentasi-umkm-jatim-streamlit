"""Base clustering setelah Fuzzy Entropy dan pemilihan ulang K (Bab 4.5),
dari notebook V27b bab 15 (15.1, 15.1d, 15.1b)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from utils.clustering import K_RANGE, RANDOM_STATE, evaluate_labels
from utils.gower_km import jalankan_gower_baseline
from utils.kproto import jalankan_kproto_baseline
from utils.quality import pilih_k


def siapkan_fe(X_raw, selected, num_cols, cat_cols):
    """Membentuk X_fe_raw, X_fe_encoded (untuk K-Means) dan X_eval_fe (untuk evaluasi)."""
    X_fe_raw = X_raw.loc[:, selected].copy()
    fe_num_cols = [c for c in selected if c in num_cols]
    fe_cat_cols = [c for c in selected if c in cat_cols]

    # Representasi K-Means: numerik apa adanya, kategori -> kode factorize, lalu MinMax
    num_df = pd.DataFrame(index=X_fe_raw.index)
    for c in fe_num_cols:
        s = pd.to_numeric(X_fe_raw[c], errors="coerce").astype(float)
        med = s.median()
        num_df[c] = s.fillna(0.0 if pd.isna(med) else float(med))
    for c in fe_cat_cols:
        s = X_fe_raw[c].astype("string").fillna("Tidak Diketahui")
        codes, _ = pd.factorize(s.astype(str), sort=True)
        num_df[c] = codes.astype(float)
    if num_df.shape[1] < 2:
        raise ValueError("Fitur terpilih kurang dari 2.")
    X_fe_encoded = MinMaxScaler().fit_transform(num_df)

    # Representasi evaluasi bersama: StandardScaler + One-Hot
    ohe = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    pre = ColumnTransformer(
        [("num", StandardScaler(), fe_num_cols), ("cat", ohe, fe_cat_cols)],
        remainder="drop",
    )
    X_eval_fe = np.asarray(pre.fit_transform(X_fe_raw))

    return {
        "X_fe_raw": X_fe_raw, "X_fe_encoded": X_fe_encoded, "X_eval_fe": X_eval_fe,
        "fe_num_cols": fe_num_cols, "fe_cat_cols": fe_cat_cols,
        "nama_eval": [n.split("__", 1)[-1] for n in pre.get_feature_names_out()],
    }


def jalankan_base_fe(X_fe_raw, X_fe_encoded, X_eval_fe, fe_num_cols, fe_cat_cols,
                     k_range=K_RANGE):
    """K-Means, Gower K-Medoids, K-Prototypes pada K = 2..10, dievaluasi di X_eval_fe."""
    # K-Means: clustering di X_fe_encoded, evaluasi di X_eval_fe
    hasil, lab_km = [], {}
    for k in k_range:
        model = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        lab = model.fit_predict(X_fe_encoded)
        lab_km[k] = lab
        hasil.append({"K": k, **evaluate_labels(X_eval_fe, lab)})
    ev_km = pd.DataFrame(hasil)

    ev_gw, lab_gw = jalankan_gower_baseline(X_fe_raw, X_eval_fe)
    ev_kp, lab_kp = jalankan_kproto_baseline(X_fe_raw, X_eval_fe, fe_num_cols, fe_cat_cols)

    evals = {"K-Means": ev_km, "Gower K-Medoids": ev_gw, "K-Prototypes": ev_kp}
    labels_k = {"K-Means": lab_km, "Gower K-Medoids": lab_gw, "K-Prototypes": lab_kp}
    kualitas, mean_q, k_fe = pilih_k(evals, labels_k)
    return {"evals": evals, "labels_k": labels_k, "mean_q": mean_q, "k_fe": k_fe}