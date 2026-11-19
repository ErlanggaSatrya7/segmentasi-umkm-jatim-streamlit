"""Fuzzy Entropy dan seleksi fitur (Bab 4.5), disalin dari notebook V27b bab 14."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

RANDOM_STATE = 42
FE_EPS = 1e-12


def fuzzy_membership_1d(values, k, fuzzifier=2.0, max_iter=100):
    """Fuzzy C-Means 1D untuk satu indikator. Mengembalikan membership (n x k)."""
    x = np.asarray(values, dtype=float).reshape(-1)
    n = len(x)
    if n == 0:
        raise ValueError("Feature kosong.")
    if np.allclose(x, x[0]):
        U = np.zeros((n, k), dtype=float)
        U[:, 0] = 1.0
        return U

    rng = np.random.default_rng(RANDOM_STATE)
    U = rng.random((n, k))
    U = U / U.sum(axis=1, keepdims=True)
    m = float(fuzzifier)

    for _ in range(max_iter):
        U_m = U ** m
        centers = (U_m * x[:, None]).sum(axis=0) / (U_m.sum(axis=0) + FE_EPS)
        distance = np.abs(x[:, None] - centers[None, :]) + FE_EPS
        power = 2.0 / (m - 1.0)
        ratio = distance[:, :, None] / distance[:, None, :]
        U_new = 1.0 / (ratio ** power).sum(axis=2)
        if np.max(np.abs(U_new - U)) < 1e-7:
            U = U_new
            break
        U = U_new
    return U


def encode_feature_for_fe(series):
    """Satu indikator menjadi angka 0..1 (hanya untuk tahap seleksi fitur)."""
    s = series.copy()
    if pd.api.types.is_numeric_dtype(s.dtype):
        x = pd.to_numeric(s, errors="coerce").astype(float)
        x = x.fillna(x.median() if pd.notna(x.median()) else 0.0)
    else:
        s = s.astype(str).fillna("Tidak Diketahui")
        codes, _ = pd.factorize(s, sort=True)
        x = pd.Series(codes, index=s.index, dtype=float)
    arr = x.to_numpy(dtype=float).reshape(-1, 1)
    return MinMaxScaler().fit_transform(arr).reshape(-1)


def compute_fuzzy_entropy(U):
    """H = mean[-(u log u + (1-u) log(1-u))] / log 2 (Vommi & Battula, 2023, Eq. 13)."""
    U = np.clip(np.asarray(U, dtype=float), FE_EPS, 1.0 - FE_EPS)
    shannon = -(U * np.log(U) + (1.0 - U) * np.log(1.0 - U))
    return float(shannon.mean() / np.log(2.0))


def seleksi_fitur_fe(X_raw, k):
    """Fuzzy Entropy per fitur dan seleksi (biner = fitur inti, median untuk non-biner).

    Mengembalikan dict: tabel, selected, removed, binary, threshold, X_fe_raw.
    """
    baris = []
    for fitur in X_raw.columns:
        x = encode_feature_for_fe(X_raw[fitur])
        U = fuzzy_membership_1d(x, k=k, fuzzifier=2.0, max_iter=100)
        e = compute_fuzzy_entropy(U)
        baris.append({"Feature": fitur, "Fuzzy Entropy": e, "Informativeness": 1.0 - e})
    tabel = pd.DataFrame(baris)
    tabel["Entropy Rank"] = tabel["Fuzzy Entropy"].rank(method="min", ascending=True).astype(int)
    tabel["Informativeness Rank"] = (tabel["Informativeness"]
                                     .rank(method="min", ascending=False).astype(int))

    binary = [f for f in X_raw.columns if X_raw[f].nunique(dropna=True) == 2]
    tabel["Tipe Fitur"] = np.where(tabel["Feature"].isin(binary),
                                   "Biner (fitur inti)", "Non-biner (diseleksi FE)")

    nb = ~tabel["Feature"].isin(binary)
    threshold = float(tabel.loc[nb, "Informativeness"].median())
    tabel["Selected?"] = tabel["Feature"].isin(binary) | (tabel["Informativeness"] > threshold)

    selected = [f for f in X_raw.columns
                if bool(tabel.loc[tabel["Feature"] == f, "Selected?"].iloc[0])]
    if len(selected) < 2:  # guard clause
        selected = tabel.sort_values("Informativeness", ascending=False).head(2)["Feature"].tolist()
        tabel["Selected?"] = tabel["Feature"].isin(selected)
    removed = [f for f in X_raw.columns if f not in selected]

    return {"tabel": tabel, "selected": selected, "removed": removed, "binary": binary,
            "threshold": threshold, "X_fe_raw": X_raw[selected].copy()}