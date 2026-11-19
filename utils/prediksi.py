"""Prediksi cluster UMKM baru dengan ensemble penuh (Bab 4.6.2).

Tiga model dilatih ulang pada 8 fitur terpilih dengan parameter yang sama seperti
base_fe.py, lalu dipakai untuk memberi label data baru. Label disejajarkan dengan
Hungarian (referensi K-Means) dan diputuskan lewat voting berbobot.
Masukan baris baru harus berformat X_fe_raw (gaji sudah log1p, status_usaha sudah kode 1-8).
"""
import numpy as np
import pandas as pd
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

from utils.clustering import RANDOM_STATE
from utils.ensemble import hungarian_align
from utils.gower_km import gower_kmedoids, prepare_gower_data
from utils.kproto import PERCOBAAN_INIT, siapkan_kproto
from utils.skenario import weighted_vote

MODEL = ["K-Means", "Gower K-Medoids", "K-Prototypes"]


def _encode_kmeans(X, num_cols, cat_cols, kamus, scaler=None):
    df = pd.DataFrame(index=X.index)
    for c in num_cols:
        df[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in cat_cols:
        df[c] = X[c].astype(str).map(kamus[c]).fillna(-1).astype(float)
    return df, scaler


def latih_model(X_fe_raw, num_cols, cat_cols, k=2):
    """Melatih tiga model dan menyimpan semua parameter untuk prediksi."""
    X = X_fe_raw.reset_index(drop=True)

    # K-Means: kode kategori (urut alfabet), MinMax, lalu KMeans
    kamus = {c: {v: i for i, v in enumerate(sorted(X[c].astype(str).unique()))}
             for c in cat_cols}
    df, _ = _encode_kmeans(X, num_cols, cat_cols, kamus)
    df = df.fillna(df.median())
    scaler = MinMaxScaler().fit(df.to_numpy())
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
    lab_km = km.fit_predict(scaler.transform(df.to_numpy()))

    # Gower K-Medoids: simpan medoid dan rentang numerik dari data latih
    Xg = prepare_gower_data(X)
    lab_gw, medoids, _ = gower_kmedoids(Xg, k, random_state=RANDOM_STATE)
    rentang = {c: float(Xg[c].max() - Xg[c].min()) for c in num_cols}

    # K-Prototypes: urutan percobaan inisialisasi sama dengan kproto.py
    arr, cat_idx = siapkan_kproto(X, num_cols, cat_cols)
    kp, lab_kp = None, None
    for init, n_init, seed in PERCOBAAN_INIT:
        try:
            kp = KPrototypes(n_clusters=k, init=init, n_init=n_init,
                             max_iter=100, random_state=seed, verbose=0)
            lab_kp = kp.fit_predict(arr, categorical=cat_idx)
            break
        except ValueError:
            kp = None
    if kp is None:
        raise RuntimeError("K-Prototypes gagal dilatih.")

    # Pemetaan Hungarian ke K-Means
    _, map_gw, _ = hungarian_align(lab_km, lab_gw)
    _, map_kp, _ = hungarian_align(lab_km, lab_kp)

    return {
        "kolom": list(X.columns), "num_cols": num_cols, "cat_cols": cat_cols,
        "kamus": kamus, "scaler": scaler, "kmeans": km,
        "gower_medoid": Xg.iloc[medoids].reset_index(drop=True), "gower_rentang": rentang,
        "kproto": kp, "cat_idx": cat_idx,
        "map": {"Gower K-Medoids": map_gw, "K-Prototypes": map_kp},
        "label_latih": {"K-Means": lab_km, "Gower K-Medoids": lab_gw, "K-Prototypes": lab_kp},
    }


def _jarak_gower(Xg, M, rentang, num_cols, cat_cols):
    """Jarak Gower baris Xg ke tiap medoid M (n x k), bobot fitur sama."""
    n, k = len(Xg), len(M)
    D = np.zeros((n, k))
    for j in range(k):
        total = np.zeros(n)
        for c in num_cols:
            r = rentang[c] if rentang[c] > 0 else 1.0
            total += np.abs(Xg[c].to_numpy(float) - float(M.loc[j, c])) / r
        for c in cat_cols:
            total += (Xg[c].astype(str).to_numpy() != str(M.loc[j, c])).astype(float)
        D[:, j] = total / (len(num_cols) + len(cat_cols))
    return D


def prediksi(model, X_baru, bobot):
    """X_baru: DataFrame berkolom sama dengan X_fe_raw. bobot: {model: bobot}.

    Mengembalikan dict: suara_mentah, suara_selaras, akhir (array label).
    """
    X = X_baru[model["kolom"]].reset_index(drop=True)
    nc, cc = model["num_cols"], model["cat_cols"]

    df, _ = _encode_kmeans(X, nc, cc, model["kamus"])
    lab_km = model["kmeans"].predict(model["scaler"].transform(df.to_numpy()))

    Xg = prepare_gower_data(X)
    D = _jarak_gower(Xg, model["gower_medoid"], model["gower_rentang"], nc, cc)
    lab_gw = np.argmin(D, axis=1)

    arr, _ = siapkan_kproto(X, nc, cc)
    lab_kp = model["kproto"].predict(arr, categorical=model["cat_idx"])

    mentah = {"K-Means": lab_km, "Gower K-Medoids": lab_gw, "K-Prototypes": lab_kp}
    selaras = {"K-Means": np.asarray(lab_km, dtype=int)}
    for m in ["Gower K-Medoids", "K-Prototypes"]:
        mp = model["map"][m]
        selaras[m] = np.array([mp.get(x, x) for x in mentah[m]], dtype=int)
    akhir = weighted_vote(selaras, bobot)
    return {"suara_mentah": mentah, "suara_selaras": selaras, "akhir": akhir}