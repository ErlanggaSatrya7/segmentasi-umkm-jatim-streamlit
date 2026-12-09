"""Seluruh tahapan penelitian dalam satu tempat.

Fungsi ber-cache di sini dipakai bersama oleh halaman Baseline, Fuzzy Entropy,
Base Clustering FE, dan tombol "Hitung seluruh tahapan", sehingga perhitungan
yang sama tidak diulang.
"""
import pandas as pd
import streamlit as st

from utils.base_fe import jalankan_base_fe, siapkan_fe
from utils.cleaning import bersihkan_data
from utils.clustering import jalankan_kmeans_baseline
from utils.ensemble import bentuk_b1
from utils.evaluasi import matriks_gower, tabel_perbandingan
from utils.fuzzy_entropy import seleksi_fitur_fe
from utils.gower_km import jalankan_gower_baseline
from utils.kproto import jalankan_kproto_baseline
from utils.loader import ambil_data_mentah
from utils.preprocessing import siapkan_data_clustering
from utils.quality import pilih_k
from utils.skenario import (hitung_bobot, sejajarkan_fe, tabel_diversity,
                            tabel_quality, weighted_vote)

KUNCI = ["k_baseline", "b1", "base", "hasil_fe", "k_fe", "fe_labels", "fe_eval",
         "fe_rep", "fe_aligned", "fe_bobot", "fe_s", "tabel_perbandingan"]


@st.cache_data(show_spinner="Menyiapkan data clustering...")
def siapkan(df_raw):
    df, log = bersihkan_data(df_raw)
    return siapkan_data_clustering(df, log)


@st.cache_data(show_spinner="Menjalankan K-Means pada K = 2 sampai 10...")
def kmeans_baseline(X):
    return jalankan_kmeans_baseline(X)


@st.cache_data(show_spinner="Menjalankan Gower K-Medoids pada K = 2 sampai 10...")
def gower_baseline(X_raw, X_encoded):
    return jalankan_gower_baseline(X_raw, X_encoded)


@st.cache_data(show_spinner="Menjalankan K-Prototypes pada K = 2 sampai 10 (sekitar 20 detik)...")
def kproto_baseline(X_raw, X_encoded, num_cols, cat_cols):
    return jalankan_kproto_baseline(X_raw, X_encoded, num_cols, cat_cols)


@st.cache_data(show_spinner="Menghitung Fuzzy Entropy...")
def hitung_fe(X_raw, k):
    return seleksi_fitur_fe(X_raw, k)


@st.cache_data(show_spinner="Menjalankan tiga base clustering pada K = 2 sampai 10 (sekitar 25 detik)...")
def base_fe(X_fe_raw, X_fe_encoded, X_eval_fe, fe_num_cols, fe_cat_cols):
    return jalankan_base_fe(X_fe_raw, X_fe_encoded, X_eval_fe, fe_num_cols, fe_cat_cols)


@st.cache_data(show_spinner="Menghitung jarak Gower...")
def gower_d(X):
    return matriks_gower(X)


def _tanda(df_raw) -> str:
    try:
        return str(int(pd.util.hash_pandas_object(df_raw.astype(str), index=True).sum()))
    except Exception:
        return f"{df_raw.shape}"


def jalankan_semua(df_raw=None):
    """Jalankan Baseline, Fuzzy Entropy, Base Clustering FE, Bobot, dan Evaluasi, lalu simpan ke session_state."""
    if df_raw is None:
        df_raw = ambil_data_mentah()
    ss = st.session_state

    # Baseline dan Ensemble B1
    h = siapkan(df_raw)
    X = h["X_encoded"]
    ev_km, lab_km = kmeans_baseline(X)
    ev_gw, lab_gw = gower_baseline(h["X_raw"], X)
    ev_kp, lab_kp = kproto_baseline(h["X_raw"], X, h["num_cols"], h["cat_cols"])
    _, _, k_baseline = pilih_k(
        {"K-Means": ev_km, "Gower K-Medoids": ev_gw, "K-Prototypes": ev_kp},
        {"K-Means": lab_km, "Gower K-Medoids": lab_gw, "K-Prototypes": lab_kp},
    )
    b1 = bentuk_b1(lab_km[k_baseline], lab_gw[k_baseline], lab_kp[k_baseline])
    ss["k_baseline"] = k_baseline
    ss["b1"] = b1
    ss["base"] = {
        "k": k_baseline,
        "labels": {"K-Means": lab_km[k_baseline],
                   "Gower K-Medoids": lab_gw[k_baseline],
                   "K-Prototypes": lab_kp[k_baseline]},
        "X_encoded": X, "X_raw": h["X_raw"], "b1": b1["konsensus"],
    }

    # Fuzzy Entropy dan base clustering FE
    hasil_fe = hitung_fe(h["X_raw"], int(k_baseline))
    ss["hasil_fe"] = hasil_fe
    rep = siapkan_fe(h["X_raw"], hasil_fe["selected"], h["num_cols"], h["cat_cols"])
    hasil = base_fe(rep["X_fe_raw"], rep["X_fe_encoded"], rep["X_eval_fe"],
                    rep["fe_num_cols"], rep["fe_cat_cols"])
    evals, labels_k, k_fe = hasil["evals"], hasil["labels_k"], hasil["k_fe"]
    ss["k_fe"] = k_fe
    ss["fe_labels"] = {m: labels_k[m][k_fe] for m in labels_k}
    ss["fe_eval"] = evals
    ss["fe_rep"] = {"X_eval_fe": rep["X_eval_fe"], "X_fe_encoded": rep["X_fe_encoded"],
                    "fe_num_cols": rep["fe_num_cols"], "fe_cat_cols": rep["fe_cat_cols"]}

    # Bobot dan konsensus S1 sampai S3
    aligned, _ = sejajarkan_fe(ss["fe_labels"])
    qt = tabel_quality(evals, k_fe)
    _, div = tabel_diversity(aligned)
    bw = hitung_bobot(qt, div)
    b = bw.set_index("Model")
    ss["fe_aligned"] = aligned
    ss["fe_bobot"] = bw
    ss["fe_s"] = {"S1": weighted_vote(aligned, b["S1"].to_dict()),
                  "S2": weighted_vote(aligned, b["S2"].to_dict()),
                  "S3": weighted_vote(aligned, b["S3"].to_dict())}

    # Evaluasi akhir
    fe_s = ss["fe_s"]
    semua = {"B1 Baseline + Majority": ("B", ss["base"]["b1"]),
             "S1 FE + Majority": ("S", fe_s["S1"]),
             "S2 FE + Quality": ("S", fe_s["S2"]),
             "S3 FE + Quality-Diversity": ("S", fe_s["S3"])}
    ss["tabel_perbandingan"] = tabel_perbandingan(
        semua,
        {"B": X, "S": rep["X_eval_fe"]},
        {"B": gower_d(h["X_raw"]), "S": gower_d(hasil_fe["X_fe_raw"])},
        {"B": h["X_raw"].shape[1], "S": len(hasil_fe["selected"])},
        {"B": k_baseline, "S": k_fe},
    )


def pastikan_semua():
    """Pastikan hasil semua tahapan tersedia; hitung otomatis bila belum (atau data berganti)."""
    df_raw = ambil_data_mentah()
    tanda = _tanda(df_raw)
    ss = st.session_state
    if ss.get("_tanda_pipeline") != tanda or any(k not in ss for k in KUNCI):
        with st.spinner("Menjalankan seluruh tahapan penelitian. Pemakaian pertama memerlukan sekitar satu menit..."):
            jalankan_semua(df_raw)
        ss["_tanda_pipeline"] = tanda