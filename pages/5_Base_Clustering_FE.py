import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.base_fe import jalankan_base_fe, siapkan_fe
from utils.cleaning import bersihkan_data
from utils.fuzzy_entropy import seleksi_fitur_fe
from utils.loader import ambil_data_mentah, angka
from utils.preprocessing import siapkan_data_clustering

st.set_page_config(page_title="Base Clustering FE", layout="wide")


@st.cache_data(show_spinner="Menyiapkan data clustering...")
def siapkan(df_raw):
    df, log = bersihkan_data(df_raw)
    return siapkan_data_clustering(df, log)


@st.cache_data(show_spinner="Menghitung Fuzzy Entropy...")
def hitung_fe(X_raw, k):
    return seleksi_fitur_fe(X_raw, k)


@st.cache_data(show_spinner="Menjalankan tiga base clustering pada K = 2 sampai 10 (sekitar 25 detik)...")
def base_fe(X_fe_raw, X_fe_encoded, X_eval_fe, fe_num_cols, fe_cat_cols):
    return jalankan_base_fe(X_fe_raw, X_fe_encoded, X_eval_fe, fe_num_cols, fe_cat_cols)


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def tampil_model(nama, ev, labels_k, n_data, kunci):
    st.subheader(nama)
    st.dataframe(pd.DataFrame({
        "K": ev["K"],
        "SC": [koma(v) for v in ev["Silhouette"]],
        "DBI": [koma(v) for v in ev["DBI"]],
        "CHI": [koma(v, 2) for v in ev["CHI"]],
    }), hide_index=True, width="stretch")
    k_pilih = st.selectbox("Lihat ukuran cluster untuk K", list(labels_k.keys()),
                           index=0, key=f"kfe_{kunci}")
    ukuran = pd.Series(labels_k[k_pilih]).value_counts().sort_index()
    st.dataframe(pd.DataFrame({
        "Cluster": ukuran.index,
        "Jumlah UMKM": [angka(v) for v in ukuran.values],
        "Persentase": [f"{koma(v / n_data * 100, 1)}%" for v in ukuran.values],
    }), hide_index=True, width="stretch")


st.title("Base Clustering Setelah Fuzzy Entropy")
st.caption("Tiga base clustering pada fitur terpilih, evaluasi pada satu representasi bersama (Bab 4.4.6)")

h = siapkan(ambil_data_mentah())
k_acuan = int(st.session_state.get("k_baseline", 2))
hasil_fe = hitung_fe(h["X_raw"], k_acuan)
st.session_state["hasil_fe"] = hasil_fe

rep = siapkan_fe(h["X_raw"], hasil_fe["selected"], h["num_cols"], h["cat_cols"])

c1, c2, c3 = st.columns(3)
c1.metric("Fitur terpilih", len(hasil_fe["selected"]))
c2.metric("Kolom X_eval_fe (one-hot)", rep["X_eval_fe"].shape[1])
c3.metric("Jumlah UMKM", angka(rep["X_eval_fe"].shape[0]))
st.write("Numerik: " + ", ".join(rep["fe_num_cols"]))
st.write("Kategorikal: " + ", ".join(rep["fe_cat_cols"]))
st.caption("X_eval_fe (StandardScaler pada numerik, One-Hot pada kategorikal) hanya dipakai "
           "untuk menghitung SC, DBI, dan CHI. Proses clustering tiap model memakai "
           "representasinya sendiri.")

hasil = base_fe(rep["X_fe_raw"], rep["X_fe_encoded"], rep["X_eval_fe"],
                rep["fe_num_cols"], rep["fe_cat_cols"])
evals, labels_k, mean_q, k_fe = (hasil["evals"], hasil["labels_k"],
                                 hasil["mean_q"], hasil["k_fe"])
n = rep["X_eval_fe"].shape[0]

tampil_model("K-Means (FE)", evals["K-Means"], labels_k["K-Means"], n, "kmeans")
tampil_model("Gower K-Medoids (FE)", evals["Gower K-Medoids"], labels_k["Gower K-Medoids"], n, "gower")
tampil_model("K-Prototypes (FE)", evals["K-Prototypes"], labels_k["K-Prototypes"], n, "kproto")

st.header("Pemilihan ulang K setelah Fuzzy Entropy")
urut = mean_q.sort_index()
peringkat = mean_q.rank(ascending=False, method="first").astype(int)
st.dataframe(pd.DataFrame({
    "K": urut.index,
    "Mean Quality": [koma(v) for v in urut.values],
    "Peringkat": [int(peringkat[k]) for k in urut.index],
}), hide_index=True, width="stretch")

fig, ax = plt.subplots(figsize=(9, 4))
for nama, ev in evals.items():
    ax.plot(ev["K"], ev["Silhouette"], marker="o", label=nama)
ax.axvline(k_fe, linestyle="--", label=f"K terpilih = {k_fe}")
ax.set_xlabel("K")
ax.set_ylabel("Silhouette")
ax.set_title("Silhouette vs K setelah Fuzzy Entropy")
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

k_base = st.session_state.get("k_baseline")
if k_base is not None and k_base != k_fe:
    st.warning(f"K berubah dari {k_base} (baseline) menjadi {k_fe} setelah Fuzzy Entropy.")
else:
    st.info(f"K tetap {k_fe} setelah fitur direduksi Fuzzy Entropy.")
st.metric("K setelah FE terpilih", k_fe)

# Simpan untuk halaman Bobot, Evaluasi, dan Profil
st.session_state["k_fe"] = k_fe
st.session_state["fe_labels"] = {m: labels_k[m][k_fe] for m in labels_k}
st.session_state["fe_eval"] = evals
st.session_state["fe_rep"] = {
    "X_eval_fe": rep["X_eval_fe"],
    "X_fe_encoded": rep["X_fe_encoded"],
    "fe_num_cols": rep["fe_num_cols"],
    "fe_cat_cols": rep["fe_cat_cols"],
}