import pandas as pd
import streamlit as st

from utils.cleaning import bersihkan_data
from utils.loader import ambil_data_mentah, angka
from utils.preprocessing import hitung_hopkins, siapkan_data_clustering
from utils.ui import setup_page

setup_page(
    "Transformasi dan Hopkins",
    "Transformasi log1p, standarisasi z-score, dan uji clustering tendency",
    bab="Bab 4.3.5 – 4.3.7",
)


@st.cache_data(show_spinner="Menyiapkan data clustering...")
def proses(df_raw):
    df, log = bersihkan_data(df_raw)
    hasil = siapkan_data_clustering(df, log)
    hasil["hopkins"] = hitung_hopkins(hasil["X_encoded"])
    return df, log, hasil


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


df, log, h = proses(ambil_data_mentah())
st.session_state["df_bersih"] = df
st.session_state["hasil_prep"] = h

X = h["X_encoded"]
c1, c2, c3 = st.columns(3)
c1.metric("Variabel", len(h["num_cols"]) + len(h["cat_cols"]))
c2.metric("Kolom setelah encoding", X.shape[1])
c3.metric("Hopkins (rata-rata)", koma(h["hopkins"]["rata"]))

# Skewness
st.subheader("Skewness variabel finansial sebelum dan sesudah log1p")
skew = pd.DataFrame({
    "Variabel": h["fin_cols"],
    "Sebelum log1p": [koma(v, 2) for v in h["skew_sebelum"]],
    "Sesudah log1p": [koma(v, 2) for v in h["skew_sesudah"]],
})
st.dataframe(skew, hide_index=True, width="stretch")

# Parameter standarisasi
st.subheader("Parameter standarisasi (z-score)")
p = h["parameter_standarisasi"].copy()
p["Rata-rata"] = p["Rata-rata"].map(koma)
p["Simpangan baku"] = p["Simpangan baku"].map(koma)
st.dataframe(p, hide_index=True, width="stretch")
st.caption("Simpangan baku populasi, sama dengan StandardScaler.")

# Struktur kolom
st.subheader("Struktur kolom data siap clustering")
n_num = len(h["num_cols"])
n_jk = sum(n.startswith("jenis_kesulitan") for n in h["nama_fitur"])
n_bin = X.shape[1] - n_num - n_jk
struktur = pd.DataFrame({
    "Kelompok": ["Numerik dan ordinal (z-score)", "Biner (0/1)",
                 "Nominal (one-hot)", "Total"],
    "Jumlah kolom": [n_num, n_bin, n_jk, X.shape[1]],
})
st.dataframe(struktur, hide_index=True, width="stretch")
with st.expander("Daftar 19 kolom"):
    st.write(h["nama_fitur"])

# Hopkins
st.subheader("Uji clustering tendency (Hopkins Statistic)")
hp = h["hopkins"]
st.write(f"Sampel {angka(hp['m'])} dari {angka(len(X))} baris (10%), "
         f"diulang {len(hp['skor'])} kali dengan random seed berbeda.")
tabel_h = pd.DataFrame({
    "Iterasi": range(1, len(hp["skor"]) + 1),
    "Hopkins": [koma(s) for s in hp["skor"]],
})
st.dataframe(tabel_h, hide_index=True, width="stretch")
k1, k2 = st.columns(2)
k1.metric("Rata-rata", koma(hp["rata"]))
k2.metric("Simpangan baku", koma(hp["std"]))
st.info(
    "Nilai di atas 0,75 menunjukkan kecenderungan membentuk struktur cluster. "
    "Karena data memuat kolom biner hasil one-hot encoding, nilai ini dibaca sebagai "
    "indikasi awal, bukan jaminan bahwa cluster akan terpisah jelas."
)