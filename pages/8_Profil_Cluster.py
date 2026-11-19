import pandas as pd
import streamlit as st

from utils.cleaning import bersihkan_data
from utils.loader import ambil_data_mentah, angka

st.set_page_config(page_title="Profil Cluster", layout="wide")


@st.cache_data(show_spinner="Menyiapkan data bersih...")
def data_bersih(df_raw):
    df, log = bersihkan_data(df_raw)
    return df.reset_index(drop=True), log


def fmt(x, d=2):
    """Format angka gaya Indonesia: 9270559.65 menjadi 9.270.559,65."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def cari_kolom(df, log, kunci, kata):
    nama = log["kolom"].get(kunci)
    if nama in df.columns:
        return nama
    for c in df.columns:
        if kata in str(c).lower().replace(" ", "_"):
            return c
    return None


st.title("Profil Cluster")
st.caption("Karakteristik UMKM pada tiap cluster, dihitung dari data bersih asli (Bab 4.6)")

perlu = ["fe_s", "fe_rep", "tabel_perbandingan"]
if any(k not in st.session_state for k in perlu):
    st.warning("Buka dulu halaman Baseline, Base Clustering FE, Bobot dan Konsensus, "
               "dan Evaluasi dan Perbandingan secara berurutan, lalu kembali ke halaman ini.")
    st.stop()

fe_s = st.session_state["fe_s"]
rep = st.session_state["fe_rep"]
tab = st.session_state["tabel_perbandingan"]

df, log = data_bersih(ambil_data_mentah())

# Skenario terbaik menurut Silhouette (seperti notebook), tetapi bisa diganti
tab_s = tab[tab["Skenario"].str.startswith("S")].sort_values("SC", ascending=False)
nama_skenario = {"S1": "S1 FE + Majority", "S2": "S2 FE + Quality", "S3": "S3 FE + Quality-Diversity"}
terbaik = tab_s.iloc[0]["Skenario"]
pilihan = list(nama_skenario.values())
skenario = st.selectbox("Skenario yang diprofilkan", pilihan, index=pilihan.index(terbaik))
st.caption(f"Skenario dengan Silhouette tertinggi: {terbaik}.")
kunci = [k for k, v in nama_skenario.items() if v == skenario][0]
label = pd.Series(fe_s[kunci], name="Cluster")

if len(label) != len(df):
    st.error("Jumlah label tidak sama dengan jumlah baris data bersih. Muat ulang halaman Baseline.")
    st.stop()

prof = df.copy()
prof["Cluster"] = label.values

# Ukuran
uk = prof["Cluster"].value_counts().sort_index()
st.subheader("Ukuran cluster")
st.dataframe(pd.DataFrame({
    "Cluster": uk.index,
    "Jumlah UMKM": [angka(v) for v in uk.values],
    "Persentase": [fmt(v / len(prof) * 100, 2) + "%" for v in uk.values],
}), hide_index=True, width="stretch")
st.caption("Cluster dengan jumlah anggota kecil perlu dibaca sebagai segmen khusus atau pencilan, "
           "bukan segmen utama.")

# Numerik
st.subheader("Variabel numerik")
for col in rep["fe_num_cols"]:
    g = prof.groupby("Cluster")[col].agg(["count", "mean", "median", "min", "max"])
    st.write(col)
    st.dataframe(pd.DataFrame({
        "Cluster": g.index,
        "Jumlah": [angka(v) for v in g["count"]],
        "Rata-rata": [fmt(v) for v in g["mean"]],
        "Median": [fmt(v) for v in g["median"]],
        "Minimum": [fmt(v) for v in g["min"]],
        "Maksimum": [fmt(v) for v in g["max"]],
    }), hide_index=True, width="stretch")

# Kategorikal
st.subheader("Variabel kategorikal (persentase dalam cluster)")
kolom_extra = [c for c in [cari_kolom(df, log, "klasifikasi_usaha", "klasifikasi")] if c]
for col in rep["fe_cat_cols"] + kolom_extra:
    ct = pd.crosstab(prof["Cluster"], prof[col], normalize="index") * 100
    st.write(col)
    out = ct.map(lambda v: fmt(v) + "%")
    out.index.name = "Cluster"
    st.dataframe(out, width="stretch")

kol_ekspor = cari_kolom(df, log, "tujuan_ekspor", "tujuan_ekspor")
if kol_ekspor:
    with st.expander("Tujuan ekspor (10 kategori terbanyak)"):
        top = prof[kol_ekspor].value_counts().head(10).index
        ct = pd.crosstab(prof["Cluster"], prof[kol_ekspor], normalize="index")[top] * 100
        st.dataframe(ct.map(lambda v: fmt(v) + "%"), width="stretch")