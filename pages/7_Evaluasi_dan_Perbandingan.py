import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.evaluasi import tabel_perbandingan
from utils.pipeline import gower_d, pastikan_semua
from utils.ui import setup_page
from utils.visual import fig_perbandingan, ke_excel

setup_page(
    "Evaluasi dan Perbandingan",
    "Perbandingan B1 (tanpa seleksi fitur) dengan S1 sampai S3 (dengan Fuzzy Entropy)",
    bab="Bab 4.5.1 dan 4.5.3",
)


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


pastikan_semua()

base = st.session_state["base"]
fe_s = st.session_state["fe_s"]
rep = st.session_state["fe_rep"]
fe = st.session_state["hasil_fe"]
k_base, k_fe = base["k"], st.session_state["k_fe"]

# Perbandingan
D_b = gower_d(base["X_raw"])
D_s = gower_d(fe["X_fe_raw"])

semua = {"B1 Baseline + Majority": ("B", base["b1"]),
         "S1 FE + Majority": ("S", fe_s["S1"]),
         "S2 FE + Quality": ("S", fe_s["S2"]),
         "S3 FE + Quality-Diversity": ("S", fe_s["S3"])}
tab = tabel_perbandingan(
    semua,
    {"B": base["X_encoded"], "S": rep["X_eval_fe"]},
    {"B": D_b, "S": D_s},
    {"B": base["X_raw"].shape[1], "S": len(fe["selected"])},
    {"B": k_base, "S": k_fe},
)
st.session_state["tabel_perbandingan"] = tab

st.header("Perbandingan akhir B1, S1, S2, S3")
tabel_tampil = pd.DataFrame({
    "Skenario": tab["Skenario"],
    "Fitur": tab["Jumlah Fitur"],
    "K": tab["K"],
    "SC": tab["SC"].map(koma),
    "DBI": tab["DBI"].map(koma),
    "CHI": tab["CHI"].map(lambda v: koma(v, 2)),
    "Cluster terkecil": tab["Cluster Min"],
    "Cluster terbesar": tab["Cluster Max"],
})
kiri, kanan = st.columns([5, 4], gap="large")
with kiri:
    st.dataframe(tabel_tampil, hide_index=True, width="stretch")
    st.caption("Baris B dievaluasi pada 13 fitur (X_encoded), baris S pada fitur terpilih (X_eval_fe). "
               "Selisih antar kelompok adalah indikasi efek seleksi fitur, bukan uji yang setara penuh.")
with kanan:
    st.subheader("Silhouette berbasis jarak Gower (pelengkap)")
    st.dataframe(pd.DataFrame({
        "Skenario": tab["Skenario"],
        "SC Euclidean": tab["SC"].map(koma),
        "SC Gower": tab["SC (Gower)"].map(koma),
        "Kategori (Kaufman & Rousseeuw)": tab["Kategori SC Gower"],
    }), hide_index=True, width="stretch")
    st.caption("Dua ukuran Silhouette ini dilaporkan berdampingan dan tidak boleh dicampur.")

st.subheader("Perbandingan visual")
fig = fig_perbandingan(tab)
st.pyplot(fig)
plt.close(fig)

st.download_button(
    "Unduh tabel perbandingan (Excel)",
    data=ke_excel({"Perbandingan": tabel_tampil}),
    file_name="perbandingan_skenario.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

# Catatan interpretasi
st.subheader("Catatan interpretasi")
s2, s3 = fe_s["S2"], fe_s["S3"]
if (s2 == s3).all():
    st.warning("S2 dan S3 identik pada data ini (lihat halaman Bobot dan Konsensus).")
kecil = tab[(tab["Cluster Min"] < 30) | (tab["Cluster Min"] / len(s2) < 0.01)]
if len(kecil):
    st.warning("Cluster sangat kecil (kurang dari 1% atau kurang dari 30 UMKM): "
               + ", ".join(kecil["Skenario"]))
else:
    s23 = tab[tab["Skenario"].str.startswith(("S2", "S3"))]
    persen = (s23["Cluster Min"] / len(s2)).min() * 100
    st.info("Tidak ada cluster di bawah 1% data atau di bawah 30 UMKM. "
            f"Cluster terkecil S2 dan S3 adalah {koma(persen, 1)}% data.")