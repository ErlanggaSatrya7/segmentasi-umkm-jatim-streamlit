import pandas as pd
import streamlit as st

from utils.evaluasi import (baseline_berbobot, kategori_silhouette, matriks_gower,
                            tabel_perbandingan)

st.set_page_config(page_title="Evaluasi dan Perbandingan", layout="wide")


@st.cache_data(show_spinner="Menghitung jarak Gower...")
def gower_d(X):
    return matriks_gower(X)


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


st.title("Evaluasi dan Perbandingan Akhir")
st.caption("B1 sampai B3 (tanpa seleksi fitur) dan S1 sampai S3 (dengan Fuzzy Entropy), Bab 4.5")

perlu = ["base", "fe_s", "fe_rep", "hasil_fe", "k_fe"]
if any(k not in st.session_state for k in perlu):
    st.warning("Buka dulu halaman Baseline, Base Clustering FE, dan Bobot dan Konsensus "
               "secara berurutan, lalu kembali ke halaman ini.")
    st.stop()

base = st.session_state["base"]
fe_s = st.session_state["fe_s"]
rep = st.session_state["fe_rep"]
fe = st.session_state["hasil_fe"]
k_base, k_fe = base["k"], st.session_state["k_fe"]

# B1 sampai B3
lab_b, bobot_b, sama_b = baseline_berbobot(base["labels"], base["X_encoded"], k_base)

st.header("Bobot baseline B1, B2, B3")
st.write("Rumus sama persis dengan S1, S2, S3. Bedanya hanya masukan: tiga base clustering "
         "pada 13 fitur tanpa seleksi fitur.")
st.dataframe(pd.DataFrame({
    "Model": bobot_b["Model"],
    "Quality": bobot_b["Quality"].map(koma),
    "Diversity": bobot_b["Diversity"].map(koma),
    "B1 Majority": bobot_b["S1"].map(koma),
    "B2 Quality": bobot_b["S2"].map(koma),
    "B3 Quality-Diversity": bobot_b["S3"].map(koma),
}), hide_index=True, width="stretch")

if not (lab_b["B1 Baseline + Majority"] == base["b1"]).all():
    st.error("B1 di halaman ini tidak sama dengan B1 di halaman Baseline. Periksa kode.")

# Perbandingan
D_b = gower_d(base["X_raw"])
D_s = gower_d(fe["X_fe_raw"])

semua = {n: ("B", l) for n, l in lab_b.items()}
semua.update({"S1 FE + Majority": ("S", fe_s["S1"]),
              "S2 FE + Quality": ("S", fe_s["S2"]),
              "S3 FE + Quality-Diversity": ("S", fe_s["S3"])})
tab = tabel_perbandingan(
    semua,
    {"B": base["X_encoded"], "S": rep["X_eval_fe"]},
    {"B": D_b, "S": D_s},
    {"B": base["X_raw"].shape[1], "S": len(fe["selected"])},
    {"B": k_base, "S": k_fe},
)
st.session_state["tabel_perbandingan"] = tab

st.header("Perbandingan akhir B1, B2, B3, S1, S2, S3")
st.dataframe(pd.DataFrame({
    "Skenario": tab["Skenario"],
    "Fitur": tab["Jumlah Fitur"],
    "K": tab["K"],
    "SC": tab["SC"].map(koma),
    "DBI": tab["DBI"].map(koma),
    "CHI": tab["CHI"].map(lambda v: koma(v, 2)),
    "Cluster terkecil": tab["Cluster Min"],
    "Cluster terbesar": tab["Cluster Max"],
}), hide_index=True, width="stretch")
st.caption("Baris B dievaluasi pada 13 fitur (X_encoded), baris S pada fitur terpilih (X_eval_fe). "
           "Selisih antar kelompok adalah indikasi efek seleksi fitur, bukan uji yang setara penuh.")

st.subheader("Silhouette berbasis jarak Gower (pelengkap)")
st.dataframe(pd.DataFrame({
    "Skenario": tab["Skenario"],
    "SC Euclidean": tab["SC"].map(koma),
    "SC Gower": tab["SC (Gower)"].map(koma),
    "Kategori (Kaufman & Rousseeuw)": tab["Kategori SC Gower"],
}), hide_index=True, width="stretch")
st.caption("Dua ukuran Silhouette ini dilaporkan berdampingan dan tidak boleh dicampur.")

st.subheader("Desain 2 x 3: seleksi fitur dan jenis voting")
sc = tab.set_index("Skenario")["SC"]
desain = pd.DataFrame({
    "Majority": [sc["B1 Baseline + Majority"], sc["S1 FE + Majority"]],
    "Quality": [sc["B2 Baseline + Quality"], sc["S2 FE + Quality"]],
    "Quality-Diversity": [sc["B3 Baseline + Quality-Diversity"], sc["S3 FE + Quality-Diversity"]],
}, index=[f"Tanpa FE ({base['X_raw'].shape[1]} fitur, K={k_base})",
          f"Dengan FE ({len(fe['selected'])} fitur, K={k_fe})"]).map(koma)
st.dataframe(desain, width="stretch")

# Catatan interpretasi
st.subheader("Catatan interpretasi")
for nama, m in sama_b.items():
    if m != "-":
        st.warning(f"{nama}: label identik dengan {m} karena bobot terbesarnya lebih dari 0,5. "
                   "Perbedaan metrik terhadap B1 berasal dari model tersebut, bukan dari kekuatan ensemble.")
s2, s3 = fe_s["S2"], fe_s["S3"]
if (s2 == s3).all():
    st.warning("S2 dan S3 identik pada data ini (lihat halaman Bobot dan Konsensus).")
kecil = tab[(tab["Cluster Min"] < 30) | (tab["Cluster Min"] / len(s2) < 0.01)]
if len(kecil):
    st.warning("Cluster sangat kecil (kurang dari 1% atau kurang dari 30 UMKM): "
               + ", ".join(kecil["Skenario"]))
else:
    st.info("Tidak ada cluster di bawah 1% data atau di bawah 30 UMKM. "
            "Cluster terkecil S2 dan S3 adalah 8,7% data.")