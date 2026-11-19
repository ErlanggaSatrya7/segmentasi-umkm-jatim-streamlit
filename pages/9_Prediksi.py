import numpy as np
import pandas as pd
import streamlit as st

from utils.base_fe import siapkan_fe
from utils.cleaning import bersihkan_data
from utils.fuzzy_entropy import seleksi_fitur_fe
from utils.loader import ambil_data_mentah, angka
from utils.prediksi import latih_model, prediksi
from utils.preprocessing import siapkan_data_clustering

st.set_page_config(page_title="Prediksi Cluster", layout="wide")

STATUS_USAHA = {
    "Perseorangan (belum ada legalitas)": 1, "IUMK": 2, "UD": 3, "Firma": 4,
    "CV": 5, "Yayasan": 6, "PT": 7, "Persero": 8,
}
# Bobot dari notebook V27b, dipakai bila halaman Bobot dan Konsensus belum dibuka
BOBOT_CADANGAN = {
    "S1": {"K-Means": 1 / 3, "Gower K-Medoids": 1 / 3, "K-Prototypes": 1 / 3},
    "S2": {"K-Means": 0.0, "Gower K-Medoids": 0.1038, "K-Prototypes": 0.8962},
    "S3": {"K-Means": 0.0, "Gower K-Medoids": 0.0873, "K-Prototypes": 0.9127},
}
NAMA_SKENARIO = {"S3": "S3 Quality-Diversity (default)", "S2": "S2 Quality", "S1": "S1 Majority"}


@st.cache_resource(show_spinner="Melatih tiga model untuk prediksi (sekitar 20 detik)...")
def siapkan_model(df_raw):
    df, log = bersihkan_data(df_raw)
    h = siapkan_data_clustering(df, log)
    fe = seleksi_fitur_fe(h["X_raw"], 2)
    rep = siapkan_fe(h["X_raw"], fe["selected"], h["num_cols"], h["cat_cols"])
    model = latih_model(rep["X_fe_raw"], rep["fe_num_cols"], rep["fe_cat_cols"], k=2)
    return model, rep["X_fe_raw"]


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def judul(c):
    return c.replace("_", " ").capitalize()


st.title("Prediksi Cluster UMKM Baru")
st.caption("Ensemble penuh: tiga model, Hungarian Alignment, dan weighted voting (Bab 4.6.2)")

model, X_latih = siapkan_model(ambil_data_mentah())
nc, cc = model["num_cols"], model["cat_cols"]

# Bobot
kunci = st.selectbox("Skenario voting", list(NAMA_SKENARIO.keys()),
                     format_func=lambda k: NAMA_SKENARIO[k], index=0)
if "fe_bobot" in st.session_state:
    b = st.session_state["fe_bobot"].set_index("Model")[kunci].to_dict()
    sumber = "halaman Bobot dan Konsensus"
else:
    b = BOBOT_CADANGAN[kunci]
    sumber = "nilai notebook V27b (halaman Bobot dan Konsensus belum dibuka)"
st.caption(f"Bobot diambil dari {sumber}.")

# Form
st.subheader("Data UMKM")
with st.form("form_prediksi"):
    k1, k2 = st.columns(2)
    isi = {}
    with k1:
        if "jumlah_tenaga_kerja" in nc:
            isi["jumlah_tenaga_kerja"] = st.number_input("Jumlah tenaga kerja (orang)",
                                                         min_value=0, max_value=1000, value=2, step=1)
        if "gaji_karyawan" in nc:
            gaji = st.number_input("Gaji karyawan per bulan (Rp)", min_value=0,
                                   value=2_000_000, step=100_000)
        if "status_usaha" in nc:
            status = st.selectbox("Status usaha", list(STATUS_USAHA.keys()), index=1)
    with k2:
        for c in cc:
            pilihan = sorted(model["kamus"][c].keys())
            isi[c] = st.selectbox(judul(c), pilihan)
    kirim = st.form_submit_button("Prediksi cluster")

if kirim:
    baris = dict(isi)
    if "gaji_karyawan" in nc:
        baris["gaji_karyawan"] = float(np.log1p(gaji))
    if "status_usaha" in nc:
        baris["status_usaha"] = float(STATUS_USAHA[status])
    X_baru = pd.DataFrame([baris])[model["kolom"]]

    hasil = prediksi(model, X_baru, b)
    akhir = int(hasil["akhir"][0])

    st.subheader("Hasil")
    st.metric("Cluster hasil prediksi", akhir)

    st.write("Suara tiap model")
    st.dataframe(pd.DataFrame({
        "Model": list(hasil["suara_mentah"].keys()),
        "Label model": [int(v[0]) for v in hasil["suara_mentah"].values()],
        "Label setelah alignment": [int(v[0]) for v in hasil["suara_selaras"].values()],
        "Bobot": [koma(b[m]) for m in hasil["suara_mentah"]],
    }), hide_index=True, width="stretch")

    if max(b.values()) > 0.5:
        m_besar = max(b, key=b.get)
        st.info(f"Keputusan akhir ditentukan oleh {m_besar} karena bobotnya lebih dari 0,5, "
                "sama seperti pada data latih (S2 = S3).")

    # Profil singkat cluster hasil prediksi
    lab_latih = prediksi(model, X_latih, b)["akhir"]
    anggota = X_latih[lab_latih == akhir]
    st.write(f"Profil singkat cluster {akhir} pada data latih")
    profil = {"Jumlah UMKM": f"{angka(len(anggota))} ({koma(len(anggota) / len(X_latih) * 100, 2)}%)"}
    if "jumlah_tenaga_kerja" in nc:
        profil["Median tenaga kerja"] = koma(anggota["jumlah_tenaga_kerja"].median(), 0)
    if "gaji_karyawan" in nc:
        profil["Median gaji (Rp)"] = angka(int(np.expm1(anggota["gaji_karyawan"].median())))
    for c in ["sertifikasi", "nib"]:
        if c in cc and (anggota[c].astype(str) == "ADA").any():
            profil[f"{judul(c)} ADA"] = f"{koma((anggota[c].astype(str) == 'ADA').mean() * 100, 2)}%"
    st.dataframe(pd.DataFrame(profil, index=["Nilai"]).T, width="stretch")