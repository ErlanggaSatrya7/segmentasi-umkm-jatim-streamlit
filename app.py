import pandas as pd
import streamlit as st

st.set_page_config(page_title="Segmentasi UMKM Jawa Timur", layout="wide")

DATA_CONTOH = "data/Data-UKM-JATIM-fix-revisi.xlsx"
SHEET_MENTAH = "Data UKM"


@st.cache_data(show_spinner=False)
def baca_data(sumber, nama_sheet):
    return pd.read_excel(sumber, sheet_name=nama_sheet)


st.title("Segmentasi UMKM Jawa Timur")
st.caption("Weighted Ensemble Clustering berbasis Fuzzy Entropy")

st.subheader("Sumber data")
file_unggah = st.file_uploader(
    "Unggah berkas Excel data UMKM (.xlsx)", type=["xlsx"]
)

if file_unggah is not None:
    df_raw = baca_data(file_unggah, SHEET_MENTAH)
    st.success(f"Menggunakan berkas yang diunggah: {file_unggah.name}")
else:
    df_raw = baca_data(DATA_CONTOH, SHEET_MENTAH)
    st.info("Belum ada berkas diunggah. Menggunakan data contoh bawaan.")

st.session_state["df_raw"] = df_raw

st.subheader("Ukuran data")
k1, k2 = st.columns(2)
k1.metric("Jumlah baris", f"{df_raw.shape[0]:,}".replace(",", "."))
k2.metric("Jumlah kolom", df_raw.shape[1])

st.subheader("Lima baris pertama")
st.dataframe(df_raw.head().astype(str), width="stretch")