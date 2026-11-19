import pandas as pd
import streamlit as st

DATA_CONTOH = "data/Data-UKM-JATIM-fix-revisi.xlsx"
SHEET_MENTAH = "Data UKM"


@st.cache_data(show_spinner=False)
def _baca_contoh():
    return pd.read_excel(DATA_CONTOH, sheet_name=SHEET_MENTAH)


def ambil_data_mentah():
    """Data dari upload di Beranda; kalau belum ada, pakai data contoh."""
    if "df_raw" in st.session_state:
        return st.session_state["df_raw"]
    return _baca_contoh()


def angka(n):
    """Format ribuan gaya Indonesia: 1368 menjadi 1.368."""
    return f"{int(n):,}".replace(",", ".")