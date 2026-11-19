import pandas as pd
import streamlit as st

from utils.cleaning import bersihkan_data
from utils.fuzzy_entropy import seleksi_fitur_fe
from utils.loader import ambil_data_mentah, angka
from utils.preprocessing import siapkan_data_clustering

st.set_page_config(page_title="Fuzzy Entropy", layout="wide")


@st.cache_data(show_spinner="Menyiapkan data clustering...")
def siapkan(df_raw):
    df, log = bersihkan_data(df_raw)
    return siapkan_data_clustering(df, log)


@st.cache_data(show_spinner="Menghitung Fuzzy Entropy...")
def hitung_fe(X_raw, k):
    return seleksi_fitur_fe(X_raw, k)


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


st.title("Fuzzy Entropy dan Seleksi Fitur")
st.caption("Fuzzy C-Means 1D, Fuzzy Entropy, Informativeness, dan threshold median (Bab 4.4.5)")

h = siapkan(ambil_data_mentah())

k_acuan = st.session_state.get("k_baseline")
if k_acuan is None:
    k_acuan = 2
    st.warning("K baseline belum dihitung. Buka halaman Baseline dulu. "
               "Sementara ini dipakai K = 2.")

hasil = hitung_fe(h["X_raw"], int(k_acuan))
st.session_state["hasil_fe"] = hasil

c1, c2, c3, c4 = st.columns(4)
c1.metric("K acuan", k_acuan)
c2.metric("Fitur awal", h["X_raw"].shape[1])
c3.metric("Fitur terpilih", len(hasil["selected"]))
c4.metric("Threshold median", koma(hasil["threshold"], 6))

st.write(
    "Fitur biner (dua nilai unik) tidak dinilai Fuzzy Entropy dan dipertahankan sebagai "
    "fitur inti, karena FCM 1D pada data dua nilai selalu menghasilkan keanggotaan tegas "
    "(entropi 0). Fuzzy Entropy dan threshold median hanya dipakai untuk fitur non-biner."
)

st.subheader("Fuzzy Entropy per indikator")
t = hasil["tabel"].sort_values(["Tipe Fitur", "Informativeness"],
                               ascending=[True, False]).reset_index(drop=True)
tampil = pd.DataFrame({
    "Fitur": t["Feature"],
    "Tipe": t["Tipe Fitur"],
    "Fuzzy Entropy": [f"{v:.6f}".replace(".", ",") for v in t["Fuzzy Entropy"]],
    "Informativeness": [koma(v) for v in t["Informativeness"]],
    "Peringkat": t["Informativeness Rank"],
    "Terpilih": ["Ya" if s else "Tidak" for s in t["Selected?"]],
})
st.dataframe(tampil, hide_index=True, width="stretch")

k1, k2 = st.columns(2)
with k1:
    st.subheader("Fitur terpilih")
    st.dataframe(pd.DataFrame({"Fitur": hasil["selected"]}), hide_index=True, width="stretch")
with k2:
    st.subheader("Fitur dibuang")
    st.dataframe(pd.DataFrame({"Fitur": hasil["removed"]}), hide_index=True, width="stretch")

st.subheader("Data setelah seleksi fitur")
st.write(f"Ukuran: {angka(hasil['X_fe_raw'].shape[0])} baris, "
         f"{hasil['X_fe_raw'].shape[1]} kolom.")
st.dataframe(hasil["X_fe_raw"].head(10), width="stretch")