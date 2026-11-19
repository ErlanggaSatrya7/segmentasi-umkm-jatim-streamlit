import pandas as pd
import streamlit as st

from utils.cleaning import bersihkan_data
from utils.loader import ambil_data_mentah, angka

st.set_page_config(page_title="Data Preparation", layout="wide")


@st.cache_data(show_spinner="Menjalankan data cleaning...")
def jalankan_cleaning(df_raw):
    return bersihkan_data(df_raw)


st.title("Data Preparation")
st.caption("Pembersihan, validasi, dan imputasi data (Bab 4.3.1 sampai 4.3.3)")

df_raw = ambil_data_mentah()
df, log = jalankan_cleaning(df_raw)
st.session_state["df_bersih"] = df
st.session_state["log_cleaning"] = log

# Ringkasan
c1, c2, c3 = st.columns(3)
c1.metric("Data mentah", angka(log["baris_awal"]))
c2.metric("Duplikat identik dihapus", angka(log["duplikat_identik"]))
c3.metric("Data bersih", angka(log["baris_akhir"]))

# Tabel penghapusan data
st.subheader("Penghapusan data")
tabel_hapus = pd.DataFrame({
    "Tahap": ["Data mentah",
              "Baris tidak valid (ID ganda dengan teks pada kolom angka)",
              "Baris duplikat identik"],
    "Baris dihapus": ["-", angka(log["baris_tidak_valid"]), angka(log["duplikat_identik"])],
    "Baris tersisa": [angka(log["baris_awal"]),
                      angka(log["baris_setelah_tidak_valid"]),
                      angka(log["baris_akhir"])],
})
st.dataframe(tabel_hapus, hide_index=True, width="stretch")

# Imputasi numerik
st.subheader("Validasi dan imputasi nilai numerik")
label_num = {
    "tahun_mulai_usaha": "Tahun mulai usaha",
    "umur": "Umur",
    "jumlah_tenaga_kerja": "Jumlah tenaga kerja",
    "omset": "Omset",
    "gaji_karyawan": "Gaji karyawan",
    "biaya_produksi": "Biaya produksi",
}
baris = []
for kunci, nama in label_num.items():
    info = log["imputasi_numerik"][kunci]
    baris.append({
        "Variabel": nama,
        "Nilai diimputasi": angka(info["diimputasi"]),
        "Median pengganti": angka(info["median"]),
    })
st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")
st.caption("Jumlah nilai diimputasi dihitung setelah duplikat dihapus.")

# Kategorikal
st.subheader("Pembersihan variabel kategorikal")
kat = log["kategorikal"]
col_jk = log["kolom"]["jenis_kesulitan"]
imp = log["imputasi_kategorikal"]
tabel_kat = pd.DataFrame([
    ["Sertifikasi", "Tanda '-' dikodekan TIDAK ADA", kat["sertifikasi_strip"]],
    ["NIB", "Tanda '-' dikodekan TIDAK ADA", kat["nib_strip"]],
    ["NIB", "Nomor nol semua dikodekan TIDAK ADA", kat["nib_nol_semua"]],
    ["NIB", "Nomor 13 digit dikodekan ADA", kat["nib_ada"]],
    ["Jenis kesulitan usaha", "Tanda '-' (tidak ada kesulitan) dikodekan TIDAK ADA",
     kat["jenis_kesulitan_tidak_ada"]],
    ["Jenis kesulitan usaha", f"Kosong, diisi modus ({imp[col_jk]['modus']})",
     imp[col_jk]["diimputasi"]],
    ["Pemasaran online",
     f"Kosong, diisi modus ({imp[log['kolom']['pemasaran_online']]['modus']})",
     imp[log["kolom"]["pemasaran_online"]]["diimputasi"]],
], columns=["Variabel", "Perlakuan", "Jumlah data"])
tabel_kat["Jumlah data"] = tabel_kat["Jumlah data"].map(angka)
st.dataframe(tabel_kat, hide_index=True, width="stretch")

# Pratinjau 13 variabel
st.subheader("Pratinjau data bersih (13 variabel)")
urutan = ["usia_usaha", "umur", "jumlah_tenaga_kerja", "omset", "gaji_karyawan",
          "biaya_produksi", "status_usaha", "sertifikasi", "nib",
          "wilayah_pemasaran", "pemasaran_online", "jenis_kesulitan",
          "pembinaan_pemerintah"]
kolom_fitur = [log["kolom"].get(k, k) if k != "usia_usaha" else "usia_usaha" for k in urutan]
st.dataframe(df[kolom_fitur].head(10), width="stretch")