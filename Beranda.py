import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.pipeline import pastikan_semua
from utils.ui import setup_page
from utils.visual import fig_perbandingan, fmt

setup_page(
    "Segmentasi UMKM Jawa Timur",
    "Weighted Ensemble Clustering berbasis Fuzzy Entropy",
)

DATA_CONTOH = "data/Data-UKM-JATIM-fix-revisi.xlsx"
SHEET_MENTAH = "Data UKM"


@st.cache_data(show_spinner=False)
def baca_data(sumber, nama_sheet):
    return pd.read_excel(sumber, sheet_name=nama_sheet)


# ------------------------------------------------------------ tentang
st.subheader("Tentang penelitian")
st.markdown(
    '<div class="about">Penelitian ini mengelompokkan UMKM di Jawa Timur ke dalam segmen berdasarkan '
    '13 variabel usaha. Tiga algoritme base clustering (K-Means, Gower K-Medoids, dan K-Prototypes) '
    'digabungkan dengan weighted ensemble, dan Fuzzy Entropy dipakai untuk menyeleksi fitur yang paling '
    'informatif. Skenario baseline tanpa seleksi fitur (B1) dibandingkan dengan tiga skenario berbobot '
    '(S1 sampai S3) menggunakan Silhouette, Davies-Bouldin, dan Calinski-Harabasz.</div>',
    unsafe_allow_html=True,
)

st.subheader("Alur metodologi")
LANGKAH = [
    ("Data Preparation", "Pembersihan, validasi, dan imputasi data."),
    ("Transformasi dan Hopkins", "Transformasi log1p, standarisasi z-score, dan uji clustering tendency."),
    ("Baseline", "Tiga model tanpa seleksi fitur, dilanjutkan Ensemble B1."),
    ("Fuzzy Entropy", "Seleksi fitur berdasarkan informativeness."),
    ("Base Clustering FE", "Tiga model pada fitur terpilih dan pemilihan ulang K."),
    ("Bobot dan Konsensus", "Pembobotan Quality dan Diversity, weighted voting S1 sampai S3."),
    ("Evaluasi dan Perbandingan", "SC, DBI, dan CHI untuk B1 dibanding S1 sampai S3."),
    ("Profil Cluster", "Karakteristik dan rekomendasi pembinaan tiap segmen."),
]
kartu = "".join(
    f'<div class="it"><small>Tahap {i}</small><b>{judul}</b><span>{ket}</span></div>'
    for i, (judul, ket) in enumerate(LANGKAH, start=1)
)
st.markdown(f'<div class="flow">{kartu}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------ data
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

# ------------------------------------------------------------ hasil utama
st.subheader("Hasil utama penelitian")
if st.button("Hitung seluruh tahapan"):
    pastikan_semua()

ss = st.session_state
if "tabel_perbandingan" in ss and "hasil_fe" in ss:
    tab = ss["tabel_perbandingan"]
    tab_s = tab[tab["Skenario"].str.startswith("S")].sort_values("SC", ascending=False)
    terbaik = tab_s.iloc[0]
    b1 = tab[tab["Skenario"].str.startswith("B1")].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("K baseline", ss["k_baseline"])
    m2.metric("K setelah Fuzzy Entropy", ss["k_fe"])
    m3.metric("Fitur terpilih", f"{len(ss['hasil_fe']['selected'])} dari {ss['base']['X_raw'].shape[1]}")
    m4.metric("SC tertinggi (skenario S)", fmt(float(terbaik["SC"]), 4))
    st.write(
        f"Skenario S dengan Silhouette tertinggi adalah **{terbaik['Skenario']}** "
        f"(SC {fmt(float(terbaik['SC']), 4)}, K = {terbaik['K']}), "
        f"sedangkan B1 memperoleh SC {fmt(float(b1['SC']), 4)}. "
        "Baca perbandingan lengkap dan catatan interpretasinya di halaman Evaluasi dan Perbandingan."
    )
    fig = fig_perbandingan(tab)
    st.pyplot(fig)
    plt.close(fig)
else:
    st.caption("Tekan tombol di atas untuk menjalankan seluruh tahapan sekaligus. "
               "Pemakaian pertama memerlukan sekitar satu menit, setelah itu hasilnya tersimpan.")