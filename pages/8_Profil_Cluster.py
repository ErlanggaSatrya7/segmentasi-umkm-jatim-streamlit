import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.cleaning import bersihkan_data
from utils.loader import ambil_data_mentah, angka
from utils.pipeline import pastikan_semua
from utils.ui import setup_page
from utils.visual import (fig_heatmap, fig_kabkota, fig_pca, fig_ukuran,
                          kol, ringkasan_cluster, ke_excel)

setup_page(
    "Profil Cluster",
    "Karakteristik UMKM pada tiap cluster, dihitung dari data bersih asli",
    bab="Bab 4.6.1",
)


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


pastikan_semua()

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

# ---------------------------------------------------------------- ukuran
uk = prof["Cluster"].value_counts().sort_index()
st.subheader("Ukuran cluster")
kiri, kanan = st.columns([2, 3], gap="large")
with kiri:
    st.dataframe(pd.DataFrame({
        "Cluster": uk.index,
        "Jumlah UMKM": [angka(v) for v in uk.values],
        "Persentase": [fmt(v / len(prof) * 100, 2) + "%" for v in uk.values],
    }), hide_index=True, width="stretch")
    st.caption("Cluster dengan jumlah anggota kecil perlu dibaca sebagai segmen khusus atau pencilan, "
               "bukan segmen utama.")
with kanan:
    fig = fig_ukuran(label)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------- visualisasi
st.subheader("Visualisasi segmen")
kab_col = cari_kolom(df, log, "kab_kota", "kab")
nama_tab = ["Sebaran 2D (PCA)", "Heatmap variabel numerik"]
if kab_col:
    nama_tab.append("Komposisi per kabupaten/kota")
gaji_col = cari_kolom(df, log, "gaji_karyawan", "gaji")
if gaji_col:
    nama_tab.append("Sebaran gaji karyawan")
tabs = st.tabs(nama_tab)

with tabs[0]:
    X_eval = rep["X_eval_fe"]
    if len(X_eval) == len(prof):
        fig, total = fig_pca(X_eval, label.values)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Proyeksi PCA dua komponen dari representasi X_eval_fe menjelaskan {fmt(total, 1)}% "
                   "varians total. Tumpang tindih titik pada gambar 2D tidak berarti cluster tidak terpisah "
                   "pada ruang fitur penuh.")
    else:
        st.info("Jumlah baris representasi evaluasi tidak sama dengan data bersih, grafik PCA dilewati.")

with tabs[1]:
    if rep["fe_num_cols"]:
        fig = fig_heatmap(prof, rep["fe_num_cols"])
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Warna menunjukkan seberapa jauh rata-rata cluster dari rata-rata seluruh UMKM, "
                   "dalam satuan simpangan baku. Navy berarti di atas rata-rata, emas berarti di bawah.")

if kab_col:
    with tabs[2]:
        fig = fig_kabkota(prof, kab_col)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Komposisi cluster di setiap kabupaten/kota, diurutkan dari jumlah UMKM terbanyak (atas).")

if gaji_col:
    with tabs[-1]:
        gaji = pd.to_numeric(prof[gaji_col], errors="coerce")
        warna = ["#061F68", "#FFCC03", "#8BA1CF", "#051B45"]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        bins = np.linspace(0, np.log1p(gaji.max()), 30)
        for i, (c, g) in enumerate(prof.assign(_g=np.log1p(gaji)).groupby("Cluster")):
            ax.hist(g["_g"].dropna(), bins=bins, alpha=0.8, color=warna[i % len(warna)],
                    label=f"Cluster {c} (n = {len(g)})")
        ax.set_xlabel("log1p(gaji karyawan)")
        ax.set_ylabel("Jumlah UMKM")
        ax.legend(frameon=False)
        for sisi in ("top", "right"):
            ax.spines[sisi].set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
        rng = prof.groupby("Cluster")[gaji_col].agg(["min", "max"])
        st.caption("Rentang gaji karyawan per cluster: "
                   + "; ".join(f"cluster {c} Rp{fmt(r['min'], 0)} sampai Rp{fmt(r['max'], 0)}"
                               for c, r in rng.iterrows())
                   + ". Sumbu horizontal memakai log1p agar nilai gaji yang sangat besar tidak menutupi sebaran.")

# ---------------------------------------------------------------- nama segmen
st.subheader("Nama segmen dan rekomendasi pembinaan")
st.caption("Nama, karakteristik, dan rekomendasi di bawah adalah draf otomatis dari aturan sederhana "
           "(peringkat median omset, status NIB, sertifikasi, dan pemasaran online). "
           "Pada skenario S2 dan S3, nama default mengikuti interpretasi di skripsi. "
           "Tinjau dan ubah sesuai interpretasi penelitian sebelum dikutip.")
draf = ringkasan_cluster(prof, log)

# Nama default S2/S3 mengikuti skripsi: pembeda utamanya adalah gaji karyawan
if kunci in ("S2", "S3") and gaji_col and prof["Cluster"].nunique() == 2:
    med = prof.groupby("Cluster")[gaji_col].median()
    if med.max() != med.min():
        nama_skripsi = {med.idxmax(): "UMKM bergaji, legalitas dan pembinaan lebih tinggi",
                        med.idxmin(): "UMKM tanpa gaji karyawan, skala lebih kecil"}
        draf["Nama segmen"] = draf["Cluster"].map(nama_skripsi).fillna(draf["Nama segmen"])
hasil_segmen = []
for _, r in draf.iterrows():
    with st.container(border=True):
        a, b = st.columns([2, 3], gap="large")
        with a:
            nama = st.text_input(f"Nama segmen, cluster {r['Cluster']}", value=r["Nama segmen"],
                                 key=f"nm_{kunci}_{r['Cluster']}")
            st.caption(f"{r['Jumlah UMKM']} UMKM ({r['Persentase']})")
            st.write(r["Karakteristik"])
        with b:
            rek = st.text_area("Rekomendasi pembinaan", value=r["Rekomendasi"], height=120,
                               key=f"rk_{kunci}_{r['Cluster']}")
    hasil_segmen.append({"Cluster": r["Cluster"], "Nama segmen": nama,
                         "Jumlah UMKM": r["Jumlah UMKM"], "Persentase": r["Persentase"],
                         "Karakteristik": r["Karakteristik"], "Rekomendasi pembinaan": rek})
seg_df = pd.DataFrame(hasil_segmen)

# ---------------------------------------------------------------- detail statistik
st.subheader("Detail statistik per cluster")
t_num, t_kat = st.tabs(["Variabel numerik", "Variabel kategorikal"])

with t_num:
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

with t_kat:
    st.caption("Persentase dalam cluster")
    kolom_extra = [c for c in [cari_kolom(df, log, "klasifikasi_usaha", "klasifikasi")] if c]
    for col in rep["fe_cat_cols"] + kolom_extra:
        ct = pd.crosstab(prof["Cluster"], prof[col], normalize="index") * 100
        st.write(col)
        out = ct.map(lambda v: fmt(v) + "%")
        out.index.name = "Cluster"
        st.dataframe(out, width="stretch")

# ---------------------------------------------------------------- unduh
st.subheader("Unduh hasil")
peta = dict(zip(seg_df["Cluster"], seg_df["Nama segmen"]))
data_unduh = prof.copy()
data_unduh["Nama segmen"] = data_unduh["Cluster"].map(peta)
st.download_button(
    "Unduh hasil segmentasi (Excel)",
    data=ke_excel({"Data berlabel": data_unduh, "Ringkasan segmen": seg_df}),
    file_name=f"hasil_segmentasi_umkm_{kunci}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)