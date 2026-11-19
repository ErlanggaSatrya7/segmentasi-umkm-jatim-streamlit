import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.cleaning import bersihkan_data
from utils.clustering import evaluate_labels, jalankan_kmeans_baseline
from utils.ensemble import bentuk_b1
from utils.gower_km import jalankan_gower_baseline
from utils.grafik import AMBER, MINT, terapkan_tema_gelap
from utils.kproto import jalankan_kproto_baseline
from utils.loader import ambil_data_mentah, angka
from utils.preprocessing import siapkan_data_clustering
from utils.quality import pilih_k

st.set_page_config(page_title="Baseline Unweighted", layout="wide")
terapkan_tema_gelap()


@st.cache_data(show_spinner="Menyiapkan data clustering...")
def siapkan(df_raw):
    df, log = bersihkan_data(df_raw)
    return siapkan_data_clustering(df, log)


@st.cache_data(show_spinner="Menjalankan K-Means pada K = 2 sampai 10...")
def kmeans_baseline(X):
    return jalankan_kmeans_baseline(X)


@st.cache_data(show_spinner="Menjalankan Gower K-Medoids pada K = 2 sampai 10...")
def gower_baseline(X_raw, X_encoded):
    return jalankan_gower_baseline(X_raw, X_encoded)


@st.cache_data(show_spinner="Menjalankan K-Prototypes pada K = 2 sampai 10 (sekitar 20 detik)...")
def kproto_baseline(X_raw, X_encoded, num_cols, cat_cols):
    return jalankan_kproto_baseline(X_raw, X_encoded, num_cols, cat_cols)


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def tampil_model(nama, ev, labels_k, n_data, kunci):
    st.subheader(nama)
    tabel = pd.DataFrame({
        "K": ev["K"],
        "SC": [koma(v) for v in ev["Silhouette"]],
        "DBI": [koma(v) for v in ev["DBI"]],
        "CHI": [koma(v, 2) for v in ev["CHI"]],
    })
    st.dataframe(tabel, hide_index=True, width="stretch")
    k_pilih = st.selectbox("Lihat ukuran cluster untuk K",
                           list(labels_k.keys()), index=0, key=f"k_{kunci}")
    ukuran = pd.Series(labels_k[k_pilih]).value_counts().sort_index()
    st.dataframe(
        pd.DataFrame({
            "Cluster": ukuran.index,
            "Jumlah UMKM": [angka(v) for v in ukuran.values],
            "Persentase": [f"{koma(v / n_data * 100, 1)}%" for v in ukuran.values],
        }),
        hide_index=True, width="stretch",
    )


st.title("Baseline Unweighted")
st.caption("13 fitur tanpa seleksi fitur dan tanpa pembobotan (Bab 4.4.1)")

h = siapkan(ambil_data_mentah())
X = h["X_encoded"]
st.write(f"Data: {angka(X.shape[0])} UMKM, {X.shape[1]} kolom setelah encoding.")

ev_km, lab_km = kmeans_baseline(X)
tampil_model("K-Means", ev_km, lab_km, len(X), "kmeans")

ev_gw, lab_gw = gower_baseline(h["X_raw"], X)
tampil_model("Gower K-Medoids", ev_gw, lab_gw, len(X), "gower")

ev_kp, lab_kp = kproto_baseline(h["X_raw"], X, h["num_cols"], h["cat_cols"])
tampil_model("K-Prototypes", ev_kp, lab_kp, len(X), "kproto")

# Pemilihan K
st.subheader("Pemilihan K (Mean Quality)")
st.write(
    "Setiap metrik dinormalisasi min-max pada masing-masing model di seluruh K "
    "(DBI dibalik karena nilai kecil lebih baik), dirata-ratakan menjadi Quality, "
    "lalu dirata-ratakan pada ketiga model."
)
kualitas, mean_q, k_baseline = pilih_k(
    {"K-Means": ev_km, "Gower K-Medoids": ev_gw, "K-Prototypes": ev_kp},
    {"K-Means": lab_km, "Gower K-Medoids": lab_gw, "K-Prototypes": lab_kp},
)
st.session_state["k_baseline"] = k_baseline

urut = mean_q.sort_index()
peringkat = mean_q.rank(ascending=False, method="first").astype(int)
st.dataframe(
    pd.DataFrame({
        "K": urut.index,
        "Mean Quality": [koma(v) for v in urut.values],
        "Peringkat": [int(peringkat[k]) for k in urut.index],
    }),
    hide_index=True, width="stretch",
)

fig, ax = plt.subplots(figsize=(9, 4))

ax.plot(urut.index, urut.values, marker="o", color=MINT)
ax.axvline(k_baseline, linestyle="--", color=AMBER)
ax.set_xlabel("K")
ax.set_ylabel("Mean Normalized Quality")
ax.set_title("Skor Mean Quality untuk Pemilihan K Baseline")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.metric("K baseline terpilih", k_baseline)

# Hungarian Alignment dan Ensemble B1
st.header("Ensemble B1: Hungarian Alignment dan Majority Voting")
st.caption("Bab 4.5. K-Means sebagai referensi, tiga model masing-masing 1 suara.")

b1 = bentuk_b1(lab_km[k_baseline], lab_gw[k_baseline], lab_kp[k_baseline])
st.session_state["b1"] = b1

st.subheader("Kesepakatan dengan K-Means setelah alignment")
st.dataframe(
    pd.DataFrame({
        "Model": ["Gower K-Medoids", "K-Prototypes"],
        "Kesepakatan": [f"{koma(b1['kesepakatan_gower'] * 100, 1)}%",
                        f"{koma(b1['kesepakatan_kproto'] * 100, 1)}%"],
    }),
    hide_index=True, width="stretch",
)

c1, c2 = st.columns(2)
with c1:
    st.write("Tabel overlap Gower terhadap K-Means (baris: K-Means, kolom: Gower)")
    st.dataframe(pd.DataFrame(b1["overlap_gower"]), width="stretch")
with c2:
    st.write("Tabel overlap K-Prototypes terhadap K-Means (baris: K-Means, kolom: K-Prototypes)")
    st.dataframe(pd.DataFrame(b1["overlap_kproto"]), width="stretch")

st.subheader("Kekuatan consensus")
sv = pd.Series(b1["suara"]).value_counts().sort_index()
st.dataframe(
    pd.DataFrame({"Jumlah suara consensus": sv.index,
                  "Jumlah data": [angka(v) for v in sv.values]}),
    hide_index=True, width="stretch",
)
st.metric("Rata-rata agreement", koma(b1["agreement"].mean()))

st.subheader("Evaluasi B1 dibanding base clustering")
ev_b1 = evaluate_labels(X, b1["konsensus"])
perb = pd.DataFrame({
    "Model": ["K-Means", "Gower K-Medoids", "K-Prototypes", "Ensemble B1 (Majority)"],
    "SC": [ev_km.set_index("K").loc[k_baseline, "Silhouette"],
           ev_gw.set_index("K").loc[k_baseline, "Silhouette"],
           ev_kp.set_index("K").loc[k_baseline, "Silhouette"], ev_b1["Silhouette"]],
    "DBI": [ev_km.set_index("K").loc[k_baseline, "DBI"],
            ev_gw.set_index("K").loc[k_baseline, "DBI"],
            ev_kp.set_index("K").loc[k_baseline, "DBI"], ev_b1["DBI"]],
    "CHI": [ev_km.set_index("K").loc[k_baseline, "CHI"],
            ev_gw.set_index("K").loc[k_baseline, "CHI"],
            ev_kp.set_index("K").loc[k_baseline, "CHI"], ev_b1["CHI"]],
})
perb["SC"] = perb["SC"].map(koma)
perb["DBI"] = perb["DBI"].map(koma)
perb["CHI"] = perb["CHI"].map(lambda v: koma(v, 2))
st.dataframe(perb, hide_index=True, width="stretch")

st.subheader("Ukuran cluster")
ukuran_b1 = pd.DataFrame({
    "K-Means": pd.Series(lab_km[k_baseline]).value_counts().sort_index(),
    "Gower K-Medoids": pd.Series(lab_gw[k_baseline]).value_counts().sort_index(),
    "K-Prototypes": pd.Series(lab_kp[k_baseline]).value_counts().sort_index(),
    "Ensemble B1": pd.Series(b1["konsensus"]).value_counts().sort_index(),
})
ukuran_b1.index.name = "Cluster"
st.dataframe(ukuran_b1, width="stretch")

# Simpan hasil baseline untuk halaman evaluasi
st.session_state["base"] = {
    "k": k_baseline,
    "labels": {"K-Means": lab_km[k_baseline],
               "Gower K-Medoids": lab_gw[k_baseline],
               "K-Prototypes": lab_kp[k_baseline]},
    "X_encoded": X,
    "X_raw": h["X_raw"],
    "b1": b1["konsensus"],
}