import pandas as pd
import streamlit as st

from utils.loader import angka
from utils.skenario import (diagnostik_voting, hitung_bobot, sejajarkan_fe,
                            tabel_diversity, tabel_quality, weighted_vote)

st.set_page_config(page_title="Bobot dan Konsensus", layout="wide")


def koma(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


st.title("Hungarian Alignment, Bobot, dan Konsensus S1 sampai S3")
st.caption("Bab 4.4.7 sampai 4.4.9: Quality, Diversity (Pairwise NMI), dan weighted voting")

if "fe_labels" not in st.session_state:
    st.warning("Buka halaman Base Clustering FE dulu supaya hasilnya tersedia di sini, "
               "lalu kembali ke halaman ini.")
    st.stop()

labels = st.session_state["fe_labels"]
evals = st.session_state["fe_eval"]
k_fe = st.session_state["k_fe"]
n = len(labels["K-Means"])

# Hungarian
st.header("Hungarian Alignment")
st.write("K-Means FE dipakai sebagai partisi acuan. Label Gower K-Medoids dan "
         "K-Prototypes disejajarkan ke label K-Means.")
aligned, info = sejajarkan_fe(labels)
cols = st.columns(len(info))
for col, (nama, d) in zip(cols, info.items()):
    with col:
        st.write(f"Overlap {nama} (baris: K-Means, kolom: {nama})")
        st.dataframe(pd.DataFrame(d["overlap"]), width="stretch")

# Quality
st.header("Quality")
st.write("Silhouette, DBI (dibalik), dan CHI dinormalisasi min-max antar model "
         "pada K terpilih, lalu dirata-ratakan menjadi Quality.")
qt = tabel_quality(evals, k_fe)
tq = pd.DataFrame({
    "Model": qt["Model"],
    "SC": qt["Silhouette"].map(koma), "DBI": qt["DBI"].map(koma),
    "CHI": qt["CHI"].map(lambda v: koma(v, 2)),
    "SC norm": qt["SC_norm"].map(koma), "DBI norm": qt["DBI_norm"].map(koma),
    "CHI norm": qt["CHI_norm"].map(koma),
    "Quality": qt["Quality"].map(koma), "Bobot Quality": qt["Quality Weight"].map(koma),
})
st.dataframe(tq, hide_index=True, width="stretch")

# Diversity
st.header("Pairwise NMI dan Diversity")
nmi_tbl, div = tabel_diversity(aligned)
st.dataframe(pd.DataFrame({
    "Model A": nmi_tbl["Model A"], "Model B": nmi_tbl["Model B"],
    "NMI": nmi_tbl["NMI"].map(lambda v: koma(v, 6)),
    "Diversity (1 - NMI)": nmi_tbl["Diversity (1 - NMI)"].map(lambda v: koma(v, 6)),
}), hide_index=True, width="stretch")
st.dataframe(pd.DataFrame({
    "Model": list(div.keys()),
    "Diversity Score": [koma(v, 6) for v in div.values()],
}), hide_index=True, width="stretch")
st.caption("NMI hanya dipakai untuk menghitung Diversity pada pembobotan S3, "
           "bukan sebagai metrik evaluasi akhir.")

# Bobot
st.header("Bobot tiga skenario")
bw = hitung_bobot(qt, div)
st.dataframe(pd.DataFrame({
    "Model": bw["Model"],
    "Quality": bw["Quality"].map(koma),
    "Diversity": bw["Diversity"].map(koma),
    "Quality x Diversity": bw["CombinedScore"].map(koma),
    "S1 Majority": bw["S1"].map(koma),
    "S2 Quality": bw["S2"].map(koma),
    "S3 Quality-Diversity": bw["S3"].map(koma),
}), hide_index=True, width="stretch")
st.caption("Jumlah bobot tiap skenario sama dengan 1.")

# Konsensus
st.header("Konsensus S1, S2, S3")
b = bw.set_index("Model")
s1 = weighted_vote(aligned, b["S1"].to_dict())
s2 = weighted_vote(aligned, b["S2"].to_dict())
s3 = weighted_vote(aligned, b["S3"].to_dict())
st.session_state["fe_aligned"] = aligned
st.session_state["fe_bobot"] = bw
st.session_state["fe_s"] = {"S1": s1, "S2": s2, "S3": s3}

uk = pd.DataFrame({
    "S1 Majority": pd.Series(s1).value_counts().sort_index(),
    "S2 Quality": pd.Series(s2).value_counts().sort_index(),
    "S3 Quality-Diversity": pd.Series(s3).value_counts().sort_index(),
})
uk.index.name = "Cluster"
st.dataframe(uk, width="stretch")

n_beda = int((s2 != s3).sum())
st.metric("UMKM dengan label berbeda antara S2 dan S3", f"{angka(n_beda)} ({koma(n_beda / n * 100, 2)}%)")
if n_beda == 0:
    st.warning(
        "S2 dan S3 menghasilkan label identik di seluruh data. Dengan tiga base clustering, "
        "dua model yang sepakat selalu mengalahkan satu model yang berbeda, jadi S2 dan S3 "
        "hanya bisa berbeda pada UMKM yang ketiga modelnya memberi label berbeda. "
        "Ini sifat struktural tiga base clustering, bukan kesalahan perhitungan."
    )

st.subheader("Diagnostik voting")
kond, pasang = diagnostik_voting(aligned, s1, s2, s3)
kond["Persen"] = kond["Persen"].map(lambda v: koma(v, 2))
st.dataframe(kond, hide_index=True, width="stretch")
st.dataframe(pasang, hide_index=True, width="stretch")