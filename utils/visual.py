"""Grafik, ringkasan segmen, dan ekspor Excel untuk halaman hasil penelitian."""
import io
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.decomposition import PCA

from utils.ui import GOLD, MUTED, NAVY

PALET = [NAVY, GOLD, "#2A9D8F", "#C0504D", "#7B6FB0", "#8D6E63", "#5C9EAD", "#B0A04F", "#6B8E23", "#A0522D"]


def warna(i):
    return PALET[i % len(PALET)]


def fmt(x, d=0):
    """Format angka gaya Indonesia: 9270559.65 -> 9.270.559,65."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _awal(teks):
    """Huruf pertama kapital tanpa mengubah huruf lain (NIB, Rp tetap utuh)."""
    return teks[:1].upper() + teks[1:]


def _ringkas(x, d=1):
    t = fmt(x, d)
    return t[:-2] if t.endswith(",0") else t


def kol(df, log, kunci, kata=None):
    """Cari nama kolom: lewat log['kolom'] dulu, lalu lewat kata kunci pada nama kolom."""
    nama = (log.get("kolom") or {}).get(kunci)
    if nama in df.columns:
        return nama
    kata = kata or kunci
    for c in df.columns:
        if kata in str(c).lower().replace(" ", "_"):
            return c
    return None


# ------------------------------------------------------------------ grafik
def fig_ukuran(label):
    uk = pd.Series(label).value_counts().sort_index()
    total = uk.sum()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bars = ax.bar([str(c) for c in uk.index], uk.values, color=[warna(i) for i in range(len(uk))], width=0.62)
    for b, v in zip(bars, uk.values):
        teks = f"{fmt(v)}\n{fmt(v / total * 100, 1)}%"
        ax.annotate(teks, (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                    fontsize=9, color="#1B2430", xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0, uk.max() * 1.22)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Jumlah UMKM")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def fig_pca(X, label):
    Xa = np.asarray(X, dtype=float)
    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(Xa)
    ev = pca.explained_variance_ratio_ * 100
    lab = np.asarray(label)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for i, c in enumerate(sorted(pd.unique(lab))):
        m = lab == c
        ax.scatter(Z[m, 0], Z[m, 1], s=16, alpha=0.65, color=warna(i), edgecolors="none", label=f"Cluster {c} (n={fmt(m.sum())})")
    ax.set_xlabel(f"Komponen utama 1 ({fmt(ev[0], 1)}% varians)")
    ax.set_ylabel(f"Komponen utama 2 ({fmt(ev[1], 1)}% varians)")
    ax.legend(loc="best", fontsize=9, markerscale=1.5)
    fig.tight_layout()
    return fig, float(ev.sum())


def fig_heatmap(prof, kolom_num):
    cols = [c for c in kolom_num if c in prof.columns]
    data = prof[cols].apply(pd.to_numeric, errors="coerce")
    g = data.groupby(prof["Cluster"]).mean()
    sd = data.std(ddof=0).replace(0, np.nan)
    z = ((g - data.mean()) / sd).fillna(0)
    vmax = max(1.0, float(np.abs(z.values).max()))
    cmap = LinearSegmentedColormap.from_list("emas_navy", [GOLD, "#FFFFFF", NAVY])
    fig, ax = plt.subplots(figsize=(max(6.5, 1.25 * len(cols) + 2), 0.62 * len(g) + 2.1))
    im = ax.imshow(z.values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("_", " ") for c in cols], rotation=25, ha="right")
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels([f"Cluster {c}" for c in g.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = z.values[i, j]
            ax.text(j, i, f"{v:+.2f}".replace(".", ","), ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 * vmax else "#1B2430")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Selisih dari rata-rata keseluruhan (simpangan baku)", fontsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig


def fig_kabkota(prof, kab_col):
    nama = (prof[kab_col].astype(str).str.replace(r"^\s*\[\d+\]\s*", "", regex=True).str.strip().str.title())
    ct = pd.crosstab(nama, prof["Cluster"])
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    etiket = [f"{n} (n={fmt(t)})" for n, t in zip(ct.index, ct.sum(axis=1))]
    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.3 * len(ct) + 1.4)))
    kiri = np.zeros(len(pct))
    for i, c in enumerate(pct.columns):
        ax.barh(etiket, pct[c].values, left=kiri, color=warna(i), label=f"Cluster {c}", height=0.72)
        kiri += pct[c].values
    ax.set_xlim(0, 100)
    ax.set_xlabel("Komposisi cluster (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=min(len(pct.columns), 5), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.tight_layout()
    return fig


def fig_informativeness(tabel):
    t = tabel.copy()
    t["Informativeness"] = pd.to_numeric(t["Informativeness"], errors="coerce")
    tipe = t["Tipe Fitur"].astype(str).str.lower()
    t = t[t["Informativeness"].notna() & ~tipe.str.contains("biner")]
    if t.empty:
        return None
    t = t.sort_values("Informativeness")
    warna_bar = [NAVY if s else "#B9C3CF" for s in t["Selected?"]]
    fig, ax = plt.subplots(figsize=(7.5, max(2.8, 0.36 * len(t) + 1.2)))
    ax.barh(t["Feature"].astype(str), t["Informativeness"], color=warna_bar, height=0.68)
    ax.set_xlabel("Informativeness")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=NAVY, label="Terpilih"), Patch(color="#B9C3CF", label="Dibuang")],
              loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def fig_perbandingan(tab):
    skn = [str(s) for s in tab["Skenario"]]
    pendek = [s.split(" ")[0] for s in skn]
    palet = {"B1": "#9AA7B8", "S1": "#5B86B5", "S2": NAVY, "S3": GOLD}
    warna_bar = [palet.get(p, MUTED) for p in pendek]
    metrik = [("SC", "Silhouette (lebih tinggi lebih baik)", 3),
              ("DBI", "Davies-Bouldin (lebih rendah lebih baik)", 3),
              ("CHI", "Calinski-Harabasz (lebih tinggi lebih baik)", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, (kol_m, judul, d) in zip(axes, metrik):
        v = pd.to_numeric(tab[kol_m]).values
        bars = ax.bar(pendek, v, color=warna_bar, width=0.62)
        for b, val in zip(bars, v):
            ax.annotate(fmt(val, d), (b.get_x() + b.get_width() / 2, val), ha="center", va="bottom",
                        fontsize=8.5, xytext=(0, 2), textcoords="offset points")
        ax.set_title(judul, fontsize=9.5)
        ax.set_ylim(0, v.max() * 1.18)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------ ringkasan dan nama segmen
def _share(serie, nilai):
    s = serie.astype(str).str.strip().str.upper()
    return float((s == nilai).mean() * 100) if len(s) else 0.0


def ringkasan_cluster(prof, log):
    """Draf nama segmen, karakteristik, dan rekomendasi pembinaan per cluster (aturan sederhana)."""
    c_om = kol(prof, log, "omset")
    c_tk = kol(prof, log, "jumlah_tenaga_kerja", "tenaga")
    c_um = kol(prof, log, "umur")
    c_nib = kol(prof, log, "nib")
    c_ser = kol(prof, log, "sertifikasi")
    c_onl = kol(prof, log, "pemasaran_online")

    clusters = sorted(prof["Cluster"].unique())
    k = len(clusters)
    peringkat = {}
    if c_om is not None:
        med = pd.to_numeric(prof[c_om], errors="coerce").groupby(prof["Cluster"]).median()
        for r, c in enumerate(med.sort_values(kind="stable").index):
            peringkat[c] = r
    med_all = pd.to_numeric(prof[c_om], errors="coerce").median() if c_om else None

    baris = []
    for c in clusters:
        d = prof[prof["Cluster"] == c]
        n = len(d)
        ciri, rek = [], []

        tier = None
        if c in peringkat:
            r = peringkat[c]
            tier = "omset rendah" if r == 0 else "omset tinggi" if r == k - 1 else "omset menengah"
            if k == 1:
                tier = None
        nama = tier.capitalize() if tier else f"Segmen {c}"

        if c_om:
            m = pd.to_numeric(d[c_om], errors="coerce").median()
            t = f"median omset Rp{fmt(m)}"
            if med_all and med_all > 0:
                selisih = (m / med_all - 1) * 100
                t += f" ({'+' if selisih >= 0 else '-'}{fmt(abs(selisih))}% dari median keseluruhan)"
            ciri.append(t)
        if c_tk:
            ciri.append(f"median tenaga kerja {_ringkas(pd.to_numeric(d[c_tk], errors='coerce').median())} orang")
        if c_um:
            ciri.append(f"median umur pemilik {fmt(pd.to_numeric(d[c_um], errors='coerce').median())} tahun")
        if c_nib:
            s = _share(d[c_nib], "ADA")
            ciri.append(f"{fmt(s, 1)}% memiliki NIB")
            nama += ", ber-NIB" if s >= 50 else ", belum ber-NIB"
            if s < 50:
                rek.append("fasilitasi pengurusan NIB dan legalitas usaha")
        if c_ser:
            s = _share(d[c_ser], "ADA")
            ciri.append(f"{fmt(s, 1)}% bersertifikasi")
            if s < 50:
                rek.append("pendampingan sertifikasi produk")
        if c_onl:
            s = _share(d[c_onl], "YA")
            ciri.append(f"{fmt(s, 1)}% memasarkan secara online")
            if s < 50:
                rek.append("pelatihan pemasaran digital dan akses marketplace")
        if c in peringkat and k > 1:
            if peringkat[c] == 0:
                rek.append("akses permodalan dan pendampingan peningkatan omset")
            elif peringkat[c] == k - 1:
                rek.append("penguatan ekspansi pasar dan kemitraan usaha")
        if not rek:
            rek.append("pertahankan pembinaan dan dorong peningkatan skala usaha")

        baris.append({
            "Cluster": c,
            "Jumlah UMKM": fmt(n),
            "Persentase": fmt(n / len(prof) * 100, 1) + "%",
            "Nama segmen": nama,
            "Karakteristik": _awal("; ".join(ciri)) + ".",
            "Rekomendasi": _awal("; ".join(rek)) + ".",
        })
    return pd.DataFrame(baris)


# ------------------------------------------------------------------ ekspor
def ke_excel(lembar: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for nama, df in lembar.items():
            df.to_excel(w, sheet_name=nama[:31], index=False)
    return buf.getvalue()