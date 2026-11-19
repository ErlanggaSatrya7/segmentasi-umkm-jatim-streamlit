"""Quality, Diversity (Pairwise NMI), bobot S1-S3, dan weighted voting (Bab 4.5),
dari notebook V27b bab 17-19."""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from utils.ensemble import hungarian_align
from utils.quality import minmax_series


def sejajarkan_fe(labels_by_model, referensi="K-Means"):
    """Hungarian alignment semua model ke referensi (K-Means)."""
    ref = np.asarray(labels_by_model[referensi], dtype=int)
    aligned, info = {referensi: ref}, {}
    for nama, lab in labels_by_model.items():
        if nama == referensi:
            continue
        al, mp, ov = hungarian_align(ref, lab)
        aligned[nama] = np.asarray(al, dtype=int)
        info[nama] = {"mapping": mp, "overlap": ov}
    return aligned, info


def tabel_quality(eval_by_model, k):
    """Quality tiap model pada K terpilih, dinormalisasi min-max antar model (Bab 17)."""
    baris = []
    for nama, ev in eval_by_model.items():
        r = ev.set_index("K").loc[k]
        baris.append({"Model": nama, "Silhouette": r["Silhouette"],
                      "DBI": r["DBI"], "CHI": r["CHI"]})
    t = pd.DataFrame(baris)
    t["SC_norm"] = minmax_series(t["Silhouette"], True).to_numpy()
    t["DBI_norm"] = minmax_series(t["DBI"], False).to_numpy()
    t["CHI_norm"] = minmax_series(t["CHI"], True).to_numpy()
    t["Quality"] = t[["SC_norm", "DBI_norm", "CHI_norm"]].mean(axis=1)
    t["Quality Weight"] = t["Quality"] / t["Quality"].sum()
    return t


def tabel_diversity(aligned):
    """Pairwise NMI dan Diversity Score per model (Bab 18)."""
    nama = list(aligned.keys())
    nmi, baris = {}, []
    for a, b in itertools.combinations(nama, 2):
        v = normalized_mutual_info_score(aligned[a], aligned[b])
        nmi[(a, b)] = nmi[(b, a)] = v
        baris.append({"Model A": a, "Model B": b, "NMI": v, "Diversity (1 - NMI)": 1.0 - v})
    div = {m: float(np.mean([1.0 - nmi[(m, o)] for o in nama if o != m])) for m in nama}
    return pd.DataFrame(baris), div


def hitung_bobot(quality_tbl, diversity):
    """Bobot S1 (sama rata), S2 (Quality), S3 (Quality x Diversity)."""
    models = list(quality_tbl["Model"])
    q = quality_tbl["Quality"].to_numpy(dtype=float)
    if np.isclose(q.sum(), 0.0):
        q = np.ones(len(models))
    d = np.array([diversity[m] for m in models], dtype=float)
    comb = q * d
    if np.isclose(comb.sum(), 0.0):
        comb = np.ones(len(models))
    return pd.DataFrame({
        "Model": models, "Quality": q, "Diversity": d, "CombinedScore": comb,
        "S1": 1.0 / len(models), "S2": q / q.sum(), "S3": comb / comb.sum(),
    })


def weighted_vote(aligned, bobot):
    """Weighted majority voting. bobot: dict {model: bobot global}. Seri -> label terkecil."""
    nama = list(aligned.keys())
    n = len(aligned[nama[0]])
    hasil = np.zeros(n, dtype=int)
    for i in range(n):
        suara = {}
        for m in nama:
            lab = int(aligned[m][i])
            suara[lab] = suara.get(lab, 0.0) + float(bobot[m])
        hasil[i] = sorted(suara.items(), key=lambda x: (-x[1], x[0]))[0][0]
    return hasil


def diagnostik_voting(aligned, s1, s2, s3):
    """Kondisi suara dan perbedaan antar skenario (Bab 19.3)."""
    L = np.column_stack([np.asarray(aligned[m], dtype=int) for m in aligned])
    n_uni = np.array([len(set(r)) for r in L])
    n = len(L)
    kondisi = pd.DataFrame({
        "Kondisi suara": ["Ketiga model sepakat", "Dua model sepakat", "Ketiga model berbeda (seri)"],
        "Jumlah UMKM": [int((n_uni == 1).sum()), int((n_uni == 2).sum()), int((n_uni >= 3).sum())],
    })
    kondisi["Persen"] = kondisi["Jumlah UMKM"] / n * 100
    pasang = pd.DataFrame([
        {"Pasangan": f"{a} vs {b}", "UMKM berbeda label": int(np.sum(np.asarray(x) != np.asarray(y)))}
        for a, b, x, y in [("S1", "S2", s1, s2), ("S1", "S3", s1, s3), ("S2", "S3", s2, s3)]
    ])
    return kondisi, pasang