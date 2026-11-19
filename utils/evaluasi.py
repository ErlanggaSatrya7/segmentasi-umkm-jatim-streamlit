"""Evaluasi S1-S3, baseline berbobot B1-B3, Silhouette Gower, dan tabel perbandingan akhir
(Bab 4.5), dari notebook V27b bab 20."""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from utils.clustering import evaluate_labels
from utils.ensemble import hungarian_align
from utils.skenario import hitung_bobot, tabel_diversity, tabel_quality, weighted_vote


def kategori_silhouette(v):
    """Kategori Kaufman & Rousseeuw."""
    if pd.isna(v):
        return "-"
    if v > 0.70:
        return "struktur kuat"
    if v > 0.50:
        return "struktur wajar"
    if v > 0.25:
        return "struktur lemah"
    return "tidak substansial"


def matriks_gower(X):
    import gower
    from utils.gower_km import prepare_gower_data
    Xg = prepare_gower_data(X)
    cat = np.array([not pd.api.types.is_numeric_dtype(Xg[c].dtype) for c in Xg.columns], dtype=bool)
    return np.asarray(gower.gower_matrix(Xg, cat_features=cat), dtype=np.float64)


def silhouette_gower(D, labels):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return np.nan
    return float(silhouette_score(D, labels, metric="precomputed"))


def baseline_berbobot(raw_labels, X_encoded, k):
    """B1, B2, B3: tiga base clustering TANPA seleksi fitur, rumus sama dengan S1-S3.

    raw_labels: {model: label pada K baseline}. Dievaluasi pada X_encoded (13 fitur).
    Mengembalikan (label per skenario, tabel bobot, dict sama-dengan-model).
    """
    ref = np.asarray(raw_labels["K-Means"], dtype=int)
    aligned = {"K-Means": ref}
    for m in raw_labels:
        if m != "K-Means":
            aligned[m] = np.asarray(hungarian_align(ref, raw_labels[m])[0], dtype=int)

    ev = {m: pd.DataFrame([{"K": k, **evaluate_labels(X_encoded, lab)}])
          for m, lab in raw_labels.items()}
    qt = tabel_quality(ev, k)
    _, div = tabel_diversity(aligned)
    bw = hitung_bobot(qt, div)
    b = bw.set_index("Model")

    label = {
        "B1 Baseline + Majority": weighted_vote(aligned, b["S1"].to_dict()),
        "B2 Baseline + Quality": weighted_vote(aligned, b["S2"].to_dict()),
        "B3 Baseline + Quality-Diversity": weighted_vote(aligned, b["S3"].to_dict()),
    }
    sama = {}
    for nama, lab in label.items():
        persis = [m for m in aligned if np.array_equal(lab, aligned[m])]
        sama[nama] = persis[0] if persis else "-"
    return label, bw, sama


def tabel_perbandingan(skenario_label, X_eval_by_group, gower_by_group, n_fitur, k_by_group):
    """Enam baris B1, B2, B3, S1, S2, S3.

    skenario_label: {nama: (kelompok 'B'/'S', label)}.
    X_eval_by_group: {'B': X_encoded, 'S': X_eval_fe}; gower_by_group: {'B': D, 'S': D}.
    """
    baris = []
    for nama, (grp, lab) in skenario_label.items():
        m = evaluate_labels(X_eval_by_group[grp], lab)
        vc = pd.Series(lab).value_counts()
        sg = silhouette_gower(gower_by_group[grp], lab)
        baris.append({
            "Skenario": nama, "Jumlah Fitur": n_fitur[grp], "K": k_by_group[grp],
            "SC": m["Silhouette"], "DBI": m["DBI"], "CHI": m["CHI"],
            "SC (Gower)": sg, "Kategori SC Gower": kategori_silhouette(sg),
            "Cluster Min": int(vc.min()), "Cluster Max": int(vc.max()),
        })
    return pd.DataFrame(baris)