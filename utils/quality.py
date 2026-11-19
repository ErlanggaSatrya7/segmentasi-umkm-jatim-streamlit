"""Skor Mean Quality dan pemilihan K (Bab 4.4.1), disalin dari notebook V27b."""
import pandas as pd


def minmax_series(s, higher_better=True):
    s = pd.Series(s, dtype=float)
    if abs(s.max() - s.min()) < 1e-12:
        return pd.Series(1.0, index=s.index)
    if higher_better:
        return (s - s.min()) / (s.max() - s.min())
    return (s.max() - s) / (s.max() - s.min())


def pilih_k(eval_tables, labels_by_model):
    """eval_tables: {nama model: tabel evaluasi}. labels_by_model: {nama model: {K: label}}.

    Normalisasi min-max dilakukan per model di seluruh K. Mengembalikan
    (tabel Quality per model, Mean Quality per K, K terpilih).
    """
    baris = []
    for nama, tab in eval_tables.items():
        t = tab.set_index("K")
        q = pd.DataFrame(index=t.index)
        q["Silhouette_N"] = minmax_series(t["Silhouette"], True)
        q["DBI_N"] = minmax_series(t["DBI"], False)
        q["CHI_N"] = minmax_series(t["CHI"], True)
        q["Quality"] = q.mean(axis=1)
        q["Model"] = nama
        baris.append(q.reset_index())
    kualitas = pd.concat(baris, ignore_index=True)

    mean_q = kualitas.groupby("K")["Quality"].mean().sort_values(ascending=False)

    k_valid = set.intersection(*[set(v.keys()) for v in labels_by_model.values()])
    mean_valid = mean_q[mean_q.index.isin(k_valid)]
    if len(mean_valid) == 0:
        raise RuntimeError("Tidak ada K yang valid pada ketiga base clustering.")
    return kualitas, mean_q, int(mean_valid.index[0])