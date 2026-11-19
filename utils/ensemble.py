"""Hungarian alignment dan consensus B1 / Majority Voting (Bab 4.5), dari notebook V27b bab 9-10."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def hungarian_align(reference_labels, target_labels):
    """Sejajarkan label target ke label referensi. Mengembalikan (label, mapping, overlap)."""
    ref = np.asarray(reference_labels)
    tgt = np.asarray(target_labels)
    ref_labels = np.unique(ref)
    tgt_labels = np.unique(tgt)

    overlap = np.zeros((len(ref_labels), len(tgt_labels)), dtype=int)
    for i, r in enumerate(ref_labels):
        for j, t in enumerate(tgt_labels):
            overlap[i, j] = np.sum((ref == r) & (tgt == t))

    row_ind, col_ind = linear_sum_assignment(-overlap)
    mapping = {tgt_labels[j]: ref_labels[i] for i, j in zip(row_ind, col_ind)}
    aligned = np.array([mapping.get(x, x) for x in tgt])
    return aligned, mapping, overlap


def majority_vote_equal(label_matrix):
    """Suara terbanyak; bila seri, label terkecil (deterministik)."""
    label_matrix = np.asarray(label_matrix)
    hasil = []
    for row in label_matrix:
        nilai, jumlah = np.unique(row, return_counts=True)
        hasil.append(np.min(nilai[jumlah == jumlah.max()]))
    return np.asarray(hasil)


def bentuk_b1(lab_kmeans, lab_gower, lab_kproto):
    """B1: K-Means sebagai referensi, Gower dan K-Prototypes disejajarkan, lalu voting."""
    al_gw, map_gw, ov_gw = hungarian_align(lab_kmeans, lab_gower)
    al_kp, map_kp, ov_kp = hungarian_align(lab_kmeans, lab_kproto)
    matriks = np.column_stack([lab_kmeans, al_gw, al_kp])
    konsensus = majority_vote_equal(matriks)
    suara = np.array([np.sum(r == c) for r, c in zip(matriks, konsensus)])
    return {
        "konsensus": konsensus, "matriks": matriks,
        "aligned_gower": al_gw, "aligned_kproto": al_kp,
        "overlap_gower": ov_gw, "overlap_kproto": ov_kp,
        "suara": suara, "agreement": suara / matriks.shape[1],
        "kesepakatan_gower": float(np.mean(np.asarray(lab_kmeans) == al_gw)),
        "kesepakatan_kproto": float(np.mean(np.asarray(lab_kmeans) == al_kp)),
    }