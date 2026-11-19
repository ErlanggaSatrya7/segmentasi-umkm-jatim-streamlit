"""Tahap Data Cleaning (Bab 4.3.1 - 4.3.3).

Urutan langkah mengikuti notebook V27b, Bab 3 (sel 3.1 sampai 3.7a).
"""
import re

import numpy as np
import pandas as pd

TAHUN_REFERENSI = 2026

COLUMN_ALIASES = {
    "id_usaha": ["id_usaha", "id_binaan", "id", "id_umkm", "kode_umkm", "kode_usaha", "id_dt_binaan_excel"],
    "tahun_mulai_usaha": ["tahun_mulai_usaha", "tahun mulai usaha", "tahun_usaha", "tahun mulai"],
    "status_usaha": ["status_usaha", "status usaha", "status"],
    "sertifikasi": ["sertifikasi"],
    "nib": ["nib", "nomor_induk_berusaha"],
    "umur": ["umur", "usia"],
    "jumlah_tenaga_kerja": ["jumlah_tenaga_kerja", "jumlah tenaga kerja", "tenaga kerja", "jumlah karyawan"],
    "omset": ["omset", "omzet", "pendapatan", "omset tahunan"],
    "gaji_karyawan": ["gaji_karyawan", "gaji karyawan", "biaya tenaga kerja"],
    "biaya_produksi": ["biaya_produksi", "biaya produksi", "biaya operasional"],
    "wilayah_pemasaran": ["wilayah_pemasaran", "wilayah pemasaran", "cakupan_pemasaran"],
    "pemasaran_online": ["pemasaran_online", "pemasaran online", "online marketing", "pemasaran digital"],
    "kesulitan_usaha": ["kesulitan_usaha", "kesulitan usaha", "kesulitan"],
    "jenis_kesulitan": ["jenis_kesulitan", "jenis kesulitan", "jenis_kesulitan_usaha", "kategori kesulitan"],
    "pembinaan_pemerintah": ["pembinaan_pemerintah", "pembinaan pemerintah", "pembinaan", "binaan pemerintah"],
}

NUMERIC_TARGETS = ["tahun_mulai_usaha", "umur", "jumlah_tenaga_kerja",
                   "omset", "gaji_karyawan", "biaya_produksi"]
CLUSTER_TARGETS = ["usia_usaha", "umur", "jumlah_tenaga_kerja", "omset", "gaji_karyawan",
                   "biaya_produksi", "status_usaha", "sertifikasi", "nib", "wilayah_pemasaran",
                   "pemasaran_online", "jenis_kesulitan", "pembinaan_pemerintah"]

STATUS_USAHA_ORDER = {
    "PERSEORANGAN (BELUM ADA LEGALITAS)": 1, "IUMK": 2, "UD": 3, "FIRMA": 4,
    "CV": 5, "YAYASAN": 6, "PT": 7, "PERSERO": 8,
}


def norm_col(x):
    x = str(x).strip().lower()
    x = re.sub(r"[^a-z0-9]+", "_", x)
    return x.strip("_")


def _angka_bersih(seri):
    s = seri.astype("string").str.strip()
    return (s.str.replace(r"(?i)rp", "", regex=True)
             .str.replace(".", "", regex=False)
             .str.replace(",", ".", regex=False)
             .str.replace(r"[^0-9.\-]", "", regex=True))


def _to_na(s):
    s = s.astype("string").str.strip()
    return s.mask(s.isna() | s.isin(["", "-", "nan", "NaN", "None"]))


def _wilayah_ke_kode(v):
    t = str(v).upper()
    if "EKSPOR" in t or "LUAR NEGERI" in t:
        return 4
    if "PROVINSI" in t:
        return 3
    if "ANTAR KAB" in t:
        return 2
    if "LOKAL" in t:
        return 1
    return np.nan


def bersihkan_data(df_raw, tahun_berjalan=TAHUN_REFERENSI):
    """Mengembalikan (df_bersih, log) dengan log berisi hitungan tiap tahap."""
    df = df_raw.copy()
    log = {"baris_awal": len(df)}

    # 3.1 nama kolom
    df.columns = [norm_col(c) for c in df.columns]
    R = {}
    for target, aliases in COLUMN_ALIASES.items():
        R[target] = next((norm_col(a) for a in aliases if norm_col(a) in df.columns), None)

    # 3.2 whitespace dan placeholder
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA,
                                   "N/A": pd.NA, "NA": pd.NA, "-": pd.NA})

    # 3.3 Ya/Tidak
    yes_tokens = {"ya", "yes", "y", "1", "true", "benar"}
    no_tokens = {"tidak", "no", "n", "0", "false", "salah"}

    def yn(x):
        if pd.isna(x):
            return pd.NA
        s = str(x).strip().lower()
        if s in yes_tokens:
            return "Ya"
        if s in no_tokens:
            return "Tidak"
        return str(x).strip()

    for t in ["pemasaran_online", "kesulitan_usaha", "pembinaan_pemerintah"]:
        if R.get(t):
            df[R[t]] = df[R[t]].map(yn).astype("string")

    # 3.3b baris ber-ID ganda dengan teks pada kolom angka
    id_col = R.get("id_usaha")
    n_invalid = 0
    if id_col:
        id_dup = df.duplicated(subset=[id_col], keep=False)
        bad = pd.Series(False, index=df.index)
        for t in ["jumlah_tenaga_kerja", "omset", "gaji_karyawan", "biaya_produksi"]:
            c = R.get(t)
            if c:
                raw_txt = df[c].astype("string").str.strip()
                not_num = pd.to_numeric(_angka_bersih(df[c]), errors="coerce").isna()
                has_val = raw_txt.notna() & ~raw_txt.isin(["", "-"])
                bad |= (not_num & has_val).fillna(False)
        drop_mask = id_dup & bad
        n_invalid = int(drop_mask.sum())
        df = df.loc[~drop_mask].reset_index(drop=True)
    log["baris_tidak_valid"] = n_invalid
    log["baris_setelah_tidak_valid"] = len(df)

    # 3.4 konversi numerik
    for t in NUMERIC_TARGETS:
        c = R.get(t)
        if c:
            df[c] = pd.to_numeric(_angka_bersih(df[c]), errors="coerce")

    # 3.5 validasi rentang -> kosong
    checks = {
        "tahun_mulai_usaha": lambda s: (s < 1900) | (s > tahun_berjalan),
        "umur": lambda s: (s < 15) | (s > 90),
        "jumlah_tenaga_kerja": lambda s: s < 0,
        "omset": lambda s: s < 0,
        "gaji_karyawan": lambda s: s < 0,
        "biaya_produksi": lambda s: s < 0,
    }
    invalid_numerik = {}
    for t, fn in checks.items():
        c = R.get(t)
        if c:
            m = fn(df[c]).fillna(False)
            invalid_numerik[t] = int(m.sum())
            df.loc[m, c] = np.nan
    log["invalid_numerik_sebelum_duplikat"] = invalid_numerik

    # 3.6 duplikat identik
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplikat_identik"] = n_dup
    log["baris_akhir"] = len(df)

    # 3.6b kategorikal
    c_st, c_wp = R["status_usaha"], R["wilayah_pemasaran"]
    c_sert, c_jk = R["sertifikasi"], R["jenis_kesulitan"]
    c_ks, c_po, c_nib = R["kesulitan_usaha"], R["pemasaran_online"], R["nib"]
    kat = {}

    df[c_st] = _to_na(df[c_st]).str.upper()
    df[c_wp] = _to_na(df[c_wp]).str.upper()

    s = _to_na(df[c_sert])
    kat["sertifikasi_strip"] = int(s.isna().sum())
    df[c_sert] = s.fillna("TIDAK ADA").str.upper()

    s = _to_na(df[c_po])
    kat["pemasaran_online_kosong"] = int(s.isna().sum())
    df[c_po] = s

    s = _to_na(df[c_jk]).str.upper()
    ks_tidak = df[c_ks].astype("string").str.strip().str.lower().eq("tidak").fillna(False)
    fill_mask = s.isna() & ks_tidak
    kat["jenis_kesulitan_tidak_ada"] = int(fill_mask.sum())
    s = s.mask(fill_mask, "TIDAK ADA")
    kat["jenis_kesulitan_kosong"] = int(s.isna().sum())
    df[c_jk] = s

    def nib_status(v):
        if pd.isna(v):
            return "TIDAK ADA"
        digits = re.sub(r"\D", "", str(v))
        return "ADA" if (digits and int(digits) != 0) else "TIDAK ADA"

    nib_asli = df[c_nib].astype("string")
    kat["nib_strip"] = int(nib_asli.isna().sum())
    df[c_nib] = df[c_nib].map(nib_status)
    kat["nib_ada"] = int((df[c_nib] == "ADA").sum())
    kat["nib_nol_semua"] = int((df[c_nib].eq("TIDAK ADA") & nib_asli.notna()).sum())
    log["kategorikal"] = kat

    # 3.7 imputasi
    num_cols = [R[t] for t in NUMERIC_TARGETS if R.get(t)]
    cat_cols = [R[t] for t in CLUSTER_TARGETS
                if R.get(t) and R[t] in df.columns and R[t] not in num_cols]
    imp_num = {}
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
        med = df[c].median()
        imp_num[c] = {"diimputasi": int(df[c].isna().sum()), "median": float(med)}
        df[c] = df[c].fillna(float(med))
    imp_cat = {}
    for c in cat_cols:
        mv = df[c].mode(dropna=True)
        fill = mv.iloc[0] if len(mv) else "Tidak Diketahui"
        imp_cat[c] = {"diimputasi": int(df[c].isna().sum()), "modus": str(fill)}
        df[c] = df[c].fillna(fill)
    log["imputasi_numerik"] = imp_num
    log["imputasi_kategorikal"] = imp_cat

    # 3.7a usia usaha
    df["usia_usaha"] = (TAHUN_REFERENSI - df[R["tahun_mulai_usaha"]].astype(float)).clip(lower=0).astype(np.float64)

    # 3.7b encoding ordinal
    teks = df[c_st].astype("string").str.strip().str.upper()
    kode = teks.map(STATUS_USAHA_ORDER)
    kode = kode.fillna(kode.mode().iloc[0]).astype(float)
    df[c_st] = kode
    kode_w = df[c_wp].astype("string").map(_wilayah_ke_kode).astype(float)
    kode_w = kode_w.fillna(kode_w.mode().iloc[0]).astype(float)
    df[c_wp] = kode_w

    def punya_sert(v):
        v = str(v).strip().upper()
        return "TIDAK ADA" if v in ("", "-", "TIDAK ADA", "NAN", "NONE", "<NA>") else "ADA"

    df[c_sert] = df[c_sert].astype("string").map(punya_sert).astype("object")

    log["kolom"] = R
    return df, log