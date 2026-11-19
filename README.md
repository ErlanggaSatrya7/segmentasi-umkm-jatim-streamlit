# Segmentasi UMKM Jawa Timur (Streamlit)

Aplikasi web berbasis Streamlit untuk skripsi **"Segmentasi UMKM Provinsi Jawa Timur Menggunakan Metode Weighted Ensemble Clustering Berbasis Fuzzy Entropy"**.

Aplikasi menampilkan tahapan pengolahan data dan hasil segmentasi UMKM secara otomatis setelah pengguna mengunggah berkas Excel data UMKM.

- **Penulis:** Erlangga Satrya Husada (230441100101)
- **Program studi:** S1 Sistem Informasi, Fakultas Teknik, Universitas Trunojoyo Madura
- **Pembimbing I:** Dr. Yeni Kustiyahningsih, S.Kom., M.Kom.
- **Pembimbing II:** Prof. Wahyudi Agustiono, S.Kom., M.Sc., Ph.D.

## Metode

1. Seleksi fitur dengan **Fuzzy Entropy** (threshold median Informativeness).
2. Tiga *base clustering*: **K-Means**, **Gower K-Medoids**, dan **K-Prototypes**.
3. Penyelarasan label dengan **Hungarian Alignment**.
4. *Consensus clustering* dengan tiga skenario voting: **Majority Voting**, **Quality-based Weighted Voting**, dan **Quality-Diversity Weighted Voting**.
5. Evaluasi dengan **Silhouette Coefficient (SC)**, **Davies-Bouldin Index (DBI)**, dan **Calinski-Harabasz Index (CHI)**.

## Halaman aplikasi

Urutan halaman mengikuti alur CRISP-DM pada Bab IV skripsi.

| Halaman | Isi |
| --- | --- |
| app | Unggah berkas Excel dan ringkasan data |
| Data Preparation | Pembersihan, validasi, dan imputasi data |
| Transformasi dan Hopkins | Transformasi log1p, standardisasi, encoding, dan uji Hopkins Statistic |
| Baseline | Clustering 13 fitur tanpa seleksi fitur dan tanpa pembobotan |
| Fuzzy Entropy | Seleksi fitur dengan Fuzzy Entropy |
| Base Clustering FE | Tiga base clustering pada fitur terpilih |
| Bobot dan Konsensus | Hungarian Alignment, Quality, Diversity, dan consensus S1 sampai S3 |
| Evaluasi dan Perbandingan | Perbandingan skenario berdasarkan SC, DBI, dan CHI |
| Profil Cluster | Karakteristik tiap cluster hasil segmentasi |

## Cara menjalankan

Membutuhkan Python 3.10 atau lebih baru.

```bash
# 1. Buat dan aktifkan virtual environment (Windows PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1

# 2. Pasang library
pip install -r requirements.txt

# 3. Jalankan aplikasi
streamlit run app.py
```

Setelah aplikasi terbuka di browser, unggah berkas Excel data UMKM di halaman depan, lalu buka halaman-halaman pada menu samping secara berurutan dari atas ke bawah.

## Format data

Berkas Excel harus memiliki sheet bernama **`Data UKM`** dengan kolom yang sama seperti data asli dari Dinas Koperasi dan UKM Provinsi Jawa Timur (43 kolom).

> **Data tidak disertakan dalam repositori ini.** Data berisi informasi pelaku usaha (nama pemilik, nama usaha, dan alamat) sehingga tidak dipublikasikan. Data hanya digunakan untuk keperluan penelitian.

## Ringkasan hasil

- Data awal 2.000 UMKM menjadi 1.368 UMKM setelah pembersihan, dengan 13 variabel.
- Fuzzy Entropy memilih 8 dari 13 fitur.
- Jumlah cluster terbaik K = 2.
- Detail hasil dan pembahasan ada pada naskah skripsi.