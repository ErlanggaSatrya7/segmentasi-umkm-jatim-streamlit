import numpy as np
import pandas as pd

from utils.cleaning import bersihkan_data
from utils.fuzzy_entropy import seleksi_fitur_fe
from utils.preprocessing import siapkan_data_clustering
from utils.base_fe import siapkan_fe
from utils.prediksi import latih_model, prediksi

raw = pd.read_excel("data/Data-UKM-JATIM-fix-revisi.xlsx", sheet_name="Data UKM")
df, log = bersihkan_data(raw)
h = siapkan_data_clustering(df, log)
fe = seleksi_fitur_fe(h["X_raw"], 2)
rep = siapkan_fe(h["X_raw"], fe["selected"], h["num_cols"], h["cat_cols"])

model = latih_model(rep["X_fe_raw"], rep["fe_num_cols"], rep["fe_cat_cols"], k=2)

# Bobot S3 dari notebook (K-Means, Gower, K-Prototypes)
s3 = {"K-Means": 0.0, "Gower K-Medoids": 0.0873, "K-Prototypes": 0.9127}
hasil = prediksi(model, rep["X_fe_raw"], s3)

print("Ukuran S3 prediksi:", np.bincount(hasil["akhir"]))
for m, lab in hasil["suara_mentah"].items():
    sama = (lab == model["label_latih"][m]).mean() * 100
    print(f"{m}: sama dengan label latih {sama:.2f}%")