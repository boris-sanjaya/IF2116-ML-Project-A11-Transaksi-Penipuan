# Data

Dataset: *Credit Card Fraud Detection* (MLG-ULB, Kaggle), berkas `creditcard.csv` (sekitar 150 MB). Berkas data **tidak di-commit** ke GitHub (lihat `.gitignore`).

| Folder | Isi |
|---|---|
| `raw/` | `creditcard.csv` asli, tidak boleh diubah |
| `processed/` | keluaran turunan kecil, mis. `split_indices.npz` (indeks pembagian latih/uji dari notebook 03) |
| `external/` | data eksternal (tidak dipakai pada proyek ini) |

## Cara mendapatkan data
1. Unduh manual dari https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud dan simpan sebagai `data/raw/creditcard.csv`; atau
2. biarkan notebook mengunduhnya otomatis lewat `kagglehub` (butuh koneksi internet; di Colab bila gagal akan diminta mengunggah berkas).

Verifikasi: 284.807 baris, 31 kolom, 492 fraud, tanpa missing value.
