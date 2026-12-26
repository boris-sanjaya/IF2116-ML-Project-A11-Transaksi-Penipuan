# Dataset Description

**Sumber:** Machine Learning Group, ULB, *Credit Card Fraud Detection* (Kaggle) [5]. Transaksi kartu kredit pemegang kartu Eropa pada September 2013 selama dua hari.

| Properti | Nilai |
|---|---|
| Jumlah baris | 284.807 |
| Jumlah fitur | 30 (`Time`, `V1`-`V28`, `Amount`) + target `Class` |
| Kelas fraud | 492 (0,1727%) |
| Missing value | 0 |
| Baris duplikat | 1.081 (tidak dihapus pada M1-M3; dicatat sebagai keterbatasan) |

## Deskripsi fitur
`Time`: detik sejak transaksi pertama. `V1`-`V28`: hasil transformasi PCA terhadap fitur asli yang dirahasiakan. `Amount`: nominal transaksi. `Class`: 1 = penipuan, 0 = normal.

## Pembagian data
Stratified 80/20, `random_state=42`: latih 227.845 baris (394 fraud), uji 56.962 baris (98 fraud).

## Penyimpanan
Berkas `creditcard.csv` **tidak** ikut di-commit (lihat `data/README.md`); notebook memuatnya dari `data/raw/` atau mengunduhnya via `kagglehub`.

[5] merujuk `references.md`.
