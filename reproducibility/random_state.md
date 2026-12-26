# Random state

Semua proses acak memakai seed **42**.

| Komponen | Pengaturan |
|---|---|
| Pembagian latih/uji | `train_test_split(test_size=0.2, stratify=y, random_state=42)` |
| Validasi silang utama | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| Validasi dalam tuning M2 | `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` |
| Model | `random_state=42` pada seluruh estimator yang memilikinya |
| Pencarian acak | `RandomizedSearchCV(random_state=42)` |
| Sampel mutual information | `RandomState(42)` |
| Noise robustness | `RandomState(42)` |

Verifikasi pembagian: `src.data_preprocessing.split_data` memeriksa bahwa latih = 227.845 baris dengan 394 fraud dan uji memuat 98 fraud pada dataset penuh.

Catatan: waktu komputasi dapat berbeda antar eksekusi (beban mesin Colab) walaupun metriknya sama.
