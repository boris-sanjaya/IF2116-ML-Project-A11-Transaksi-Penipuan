# Run Instructions

## Opsi 1: Google Colab (disarankan)
1. Buka notebook dari GitHub: `File > Open notebook > GitHub`, tempel `https://github.com/boris-sanjaya/Transaksi-Penipuan`, pilih notebook di folder `notebooks/`.
2. Sel pertama setiap notebook mencari root repositori; bila tidak ditemukan di Colab, repositori di-clone otomatis ke `/content/repo` dan dependensi diinstal.
3. Data diunduh otomatis lewat `kagglehub`; bila gagal, unggah `creditcard.csv` saat diminta.
4. Jalankan `Runtime > Run all`. Hasil tersimpan di `experiments/`, `results/`, dan `models/`. Di Colab, hasil hilang saat sesi berakhir: unduh atau commit keluarannya.

## Opsi 2: Lokal
```bash
git clone https://github.com/boris-sanjaya/Transaksi-Penipuan.git
cd Transaksi-Penipuan
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# letakkan creditcard.csv di data/raw/ (atau biarkan notebook mengunduh via kagglehub)
jupyter notebook
```

## Urutan eksekusi
| Urutan | Notebook | Perkiraan waktu (Colab gratis) | Prasyarat |
|---|---|---|---|
| 1 | `01_data_understanding` | 1 menit | data |
| 2 | `02_eda` | 3 menit | data |
| 3 | `03_preprocessing` | 1 menit | data |
| 4 | `04_baseline_model` | 3 menit (tanpa Random Forest) | data |
| 5 | `05_candidate_models` | 15-25 menit | data |
| 6 | `experiments/feature_experiments/Milestone3_*.ipynb` | 20-40 menit | data; salin hasilnya ke folder yang sama |
| 7 | `06_advanced_experiments` | 30-60 menit | opsional: hasil M3 |
| 8 | `07_hyperparameter_tuning` | 30-60 menit | data |
| 9 | `08_model_comparison` | 10-20 menit | `best_params_m6.json` dari notebook 07 |
| 10 | `09_final_model_evaluation` | 5-10 menit | `models/model_config.json` dari notebook 08 |

Waktu hanya perkiraan; ukur ulang dan catat pada laporan.

## Variabel lingkungan
`QUICK=1` mengurangi iterasi pencarian dan ukuran learning curve **hanya untuk uji cepat**; hasil laporan harus dibuat tanpa `QUICK`.

## Opsi tambahan
`RUN_RF = True` pada notebook `04` menjalankan Random Forest (sekitar 20 menit untuk validasi silang).

## Menjalankan tanpa Jupyter
Seluruh logika ada di `src/`, mis.:
```python
from src import data_preprocessing as dp, models as mdl, evaluation as ev
df = dp.load_data(); X_tr, X_te, y_tr, y_te = dp.split_data(df)
print(ev.run_cv('LR', mdl.make_pipe(mdl.get_models(False)['Logistic Regression']()), X_tr, y_tr, dp.get_cv()))
```
