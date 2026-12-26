# Milestone 6: Advanced Hyperparameter Tuning and Model Selection

**Status: notebook siap (`07_hyperparameter_tuning`, `08_model_comparison`); hasil menunggu eksekusi. Laporan belum disusun.**

## Luaran dosen
Laporan PDF; eksperimen tuning; konfigurasi hyperparameter terbaik; tabel perbandingan model; keputusan model final beserta justifikasi; pembaruan repositori GitHub.

## Ketentuan (ringkas)
Evaluasi ulang hasil M1-M5 (preprocessing, FE/FS, baseline, kandidat, validasi dan metrik) sebelum tuning; tentukan kandidat (baseline dipertahankan, minimal dua kandidat dari keluarga algoritma berbeda, dengan alasan); tuning minimal dua kandidat (GridSearchCV, RandomizedSearchCV, atau Optuna) dengan ruang pencarian dan jumlah percobaan terdokumentasi; multi-model comparison (algoritma, hyperparameter terbaik, metrik, mean dan std CV, waktu, kelebihan dan keterbatasan); pemeriksaan validitas: CV benar, preprocessing dalam Pipeline, FS tanpa informasi fold validasi, SMOTE hanya pada fold latih (bila dipakai), data uji tidak untuk memilih hyperparameter, random state dicatat; tetapkan model final (skor tertinggi tidak otomatis terbaik; pertimbangkan stabilitas, kompleksitas, efisiensi, kesesuaian tujuan, keterbatasan).

## Format laporan (ringkas, bukan laporan proyek ditulis ulang)
Project Identity; Experiment Review; Candidate Models (baseline dan kandidat); Tuning Strategy (metode, hyperparameter, rentang, distribusi percobaan, CV, random state, Pipeline); Experimental Setup; Tuning Results; Hyperparameter Analysis; Model Comparison; Final Model (justifikasi); Limitations.

## Tabel wajib
Tabel 1 Evaluasi proses (preprocessing, FE/FS, validasi, metrik); Tabel 2 Hasil tuning (model, metode, best CV score, best params); Tabel 3 Model comparison matrix; Tabel 4 Justifikasi model final.

## Artefak
Notebook tuning; hasil eksperimen (`experiments/hyperparameter_tuning/`); konfigurasi hyperparameter (`best_params_m6.json`, `models/model_config.json`); tabel perbandingan (`results/tables/model_comparison_m6.csv`); visualisasi (`results/figures/fig_m6_*.png`); dokumentasi keputusan model final.
