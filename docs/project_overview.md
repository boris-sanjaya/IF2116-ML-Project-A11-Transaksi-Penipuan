# Project Overview

**Project ID:** A11 | **Kelompok:** Stella | **Kelas:** IF-A | **Mata kuliah:** IF2116 Machine Learning

## Latar belakang
Penipuan kartu kredit menimbulkan kerugian finansial bagi bank dan pemegang kartu, sementara transaksi penipuan sangat jarang dibanding transaksi normal [1], [2]. Sistem deteksi harus menangkap sebanyak mungkin penipuan tanpa membanjiri analis dengan peringatan palsu.

## Tujuan
Membangun dan mengevaluasi model machine learning klasik yang mendeteksi transaksi penipuan pada dataset *Credit Card Fraud Detection*, lalu menentukan model dan konfigurasi fitur yang layak digunakan berdasarkan bukti eksperimen (bukan hanya skor tertinggi).

## Ruang lingkup
Klasifikasi biner terawasi, hanya algoritma machine learning klasik (tidak memakai deep learning), data tabular numerik. Dataset dan rumusan masalah tidak berubah sejak Milestone 1.

## Alur pengerjaan
M1: rumusan masalah, EDA, preprocessing, baseline. M2: model kandidat dan tuning awal. M3: feature analysis, feature engineering, feature selection. M4: model dan representasi lanjutan. M5: diagnosis kesalahan, threshold, learning curve, robustness. M6: tuning lanjutan dan pemilihan model final. M7: interpretasi, reproducibility, finalisasi repositori dan laporan akhir.

## Temuan utama sampai Milestone 2 (hasil nyata, lihat `experiments/`)
Random Forest adalah model terbaik pada Milestone 1 (PR-AUC CV 0,842 ± 0,019; PR-AUC uji 0,862; precision 0,962; recall 0,765). Pada Milestone 2, tidak ada model tambahan (Gaussian NB, Linear SVM, HistGradientBoosting) yang melampaui Random Forest dan tuning tidak memperbaiki HistGradientBoosting (PR-AUC CV 0,746 default vs 0,751 tuned). Temuan milestone berikutnya dicatat di `reports/`.

## Referensi
Daftar lengkap: [`references.md`](references.md).
