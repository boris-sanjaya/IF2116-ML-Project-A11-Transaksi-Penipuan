# Milestone 5: Advanced Evaluation and Diagnostic Analysis

**Status: notebook siap (`notebooks/06_advanced_experiments.ipynb`, Bagian B); hasil menunggu eksekusi. Laporan belum disusun.**

## Pertanyaan utama
Pada kondisi apa model gagal, dan bukti apa yang menunjukkan penyebab kelemahannya?

## Ketentuan dosen (ringkas)
Dataset, problem statement, dan kandidat model dari milestone sebelumnya tetap. Kerjakan **minimal 4 dari 6** area eksperimen (di sini dikerjakan semuanya); tiap eksperimen memiliki tujuan, prosedur, hasil, interpretasi; sajikan **minimal tiga temuan diagnostik berbasis bukti**; bedakan observasi, interpretasi, dan dugaan penyebab; dokumentasikan konfigurasi; susun rencana optimasi untuk M6.

## Enam eksperimen dan lokasi keluaran
| # | Eksperimen | Keluaran |
|---|---|---|
| 1 | Error distribution | `results/error_analysis/error_characteristics_oof.csv`, `top_error_cases_oof.csv`, `fig_m5_error_distribution.png` |
| 2 | Segment-based performance (Amount, jam) | `segment_amount_oof.csv`, `segment_jam_oof.csv` |
| 3 | Threshold sensitivity | `threshold_sensitivity_oof.csv`, `fig_m5_threshold.png` |
| 4 | Diagnostic curves (PR, ROC) | `fig_m5_pr_roc_oof.png` |
| 5 | Learning curve | `learning_curve.csv`, `fig_m5_learning_curve.png` |
| 6 | Robustness (noise) | `robustness_noise.csv`, `fig_m5_robustness.png` |

Diagnosis memakai prediksi out-of-fold pada data latih sehingga data uji tidak ikut menentukan keputusan.

## Pertanyaan diskusi yang harus dijawab dengan bukti
Pola kesalahan terpenting; segmen yang lebih buruk; underfitting atau overfitting beserta bukti; sensitivitas terhadap threshold, parameter, dan variasi data; kestabilan; kelemahan utama yang belum terselesaikan; perbaikan yang paling berpotensi mengatasinya.
