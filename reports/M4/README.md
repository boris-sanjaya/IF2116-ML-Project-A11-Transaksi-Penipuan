# Milestone 4: Advanced Model Development and Domain-Specific Representation

**Status: notebook siap (`notebooks/06_advanced_experiments.ipynb`, Bagian A); hasil menunggu eksekusi. Laporan belum disusun.**

## Ketentuan dosen (ringkas)
Mendiagnosis model sebelumnya (kelemahan, kesalahan berulang, kesesuaian representasi fitur, pendekatan yang belum dieksplorasi); mengeksplorasi minimal satu pendekatan model atau representasi baru; eksperimen komparatif dengan model sebelumnya pada dataset dan protokol evaluasi yang konsisten; menentukan kandidat untuk tahap berikutnya. Peningkatan performa tidak diwajibkan; hasil negatif valid bila dianalisis. Proyek berbasis teks memiliki persyaratan khusus (Bag-of-Words, TF-IDF, unigram/bigram, Naive Bayes); **tidak berlaku untuk proyek ini (data tabular)**.

## Pertanyaan yang harus dijawab (bukan hanya melaporkan skor tertinggi)
1. Apakah model baru memberi peningkatan performa? 2. Apakah representasi data baru lebih sesuai? 3. Apakah peningkatan konsisten? 4. Apakah kompleksitas model meningkat? 5. Apa kelemahan pendekatan? 6. Model mana yang layak dikembangkan lebih lanjut?

## Pendekatan di repositori ini
Extra Trees dan Stacking (LR + HGB) dibandingkan dengan HistGradientBoosting pada protokol yang sama, memakai konfigurasi fitur hasil M3. Alasan pemilihan dan tabel eksperimen (Experiment, Model, Representation, Result, Notes) disusun pada laporan.
