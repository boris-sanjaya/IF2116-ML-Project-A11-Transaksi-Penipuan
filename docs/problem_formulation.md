# Problem Formulation

## Rumusan masalah
Diberikan fitur sebuah transaksi kartu kredit (`Time`, `Amount`, dan 28 komponen PCA anonim `V1`-`V28`), prediksi apakah transaksi tersebut penipuan (`Class = 1`) atau normal (`Class = 0`).

## Jenis masalah
Klasifikasi biner terawasi dengan kelas sangat tidak seimbang (rasio sekitar 578 : 1).

## Pertanyaan penelitian
1. Seberapa baik model machine learning klasik mendeteksi penipuan dibanding baseline?
2. Apakah feature engineering dan feature selection meningkatkan kualitas model secara konsisten?
3. Di mana dan mengapa model gagal (segmen, threshold, kestabilan)?
4. Model dan konfigurasi mana yang layak dipilih sebagai model final, dengan mempertimbangkan kinerja, stabilitas, kompleksitas, dan efisiensi?

## Metrik evaluasi
**PR-AUC (average precision)** sebagai metrik utama karena kelas positif sangat jarang [3]. Pendamping: recall (penipuan yang tertangkap), precision (peringatan yang benar), F1, ROC-AUC, dan MCC [4]. Accuracy tidak dipakai sebagai dasar keputusan karena model yang selalu menebak "normal" sudah mencapai 99,83%.

## Protokol
Pembagian stratified 80/20 (`random_state=42`); validasi silang 5-fold stratified pada data latih; evaluasi akhir sekali pada data uji; threshold bawaan 0,5 kecuali ditentukan dari data latih; `class_weight` seimbang untuk model yang mendukungnya; scaling dan seleksi fitur di dalam `Pipeline`.

## Batasan
Fitur `V1`-`V28` anonim sehingga interpretasi domain terbatas; data uji hanya memuat 98 fraud sehingga estimasi memiliki ketidakpastian yang besar; dataset berasal dari dua hari transaksi di Eropa pada 2013 sehingga generalisasi ke kondisi lain tidak dijamin.

[1] sampai [4] merujuk daftar pada `references.md`.
