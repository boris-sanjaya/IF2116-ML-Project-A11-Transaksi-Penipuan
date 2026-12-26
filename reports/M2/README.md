# Milestone 2: Model Kandidat dan Tuning Awal

**Status: selesai dan dikumpulkan.** Laporan: `Laporan_Milestone2_A11.pdf`. Notebook: `notebooks/05_candidate_models.ipynb`. Hasil: `experiments/candidate_models/`, `experiments/hyperparameter_tuning/`, `experiments/model_comparison/`.

Hasil utama: tidak ada model M2 yang melampaui Random Forest M1; tuning HistGradientBoosting tidak memperbaiki PR-AUC CV (0,746 default vs 0,751 tuned) dan menurunkan F1 uji (0,481 menjadi 0,352). Permutation importance: V14, V10, V12 teratas.
