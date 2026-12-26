"""Feature engineering Milestone 3: 7 fitur baru yang dihitung per baris (stateless, aman dari leakage)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

V_COLS = [f'V{i}' for i in range(1, 29)]
ENG_COLS = ['Amount_log', 'Hour_sin', 'Hour_cos', 'Amount_small', 'Amount_round', 'V_norm', 'V_core_mean']
ENG_DESCRIPTION = {
    'Amount_log': 'ln(1 + Amount): meredam kemiringan distribusi nominal',
    'Hour_sin': 'sin posisi dalam siklus 24 jam (dari Time)',
    'Hour_cos': 'cos posisi dalam siklus 24 jam (dari Time)',
    'Amount_small': '1 bila Amount <= 2 (uji kartu bernominal kecil)',
    'Amount_round': '1 bila Amount > 0 dan kelipatan 10 (nominal bulat)',
    'V_norm': 'norma L2 dari V1-V28 (jarak transaksi dari pusat ruang PCA)',
    'V_core_mean': 'rata-rata V14, V10, V12 (tiga komponen paling berpengaruh pada M1-M2)',
}


def add_engineered(d):
    d = d.copy()
    d['Amount_log'] = np.log1p(d['Amount'])
    tod = (d['Time'] % 86400) / 86400 * 2 * np.pi
    d['Hour_sin'] = np.sin(tod)
    d['Hour_cos'] = np.cos(tod)
    d['Amount_small'] = (d['Amount'] <= 2).astype(int)
    d['Amount_round'] = ((d['Amount'] > 0) & (d['Amount'] % 10 == 0)).astype(int)
    d['V_norm'] = np.sqrt((d[V_COLS] ** 2).sum(axis=1))
    d['V_core_mean'] = d[['V14', 'V10', 'V12']].mean(axis=1)
    return d


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformer tanpa parameter yang dipelajari dari data, sehingga aman dipakai di dalam Pipeline."""
    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.cols_in_ = list(X.columns)
        return self

    def transform(self, X):
        return add_engineered(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.cols_in_ + ENG_COLS)
