"""Feature selection: SelectKBest (ANOVA-F), CorrelationFilter, dan aturan one-standard-error untuk memilih k."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif, mutual_info_classif


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Membuang salah satu dari pasangan fitur dengan |r| > threshold (yang dipertahankan: skor F lebih tinggi)."""
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y):
        X = pd.DataFrame(X)
        Fs = pd.Series(f_classif(X, y)[0], index=X.columns).fillna(0)
        C = X.corr().abs()
        keep = []
        for c in Fs.sort_values(ascending=False).index:
            if all(C.loc[c, k] <= self.threshold for k in keep):
                keep.append(c)
        self.keep_ = [c for c in X.columns if c in keep]
        self.dropped_ = [c for c in X.columns if c not in keep]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.keep_)


def select_k_1se(sweep, mean_col='pr_auc_mean', std_col='pr_auc_std', k_col='k'):
    """Aturan one-standard-error: k terkecil dengan skor >= (skor terbaik - std konfigurasi terbaik)."""
    best = sweep.loc[sweep[mean_col].idxmax()]
    thr = best[mean_col] - best[std_col]
    return int(sweep.loc[sweep[mean_col] >= thr, k_col].min())


def cohen_d(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


def feature_target_relation(X, y, mi_sample_normal=40000, seed=42):
    """Hubungan tiap fitur dengan target (hanya data latih): korelasi, F, mutual information, KS, Cohen d."""
    F, p = f_classif(X, y)
    idx1 = np.where(y.values == 1)[0]
    idx0 = np.where(y.values == 0)[0]
    rng = np.random.RandomState(seed)
    idx = np.concatenate([idx1, rng.choice(idx0, size=min(mi_sample_normal, len(idx0)), replace=False)])
    mi = mutual_info_classif(X.iloc[idx], y.iloc[idx], random_state=seed)
    out = pd.DataFrame({
        'korelasi_target': X.corrwith(y), 'F_anova': F, 'p_value': p, 'mutual_info': mi,
        'KS': {c: stats.ks_2samp(X.loc[y == 1, c], X.loc[y == 0, c]).statistic for c in X.columns},
        'cohen_d': {c: cohen_d(X.loc[y == 1, c], X.loc[y == 0, c]) for c in X.columns},
    }, index=X.columns)
    out.index.name = 'fitur'
    return out.sort_values('F_anova', ascending=False)
