"""Evaluasi: validasi silang, metrik, threshold, analisis error, learning curve, dan robustness."""
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import cross_validate, cross_val_predict, learning_curve
from sklearn.metrics import (precision_score, recall_score, f1_score, average_precision_score, roc_auc_score,
                             confusion_matrix, matthews_corrcoef)

SCORING = {'pr_auc': 'average_precision', 'recall': 'recall', 'precision': 'precision', 'f1': 'f1', 'roc_auc': 'roc_auc'}


def score_of(pipe, X):
    """Skor kontinu: probabilitas bila ada, kalau tidak decision_function (mis. LinearSVC)."""
    return pipe.predict_proba(X)[:, 1] if hasattr(pipe, 'predict_proba') else pipe.decision_function(X)


def run_cv(name, pipe, X, y, cv, n_jobs=1, return_folds=False):
    """Validasi silang dengan 5 metrik. Mengembalikan baris ringkasan (rata-rata, std, waktu)."""
    t = time.time()
    res = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)
    row = {'Model': name}
    for m in SCORING:
        row[m + '_mean'] = res['test_' + m].mean()
        row[m + '_std'] = res['test_' + m].std()
    row['time_s'] = time.time() - t
    if return_folds:
        folds = pd.DataFrame({'Model': name, 'fold': np.arange(1, len(res['test_pr_auc']) + 1),
                              **{m: res['test_' + m] for m in SCORING}})
        return row, folds
    return row


def confusion_metrics(y_true, s, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {'PR-AUC': average_precision_score(y_true, s), 'ROC-AUC': roc_auc_score(y_true, s),
            'Precision': precision_score(y_true, pred, zero_division=0), 'Recall': recall_score(y_true, pred),
            'F1': f1_score(y_true, pred), 'MCC': matthews_corrcoef(y_true, pred),
            'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn)}


def fit_eval(name, pipe, X_tr, y_tr, X_te, y_te, threshold=None):
    """Latih pada data latih, evaluasi pada data uji. threshold=None memakai predict() bawaan model."""
    t = time.time()
    m = clone(pipe).fit(X_tr, y_tr)
    fit_s = time.time() - t
    s = score_of(m, X_te)
    pred = m.predict(X_te) if threshold is None else (s >= threshold).astype(int)
    return {'Model': name, **confusion_metrics(y_te, s, pred), 'fit_time_s': fit_s}, m, s, pred


def threshold_sweep(y, s, thresholds):
    """Dampak threshold terhadap FP, FN, precision, recall, F1."""
    rows = []
    for t in thresholds:
        pred = (s >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({'threshold': t, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                     'precision': precision_score(y, pred, zero_division=0),
                     'recall': recall_score(y, pred), 'f1': f1_score(y, pred, zero_division=0)})
    return pd.DataFrame(rows)


def oof_scores(pipe, X, y, cv, n_jobs=1):
    """Skor out-of-fold pada data latih (untuk diagnosis tanpa memakai data uji)."""
    method = 'predict_proba' if hasattr(pipe, 'predict_proba') else 'decision_function'
    s = cross_val_predict(pipe, X, y, cv=cv, method=method, n_jobs=n_jobs)
    return s[:, 1] if s.ndim == 2 else s


def outcome_labels(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    return np.select([(y == 1) & (pred == 1), (y == 0) & (pred == 1), (y == 1) & (pred == 0)], ['TP', 'FP', 'FN'], 'TN')


def segment_table(df, seg_col, y_col='y', pred_col='pred', score_col='score'):
    """Performa per segmen: jumlah, jumlah fraud, recall, precision, F1, PR-AUC (bila kedua kelas ada)."""
    rows = []
    for seg, g in df.groupby(seg_col, observed=True):
        y = g[y_col].values; p = g[pred_col].values
        r = {'segmen': str(seg), 'n': len(g), 'n_fraud': int(y.sum()), 'n_prediksi_fraud': int(p.sum()),
             'recall': recall_score(y, p, zero_division=0) if y.sum() else np.nan,
             'precision': precision_score(y, p, zero_division=0) if p.sum() else np.nan,
             'f1': f1_score(y, p, zero_division=0) if y.sum() else np.nan,
             'pr_auc': average_precision_score(y, g[score_col].values) if 0 < y.sum() < len(y) else np.nan}
        rows.append(r)
    return pd.DataFrame(rows)


def learning_curve_table(pipe, X, y, cv, sizes=(0.1, 0.25, 0.5, 0.75, 1.0), n_jobs=1):
    """Learning curve (PR-AUC) untuk membaca underfitting/overfitting."""
    ts, tr, va = learning_curve(pipe, X, y, cv=cv, train_sizes=list(sizes), scoring='average_precision', n_jobs=n_jobs, shuffle=True, random_state=42)
    return pd.DataFrame({'n_train': ts, 'train_mean': tr.mean(1), 'train_std': tr.std(1),
                         'val_mean': va.mean(1), 'val_std': va.std(1)})


def noise_robustness_cv(pipe, X, y, cv, scales=(0.0, 0.1, 0.25, 0.5, 1.0), seed=42, cols=None):
    """Tambahkan noise Gaussian (skala x simpangan baku fitur data latih fold) pada fold validasi; model dilatih pada data bersih."""
    cols = cols or [c for c in X.columns if c.startswith('V')]
    rng = np.random.RandomState(seed)
    rows = []
    for i, (tr, va) in enumerate(cv.split(X, y), 1):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        sd = X.iloc[tr][cols].std()
        for sc in scales:
            Xv = X.iloc[va].copy()
            if sc > 0:
                Xv[cols] = Xv[cols] + rng.normal(0, 1, size=(len(Xv), len(cols))) * sd.values * sc
            s = score_of(m, Xv); pred = m.predict(Xv)
            rows.append({'fold': i, 'noise_scale': sc, 'pr_auc': average_precision_score(y.iloc[va], s),
                         'recall': recall_score(y.iloc[va], pred), 'precision': precision_score(y.iloc[va], pred, zero_division=0),
                         'f1': f1_score(y.iloc[va], pred, zero_division=0)})
    d = pd.DataFrame(rows)
    return d.groupby('noise_scale').agg(['mean', 'std']).drop(columns='fold')


def paired_comparison(folds, ref_config, metric='pr_auc', group_col='Model', config_col='Config'):
    """Perbandingan berpasangan antar fold terhadap konfigurasi acuan (lebih baik di x/5 fold, uji-t berpasangan)."""
    rows = []
    for m, g in folds.groupby(group_col):
        ref = g[g[config_col] == ref_config].sort_values('fold')[metric].values
        for c, gc in g.groupby(config_col):
            if c == ref_config:
                continue
            d = gc.sort_values('fold')[metric].values - ref
            p = stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else np.nan
            rows.append({'Model': m, 'Config': c, 'metrik': metric, 'selisih_rata2': d.mean(), 'selisih_std': d.std(),
                         'fold_lebih_baik': int((d > 0).sum()), 'dari_fold': len(d), 'p_value_paired_t': p})
    return pd.DataFrame(rows)
