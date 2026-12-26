"""Fungsi visualisasi (matplotlib/seaborn). Semua fungsi menyimpan gambar bila `path` diberikan."""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score, roc_auc_score, confusion_matrix

sns.set_theme(style='whitegrid')
BLUE, RED, ORANGE = '#4c72b0', '#c44e52', '#dd8452'


def _save(fig, path, show=True):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def plot_class_distribution(y, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    vc = y.value_counts().sort_index()
    ax[0].bar(['Normal (0)', 'Fraud (1)'], vc.values, color=[BLUE, RED]); ax[0].set_title('Jumlah transaksi per kelas')
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f'{v:,}', ha='center', va='bottom')
    ax[1].bar(['Normal (0)', 'Fraud (1)'], vc.values, color=[BLUE, RED]); ax[1].set_yscale('log'); ax[1].set_title('Skala log')
    _save(fig, path)


def plot_amount_time(df, path=None):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for cl, col in ((0, BLUE), (1, RED)):
        d = df[df['Class'] == cl]
        ax[0].hist(np.log1p(d['Amount']), bins=40, alpha=.55, density=True, color=col, label=f'Class {cl}')
        ax[1].hist((d['Time'] % 86400) / 3600, bins=24, alpha=.55, density=True, color=col, label=f'Class {cl}')
    ax[0].set_title('log(1 + Amount)'); ax[1].set_title('Jam dalam sehari (dari Time)')
    ax[2].scatter(df.loc[df['Class'] == 0, 'Time'].sample(5000, random_state=0), df.loc[df['Class'] == 0, 'Amount'].sample(5000, random_state=0), s=3, alpha=.3, color=BLUE, label='Normal (sampel)')
    ax[2].scatter(df.loc[df['Class'] == 1, 'Time'], df.loc[df['Class'] == 1, 'Amount'], s=8, color=RED, label='Fraud')
    ax[2].set_yscale('symlog'); ax[2].set_title('Time vs Amount'); ax[0].legend(); ax[2].legend()
    _save(fig, path)


def plot_corr_heatmap(X, path=None, title='Korelasi antar fitur'):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(X.corr(), cmap='coolwarm', center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={'shrink': .7}); ax.set_title(title)
    _save(fig, path)


def plot_top_features(rel, col='F_anova', n=15, path=None):
    r = rel[col].abs().sort_values(ascending=False).head(n)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5)); ax.barh(r.index, r.values, color=BLUE); ax.set_title(f'{n} fitur teratas menurut {col}')
    _save(fig, path)


def plot_pr_roc(curves, y, path=None):
    """curves: dict nama -> skor. Menggambar kurva PR dan ROC pada satu gambar."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n, s in curves.items():
        p, r, _ = precision_recall_curve(y, s); ax[0].plot(r, p, label=f'{n} (AP={average_precision_score(y, s):.3f})')
        f, t, _ = roc_curve(y, s); ax[1].plot(f, t, label=f'{n} (AUC={roc_auc_score(y, s):.3f})')
    ax[0].axhline(y.mean(), color='gray', ls=':'); ax[0].set_xlabel('Recall'); ax[0].set_ylabel('Precision'); ax[0].set_title('Kurva Precision-Recall')
    ax[1].plot([0, 1], [0, 1], color='gray', ls=':'); ax[1].set_xlabel('False Positive Rate'); ax[1].set_ylabel('True Positive Rate'); ax[1].set_title('Kurva ROC')
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    _save(fig, path)


def plot_confusion(y, pred, path=None, title='Confusion matrix'):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', cbar=False, ax=ax, xticklabels=['Normal', 'Fraud'], yticklabels=['Normal', 'Fraud'])
    ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual'); ax.set_title(title)
    _save(fig, path)


def plot_threshold_sweep(sw, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, col in (('precision', BLUE), ('recall', RED), ('f1', ORANGE)):
        ax[0].plot(sw['threshold'], sw[c], marker='o', ms=3, label=c, color=col)
    ax[0].set_xlabel('Threshold'); ax[0].set_title('Precision, recall, F1'); ax[0].legend()
    ax[1].plot(sw['threshold'], sw['FP'], marker='o', ms=3, color=BLUE, label='False Positive'); ax[1].plot(sw['threshold'], sw['FN'], marker='o', ms=3, color=RED, label='False Negative')
    ax[1].set_yscale('symlog'); ax[1].set_xlabel('Threshold'); ax[1].set_title('Jumlah kesalahan'); ax[1].legend()
    _save(fig, path)


def plot_learning_curve(lc, path=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(lc['n_train'], lc['train_mean'], yerr=lc['train_std'], marker='o', capsize=3, color=BLUE, label='Training')
    ax.errorbar(lc['n_train'], lc['val_mean'], yerr=lc['val_std'], marker='o', capsize=3, color=RED, label='Validasi')
    ax.set_xlabel('Jumlah data latih'); ax.set_ylabel('PR-AUC'); ax.set_title('Learning curve'); ax.legend()
    _save(fig, path)


def plot_comparison_bars(df, label_col, value_col, err_col=None, path=None, title=''):
    d = df.sort_values(value_col)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(d) + 2))
    ax.barh(d[label_col], d[value_col], xerr=d[err_col] if err_col else None, color=BLUE, capsize=3)
    ax.set_xlabel(value_col); ax.set_title(title)
    _save(fig, path)


def plot_robustness(rb, path=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, col in (('pr_auc', BLUE), ('recall', RED), ('precision', ORANGE)):
        ax.errorbar(rb.index, rb[(m, 'mean')], yerr=rb[(m, 'std')], marker='o', capsize=3, label=m, color=col)
    ax.set_xlabel('Skala noise (x simpangan baku fitur V)'); ax.set_title('Robustness terhadap noise'); ax.legend()
    _save(fig, path)
