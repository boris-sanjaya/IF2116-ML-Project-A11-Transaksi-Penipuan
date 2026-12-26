"""Pemuatan data, pembagian data, dan preprocessing (identik untuk semua milestone)."""
import os, glob
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.compose import ColumnTransformer, make_column_selector

SEED = 42
TARGET = 'Class'
TEST_SIZE = 0.2
N_FOLDS = 5
SCALE_PATTERN = r'^(Time|Amount|Amount_log)$'      # kolom yang di-scale (Amount_log hanya ada bila FE aktif)
QUICK = os.environ.get('QUICK', '0') == '1'        # mode uji cepat (hanya untuk smoke test, bukan untuk hasil laporan)
KAGGLE_DATASET = 'mlg-ulb/creditcardfraud'


def repo_root():
    """Folder root repositori (folder yang berisi src/)."""
    p = Path(__file__).resolve().parent.parent
    return p


def out_dir(*parts):
    """Membuat dan mengembalikan folder keluaran relatif terhadap root repositori."""
    d = repo_root().joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_data(path=None):
    """Urutan: path eksplisit, data/raw/creditcard.csv, unduh via kagglehub, unggah manual (Colab)."""
    cands = [path] if path else []
    cands += [repo_root() / 'data' / 'raw' / 'creditcard.csv', Path('creditcard.csv')]
    for c in cands:
        if c and Path(c).exists():
            return pd.read_csv(c)
    try:
        import kagglehub
        folder = kagglehub.dataset_download(KAGGLE_DATASET)
        f = glob.glob(os.path.join(folder, '**', 'creditcard.csv'), recursive=True)[0]
        print('Data diunduh ke:', f)
        return pd.read_csv(f)
    except Exception as e:
        print('Unduh otomatis gagal:', e)
    try:
        from google.colab import files
        print('Unggah creditcard.csv (dari Kaggle).')
        files.upload()
        return pd.read_csv('creditcard.csv')
    except ImportError:
        raise FileNotFoundError('Letakkan creditcard.csv di data/raw/ (lihat data/README.md).')


def split_data(df, verify=True):
    """Stratified 80/20, random_state=42: identik dengan Milestone 1-3."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    if verify and len(df) == 284807:
        assert X_tr.shape[0] == 227845 and int(y_tr.sum()) == 394 and int(y_te.sum()) == 98, \
            'Pembagian data berbeda dari Milestone 1-3!'
    return X_tr, X_te, y_tr, y_te


def get_cv(n_splits=N_FOLDS, seed=SEED):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def make_preprocessor():
    """RobustScaler pada Time/Amount (dan Amount_log bila ada); V1-V28 diteruskan apa adanya."""
    return ColumnTransformer([('sc', RobustScaler(), make_column_selector(pattern=SCALE_PATTERN))],
                             remainder='passthrough', verbose_feature_names_out=False)
