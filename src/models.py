"""Definisi model dan pipeline. Semua pra-pemrosesan dan seleksi fitur berada di dalam Pipeline (tanpa leakage)."""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              ExtraTreesClassifier, StackingClassifier)
from sklearn.feature_selection import SelectKBest, f_classif
from .data_preprocessing import SEED, make_preprocessor
from .feature_engineering import FeatureEngineer
from .feature_selection import CorrelationFilter


def get_models(include_rf=True, n_jobs=1):
    """Model dari Milestone 1-4 (fabrik: setiap pemanggilan menghasilkan estimator baru)."""
    m = {
        'Baseline Dummy (prior)': lambda: DummyClassifier(strategy='prior'),
        'Logistic Regression': lambda: LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED),
        'Decision Tree': lambda: DecisionTreeClassifier(class_weight='balanced', random_state=SEED),
        'Gaussian NB': lambda: GaussianNB(),
        'Linear SVM': lambda: LinearSVC(C=1.0, class_weight='balanced', dual=False, max_iter=5000, random_state=SEED),
        'HistGradientBoosting': lambda: HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED),
        'Extra Trees': lambda: ExtraTreesClassifier(n_estimators=200, class_weight='balanced_subsample',
                                                    min_samples_leaf=2, n_jobs=n_jobs, random_state=SEED),
    }
    if include_rf:
        m['Random Forest'] = lambda: RandomForestClassifier(n_estimators=200, class_weight='balanced_subsample',
                                                            n_jobs=n_jobs, random_state=SEED)
    return m


def stacking_model(n_jobs=1):
    """Ensambel Stacking: Logistic Regression + HistGradientBoosting dengan meta-learner Logistic Regression."""
    return StackingClassifier(
        estimators=[('lr', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED)),
                    ('hgb', HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED))],
        final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
        cv=3, stack_method='predict_proba', n_jobs=n_jobs)


# Ruang pencarian hyperparameter (Milestone 6); awalan clf__ karena estimator berada di dalam Pipeline
SEARCH_SPACES = {
    'Logistic Regression': {'clf__C': [0.001, 0.01, 0.1, 1, 10, 100]},
    'HistGradientBoosting': {'clf__learning_rate': [0.03, 0.05, 0.1, 0.2], 'clf__max_iter': [100, 200, 300],
                             'clf__max_leaf_nodes': [15, 31, 63], 'clf__min_samples_leaf': [20, 50, 100],
                             'clf__l2_regularization': [0.0, 0.1, 1.0, 10.0]},
    'Extra Trees': {'clf__n_estimators': [100, 200, 300], 'clf__max_depth': [None, 10, 20],
                    'clf__min_samples_leaf': [1, 2, 5], 'clf__max_features': ['sqrt', 0.3]},
    'Random Forest': {'clf__n_estimators': [100, 200, 300], 'clf__max_depth': [None, 10, 20],
                      'clf__min_samples_leaf': [1, 2, 5], 'clf__max_features': ['sqrt', 0.3]},
}


def make_pipe(model, engineer=False, k=None, corr_thr=None):
    """Pipeline: [FeatureEngineer] -> scaling -> [CorrelationFilter] -> [SelectKBest] -> model."""
    steps = []
    if engineer:
        steps.append(('fe', FeatureEngineer()))
    steps.append(('pre', make_preprocessor()))
    if corr_thr:
        steps.append(('corr', CorrelationFilter(corr_thr)))
    if k:
        steps.append(('sel', SelectKBest(f_classif, k=k)))
    steps.append(('clf', model))
    p = Pipeline(steps)
    p.set_output(transform='pandas')
    return p


def feature_names(pipe_fitted, X_ref):
    """Nama fitur yang masuk ke model setelah semua langkah pra-pemrosesan dan seleksi."""
    return list(pipe_fitted[:-1].transform(X_ref.iloc[:5]).columns)
