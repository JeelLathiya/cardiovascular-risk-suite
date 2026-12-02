"""Pipelines, model zoo, SMOTE, cross-validation and the corrected t-test.

xgboost / lightgbm / catboost / imbalanced-learn could not be installed where this was
built, so the boosted models are scikit-learn's:
- GradientBoostingClassifier: classic level-wise boosting, same idea as XGBoost
- HistGradientBoostingClassifier: histogram + leaf-wise boosting, same idea as LightGBM
SMOTE is implemented below and only runs inside `fit`, so the validation folds never see
synthetic patients.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import features

from config import SEED
MODEL_NAMES = {"baseline": "Dummy (prior)", "logreg": "Logistic regression", "random_forest": "Random forest",
               "gradient_boosting": "Gradient boosting (XGBoost-style)",
               "hist_gb": "Hist gradient boosting (LightGBM-style)"}


def make_preprocessor(name, num_cols=None, cat_cols=None):
    """Median-impute + scale the numbers, most-frequent-impute + one-hot the categories.

    Everything here is fitted on the training rows only (it sits inside the Pipeline).
    """
    s = features.SPECS[name]
    num_cols = s["num"] if num_cols is None else num_cols
    cat_cols = s["cat"] if cat_cols is None else cat_cols
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False))
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)], verbose_feature_names_out=False)


def base_estimators(name, class_weight=None):
    big = name == "cardio"
    return {
        "baseline": DummyClassifier(strategy="prior"),
        "logreg": LogisticRegression(C=1.0, max_iter=5000, class_weight=class_weight),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20 if big else 5,
                                                class_weight=class_weight, n_jobs=-1, random_state=SEED),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1,
                                                        subsample=0.8, random_state=SEED),
        "hist_gb": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300 if big else 150,
                                                  max_leaf_nodes=31 if big else 8,
                                                  min_samples_leaf=50 if big else 20, l2_regularization=1.0,
                                                  early_stopping=False, class_weight=class_weight,
                                                  random_state=SEED),
    }


def get_pipelines(name, class_weight=None):
    return {k: Pipeline([("prep", make_preprocessor(name)), ("model", est)])
            for k, est in base_estimators(name, class_weight).items()}


def smote(X, y, k=5, seed=SEED):
    """Plain SMOTE: new minority points on the line between a minority point and one of its
    k nearest minority neighbours, until both classes have the same size."""
    rng = np.random.default_rng(seed)
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    minority = X[y == 1]
    n_new = int((y == 0).sum() - (y == 1).sum())
    if n_new <= 0 or len(minority) < 2:
        return X, y
    k = min(k, len(minority) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(minority)
    neigh = nn.kneighbors(minority, return_distance=False)[:, 1:]
    base = rng.integers(0, len(minority), n_new)
    pick = neigh[base, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    new = minority[base] + gap * (minority[pick] - minority[base])
    return np.vstack([X, new]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])


class SmotePipeline(BaseEstimator, ClassifierMixin):
    """preprocess -> SMOTE (training data only) -> model."""

    def __init__(self, prep, model, k_neighbors=5, random_state=SEED):
        self.prep = prep
        self.model = model
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit(self, X, y):
        self.prep_ = clone(self.prep).fit(X, y)
        Xs, ys = smote(self.prep_.transform(X), np.asarray(y), self.k_neighbors, self.random_state)
        self.model_ = clone(self.model).fit(Xs, ys)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self.prep_.transform(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def cv_splitter(name, repeats=None):
    # small data: repeat the 5 folds 3 times so the means are less noisy
    if repeats is None:
        repeats = 1 if name == "cardio" else 3
    if repeats == 1:
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)


def fold_scores(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "specificity": tn / (tn + fp) if tn + fp else np.nan}


def cross_validate(models, X, y, cv):
    """Every model on the same folds. Returns a long table: one row per model and fold."""
    rows = []
    splits = list(cv.split(X, y))
    for mname, model in models.items():
        for fold, (tr, va) in enumerate(splits):
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            p = m.predict_proba(X.iloc[va])[:, 1]
            rows.append({"model": mname, "fold": fold, **fold_scores(y.iloc[va].values, p)})
    return pd.DataFrame(rows)


def summarise(folds, metrics=("roc_auc", "pr_auc", "brier", "recall", "precision", "f1", "specificity")):
    g = folds.groupby("model")[list(metrics)]
    out = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    return out


def corrected_ttest(a, b, n_train, n_test, n_folds_total):
    """Nadeau & Bengio corrected resampled t-test for two models scored on the same CV folds.

    The plain paired t-test is too optimistic because CV training sets overlap. The fix inflates
    the variance by n_test / n_train. Returns (mean difference, t, two-sided p).
    """
    d = np.asarray(a) - np.asarray(b)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), np.nan, 1.0
    t = d.mean() / np.sqrt((1 / n_folds_total + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=n_folds_total - 1)
    return float(d.mean()), float(t), float(p)


def calibrated(model, method):
    """Same model with a calibrator fitted on 5-fold out-of-fold scores.

    ensemble=False refits ONE model on all the training rows, which is easy to save and explain.
    """
    if method == "none":
        return clone(model)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return CalibratedClassifierCV(clone(model), method=method, cv=cv, ensemble=False)


def inner_pipeline(fitted):
    """The fitted pipeline inside a CalibratedClassifierCV (or the model itself)."""
    if isinstance(fitted, CalibratedClassifierCV):
        return fitted.calibrated_classifiers_[0].estimator
    return fitted


def _scores(m, X):
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def oof_calibration_compare(model, X, y, seed=SEED):
    """Out-of-fold risks for no calibration, sigmoid and isotonic in one pass.

    Does per outer fold what CalibratedClassifierCV(ensemble=False) does: inner 5-fold scores ->
    fit the calibrator, refit the model on the whole outer-training part. Sharing the fits makes
    this ~2x faster than calling CalibratedClassifierCV once per method.
    """
    from sklearn.calibration import _SigmoidCalibration
    from sklearn.isotonic import IsotonicRegression
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    out = {m: np.zeros(len(y)) for m in ["none", "sigmoid", "isotonic"]}
    for tr, va in outer.split(X, y):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        s_in = np.zeros(len(ytr))
        for a, b in inner.split(Xtr, ytr):
            s_in[b] = _scores(clone(model).fit(Xtr.iloc[a], ytr.iloc[a]), Xtr.iloc[b])
        full = clone(model).fit(Xtr, ytr)
        s_va = _scores(full, X.iloc[va])
        out["none"][va] = full.predict_proba(X.iloc[va])[:, 1]
        out["sigmoid"][va] = _SigmoidCalibration().fit(s_in, ytr.values).predict(s_va)
        out["isotonic"][va] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_in, ytr.values).predict(s_va)
    return out


def oof_predictions(model, X, y, seed=SEED):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = np.zeros(len(y))
    for tr, va in cv.split(X, y):
        p[va] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
    return p


# random search spaces (sampled by RandomizedSearchCV)
SEARCH_SPACES = {
    "logreg": {"model__C": stats.loguniform(1e-3, 1e2)},
    "random_forest": {"model__max_depth": [None, 4, 6, 8, 12, 16], "model__min_samples_leaf": stats.randint(1, 60),
                      "model__max_features": ["sqrt", 0.3, 0.5, 0.7]},
    "gradient_boosting": {"model__n_estimators": stats.randint(80, 300), "model__max_depth": [2, 3, 4],
                          "model__learning_rate": stats.loguniform(0.02, 0.3)},
    "hist_gb": {"model__learning_rate": stats.loguniform(0.01, 0.3), "model__max_leaf_nodes": stats.randint(4, 48),
                "model__min_samples_leaf": stats.randint(10, 200), "model__l2_regularization": stats.uniform(0, 5),
                "model__max_iter": stats.randint(80, 400)},
}
