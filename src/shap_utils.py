"""SHAP values without the shap package (it could not be installed here).

Path-dependent TreeSHAP (Lundberg et al. 2018, algorithm 2) on the trees of the sklearn models,
and the exact linear SHAP for logistic regression. Everything is on the model's raw scale
(log-odds for logistic regression and the boosted models, probability for the random forest),
before calibration. The calibrator is monotone, so it keeps the order and sign of the reasons.
tests/test_basic.py checks TreeSHAP against brute-force Shapley values.
"""
import numpy as np
import pandas as pd
from sklearn.utils.parallel import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import features


def _sk_tree(t, scale=1.0, value_col=None):
    """sklearn Tree -> plain dict (value_col: which column of tree_.value to use)."""
    v = t.value[:, 0, value_col] if value_col is not None else t.value[:, 0, 0]
    return {"feature": t.feature.astype(int), "threshold": t.threshold.astype(float),
            "left": t.children_left.astype(int), "right": t.children_right.astype(int),
            "missing_left": np.zeros(t.node_count, dtype=bool), "leaf": t.children_left == -1,
            "value": v.astype(float) * scale, "count": t.weighted_n_node_samples.astype(float)}


def model_trees(model):
    """Trees + the constant added to their sum, for the three tree models."""
    if isinstance(model, HistGradientBoostingClassifier):
        trees = []
        for (pred,) in model._predictors:
            n = pred.nodes
            trees.append({"feature": n["feature_idx"].astype(int), "threshold": n["num_threshold"].astype(float),
                          "left": n["left"].astype(int), "right": n["right"].astype(int),
                          "missing_left": n["missing_go_to_left"].astype(bool), "leaf": n["is_leaf"].astype(bool),
                          "value": n["value"].astype(float), "count": n["count"].astype(float)})
        return trees, float(model._baseline_prediction.ravel()[0]), 1.0
    if isinstance(model, GradientBoostingClassifier):
        trees = [_sk_tree(e[0].tree_, scale=model.learning_rate) for e in model.estimators_]
        init = float(model._raw_predict_init(np.zeros((1, model.n_features_in_)))[0, 0])
        return trees, init, 1.0
    if isinstance(model, RandomForestClassifier):
        trees = [_sk_tree(e.tree_, value_col=1) for e in model.estimators_]
        return trees, 0.0, 1.0 / len(trees)
    raise TypeError(type(model).__name__)


def _extend(m, pz, po, pi):
    l = len(m)
    m = [row[:] for row in m] + [[pi, pz, po, 1.0 if l == 0 else 0.0]]
    for i in range(l - 1, -1, -1):
        m[i + 1][3] += po * m[i][3] * (i + 1) / (l + 1)
        m[i][3] = pz * m[i][3] * (l - i) / (l + 1)
    return m


def _unwind(m, i):
    l = len(m) - 1
    m = [row[:] for row in m]
    n = m[l][3]
    z, o = m[i][1], m[i][2]
    for j in range(l - 1, -1, -1):
        if o != 0:
            t = m[j][3]
            m[j][3] = n * (l + 1) / ((j + 1) * o)
            n = t - m[j][3] * z * (l - j) / (l + 1)
        else:
            m[j][3] = m[j][3] * (l + 1) / (z * (l - j))
    for j in range(i, l):
        m[j][0], m[j][1], m[j][2] = m[j + 1][0], m[j + 1][1], m[j + 1][2]
    return m[:l]


def _tree_shap_one(t, x, phi):
    def go_left(node):
        v = x[t["feature"][node]]
        if np.isnan(v):
            return t["missing_left"][node]
        return v <= t["threshold"][node]

    def recurse(j, m, pz, po, pi):
        m = _extend(m, pz, po, pi)
        if t["leaf"][j]:
            for i in range(1, len(m)):
                w = sum(r[3] for r in _unwind(m, i))
                phi[m[i][0]] += w * (m[i][2] - m[i][1]) * t["value"][j]
            return
        d = t["feature"][j]
        hot, cold = (t["left"][j], t["right"][j]) if go_left(j) else (t["right"][j], t["left"][j])
        iz = io = 1.0
        for k in range(1, len(m)):
            if m[k][0] == d:
                iz, io = m[k][1], m[k][2]
                m = _unwind(m, k)
                break
        rj = t["count"][j]
        recurse(hot, m, iz * t["count"][hot] / rj, io, d)
        recurse(cold, m, iz * t["count"][cold] / rj, 0.0, d)

    recurse(0, [], 1.0, 1.0, -1)


def tree_expected(t):
    # count-weighted mean of the leaves = what the tree predicts "on average"
    leaf = t["leaf"]
    return float((t["value"][leaf] * t["count"][leaf]).sum() / t["count"][leaf].sum())


def _rows_shap(trees, Xv):
    phi = np.zeros_like(Xv, dtype=float)
    for r in range(len(Xv)):
        for t in trees:
            _tree_shap_one(t, Xv[r], phi[r])
    return phi


def _many(trees, Xv):
    if len(Xv) < 40:
        return _rows_shap(trees, Xv)
    chunks = np.array_split(np.arange(len(Xv)), max(1, min(len(Xv) // 20, 8)))
    return np.vstack(Parallel(n_jobs=-1)(delayed(_rows_shap)(trees, Xv[c]) for c in chunks))


def tree_shap(model, Xt):
    trees, const, scale = model_trees(model)
    Xv = np.asarray(Xt, dtype=float)
    if not isinstance(model, HistGradientBoostingClassifier):
        # sklearn's Tree compares in float32, so do the same or a value right on a split can go the other way
        Xv = Xv.astype(np.float32).astype(float)
    phi = _many(trees, Xv) * scale
    base = const + scale * sum(tree_expected(t) for t in trees)
    return phi, base


def split_pipeline(pipe):
    """(fitted preprocessor, fitted model) from a Pipeline or SmotePipeline."""
    if hasattr(pipe, "named_steps"):
        return pipe.named_steps["prep"], pipe.named_steps["model"]
    return pipe.prep_, pipe.model_


def background_mean(pipe, X_train):
    """Mean of the encoded training columns - all that linear SHAP needs (no patient rows are kept)."""
    prep, _ = split_pipeline(pipe)
    return prep.transform(X_train).mean(axis=0)


def explain(pipe, X, background=None, mean=None):
    """SHAP values per transformed column (DataFrame) and the base value.

    For logistic regression SHAP = coef * (x - mean x), so it needs either training rows
    (`background`) or their encoded column means (`mean`).
    """
    prep, model = split_pipeline(pipe)
    Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())
    if isinstance(model, LogisticRegression):
        if mean is None and background is None:
            raise ValueError("logistic regression SHAP needs background rows or their mean")
        mu = np.asarray(mean) if mean is not None else prep.transform(background).mean(axis=0)
        phi = (Xt - mu) * model.coef_[0]
        base = float(model.intercept_[0] + mu @ model.coef_[0])
    else:
        phi, base = tree_shap(model, Xt)
    return pd.DataFrame(phi, columns=names, index=X.index), base


def group_by_feature(phi, name):
    """Sum the one-hot columns back into their original feature (ChestPainType_ASY -> ChestPainType)."""
    out = {}
    for c in features.SPECS[name]["num"]:
        out[c] = phi[c]
    for c in features.SPECS[name]["cat"]:
        cols = [k for k in phi.columns if k.startswith(c + "_")]
        out[c] = phi[cols].sum(axis=1)
    return pd.DataFrame(out, index=phi.index)
