"""Elastic-net logistic classifiers shared by 7.treatment_predictive_model.

Every MLP of the module has an elastic-net counterpart, trained on the same
cells. It is a linear model, so its coefficients show which features separate
treated from DMSO cells. The loss matches the MLPs' class-balanced
cross-entropy:

    0.5 * mean(loss of treated cells) + 0.5 * mean(loss of DMSO cells)
        + alpha * (l1_ratio * |w|_1 + (1 - l1_ratio) / 2 * |w|_2^2)

Features are z-scored (``StandardScaler``) on the cells a model is fit on, so
the penalty treats every feature alike and coefficients are on one scale: the
change in log-odds per SD of the feature. The intercept is not penalized.

Solver: scikit-learn's ``LogisticRegression`` (``saga``), on the CPU. With
cell weights that average 1, scikit-learn's ``C`` is ``1 / (alpha * n_cells)``.

Tuning scores a grid of penalties by the same cross-validation as the MLPs
(``StratifiedGroupKFold`` on the train cells, ROC AUC) and refits the best
penalty on all train cells. Features are z-scored again in every fold. Every
(fold, penalty) fit runs as its own job. Only penalties that converged in
every fold can be chosen.
"""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .mlp import MLP_RANDOM_STATE

L1_RATIOS = (0.1, 0.5, 0.9, 1.0)
N_ALPHAS = 20
# smallest penalty, as a fraction of the one that sets every coefficient to 0
ALPHA_MIN_RATIO = 1e-3
# saga epochs and stopping tolerance (scikit-learn's definitions)
MAX_ITER = 10_000
TOLERANCE = 1e-4
# parallel (fold, penalty) fits; -1 uses every CPU
N_JOBS = -1

ELASTIC_NET_HPARAMS = ["alpha", "l1_ratio", "max_iter", "tol"]


def _cell_weights(y: np.ndarray) -> np.ndarray:
    """Class-balanced cell weights that sum to 1. ``y`` is 0 / 1."""
    n_treated = y.sum()
    return np.where(y == 1, 0.5 / n_treated, 0.5 / (len(y) - n_treated))


def _max_gradient(X: np.ndarray, y: np.ndarray) -> float:
    """Largest |gradient| of the all-zero model: the L1 penalty that keeps it."""
    X_scaled = StandardScaler().fit_transform(X)
    return float(np.abs(X_scaled.T @ (_cell_weights(y) * (0.5 - y))).max())


def _fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    l1_ratio: float,
    max_iter: int,
    tol: float,
) -> tuple[StandardScaler, LogisticRegression, bool]:
    """Z-score X and fit the elastic net; also returns whether it converged."""
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(
        solver="saga",
        l1_ratio=l1_ratio,
        C=1 / (alpha * len(y)),
        max_iter=max_iter,
        tol=tol,
        random_state=MLP_RANDOM_STATE,
    )
    with warnings.catch_warnings():
        # recorded as converged_ instead
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(scaler.transform(X), y, sample_weight=_cell_weights(y) * len(y))
    return scaler, model, bool(model.n_iter_[0] < max_iter)


def _fit_fold(
    X: np.ndarray,
    y: np.ndarray,
    fit_cells: np.ndarray,
    cv_cells: np.ndarray,
    alpha: float,
    l1_ratio: float,
) -> dict:
    """One penalty on one CV fold: coefficients and train / CV ROC AUC."""
    scaler, model, converged = _fit_logistic(
        X[fit_cells], y[fit_cells], alpha, l1_ratio, MAX_ITER, TOLERANCE
    )
    scores = {
        split: roc_auc_score(
            y[cells], model.decision_function(scaler.transform(X[cells]))
        )
        for split, cells in (("train", fit_cells), ("cv", cv_cells))
    }
    return {
        "coef": model.coef_[0],
        "n_iter": int(model.n_iter_[0]),
        "converged": converged,
        **scores,
    }


class ElasticNetClassifier(ClassifierMixin, BaseEstimator):
    """Binary logistic regression with an elastic-net penalty (scikit-learn saga).

    scikit-learn compatible. ``coef_`` is in units of log-odds per SD of the
    feature; ``mean_`` and ``scale_`` are the z-scoring of the cells it was fit
    on. ``cv_coefs_`` (folds, features) is set by ``tune_elastic_net``: the
    coefficients of the cross-validation folds at the chosen penalty.
    """

    def __init__(
        self,
        alpha: float = 0.01,
        l1_ratio: float = 0.5,
        max_iter: int = MAX_ITER,
        tol: float = TOLERANCE,
    ):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        self.classes_, y_encoded = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError(f"Expected 2 classes, got {len(self.classes_)}")
        X = np.asarray(X, dtype=np.float64)
        scaler, model, converged = _fit_logistic(
            X, y_encoded, self.alpha, self.l1_ratio, self.max_iter, self.tol
        )
        self.mean_ = scaler.mean_.astype(np.float32)
        self.scale_ = scaler.scale_.astype(np.float32)
        self.coef_ = model.coef_[0].astype(np.float32)
        # a model without features predicts 0.5 exactly (classes are balanced)
        self.intercept_ = float(model.intercept_[0]) if self.coef_.any() else 0.0
        self.n_iter_ = int(model.n_iter_[0])
        self.converged_ = converged
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean_) / self.scale_ @ self.coef_ + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        treated = expit(self.decision_function(X))
        return np.stack([1 - treated, treated], axis=1)

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_elastic_net_pipeline(**hparams) -> Pipeline:
    """An elastic-net pipeline (the classifier z-scores features itself)."""
    return Pipeline([("elastic_net", ElasticNetClassifier(**hparams))])


def tune_elastic_net(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    scoring: str,
    n_splits: int,
) -> tuple[Pipeline, pd.DataFrame]:
    """Tune the penalty on grouped CV, then refit on all X.

    Takes the same arguments as ``tune_mlp`` (without the number of trials) and
    uses the same folds.

    Parameters
    ----------
    X, y : array-like
        Features and binary labels of the train cells.
    groups : array-like
        Group of each cell, so a group never spans folds.
    scoring : {"roc_auc"}
        CV score to maximize.
    n_splits : int
        Number of CV folds; capped at the number of groups of the class with
        the fewest groups.

    Returns
    -------
    (Pipeline, pandas.DataFrame)
        The pipeline refit on all X with the best penalty, and one row per
        penalty: its CV and train scores, number of selected features, and
        whether every fold converged.
    """
    if scoring != "roc_auc":
        raise ValueError(f"Unsupported scoring {scoring!r}")
    X, groups = np.asarray(X, dtype=np.float64), np.asarray(groups)
    classes, y_encoded = np.unique(np.asarray(y), return_inverse=True)
    if len(classes) != 2:
        raise ValueError(f"Expected 2 classes, got {len(classes)}")
    groups_per_class = pd.Series(groups).groupby(y_encoded).nunique()
    if groups_per_class.min() < 2:
        raise ValueError(
            f"Too few groups for a grouped search: {groups_per_class.to_dict()}"
        )
    n_splits = min(n_splits, int(groups_per_class.min()))
    folds = list(
        StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=MLP_RANDOM_STATE
        ).split(X, y_encoded, groups)
    )

    max_gradient = _max_gradient(X, y_encoded)
    # the first point of the path (every coefficient 0) is left out
    path = np.geomspace(1, ALPHA_MIN_RATIO, N_ALPHAS + 1)[1:]
    grid = [
        (max_gradient / l1_ratio * fraction, l1_ratio)
        for l1_ratio in L1_RATIOS
        for fraction in path
    ]

    fits = Parallel(n_jobs=N_JOBS)(
        delayed(_fit_fold)(X, y_encoded, fit_cells, cv_cells, alpha, l1_ratio)
        for fit_cells, cv_cells in folds
        for alpha, l1_ratio in grid
    )

    # (folds, penalties) arrays; coefficients are (folds, features, penalties)
    def stack(key: str) -> np.ndarray:
        return np.array([fit[key] for fit in fits]).reshape(len(folds), len(grid), -1)

    cv_scores, train_scores = stack("cv")[..., 0], stack("train")[..., 0]
    fold_iters, fold_converged = stack("n_iter")[..., 0], stack("converged")[..., 0]
    fold_coefs = stack("coef")
    # The weakest penalties can stop at MAX_ITER when there are more features
    # than cells. Their coefficients are not the solution, so they are not
    # chosen (unless no penalty converged).
    all_converged = fold_converged.all(axis=0)
    eligible = all_converged if all_converged.any() else ~all_converged
    best = int(np.where(eligible, cv_scores.mean(axis=0), -np.inf).argmax())
    best_alpha, best_l1_ratio = grid[best]
    pipeline = build_elastic_net_pipeline(
        alpha=float(best_alpha), l1_ratio=float(best_l1_ratio)
    ).fit(X, y)
    pipeline.named_steps["elastic_net"].cv_coefs_ = fold_coefs[:, best].astype(
        np.float32
    )

    trials_df = pd.DataFrame(
        {
            "trial": range(len(grid)),
            "state": "COMPLETE",
            "alpha": [alpha for alpha, _ in grid],
            "l1_ratio": [l1_ratio for _, l1_ratio in grid],
            "n_iter": fold_iters.max(axis=0),
            "converged": all_converged,
            "n_selected": (fold_coefs != 0).sum(axis=2).mean(axis=0),
            "mean_train_score": train_scores.mean(axis=0),
            "std_train_score": train_scores.std(axis=0),
            "mean_cv_score": cv_scores.mean(axis=0),
            "std_cv_score": cv_scores.std(axis=0),
            "is_best": np.arange(len(grid)) == best,
            "scoring": scoring,
            "n_cv_folds": n_splits,
        }
    )
    return pipeline, trials_df
