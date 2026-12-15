"""GPU elastic-net logistic classifiers shared by 7.treatment_predictive_model.

Every MLP of the module has an elastic-net counterpart, trained on the same
cells. It is a linear model, so its coefficients show which features separate
treated from DMSO cells. The loss matches the MLPs' class-balanced
cross-entropy:

    0.5 * mean(loss of treated cells) + 0.5 * mean(loss of DMSO cells)
        + alpha * (l1_ratio * |w|_1 + (1 - l1_ratio) / 2 * |w|_2^2)

Features are z-scored with the mean and SD of the cells a model is fit on, so
the penalty treats every feature alike and coefficients are on one scale: the
change in log-odds per SD of the feature. The intercept is not penalized.

Tuning scores a grid of penalties by the same cross-validation as the MLPs
(``StratifiedGroupKFold`` on the train cells, ROC AUC) and refits the best
penalty on all train cells. Features are z-scored again in every fold. Only
penalties that converged in every fold can be chosen.

Solver: accelerated proximal gradient descent (FISTA with adaptive restart) in
PyTorch. All penalties of a fold are solved at once as the columns of one
coefficient matrix, and columns leave the batch when they converge. The
objective is convex, so the solution does not depend on a seed.
"""

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .mlp import MLP_RANDOM_STATE, get_device

L1_RATIOS = (0.1, 0.5, 0.9, 1.0)
N_ALPHAS = 20
# smallest penalty, as a fraction of the one that sets every coefficient to 0
ALPHA_MIN_RATIO = 1e-3
MAX_ITER = 10_000
# converged when no coefficient's (scaled) step exceeds this fraction of the
# largest gradient of the all-zero model
TOLERANCE = 1e-4
CHECK_INTERVAL = 25
# estimate of the loss curvature, which sets the step size
MAX_POWER_ITERATIONS = 1000
POWER_TOLERANCE = 1e-4

ELASTIC_NET_HPARAMS = ["alpha", "l1_ratio", "max_iter", "tol"]


def _standardization(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of every feature (SD 1 for constant features)."""
    mean = X.mean(axis=0, dtype=np.float64)
    scale = X.std(axis=0, dtype=np.float64)
    scale[scale < 1e-8] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def _cell_weights(y: torch.Tensor) -> torch.Tensor:
    """Class-balanced cell weights that sum to 1. ``y`` is 0 / 1."""
    n_treated = y.sum()
    return torch.where(y == 1, 0.5 / n_treated, 0.5 / (len(y) - n_treated))


def _max_gradient(X: torch.Tensor, y: torch.Tensor) -> float:
    """Largest |gradient| of the all-zero model: the L1 penalty that keeps it."""
    return float((X.T @ (_cell_weights(y) * (0.5 - y))).abs().max())


def _curvature(X: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Upper estimate of the loss curvature, by power iteration.

    A quarter of the largest eigenvalue of the weighted Gram matrix of the
    features and the intercept, with a 10% margin because power iteration
    approaches the eigenvalue from below.
    """
    generator = torch.Generator().manual_seed(0)
    vector = torch.randn(X.shape[1] + 1, 1, generator=generator).to(X)
    eigenvalue = torch.zeros((), device=X.device, dtype=X.dtype)
    for _ in range(MAX_POWER_ITERATIONS):
        vector = vector / vector.norm()
        scaled = weights * (X @ vector[:-1] + vector[-1])
        vector = torch.cat([X.T @ scaled, scaled.sum(0, keepdim=True)])
        previous, eigenvalue = eigenvalue, vector.norm()
        if abs(eigenvalue - previous) <= POWER_TOLERANCE * eigenvalue:
            break
    return 0.25 * 1.1 * eigenvalue


@torch.no_grad()
def _solve(
    X: torch.Tensor,
    y: torch.Tensor,
    l1: torch.Tensor,
    l2: torch.Tensor,
    max_iter: int,
    tol: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit one model per (l1, l2) pair on z-scored features.

    Returns the coefficients (features, models), the intercepts, the number of
    iterations and whether each model converged.
    """
    if not bool(torch.isfinite(X).all()):
        raise ValueError("Features contain missing or infinite values")
    n_features, n_models = X.shape[1], len(l1)
    device, dtype = X.device, X.dtype
    y = y[:, None]
    weights = _cell_weights(y[:, 0])[:, None]
    step_tol = tol * _max_gradient(X, y[:, 0])

    curvature = _curvature(X, weights) + l2

    coef = torch.zeros(n_features, n_models, device=device, dtype=dtype)
    intercept = torch.zeros(n_models, device=device, dtype=dtype)
    n_iter = torch.full((n_models,), max_iter, device=device)
    converged = torch.zeros(n_models, dtype=torch.bool, device=device)

    # state of the models that are still running
    active = torch.arange(n_models, device=device)
    w, b = coef.clone(), intercept.clone()
    look_w, look_b = w, b
    momentum = torch.ones(n_models, device=device, dtype=dtype)
    for iteration in range(1, max_iter + 1):
        residual = weights * (torch.sigmoid(X @ look_w + look_b) - y)
        step = 1 / curvature[active]
        new_w = look_w - step * (X.T @ residual + l2[active] * look_w)
        new_w = torch.sign(new_w) * (new_w.abs() - step * l1[active]).clamp(min=0)
        new_b = look_b - step * residual.sum(0)
        # drop the momentum of models it carries uphill
        uphill = ((look_w - new_w) * (new_w - w)).sum(0) + (look_b - new_b) * (
            new_b - b
        ) > 0
        momentum = torch.where(uphill, 1.0, momentum)
        next_momentum = (1 + torch.sqrt(1 + 4 * momentum**2)) / 2
        carry = (momentum - 1) / next_momentum
        done = None
        if iteration % CHECK_INTERVAL == 0:
            # distance from the point the gradient was taken at, so that a
            # small value means the optimality conditions hold
            largest = torch.maximum(
                (new_w - look_w).abs().amax(0), (new_b - look_b).abs()
            )
            done = largest * curvature[active] < step_tol
        look_w, look_b = new_w + carry * (new_w - w), new_b + carry * (new_b - b)
        w, b, momentum = new_w, new_b, next_momentum
        if done is not None and bool(done.any()):
            finished = active[done]
            coef[:, finished], intercept[finished] = w[:, done], b[done]
            n_iter[finished], converged[finished] = iteration, True
            keep = ~done
            active, momentum = active[keep], momentum[keep]
            w, b, look_w, look_b = w[:, keep], b[keep], look_w[:, keep], look_b[keep]
            if len(active) == 0:
                break
    coef[:, active], intercept[active] = w, b
    if not bool(torch.isfinite(coef).all()):
        raise FloatingPointError("The elastic net solver diverged")
    # a model without features predicts 0.5 exactly (classes are balanced)
    intercept[(coef == 0).all(0)] = 0.0
    return coef, intercept, n_iter, converged


def _roc_auc(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """ROC AUC of every column of ``scores`` (cells, models)."""
    treated = y == 1
    n_treated, n_control = treated.sum(), (~treated).sum()
    ranks = rankdata(scores, axis=0)[treated].sum(axis=0)
    return (ranks - n_treated * (n_treated + 1) / 2) / (n_treated * n_control)


class ElasticNetClassifier(ClassifierMixin, BaseEstimator):
    """Binary logistic regression with an elastic-net penalty (GPU if available).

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
        X = np.asarray(X, dtype=np.float32)
        self.mean_, self.scale_ = _standardization(X)
        device = get_device()
        coef, intercept, n_iter, converged = _solve(
            torch.as_tensor((X - self.mean_) / self.scale_, device=device),
            torch.as_tensor(y_encoded, dtype=torch.float32, device=device),
            l1=torch.tensor([self.alpha * self.l1_ratio], device=device).float(),
            l2=torch.tensor([self.alpha * (1 - self.l1_ratio)], device=device).float(),
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self.coef_ = coef[:, 0].cpu().numpy()
        self.intercept_ = float(intercept[0])
        self.n_iter_ = int(n_iter[0])
        self.converged_ = bool(converged[0])
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean_) / self.scale_ @ self.coef_ + self.intercept_

    def predict_proba(self, X) -> np.ndarray:
        treated = torch.sigmoid(torch.as_tensor(self.decision_function(X))).numpy()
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
    X, groups = np.asarray(X, dtype=np.float32), np.asarray(groups)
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

    device = get_device()

    def on_device(cells: np.ndarray, mean: np.ndarray, scale: np.ndarray):
        return torch.as_tensor((X[cells] - mean) / scale, device=device)

    y_t = torch.as_tensor(y_encoded, dtype=torch.float32, device=device)
    max_gradient = _max_gradient(
        on_device(np.arange(len(X)), *_standardization(X)), y_t
    )
    # the first point of the path (every coefficient 0) is left out
    path = np.geomspace(1, ALPHA_MIN_RATIO, N_ALPHAS + 1)[1:]
    grid = [
        (max_gradient / l1_ratio * fraction, l1_ratio)
        for l1_ratio in L1_RATIOS
        for fraction in path
    ]
    alphas, l1_ratios = (
        torch.tensor(values, dtype=torch.float32, device=device)
        for values in zip(*grid)
    )

    scores = {"train": [], "cv": []}
    fold_coefs, fold_iters, fold_converged = [], [], []
    for fit_cells, cv_cells in folds:
        mean, scale = _standardization(X[fit_cells])
        X_fit = on_device(fit_cells, mean, scale)
        coef, intercept, n_iter, converged = _solve(
            X_fit,
            y_t[torch.as_tensor(fit_cells, device=device)],
            l1=alphas * l1_ratios,
            l2=alphas * (1 - l1_ratios),
            max_iter=MAX_ITER,
            tol=TOLERANCE,
        )
        for split, cells, X_split in (
            ("train", fit_cells, X_fit),
            ("cv", cv_cells, on_device(cv_cells, mean, scale)),
        ):
            logits = (X_split @ coef + intercept).cpu().numpy()
            scores[split].append(_roc_auc(y_encoded[cells], logits))
        fold_coefs.append(coef.cpu().numpy())
        fold_iters.append(n_iter.cpu().numpy())
        fold_converged.append(converged.cpu().numpy())
        del X_fit

    cv_scores, train_scores = np.array(scores["cv"]), np.array(scores["train"])
    # The weakest penalties can stop at MAX_ITER when there are more features
    # than cells. Their coefficients are not the solution, so they are not
    # chosen (unless no penalty converged).
    all_converged = np.all(fold_converged, axis=0)
    eligible = all_converged if all_converged.any() else ~all_converged
    best = int(np.where(eligible, cv_scores.mean(axis=0), -np.inf).argmax())
    best_alpha, best_l1_ratio = grid[best]
    pipeline = build_elastic_net_pipeline(
        alpha=float(best_alpha), l1_ratio=float(best_l1_ratio)
    ).fit(X, y)
    pipeline.named_steps["elastic_net"].cv_coefs_ = np.stack(
        [coef[:, best] for coef in fold_coefs]
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    trials_df = pd.DataFrame(
        {
            "trial": range(len(grid)),
            "state": "COMPLETE",
            "alpha": [alpha for alpha, _ in grid],
            "l1_ratio": [l1_ratio for _, l1_ratio in grid],
            "n_iter": np.max(fold_iters, axis=0),
            "converged": all_converged,
            "n_selected": np.mean([(c != 0).sum(axis=0) for c in fold_coefs], axis=0),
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
