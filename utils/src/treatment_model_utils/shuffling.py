"""Shuffled-feature baselines for the 7.treatment_predictive_model classifiers.

A shuffled model is the real model refit, with the real model's tuned
hyperparameters, on a permuted copy of the same training cells. Every feature
(column) is permuted separately with ``numpy.random.Generator.permutation``, so
each feature keeps its distribution but no longer carries information about the
label or the other features. Labels are never moved.

Only the cells passed in are permuted among themselves. Passing exactly one
model's training cells therefore shuffles within the patient for a per-patient
model, across patients for an all-patient model, and only among the compared
treatments for a one-vs-DMSO model.

``fit_shuffled_models`` trains the baselines of one real model; they are saved
with ``model_io.save_shuffled_models`` and scored later, like the real models.
"""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.base import clone

from .elastic_net import ElasticNetClassifier
from .mlp import (
    MLP_HPARAMS,
    SCORING_CHUNK,
    TorchMLPClassifier,
    _BatchedMLP,
    _set_deterministic,
    _train_batched,
    get_device,
)


def permute_features(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Copy of X with every feature permuted separately across cells."""
    X_shuffled = np.array(X, dtype=np.float32)
    for feature in range(X_shuffled.shape[1]):
        X_shuffled[:, feature] = rng.permutation(X_shuffled[:, feature])
    return X_shuffled


@dataclass
class ShuffledMLPs:
    """The shuffled versions of one MLP, as one batched network."""

    network: _BatchedMLP
    hparams: dict
    n_features: int
    n_shuffles: int

    @torch.no_grad()
    def treated_probability(self, X: np.ndarray) -> np.ndarray:
        """P(treated) of every cell, shape (n_shuffles, n_cells)."""
        X = np.asarray(X, dtype=np.float32)
        if len(X) == 0:
            return np.empty((self.n_shuffles, 0), dtype=np.float32)
        device = get_device()
        network = self.network.to(device).eval()
        parts = [
            torch.softmax(
                network(
                    torch.as_tensor(X[start : start + SCORING_CHUNK], device=device)
                ),
                -1,
            )[..., 1].cpu()
            for start in range(0, len(X), SCORING_CHUNK)
        ]
        self.network.cpu()
        return torch.cat(parts, dim=1).numpy()


@dataclass
class ShuffledElasticNets:
    """The shuffled versions of one elastic net."""

    models: list[ElasticNetClassifier]

    def treated_probability(self, X: np.ndarray) -> np.ndarray:
        """P(treated) of every cell, shape (n_shuffles, n_cells)."""
        return np.stack([model.predict_proba(X)[:, 1] for model in self.models])


def fit_shuffled_models(
    real_model: TorchMLPClassifier | ElasticNetClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_shuffles: int,
    seed: int = 0,
) -> ShuffledMLPs | ShuffledElasticNets:
    """Refit a model on shuffled copies of its own training features.

    Parameters
    ----------
    real_model : TorchMLPClassifier or ElasticNetClassifier
        Fitted real model; gives the hyperparameters and, for an MLP, the
        number of epochs.
    X_train, y_train : array-like
        The real model's own training cells (unshuffled) and labels.
    n_shuffles : int
        Number of independent permutations (seeds ``[seed, 0]``,
        ``[seed, 1]``, ...), the same for both model families.

    Returns
    -------
    ShuffledMLPs or ShuffledElasticNets
        The refit models; ``treated_probability`` scores cells with them.
    """
    classes, y_encoded = np.unique(np.asarray(y_train), return_inverse=True)
    if not np.array_equal(classes, real_model.classes_):
        raise ValueError("Training labels differ from the real model's classes")
    X_train = np.asarray(X_train, dtype=np.float32)
    if X_train.shape[1] != real_model.n_features_in_:
        raise ValueError("Training features differ from the real model's features")
    shuffled_copies = (
        permute_features(X_train, np.random.default_rng([seed, shuffle]))
        for shuffle in range(n_shuffles)
    )

    if isinstance(real_model, ElasticNetClassifier):
        return ShuffledElasticNets(
            [clone(real_model).fit(X, y_train) for X in shuffled_copies]
        )

    _set_deterministic(real_model.random_state)
    device = get_device()
    n_cells = len(y_encoded)
    X_t = torch.cat([torch.as_tensor(X, device=device) for X in shuffled_copies])
    y_t = torch.as_tensor(np.tile(y_encoded, n_shuffles), device=device).long()
    network, _ = _train_batched(
        X_t,
        y_t,
        n_classes=len(classes),
        # model k only sees the k-th permuted copy
        train_sets=[
            np.arange(n_cells) + shuffle * n_cells for shuffle in range(n_shuffles)
        ],
        params={name: getattr(real_model, name) for name in MLP_HPARAMS},
        seed=real_model.random_state,
        n_epochs=int(real_model.max_epochs),
    )
    del X_t, y_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ShuffledMLPs(
        network=network.cpu().eval(),
        hparams=real_model.get_params(),
        n_features=X_train.shape[1],
        n_shuffles=n_shuffles,
    )
