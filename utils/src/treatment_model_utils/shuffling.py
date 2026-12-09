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
"""

import numpy as np
import torch

from .mlp import (
    MLP_HPARAMS,
    SCORING_CHUNK,
    TorchMLPClassifier,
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


@torch.no_grad()
def shuffled_model_probabilities(
    real_mlp: TorchMLPClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    n_shuffles: int,
    seed: int = 0,
) -> np.ndarray:
    """Refit a model on shuffled training features and score unshuffled cells.

    The ``n_shuffles`` models are trained at once as one batched network, each
    on its own permuted copy of ``X_train``, with ``real_mlp``'s
    hyperparameters and number of epochs.

    Parameters
    ----------
    real_mlp : TorchMLPClassifier
        Fitted real model; gives the hyperparameters and the class order.
    X_train, y_train : array-like
        The real model's own training cells (unshuffled) and labels.
    X_test : array-like
        Cells to score. Not shuffled.
    n_shuffles : int
        Number of independent permutations (seeds ``[seed, 0]``,
        ``[seed, 1]``, ...).

    Returns
    -------
    numpy.ndarray
        Probabilities, shape (n_shuffles, n_test_cells, n_classes), classes in
        the order of ``real_mlp.classes_``.
    """
    classes, y_encoded = np.unique(np.asarray(y_train), return_inverse=True)
    if not np.array_equal(classes, real_mlp.classes_):
        raise ValueError("Training labels differ from the real model's classes")
    X_train = np.asarray(X_train, dtype=np.float32)
    if X_train.shape[1] != real_mlp.n_features_in_:
        raise ValueError("Training features differ from the real model's features")

    _set_deterministic(real_mlp.random_state)
    device = get_device()
    n_cells = len(y_encoded)
    X_t = torch.cat(
        [
            torch.as_tensor(
                permute_features(X_train, np.random.default_rng([seed, shuffle])),
                device=device,
            )
            for shuffle in range(n_shuffles)
        ]
    )
    y_t = torch.as_tensor(np.tile(y_encoded, n_shuffles), device=device).long()
    params = {name: getattr(real_mlp, name) for name in MLP_HPARAMS}
    with torch.enable_grad():
        network, _ = _train_batched(
            X_t,
            y_t,
            n_classes=len(classes),
            # model k only sees the k-th permuted copy
            train_sets=[
                np.arange(n_cells) + shuffle * n_cells for shuffle in range(n_shuffles)
            ],
            params=params,
            seed=real_mlp.random_state,
            n_epochs=int(params["max_epochs"]),
        )
    del X_t, y_t

    X_test = np.asarray(X_test, dtype=np.float32)
    parts = [
        torch.softmax(
            network(
                torch.as_tensor(X_test[start : start + SCORING_CHUNK], device=device)
            ),
            -1,
        ).cpu()
        for start in range(0, len(X_test), SCORING_CHUNK)
    ]
    del network
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not parts:
        return np.empty((n_shuffles, 0, len(classes)), dtype=np.float32)
    return torch.cat(parts, dim=1).numpy()
