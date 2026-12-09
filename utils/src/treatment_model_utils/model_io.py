"""Save and load the trained classifiers as PyTorch ``.pt`` files.

A pickle (and so a joblib file) can run any code when it is loaded. These files
hold only tensors and plain Python values - the network's ``state_dict``, the
hyperparameters, the class labels and the Optuna trials - and are read with
``torch.load(weights_only=True)``, which refuses anything else. The network and
the scikit-learn wrapper are rebuilt from this package's own code.
"""

import pathlib

import numpy as np
import pandas as pd
import torch

from .mlp import TorchMLPClassifier, _BatchedMLP, build_mlp_pipeline, hidden_layer_sizes

MODEL_SUFFIX = ".pt"
FORMAT_VERSION = 1
SAVED_KEYS = {"model", "hparam_search"}


def _plain(value):
    """NumPy scalars and arrays (also nested) as plain Python values."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Cannot save a value of type {type(value).__name__}")


def _pack_labels(labels: np.ndarray) -> dict:
    labels = np.asarray(labels)
    # string labels are object or fixed-width arrays; both are saved as "object"
    dtype = str(labels.dtype) if labels.dtype.kind in "biuf" else "object"
    return {"values": _plain(labels), "dtype": dtype}


def _unpack_labels(packed: dict) -> np.ndarray:
    return np.array(packed["values"], dtype=packed["dtype"])


def save_model(saved: dict, path: pathlib.Path) -> None:
    """Write a trained model to a ``.pt`` file.

    Parameters
    ----------
    saved : dict
        ``model`` (fitted pipeline from ``tune_mlp``) and optionally
        ``hparam_search`` (Optuna trials).
    path : pathlib.Path
        Output file, ending in ``MODEL_SUFFIX``.
    """
    path = pathlib.Path(path)
    if path.suffix != MODEL_SUFFIX:
        raise ValueError(f"Model files must end in {MODEL_SUFFIX}, got {path.name}")
    unknown = saved.keys() - SAVED_KEYS
    if unknown:
        raise ValueError(f"Cannot save entries {sorted(unknown)}")
    mlp = saved["model"].named_steps["mlp"]
    contents = {
        "format_version": FORMAT_VERSION,
        "hparams": {name: _plain(value) for name, value in mlp.get_params().items()},
        "n_features": int(mlp.n_features_in_),
        "classes": _pack_labels(mlp.classes_),
        "state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in mlp.network_.state_dict().items()
        },
    }
    if "hparam_search" in saved:
        contents["hparam_search"] = {
            column: _plain(saved["hparam_search"][column].tolist())
            for column in saved["hparam_search"]
        }
    torch.save(contents, path)


def load_model(path: pathlib.Path) -> dict:
    """Read a file written by ``save_model``; returns the same entries."""
    contents = torch.load(path, map_location="cpu", weights_only=True)
    if contents["format_version"] != FORMAT_VERSION:
        raise ValueError(f"Unknown model format {contents['format_version']!r}")
    hparams = contents["hparams"]
    pipeline = build_mlp_pipeline(**hparams)
    mlp: TorchMLPClassifier = pipeline.named_steps["mlp"]
    mlp.classes_ = _unpack_labels(contents["classes"])
    mlp.n_features_in_ = contents["n_features"]
    network = _BatchedMLP(
        n_models=1,
        n_features=mlp.n_features_in_,
        n_classes=len(mlp.classes_),
        hidden_sizes=hidden_layer_sizes(
            hparams["n_layers"], hparams["first_layer_width"]
        ),
        activation=hparams["activation"],
        batch_norm=hparams["batch_norm"],
        dropout=hparams["dropout"],
        generator=torch.Generator(),
        device=torch.device("cpu"),
    )
    network.load_state_dict(contents["state_dict"])
    mlp.network_ = network.eval()

    saved = {"model": pipeline}
    if "hparam_search" in contents:
        saved["hparam_search"] = pd.DataFrame(contents["hparam_search"])
    return saved
