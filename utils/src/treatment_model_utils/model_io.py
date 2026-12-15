"""Save and load the trained classifiers as PyTorch ``.pt`` files.

A pickle (and so a joblib file) can run any code when it is loaded. These files
hold only tensors and plain Python values - the network's ``state_dict`` or the
elastic net's coefficients, the hyperparameters, the class labels and the
tuning results - and are read with ``torch.load(weights_only=True)``, which
refuses anything else. The models are rebuilt from this package's own code.
"""

import pathlib

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline

from .elastic_net import ElasticNetClassifier, build_elastic_net_pipeline
from .mlp import TorchMLPClassifier, _BatchedMLP, build_mlp_pipeline, hidden_layer_sizes
from .shuffling import ShuffledElasticNets, ShuffledMLPs

MODEL_SUFFIX = ".pt"
# 3: MLPs stored as stacked torch.nn.Sequential state (torch.vmap)
FORMAT_VERSION = 3
SAVED_KEYS = {"model", "hparam_search"}
# fitted arrays of an elastic net
ELASTIC_NET_ARRAYS = ("coef_", "mean_", "scale_", "cv_coefs_")


def _plain(value):
    """NumPy scalars and arrays (also nested) as plain Python values."""
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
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


def _pack_network(network: _BatchedMLP) -> dict:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in network.state_dict().items()
    }


def _unpack_network(
    state_dict: dict, hparams: dict, n_features: int, n_classes: int, n_models: int
) -> _BatchedMLP:
    network = _BatchedMLP(
        n_models=n_models,
        n_features=n_features,
        n_classes=n_classes,
        hidden_sizes=hidden_layer_sizes(
            hparams["n_layers"], hparams["first_layer_width"]
        ),
        activation=hparams["activation"],
        batch_norm=hparams["batch_norm"],
        dropout=hparams["dropout"],
        device=torch.device("cpu"),
    )
    network.load_state_dict(state_dict)
    return network.eval()


def _pack_elastic_net(model: ElasticNetClassifier) -> dict:
    return {
        "hparams": _plain(model.get_params()),
        "classes": _pack_labels(model.classes_),
        "intercept": model.intercept_,
        "n_iter": model.n_iter_,
        "converged": model.converged_,
        "arrays": {
            name: torch.as_tensor(getattr(model, name)).clone()
            for name in ELASTIC_NET_ARRAYS
            if hasattr(model, name)
        },
    }


def _unpack_elastic_net(contents: dict) -> ElasticNetClassifier:
    model = ElasticNetClassifier(**contents["hparams"])
    model.classes_ = _unpack_labels(contents["classes"])
    model.intercept_ = contents["intercept"]
    model.n_iter_ = contents["n_iter"]
    model.converged_ = contents["converged"]
    for name, values in contents["arrays"].items():
        setattr(model, name, values.numpy())
    model.n_features_in_ = len(model.coef_)
    return model


def _save(contents: dict, path: pathlib.Path) -> None:
    path = pathlib.Path(path)
    if path.suffix != MODEL_SUFFIX:
        raise ValueError(f"Model files must end in {MODEL_SUFFIX}, got {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": FORMAT_VERSION, **contents}, path)


def _load(path: pathlib.Path) -> dict:
    contents = torch.load(path, map_location="cpu", weights_only=True)
    if contents["format_version"] != FORMAT_VERSION:
        raise ValueError(
            f"Model format {contents['format_version']!r} is not the current "
            f"{FORMAT_VERSION}: retrain with TREATMENT_MODEL_FORCE_RERUN=1"
        )
    return contents


def save_model(saved: dict, path: pathlib.Path) -> None:
    """Write a trained model to a ``.pt`` file.

    Parameters
    ----------
    saved : dict
        ``model`` (fitted pipeline from ``tune_mlp`` or ``tune_elastic_net``)
        and optionally ``hparam_search`` (its tuning results).
    path : pathlib.Path
        Output file, ending in ``MODEL_SUFFIX``. Its folder is created.
    """
    unknown = saved.keys() - SAVED_KEYS
    if unknown:
        raise ValueError(f"Cannot save entries {sorted(unknown)}")
    model = saved["model"][-1]
    if isinstance(model, ElasticNetClassifier):
        contents = {"family": "elastic_net", **_pack_elastic_net(model)}
    elif isinstance(model, TorchMLPClassifier):
        contents = {
            "family": "mlp",
            "hparams": _plain(model.get_params()),
            "n_features": int(model.n_features_in_),
            "classes": _pack_labels(model.classes_),
            "state_dict": _pack_network(model.network_),
        }
    else:
        raise TypeError(f"Cannot save a {type(model).__name__}")
    if "hparam_search" in saved:
        contents["hparam_search"] = {
            column: _plain(saved["hparam_search"][column].tolist())
            for column in saved["hparam_search"]
        }
    _save(contents, path)


def load_model(path: pathlib.Path) -> dict:
    """Read a file written by ``save_model``; returns the same entries."""
    contents = _load(path)
    pipeline: Pipeline
    if contents["family"] == "elastic_net":
        pipeline = build_elastic_net_pipeline()
        pipeline.steps[-1] = ("elastic_net", _unpack_elastic_net(contents))
    else:
        pipeline = build_mlp_pipeline(**contents["hparams"])
        mlp = pipeline[-1]
        mlp.classes_ = _unpack_labels(contents["classes"])
        mlp.n_features_in_ = contents["n_features"]
        mlp.network_ = _unpack_network(
            contents["state_dict"],
            contents["hparams"],
            n_features=mlp.n_features_in_,
            n_classes=len(mlp.classes_),
            n_models=1,
        )
    saved = {"model": pipeline}
    if "hparam_search" in contents:
        saved["hparam_search"] = pd.DataFrame(contents["hparam_search"])
    return saved


def save_shuffled_models(
    shuffled: ShuffledMLPs | ShuffledElasticNets, path: pathlib.Path
) -> None:
    """Write the shuffled versions of one model to a ``.pt`` file."""
    if isinstance(shuffled, ShuffledElasticNets):
        contents = {
            "family": "elastic_net",
            "models": [_pack_elastic_net(model) for model in shuffled.models],
        }
    else:
        contents = {
            "family": "mlp",
            "hparams": _plain(shuffled.hparams),
            "n_features": shuffled.n_features,
            "n_shuffles": shuffled.n_shuffles,
            "state_dict": _pack_network(shuffled.network),
        }
    _save(contents, path)


def load_shuffled_models(path: pathlib.Path) -> ShuffledMLPs | ShuffledElasticNets:
    """Read a file written by ``save_shuffled_models``."""
    contents = _load(path)
    if contents["family"] == "elastic_net":
        return ShuffledElasticNets(
            [_unpack_elastic_net(model) for model in contents["models"]]
        )
    return ShuffledMLPs(
        network=_unpack_network(
            contents["state_dict"],
            contents["hparams"],
            n_features=contents["n_features"],
            n_classes=2,
            n_models=contents["n_shuffles"],
        ),
        hparams=contents["hparams"],
        n_features=contents["n_features"],
        n_shuffles=contents["n_shuffles"],
    )
