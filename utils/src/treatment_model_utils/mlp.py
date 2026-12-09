"""GPU multilayer-perceptron classifiers shared by 7.treatment_predictive_model.

Every classifier in the module (treated vs. DMSO, per patient or across all
patients) is a scikit-learn ``Pipeline`` with a single
``TorchMLPClassifier`` step: a feed-forward network trained in PyTorch, on the
GPU when one is available. Features are **not** re-scaled: every profile set
is already normalized upstream (median feature SD ~1).

Hyperparameters (depth, width, dropout, batch norm, activation, optimizer,
learning rate, momentum, weight decay, batch size) are tuned with Optuna. Each
trial is scored by **grouped** cross-validation (``StratifiedGroupKFold``), so
a fold never scores cells from a group it trained on. 7.treatment_predictive_model
uses one cell per group (``profile_sets.cv_groups``), so its folds are random
cells; 8.well_effects passes its own groups. The search runs on the split's
train cells and the best trial is refit on all of them; the held-out test cells
are only used for the final score.

Training length: every fold model trains for up to ``MAX_EPOCHS`` with a
cosine learning-rate schedule and stops early once the class-balanced loss on
an inner validation split (groups held out of the fold's training cells) has
not improved for ``EARLY_STOPPING_PATIENCE`` epochs; the best-epoch weights
are kept. The final model is refit on all cells for the median best epoch of
the CV folds, on the same schedule. Unpromising trials are stopped early by
Optuna's ``MedianPruner``.

Speed: the networks are small, so fitting them one at a time leaves the GPU
idle. Instead, the CV fold models of a trial are trained at once as one
batched network (every layer holds one weight matrix per fold and runs as a
batched matmul); each fold has its own data, mini-batches, early stopping, and
optimizer state, so this equals fitting the folds one by one.

Reproducibility: seeds are fixed (per trial) and PyTorch runs with
deterministic algorithms, so reruns give the same models.
"""

import math
import os

# cuBLAS needs this before it initializes to run deterministically
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

MLP_RANDOM_STATE = 0

# Optuna search space
N_LAYERS_RANGE = (1, 3)
# first hidden layer width (log scale); each later layer is half as wide
FIRST_LAYER_WIDTH_RANGE = (32, 512)
MIN_LAYER_WIDTH = 8
DROPOUT_RANGE = (0.0, 0.5)
WEIGHT_DECAY_RANGE = (1e-6, 1e-1)  # log scale
LEARNING_RATE_RANGE = (1e-4, 1e-2)  # log scale
MOMENTUM_RANGE = (0.8, 0.99)  # SGD only
BATCH_SIZES = (64, 128, 256, 512, 1024)
ACTIVATIONS = ("relu", "gelu", "silu")
OPTIMIZERS = ("adamw", "sgd")

# estimator hyperparameters recorded for each best model
MLP_HPARAMS = [
    "n_layers",
    "first_layer_width",
    "dropout",
    "batch_norm",
    "activation",
    "optimizer",
    "learning_rate",
    "momentum",
    "weight_decay",
    "batch_size",
    "max_epochs",
]

# training length
MAX_EPOCHS = 1000
EARLY_STOPPING_PATIENCE = 20
# share of a fold's training groups held out for early stopping
INNER_VAL_FRACTION = 0.2

# pruning: CV score reported every PRUNING_INTERVAL epochs
PRUNING_INTERVAL = 10
PRUNER_STARTUP_TRIALS = 10
PRUNER_WARMUP_EPOCHS = 30

# cells per forward pass when scoring (bounds GPU memory)
SCORING_CHUNK = 8192

ACTIVATION_FNS = {
    "relu": torch.nn.functional.relu,
    "gelu": torch.nn.functional.gelu,
    "silu": torch.nn.functional.silu,
}

optuna.logging.set_verbosity(optuna.logging.WARNING)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def hidden_layer_sizes(n_layers: int, first_layer_width: int) -> list[int]:
    """Funnel architecture: each hidden layer is half as wide as the last."""
    return [
        max(MIN_LAYER_WIDTH, first_layer_width // 2**layer) for layer in range(n_layers)
    ]


class _BatchedMLP(torch.nn.Module):
    """``n_models`` independent MLPs of the same architecture, run at once.

    Every layer stores one weight matrix per model, so a forward pass on
    inputs of shape (n_models, n_cells, n_features) is a batched matmul. Batch
    norm statistics, dropout masks, and gradients are all per model.
    """

    def __init__(
        self,
        n_models: int,
        n_features: int,
        n_classes: int,
        hidden_sizes: list[int],
        activation: str,
        batch_norm: bool,
        dropout: float,
        generator: torch.Generator,
        device: torch.device,
    ):
        super().__init__()
        self.activation = activation
        self.batch_norm = batch_norm
        self.dropout = dropout
        self.bn_momentum = 0.1
        self.bn_eps = 1e-5
        sizes = [n_features, *hidden_sizes, n_classes]
        self.weights = torch.nn.ParameterList()
        self.biases = torch.nn.ParameterList()
        self.bn_scales = torch.nn.ParameterList()
        self.bn_shifts = torch.nn.ParameterList()
        for layer, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            # nn.Linear's default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
            bound = 1 / math.sqrt(n_in)
            weight = torch.empty(n_models, n_in, n_out, device=device)
            bias = torch.empty(n_models, 1, n_out, device=device)
            weight.uniform_(-bound, bound, generator=generator)
            bias.uniform_(-bound, bound, generator=generator)
            self.weights.append(torch.nn.Parameter(weight))
            self.biases.append(torch.nn.Parameter(bias))
            if batch_norm and layer < len(hidden_sizes):
                shape = (n_models, 1, n_out)
                self.bn_scales.append(
                    torch.nn.Parameter(torch.ones(shape, device=device))
                )
                self.bn_shifts.append(
                    torch.nn.Parameter(torch.zeros(shape, device=device))
                )
                self.register_buffer(
                    f"running_mean_{layer}", torch.zeros(shape, device=device)
                )
                self.register_buffer(
                    f"running_var_{layer}", torch.ones(shape, device=device)
                )

    @property
    def n_hidden(self) -> int:
        return len(self.weights) - 1

    def forward(
        self, x: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Logits (n_models, n_cells, n_classes).

        ``x`` is (n_models, n_cells, n_features), or (n_cells, n_features) to
        score the same cells with every model.
        """
        act = ACTIVATION_FNS[self.activation]
        h = x
        for layer in range(self.n_hidden):
            h = torch.matmul(h, self.weights[layer]) + self.biases[layer]
            if self.batch_norm:
                running_mean = getattr(self, f"running_mean_{layer}")
                running_var = getattr(self, f"running_var_{layer}")
                if self.training:
                    mean = h.mean(dim=1, keepdim=True)
                    var = h.var(dim=1, unbiased=False, keepdim=True)
                    with torch.no_grad():
                        n = h.shape[1]
                        running_mean.lerp_(mean, self.bn_momentum)
                        running_var.lerp_(var * n / max(n - 1, 1), self.bn_momentum)
                else:
                    mean, var = running_mean, running_var
                h = (h - mean) * torch.rsqrt(var + self.bn_eps)
                h = h * self.bn_scales[layer] + self.bn_shifts[layer]
            h = act(h)
            if self.training and self.dropout > 0:
                keep = (
                    torch.rand(h.shape, device=h.device, generator=generator)
                    >= self.dropout
                )
                h = h * keep / (1 - self.dropout)
        return torch.matmul(h, self.weights[-1]) + self.biases[-1]


def _make_optimizer(
    model: _BatchedMLP,
    optimizer: str,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Weight decay on weight matrices only (not biases or batch norm)."""
    param_groups = [
        {"params": list(model.weights), "weight_decay": weight_decay},
        {
            "params": [*model.biases, *model.bn_scales, *model.bn_shifts],
            "weight_decay": 0.0,
        },
    ]
    if optimizer == "adamw":
        # elementwise per parameter, so every model keeps its own state
        return torch.optim.AdamW(param_groups, lr=learning_rate, foreach=True)
    if optimizer == "sgd":
        return torch.optim.SGD(
            param_groups,
            lr=learning_rate,
            momentum=momentum,
            nesterov=True,
            foreach=True,
        )
    raise ValueError(f"Unknown optimizer {optimizer!r}")


def _pad_indices(
    index_sets: list[np.ndarray], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack ragged index arrays as (n_models, max_len) + a validity mask."""
    max_len = max(len(idx) for idx in index_sets)
    padded = np.zeros((len(index_sets), max_len), dtype=np.int64)
    valid = np.zeros((len(index_sets), max_len), dtype=bool)
    for k, idx in enumerate(index_sets):
        padded[k, : len(idx)] = idx
        valid[k, : len(idx)] = True
    return (
        torch.as_tensor(padded, device=device),
        torch.as_tensor(valid, device=device),
    )


@torch.no_grad()
def _predict_logits(
    model: _BatchedMLP, X: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    """Each model's logits on its own cells: idx is (n_models, n_cells)."""
    model.eval()
    parts = [
        model(X[idx[:, start : start + SCORING_CHUNK]])
        for start in range(0, idx.shape[1], SCORING_CHUNK)
    ]
    return torch.cat(parts, dim=1)


def _weighted_loss(
    logits: torch.Tensor,
    y_onehot: torch.Tensor,
    class_weights: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-model class-balanced mean cross-entropy, shape (n_models,).

    ``y_onehot`` is (n_models, n_cells, n_classes) and ``class_weights``
    (n_models, n_classes). Written without gather/scatter so it is
    deterministic on the GPU.
    """
    nll = -(torch.log_softmax(logits, dim=-1) * y_onehot).sum(-1)
    weights = (y_onehot * class_weights[:, None, :]).sum(-1)
    if valid is not None:
        weights = weights * valid
    return (weights * nll).sum(1) / weights.sum(1).clamp(min=1e-12)


def _class_weights(
    y: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor, n_classes: int
) -> torch.Tensor:
    """Balanced class weights per model, n / (n_classes * n_c), from its cells."""
    onehot = torch.nn.functional.one_hot(y[idx], n_classes).float()
    counts = (onehot * valid[..., None]).sum(1)  # n_models x classes
    total = counts.sum(1, keepdim=True)
    return total / (n_classes * counts.clamp(min=1))


def _train_batched(
    X: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    train_sets: list[np.ndarray],
    params: dict,
    seed: int,
    n_epochs: int,
    early_stopping_sets: list[np.ndarray] | None = None,
    epoch_callback=None,
) -> tuple[_BatchedMLP, np.ndarray]:
    """Train one MLP per entry of ``train_sets`` at once.

    Parameters
    ----------
    X, y : tensors on the device
        All cells; ``train_sets`` / ``early_stopping_sets`` index into them.
    params : dict
        Hyperparameters (keys of ``MLP_HPARAMS`` except ``max_epochs``).
    n_epochs : int
        Epochs to train for (the cosine schedule always spans ``MAX_EPOCHS``,
        so a refit for fewer epochs follows the same learning-rate path as
        the CV fold models it was chosen from).
    early_stopping_sets : list of index arrays, optional
        Per-model inner validation cells. When given, each model keeps its
        weights from the epoch with the lowest class-balanced validation loss
        and stops after ``EARLY_STOPPING_PATIENCE`` epochs without
        improvement; training ends once every model has stopped.
    epoch_callback : callable(epoch, model) -> None, optional
        Called after every epoch (e.g. to report to an Optuna pruner); it may
        raise ``optuna.TrialPruned``.

    Returns
    -------
    (model, best_epochs)
        The trained batched model (best-epoch weights when early stopping)
        and the epoch each model's weights come from.
    """
    device = X.device
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    n_models = len(train_sets)
    model = _BatchedMLP(
        n_models=n_models,
        n_features=X.shape[1],
        n_classes=n_classes,
        hidden_sizes=hidden_layer_sizes(
            params["n_layers"], params["first_layer_width"]
        ),
        activation=params["activation"],
        batch_norm=params["batch_norm"],
        dropout=params["dropout"],
        generator=generator,
        device=device,
    )
    optimizer = _make_optimizer(
        model,
        params["optimizer"],
        params["learning_rate"],
        params.get("momentum", 0.9),
        params["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, MAX_EPOCHS)

    train_idx, train_valid = _pad_indices(train_sets, device)
    n_train = train_valid.sum(1)  # per model
    train_class_weights = _class_weights(y, train_idx, train_valid, n_classes)
    # batch size is capped at the smallest model's training set
    batch_size = int(min(params["batch_size"], int(n_train.min())))
    steps_per_epoch = math.ceil(int(n_train.max()) / batch_size)
    # random sort keys; padding sorts last so each row's first n_train[k]
    # entries are a permutation of that model's cells
    pad_key = torch.where(train_valid, 0.0, math.inf)

    early_stopping = early_stopping_sets is not None
    if early_stopping:
        es_idx, es_valid = _pad_indices(early_stopping_sets, device)
        es_onehot = torch.nn.functional.one_hot(y[es_idx], n_classes).float()
        es_class_weights = _class_weights(y, es_idx, es_valid, n_classes)
        best_loss = torch.full((n_models,), math.inf, device=device)
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        stale_epochs = torch.zeros(n_models, dtype=torch.long, device=device)
    best_epochs = torch.full((n_models,), n_epochs, dtype=torch.long, device=device)

    for epoch in range(1, n_epochs + 1):
        model.train()
        keys = torch.rand(train_idx.shape, device=device, generator=generator)
        order = torch.argsort(keys + pad_key, dim=1, stable=True)
        # cycle each model's permutation so every model gets full batches
        positions = (
            torch.arange(steps_per_epoch * batch_size, device=device)[None, :]
            % n_train[:, None]
        )
        epoch_cells = torch.gather(train_idx, 1, torch.gather(order, 1, positions))
        for step in range(steps_per_epoch):
            batch = epoch_cells[:, step * batch_size : (step + 1) * batch_size]
            logits = model(X[batch], generator=generator)
            onehot = torch.nn.functional.one_hot(y[batch], n_classes).float()
            # summed over models: each model's gradients are its own loss's
            loss = _weighted_loss(logits, onehot, train_class_weights).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if early_stopping:
            es_logits = _predict_logits(model, X, es_idx)
            es_loss = _weighted_loss(es_logits, es_onehot, es_class_weights, es_valid)
            improved = es_loss < best_loss
            best_loss = torch.where(improved, es_loss, best_loss)
            best_epochs = torch.where(improved, epoch, best_epochs)
            stale_epochs = torch.where(improved, 0, stale_epochs + 1)
            state = model.state_dict()
            for name, tensor in state.items():
                mask = improved.view(-1, *([1] * (tensor.dim() - 1)))
                best_state[name] = torch.where(mask, tensor, best_state[name])
        if epoch_callback is not None:
            epoch_callback(epoch, model)
        if early_stopping and bool((stale_epochs >= EARLY_STOPPING_PATIENCE).all()):
            break

    if early_stopping:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epochs.cpu().numpy()


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Feed-forward neural-network classifier trained in PyTorch (GPU if available).

    scikit-learn compatible (``fit`` / ``predict_proba`` / ``predict``), so it
    can sit in a ``Pipeline``. Hidden layers form a funnel (``n_layers``
    layers, the first ``first_layer_width`` wide, each later one half as
    wide). Trained with a class-balanced cross-entropy loss for exactly
    ``max_epochs`` epochs (``tune_mlp`` picks it by early stopping). The fitted
    network is kept on the CPU, so a saved model scores cells without a GPU.
    """

    def __init__(
        self,
        n_layers: int = 2,
        first_layer_width: int = 128,
        dropout: float = 0.2,
        batch_norm: bool = False,
        activation: str = "relu",
        optimizer: str = "adamw",
        learning_rate: float = 1e-3,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 100,
        random_state: int = MLP_RANDOM_STATE,
    ):
        self.n_layers = n_layers
        self.first_layer_width = first_layer_width
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.activation = activation
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_, y_encoded = np.unique(np.asarray(y), return_inverse=True)
        _set_deterministic(self.random_state)
        device = get_device()
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
        y_t = torch.as_tensor(y_encoded, dtype=torch.long, device=device)
        network, _ = _train_batched(
            X_t,
            y_t,
            n_classes=len(self.classes_),
            train_sets=[np.arange(len(y_encoded))],
            params=self.get_params(),
            seed=self.random_state,
            n_epochs=int(self.max_epochs),
        )
        self.network_ = network.cpu().eval()
        self.n_features_in_ = X_t.shape[1]
        del X_t, y_t
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        # a split can be empty for one patient (e.g. a z-depth subset with no
        # test wells for that patient); return no rows, like scikit-learn
        if len(X_t) == 0:
            return np.empty((0, len(self.classes_)), dtype=np.float32)
        self.network_.eval()
        parts = [
            torch.softmax(self.network_(X_t[start : start + SCORING_CHUNK])[0], -1)
            for start in range(0, len(X_t), SCORING_CHUNK)
        ]
        return torch.cat(parts).numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def build_mlp_pipeline(**hparams) -> Pipeline:
    """An MLP pipeline (no feature scaling)."""
    return Pipeline([("mlp", TorchMLPClassifier(**hparams))])


def _score(scoring: str, y_true: np.ndarray, probs: np.ndarray) -> float:
    if scoring == "roc_auc":
        return roc_auc_score(y_true, probs[:, 1])
    if scoring == "f1_macro":
        return f1_score(y_true, probs.argmax(axis=1), average="macro", zero_division=0)
    raise ValueError(f"Unsupported scoring {scoring!r}")


def _suggest(trial: optuna.Trial) -> dict:
    params = {
        "n_layers": trial.suggest_int("n_layers", *N_LAYERS_RANGE),
        "first_layer_width": trial.suggest_int(
            "first_layer_width", *FIRST_LAYER_WIDTH_RANGE, log=True
        ),
        "dropout": trial.suggest_float("dropout", *DROPOUT_RANGE),
        "batch_norm": trial.suggest_categorical("batch_norm", [False, True]),
        "activation": trial.suggest_categorical("activation", list(ACTIVATIONS)),
        "optimizer": trial.suggest_categorical("optimizer", list(OPTIMIZERS)),
        "learning_rate": trial.suggest_float(
            "learning_rate", *LEARNING_RATE_RANGE, log=True
        ),
        "weight_decay": trial.suggest_float(
            "weight_decay", *WEIGHT_DECAY_RANGE, log=True
        ),
        "batch_size": trial.suggest_categorical("batch_size", list(BATCH_SIZES)),
    }
    # momentum only applies to SGD (conditional parameter)
    params["momentum"] = (
        trial.suggest_float("momentum", *MOMENTUM_RANGE)
        if params["optimizer"] == "sgd"
        else 0.9
    )
    return params


def _early_stopping_split(
    train_idx: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split a fold's training cells into fit / early-stopping cells.

    Whole groups are held out (``StratifiedGroupKFold``, ~INNER_VAL_FRACTION of
    them) when every class has >= 2 groups among the training cells; otherwise
    (a class with a single group, e.g. a single well) cells are
    held out at random, stratified by class.
    """
    y_fold, groups_fold = y[train_idx], groups[train_idx]
    groups_per_class = pd.Series(groups_fold).groupby(y_fold).nunique()
    if groups_per_class.min() >= 2:
        n_splits = int(min(round(1 / INNER_VAL_FRACTION), groups_per_class.min()))
        fit_pos, es_pos = next(
            StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            ).split(train_idx, y_fold, groups_fold)
        )
    else:
        # a stratified split needs >= 2 cells of every class, so the cell of a
        # one-cell class (tiny aggregated-profile tasks) is always fit on
        has_pair = np.bincount(y_fold)[y_fold] >= 2
        splittable, singletons = np.flatnonzero(has_pair), np.flatnonzero(~has_pair)
        # hold out at least one cell of every class, or the stratified split fails
        # (many rare classes in a small fold, e.g. one patient's 2D cells)
        n_classes = np.unique(y_fold[splittable]).size
        n_es = max(int(np.ceil(INNER_VAL_FRACTION * splittable.size)), n_classes)
        fit_pos, es_pos = next(
            StratifiedShuffleSplit(n_splits=1, test_size=n_es, random_state=seed).split(
                splittable, y_fold[splittable]
            )
        )
        fit_pos = np.concatenate([splittable[fit_pos], singletons])
        es_pos = splittable[es_pos]
    return train_idx[fit_pos], train_idx[es_pos]


def tune_mlp(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    scoring: str,
    n_splits: int,
    n_trials: int,
) -> tuple[Pipeline, pd.DataFrame]:
    """Tune hyperparameters with Optuna on grouped CV, then refit on all X.

    Parameters
    ----------
    X, y : array-like
        Features (already normalized) and labels of the train + val cells.
    groups : array-like
        Group of each cell (organoid, well, ...), so a group never spans folds.
    scoring : {"roc_auc", "f1_macro"}
        CV score Optuna maximizes (roc_auc for binary tasks).
    n_splits : int
        Number of CV folds; capped at the number of groups of the class with
        the fewest groups, so every fold can hold out a group of every class.
    n_trials : int
        Optuna trials (seeded TPE sampler, MedianPruner). A trial's fold
        models are trained together on the GPU, each early-stopped on its own
        inner validation groups; the mean CV score is reported to the pruner
        every PRUNING_INTERVAL epochs.

    Returns
    -------
    (Pipeline, pandas.DataFrame)
        The pipeline refit on all X with the best trial's hyperparameters
        (for the median best epoch of its CV folds), and one row per trial:
        state, hyperparameters, best epochs, and mean/SD train and CV score
        (NaN for pruned trials).

    Raises
    ------
    ValueError
        If a binary task has a class with fewer than 2 groups (no grouped
        split can put it on both sides of a fold), or a multiclass task has
        fewer than 2 classes with >= 2 groups.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    groups_per_class = pd.Series(groups).groupby(y).nunique()
    multi_group = groups_per_class[groups_per_class >= 2]
    # binary: AUC needs both classes on both sides of every fold, so every
    # class needs >= 2 groups. Multiclass: a single-group class is kept - it is
    # trained on in every fold but the one holding out its group (where it
    # costs every trial the same F1), and the fold count is set by the classes
    # that do have >= 2 groups.
    if len(multi_group) < len(groups_per_class) and (
        len(groups_per_class) == 2 or len(multi_group) < 2
    ):
        raise ValueError(
            f"Too few groups for a grouped search: {groups_per_class.to_dict()}"
        )
    if len(multi_group) < len(groups_per_class):
        print(
            "Classes with a single group (kept, held out in one CV fold): "
            f"{groups_per_class[groups_per_class < 2].index.tolist()}"
        )
    n_splits = min(n_splits, int(multi_group.min()))
    folds = list(
        StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=MLP_RANDOM_STATE
        ).split(X, y, groups)
    )

    classes, y_encoded = np.unique(y, return_inverse=True)
    inner_splits = [
        _early_stopping_split(train_idx, y_encoded, groups, MLP_RANDOM_STATE + k)
        for k, (train_idx, _) in enumerate(folds)
    ]

    # move the data to the device once; every trial reuses it
    _set_deterministic(MLP_RANDOM_STATE)
    device = get_device()
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y_encoded, dtype=torch.long, device=device)
    test_idx_t, test_valid = _pad_indices([test for _, test in folds], device)
    test_valid = test_valid.cpu().numpy()

    def cv_scores(model: _BatchedMLP, split: str) -> list[float]:
        """Each fold model's score on its held-out (or fitting) cells."""
        if split == "cv":
            idx_t, valid = test_idx_t, test_valid
            idx_sets = [test for _, test in folds]
        else:
            idx_sets = [fit for fit, _ in inner_splits]
            idx_t, valid = _pad_indices(idx_sets, device)
            valid = valid.cpu().numpy()
        probs = torch.softmax(_predict_logits(model, X_t, idx_t), -1).cpu().numpy()
        return [
            _score(scoring, y_encoded[idx], probs[k][valid[k]])
            for k, idx in enumerate(idx_sets)
        ]

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial)

        def report(epoch: int, model: _BatchedMLP) -> None:
            if epoch % PRUNING_INTERVAL:
                return
            trial.report(float(np.mean(cv_scores(model, "cv"))), epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        model, best_epochs = _train_batched(
            X_t,
            y_t,
            n_classes=len(classes),
            train_sets=[fit for fit, _ in inner_splits],
            params=params,
            seed=MLP_RANDOM_STATE + trial.number,
            n_epochs=MAX_EPOCHS,
            early_stopping_sets=[es for _, es in inner_splits],
            epoch_callback=report,
        )
        train_scores = cv_scores(model, "train")
        test_scores = cv_scores(model, "cv")
        trial.set_user_attr("best_epochs", best_epochs.tolist())
        trial.set_user_attr("mean_train_score", float(np.mean(train_scores)))
        trial.set_user_attr("std_train_score", float(np.std(train_scores)))
        trial.set_user_attr("std_cv_score", float(np.std(test_scores)))
        return float(np.mean(test_scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=MLP_RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=PRUNER_STARTUP_TRIALS,
            n_warmup_steps=PRUNER_WARMUP_EPOCHS,
            interval_steps=PRUNING_INTERVAL,
        ),
    )
    study.optimize(objective, n_trials=n_trials)

    # release the device copies before the refit
    X_t = y_t = test_idx_t = None
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best = study.best_trial
    best_params = {**best.params}
    best_params.setdefault("momentum", 0.9)
    best_params["max_epochs"] = max(1, int(np.median(best.user_attrs["best_epochs"])))
    model = build_mlp_pipeline(**best_params).fit(X, y)

    trials_df = pd.DataFrame(
        [
            {
                "trial": trial.number,
                "state": trial.state.name,
                **trial.params,
                "best_epochs": trial.user_attrs.get("best_epochs"),
                "mean_train_score": trial.user_attrs.get("mean_train_score", np.nan),
                "std_train_score": trial.user_attrs.get("std_train_score", np.nan),
                "mean_cv_score": (trial.value if trial.value is not None else np.nan),
                "std_cv_score": trial.user_attrs.get("std_cv_score", np.nan),
                "is_best": trial.number == best.number,
            }
            for trial in study.trials
        ]
    ).assign(scoring=scoring, n_cv_folds=n_splits)
    return model, trials_df
