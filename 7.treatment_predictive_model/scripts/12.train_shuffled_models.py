#!/usr/bin/env python
# coding: utf-8

# # Train shuffled-feature baselines for every model
# Each classifier of this module is refit on shuffled features, to show how well it scores when the features carry no information about the label. A real model is only informative as far as it beats its shuffled version.
#
# - **Shuffle.** Every feature is permuted separately across cells with NumPy (`Generator.permutation`; `treatment_model_utils.permute_features`). Labels stay in place. Each feature keeps its distribution, but loses its link to the label and to the other features.
# - **Only the model's own training cells are shuffled among themselves.** A per-patient model is shuffled within its patient, an all-patient model across its patients, and always only among the treatments it compares (e.g. one drug at one dose and DMSO).
# - **Hyperparameters** (and the number of epochs) are those tuned for the matching real model; they are not tuned again.
# - **`N_SHUFFLES` shuffles per model**, each with its own seed.
# - **Test cells are the real model's test cells, not shuffled.** Real models are scored again here with the same code, and checked against the scores saved by `7` and `10`.
#
# Models covered: the cytotoxic and MEKi models (`1` per patient, `9` all patients) and the one-vs-DMSO models of every treatment and target in both scopes (`6`).
#
# - Cytotoxic and MEKi models: PR AUC, F1 and balanced accuracy, treated vs. DMSO.
# - One-vs-DMSO models: scored as a group on their own class, as in `7`: `p_predicted` and `mean_probability`. Each model scores every test cell of its patients, and the models of a task and scope that share a shuffle number call each cell together, so a shuffled score is that of a group of models that all learned nothing.
#
# Shuffled models are not saved: they are deterministic and quick to refit. Scores are plotted in `20.plot_shuffled_models.ipynb`.

# In[ ]:


import pathlib
from functools import partial

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    CALLED_COL,
    MIN_TEST_CELLS,
    MODEL_SCORE_COLS,
    SCORE_COLS,
    binary_scores,
    ensemble_calls,
    get_profile_set,
    is_cached,
    list_one_vs_dmso_models,
    load_model,
    load_profiles,
    model_performance,
    profile_set_paths,
    shuffled_model_probabilities,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET)
split_idx_file_path = paths["split_idx"].resolve(strict=True)
model_dir = paths["trained_models"].resolve(strict=True)
one_vs_dmso_dir = (model_dir / "one_vs_dmso").resolve(strict=True)
model_results_dir = paths["model_results"]
scope_metrics_path = model_results_dir / "scope_comparison_metrics.parquet"
performance_path = model_results_dir / "one_vs_dmso_performance.parquet"
shuffled_metrics_path = model_results_dir / "shuffled_model_metrics.parquet"


# In[ ]:


PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
# the columns that define a one-vs-DMSO model's classes
CLASS_COLS = [
    PATIENT_COL,
    TREATMENT_COL,
    "Metadata_Experiment_Dose",
    "Metadata_Experiment_Target",
]
N_SHUFFLES = 5
SEED = 0

# same tasks as 1.train_binary_mlp_control: treatments mapped to 0 (DMSO) / 1
BINARY_TASKS = {
    "cytotoxic": {"DMSO": 0, "Staurosporine": 1, "Digoxin": 1},
    "meki": {
        "DMSO": 0,
        "Binimetinib": 1,
        "Mirdametinib": 1,
        "Selumetinib": 1,
        "Trametinib": 1,
    },
}


# ## Load the profiles and the shared split
# Skipped if the saved scores are newer than the split and every real model, and hold every score.

# In[ ]:


# only the models used below, so leftover files cannot make the scores stale
model_paths = [
    *sorted(model_dir.glob("binary_mlp_*.pt")),
    *sorted(one_vs_dmso_dir.glob("*.pt")),
]
use_cached = is_cached(
    [shuffled_metrics_path], inputs=[split_idx_file_path, *model_paths]
) and {*SCORE_COLS, *MODEL_SCORE_COLS} <= set(
    pq.read_schema(shuffled_metrics_path).names
)
if use_cached:
    print("Using cached scores (set TREATMENT_MODEL_FORCE_RERUN=1 to recompute)")
else:
    indices_df = pd.read_parquet(split_idx_file_path)
    df = load_profiles(pathlib.Path(root_dir), PROFILE_SET)
    # split indices are positions into the unfiltered profile file (see
    # 0.generate_data_splits.ipynb). Features are kept as arrays, metadata as
    # narrow tables whose index is the array row.
    features = df[
        [col for col in df.columns if not col.startswith("Metadata_")]
    ].to_numpy(dtype=np.float32)
    metadata_df = df[[col for col in df.columns if col.startswith("Metadata_")]]
    del df
    X, split_dfs = {}, {}
    for split in ("train", "test"):
        positions = indices_df[f"{split}_idx"].dropna().astype(int).to_numpy()
        X[split] = features[positions]
        split_dfs[split] = metadata_df.iloc[positions].reset_index(drop=True)
    del features, metadata_df
    patients = sorted(split_dfs["train"][PATIENT_COL].unique())
    print({split: len(split_df) for split, split_df in split_dfs.items()})


# ## Each model's own train and test cells
# One entry per trained model, rebuilt exactly as in the step that trained it.

# In[ ]:


def control_cells(
    split_df: pd.DataFrame, task: str, patient: str | None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Cells and labels of a cytotoxic / MEKi model, as in 1 and 9."""
    cells = split_df[split_df[TREATMENT_COL].isin(BINARY_TASKS[task])]
    if patient is not None:
        cells = cells[cells[PATIENT_COL] == patient]
    return cells, cells[TREATMENT_COL].map(BINARY_TASKS[task]).to_numpy(np.float32)


def list_models() -> list[dict]:
    """Every trained model: its file, and a function that returns its cells."""
    models = []
    for task in BINARY_TASKS:
        for patient in (None, *patients):
            scope = "all_patients" if patient is None else "per_patient"
            models.append(
                {
                    "key": ("binary", task, task, scope),
                    "path": model_dir / f"binary_mlp_{task}_{patient or scope}.pt",
                    "cells": partial(control_cells, task=task, patient=patient),
                }
            )
    for model in list_one_vs_dmso_models(
        split_dfs["train"], split_dfs["test"], one_vs_dmso_dir
    ):
        models.append(
            {
                "key": ("one_vs_dmso", model.task, model.label, model.scope),
                "path": model.path,
                "cells": model.cells,
            }
        )
    return models


# ## Refit every model on shuffled features and score the test cells
# `Metadata_shuffle` is -1 for the real model and 0 to `N_SHUFFLES - 1` for the shuffled ones. A cytotoxic or MEKi model scores its own test cells; a one-vs-DMSO model scores every test cell of the patients it was trained on, as in `7`.

# In[ ]:


def model_probabilities(spec: dict, test_df: pd.DataFrame) -> np.ndarray:
    """P(treated) of test cells, shape (1 + N_SHUFFLES, cells), real model first."""
    mlp = load_model(spec["path"])["model"].named_steps["mlp"]
    fit_df, y_fit = spec["cells"](split_dfs["train"])
    X_test = X["test"][test_df.index]
    shuffled_probs = shuffled_model_probabilities(
        mlp,
        X["train"][fit_df.index],
        y_fit,
        X_test,
        n_shuffles=N_SHUFFLES,
        seed=SEED,
    )
    return np.concatenate([mlp.predict_proba(X_test)[None], shuffled_probs])[..., 1]


def score_model(spec: dict) -> dict:
    """A model's test cells and their probabilities, real and shuffled."""
    if spec["key"][0] == "binary":
        test_df, y_test = spec["cells"](split_dfs["test"])
        return {
            "patient": test_df[PATIENT_COL].to_numpy(),
            "y_true": y_test,
            "probs": model_probabilities(spec, test_df),
        }
    # one-vs-DMSO: every test cell of the patients the model was trained on
    trained_patients = spec["cells"](split_dfs["train"])[0][PATIENT_COL].unique()
    test_df = split_dfs["test"]
    test_df = test_df[test_df[PATIENT_COL].isin(trained_patients)]
    return {
        "cells": test_df[CLASS_COLS].assign(cell_idx=test_df.index),
        "probs": model_probabilities(spec, test_df),
    }


def binary_metric_rows(scored: list[dict]) -> list[dict]:
    """Scores per patient and pooled, for the real model and every shuffle.

    ``scored`` holds one entry per model of the task and scope (one per
    patient for per-patient models), pooled shuffle by shuffle.
    """
    patient = np.concatenate([result["patient"] for result in scored])
    y_true = np.concatenate([result["y_true"] for result in scored])
    probs = np.concatenate([result["probs"] for result in scored], axis=1)
    groups = {"pooled": np.ones(len(patient), dtype=bool)}
    groups.update({name: patient == name for name in np.unique(patient)})
    return [
        {
            "Metadata_shuffle": i - 1,
            PATIENT_COL: name,
            "n_cells": int(mask.sum()),
            **binary_scores(y_true[mask], probs[i, mask], min_cells=MIN_TEST_CELLS),
        }
        for i in range(1 + N_SHUFFLES)
        for name, mask in groups.items()
    ]


def one_vs_dmso_metrics(scored_models: dict) -> pd.DataFrame:
    """Group scores of every one-vs-DMSO model, real and per shuffle.

    The models of a task and scope with the same shuffle number call each
    cell together (``ensemble_calls``), as the real models do in 7.
    """
    parts = [
        result["cells"].assign(
            Metadata_task=task,
            Metadata_model=label,
            Metadata_model_scope=scope,
            Metadata_shuffle=i - 1,
            probability=result["probs"][i],
        )
        for (model_type, task, label, scope), results in scored_models.items()
        if model_type == "one_vs_dmso"
        for result in results
        for i in range(1 + N_SHUFFLES)
    ]
    predictions = pd.concat(parts, ignore_index=True)
    predictions[CALLED_COL] = ensemble_calls(
        predictions, group_cols=("Metadata_shuffle",)
    )
    performance = model_performance(
        predictions, min_cells=MIN_TEST_CELLS, group_cols=("Metadata_shuffle",)
    )
    return performance.assign(
        Metadata_model_type="one_vs_dmso",
        n_cells=performance["n_test_treated"] + performance["n_test_dmso"],
    )


# In[ ]:


KEY_COLS = [
    "Metadata_model_type",
    "Metadata_task",
    "Metadata_model",
    "Metadata_model_scope",
]
if use_cached:
    metrics_df = pd.read_parquet(shuffled_metrics_path)
else:
    scored_models = {}
    scored_files = {}  # a target with one treatment shares that treatment's model
    for spec in progress_bar(list_models(), desc="Shuffled models"):
        # patients / tasks skipped in training have no saved model
        if not spec["path"].exists():
            print(f"Skipping {spec['path'].stem}: no real model")
            continue
        if spec["path"] not in scored_files:
            scored_files[spec["path"]] = score_model(spec)
        scored_models.setdefault(spec["key"], []).append(scored_files[spec["path"]])

    metrics_df = pd.concat(
        [
            *(
                pd.DataFrame(binary_metric_rows(scored)).assign(
                    **dict(zip(KEY_COLS, key))
                )
                for key, scored in scored_models.items()
                if key[0] == "binary"
            ),
            one_vs_dmso_metrics(scored_models),
        ],
        ignore_index=True,
    ).assign(Metadata_split="test", Metadata_profile_set=PROFILE_SET)
    metrics_df["Metadata_features"] = np.where(
        metrics_df["Metadata_shuffle"] < 0, "real", "shuffled"
    )


# ## Check the real models against their saved scores
# The real models must score the same here as in `10` (cytotoxic and MEKi models, per patient) and `7` (one-vs-DMSO models). A difference would mean that the cells rebuilt above are not the cells the model was trained and tested on.

# In[ ]:


real_df = metrics_df[metrics_df["Metadata_features"] == "real"]
scope_df = pd.read_parquet(scope_metrics_path.resolve(strict=True))
scope_df = scope_df[
    (scope_df["Metadata_model_type"] == "binary")
    & (scope_df["Metadata_split"] == "test")
    & (scope_df[PATIENT_COL] != "pooled")
]
scope_df = scope_df.assign(Metadata_model=scope_df["Metadata_task"])
one_vs_dmso_df = pd.read_parquet(performance_path.resolve(strict=True)).assign(
    Metadata_model_type="one_vs_dmso"
)
n_checked = 0
for saved_df, score_cols in (
    (scope_df, SCORE_COLS),
    (one_vs_dmso_df, MODEL_SCORE_COLS),
):
    saved_df = saved_df.dropna(subset=[score_cols[0]])
    check_df = saved_df[[*KEY_COLS, PATIENT_COL, *score_cols]].merge(
        real_df[[*KEY_COLS, PATIENT_COL, *score_cols]],
        on=[*KEY_COLS, PATIENT_COL],
        suffixes=("_saved", ""),
        validate="one_to_one",
    )
    if len(check_df) != len(saved_df):
        raise ValueError(
            f"Only {len(check_df)} of {len(saved_df)} saved scores matched"
        )
    for metric in score_cols:
        if not np.allclose(
            check_df[metric], check_df[f"{metric}_saved"], atol=1e-3, equal_nan=True
        ):
            raise ValueError(f"Real models' {metric} differs from the saved scores")
    n_checked += len(check_df)
print(f"{n_checked} real scores match the saved ones")

if not use_cached:
    metrics_df.to_parquet(shuffled_metrics_path, index=False)


# In[ ]:


metrics_df[metrics_df[PATIENT_COL] == "pooled"].groupby(
    [
        "Metadata_model_type",
        "Metadata_task",
        "Metadata_model_scope",
        "Metadata_features",
    ]
)[[*SCORE_COLS, *MODEL_SCORE_COLS]].agg(["mean", "std"]).round(3)
