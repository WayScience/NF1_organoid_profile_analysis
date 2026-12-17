#!/usr/bin/env python
# coding: utf-8

# # Score the shuffled-feature baselines
# Scores the models that `4.train_shuffled_models.ipynb` refit on shuffled features, next to the real models, for one model family (`TREATMENT_MODEL_FAMILY`). A real model is only informative as far as it beats its shuffled version.
#
# **Test cells are the real model's test cells, not shuffled.** Real models are scored again here with the same code, and checked against the scores saved by `9` and `11`.
#
# - Cytotoxic and MEKi models: PR AUC, F1 and balanced accuracy, treated vs. DMSO, and the precision-recall curve of every real and shuffled model (all patients' test cells pooled).
# - One-vs-DMSO models: scored as a group on their own class, as in `9`: `p_predicted` and `mean_probability`. Each model scores every test cell of its patients, and the models of a task and scope that share a shuffle number call each cell together, so a shuffled score is that of a group of models that all learned nothing.
#
# An elastic net can keep no feature at all when the features are shuffled. It then gives every cell a probability of 0.5: it has the no-skill F1, and never calls a cell its class.
#
# Scores are plotted in `29.plot_shuffled_models.ipynb`.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from sklearn.metrics import average_precision_score, precision_recall_curve
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    CALLED_COL,
    MIN_TEST_CELLS,
    MODEL_SCORE_COLS,
    SCORE_COLS,
    binary_scores,
    ensemble_calls,
    get_model_family,
    get_profile_set,
    is_cached,
    list_models,
    load_model,
    load_shuffled_models,
    load_split_cells,
    model_performance,
    profile_set_paths,
    shuffled_path,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set and model family to run - set
# TREATMENT_MODEL_PROFILE_SET / TREATMENT_MODEL_FAMILY to override; default to
# the MLPs of the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
MODEL_FAMILY = get_model_family()
print(f"Profile set: {PROFILE_SET}, model family: {MODEL_FAMILY}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET, MODEL_FAMILY)
split_idx_path = paths["split_idx"].resolve(strict=True)
# a model is stale when its split or its profiles changed: the split file
# keeps its modification time when the stratification is unchanged
cache_inputs = [split_idx_path, paths["profiles"].resolve(strict=True)]
model_dir = paths["trained_models"].resolve(strict=True)
shuffled_dir = paths["shuffled_models"].resolve(strict=True)
model_results_dir = paths["model_results"]
scope_metrics_path = model_results_dir / "scope_comparison_metrics.parquet"
performance_path = model_results_dir / "one_vs_dmso_performance.parquet"
shuffled_metrics_path = model_results_dir / "shuffled_model_metrics.parquet"
shuffled_pr_curve_path = model_results_dir / "shuffled_pr_curve_points.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
# the columns that define a one-vs-DMSO model's classes
CLASS_COLS = [
    PATIENT_COL,
    "Metadata_Experiment_Treatment",
    "Metadata_Experiment_Dose",
    "Metadata_Experiment_Target",
]
KEY_COLS = [
    "Metadata_model_type",
    "Metadata_task",
    "Metadata_model",
    "Metadata_model_scope",
]


# ## Score every real and shuffled model
# `Metadata_shuffle` is -1 for the real model and 0, 1, ... for the shuffled ones. A cytotoxic or MEKi model scores its own test cells; a one-vs-DMSO model scores every test cell of the patients it was trained on, as in `9`. Skipped if the saved scores are newer than the split and every model.

# In[ ]:


def score_model(model) -> dict:
    """A model's test cells and their P(treated), shape (1 + shuffles, cells)."""
    result = {}
    if model.model_type == "binary":
        test_df, result["y_true"] = model.cells(cells["test"])
    else:
        trained_patients = model.cells(cells["train"])[0][PATIENT_COL].unique()
        test_df = cells["test"]
        test_df = test_df[test_df[PATIENT_COL].isin(trained_patients)]
    X = features["test"][test_df.index]
    real = load_model(model.path.resolve(strict=True))["model"]
    shuffled = load_shuffled_models(shuffled_path(model, shuffled_dir))
    return {
        **result,
        "cells": test_df[[*CLASS_COLS, "cell_idx"]],
        "probs": np.concatenate(
            [real.predict_proba(X)[None, :, 1], shuffled.treated_probability(X)]
        ),
    }


def binary_metric_rows(scored: list[dict]) -> list[dict]:
    """Scores per patient and pooled, for the real model and every shuffle.

    ``scored`` holds one entry per model of the task and scope (one per
    patient for per-patient models), pooled shuffle by shuffle.
    """
    patient = np.concatenate([result["cells"][PATIENT_COL] for result in scored])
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
        for i in range(len(probs))
        for name, mask in groups.items()
    ]


def binary_pr_curve_rows(scored: list[dict]) -> pd.DataFrame:
    """Precision-recall curve of the real model and of every shuffle.

    All patients' test cells pooled, as for the pooled scores above.
    ``no_skill`` is the share of treated cells (precision of a random model).
    """
    y_true = np.concatenate([result["y_true"] for result in scored])
    probs = np.concatenate([result["probs"] for result in scored], axis=1)
    parts = []
    for i, prob in enumerate(probs):
        precision, recall, _ = precision_recall_curve(y_true, prob)
        parts.append(
            pd.DataFrame(
                {
                    "Metadata_shuffle": i - 1,
                    "recall": recall,
                    "precision": precision,
                    "average_precision": average_precision_score(y_true, prob),
                    "no_skill": y_true.mean(),
                    "n_cells": len(y_true),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def one_vs_dmso_metrics(scored_models: dict) -> pd.DataFrame:
    """Group scores of every one-vs-DMSO model, real and per shuffle.

    The models of a task and scope with the same shuffle number call each
    cell together (``ensemble_calls``), as the real models do in 9.
    """
    parts = [
        result["cells"].assign(
            Metadata_task=task,
            Metadata_model=label,
            Metadata_model_scope=scope,
            Metadata_shuffle=i - 1,
            probability=probability,
        )
        for (model_type, task, label, scope), results in scored_models.items()
        if model_type == "one_vs_dmso"
        for result in results
        for i, probability in enumerate(result["probs"])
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


model_paths = [
    path
    for path in model_dir.rglob("*.pt")  # real and shuffled models
]
use_cached = is_cached(
    [shuffled_metrics_path, shuffled_pr_curve_path],
    inputs=[*cache_inputs, *model_paths],
)
if use_cached:
    print("Using saved scores (set TREATMENT_MODEL_FORCE_RERUN=1 to rescore)")
    metrics_df = pd.read_parquet(shuffled_metrics_path)
    pr_curve_df = pd.read_parquet(shuffled_pr_curve_path)
else:
    features, cells, _ = load_split_cells(
        pathlib.Path(root_dir), PROFILE_SET, feature_splits=("test",)
    )
    scored_models = {}
    scored_files = {}  # a target with one treatment shares that treatment's model
    for model in progress_bar(
        list_models(cells["train"], cells["test"], model_dir), desc="Scoring models"
    ):
        if model.path not in scored_files:
            scored_files[model.path] = score_model(model)
        key = (model.model_type, model.task, model.label, model.scope)
        scored_models.setdefault(key, []).append(scored_files[model.path])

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
    ).assign(
        Metadata_split="test",
        Metadata_profile_set=PROFILE_SET,
        Metadata_model_family=MODEL_FAMILY,
    )
    metrics_df["Metadata_features"] = np.where(
        metrics_df["Metadata_shuffle"] < 0, "real", "shuffled"
    )
    pr_curve_df = pd.concat(
        [
            binary_pr_curve_rows(scored).assign(**dict(zip(KEY_COLS, key)))
            for key, scored in scored_models.items()
            if key[0] == "binary"
        ],
        ignore_index=True,
    ).assign(
        Metadata_split="test",
        Metadata_profile_set=PROFILE_SET,
        Metadata_model_family=MODEL_FAMILY,
    )
    pr_curve_df["Metadata_features"] = np.where(
        pr_curve_df["Metadata_shuffle"] < 0, "real", "shuffled"
    )


# ## Check the real models against their saved scores
# The real models must score the same here as in `12` (cytotoxic and MEKi models, per patient and pooled) and `10` (one-vs-DMSO models). A difference would mean that the cells rebuilt above are not the cells the model was trained and tested on.

# In[ ]:


real_df = metrics_df[metrics_df["Metadata_features"] == "real"]
scope_df = pd.read_parquet(scope_metrics_path.resolve(strict=True))
scope_df = scope_df[
    (scope_df["Metadata_model_type"] == "binary")
    & (scope_df["Metadata_split"] == "test")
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
    pr_curve_df.to_parquet(shuffled_pr_curve_path, index=False)


# In[ ]:


metrics_df[metrics_df[PATIENT_COL] == "pooled"].groupby(
    [
        "Metadata_model_type",
        "Metadata_task",
        "Metadata_model_scope",
        "Metadata_features",
    ]
)[[*SCORE_COLS, *MODEL_SCORE_COLS]].agg(["mean", "std"]).round(3)
