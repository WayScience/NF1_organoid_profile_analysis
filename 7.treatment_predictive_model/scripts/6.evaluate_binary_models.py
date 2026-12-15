#!/usr/bin/env python
# coding: utf-8

# # Score the cytotoxic and MEKi models
# This notebook scores the binary classifiers (`cytotoxic`: DMSO vs. Staurosporine + Digoxin; `meki`: DMSO vs. MEK1/2 inhibitors) of one model family: the MLPs of `1.train_binary_mlp_models.ipynb`, or the elastic nets of `3.train_elastic_net_models.ipynb` (`TREATMENT_MODEL_FAMILY=elastic_net`).
#
# Every model scores its train cells (the cells it was fit on) and its held-out test cells. Per-cell predictions of both scopes (per patient and all patients) are saved, each tagged with its split so train and test performance can be compared. Precision-recall curve points and summary metrics are saved for the per-patient models, per patient and pooled; the two scopes are compared in `12.compile_scope_comparison.ipynb`. Plotted in `7.plot_binary_model_performance.ipynb` (R).

# In[ ]:


import pathlib

import pandas as pd
from notebook_init_utils import init_notebook
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
)
from treatment_model_utils import (
    MIN_TEST_CELLS,
    PER_PATIENT,
    binary_scores,
    get_model_family,
    get_profile_set,
    is_cached,
    list_binary_models,
    load_model,
    load_split_cells,
    profile_set_paths,
)

root_dir, in_notebook = init_notebook()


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
model_dir = (paths["trained_models"] / "binary").resolve(strict=True)
model_results_dir = paths["model_results"]
model_results_dir.mkdir(parents=True, exist_ok=True)
predictions_path = model_results_dir / "binary_predictions.parquet"
pr_curve_path = model_results_dir / "binary_pr_curve_points.parquet"
summary_path = model_results_dir / "binary_evaluation_summary.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
EVAL_SPLITS = ("train", "test")


# ## Score train and test cells with every saved model
# Saved predictions are reused while they are newer than the split and every model.

# In[ ]:


if is_cached(
    [predictions_path], inputs=[*cache_inputs, *sorted(model_dir.glob("*.pt"))]
):
    predictions_df = pd.read_parquet(predictions_path)
    print("Using saved predictions (set TREATMENT_MODEL_FORCE_RERUN=1 to rescore)")
else:
    features, cells, _ = load_split_cells(
        pathlib.Path(root_dir), PROFILE_SET, feature_splits=EVAL_SPLITS
    )
    prediction_dfs = []
    for model in list_binary_models(cells["train"], cells["test"], model_dir):
        classifier = load_model(model.path.resolve(strict=True))["model"]
        for split in EVAL_SPLITS:
            model_cells, labels = model.cells(cells[split])
            probability = classifier.predict_proba(features[split][model_cells.index])
            prediction_dfs.append(
                model_cells[[PATIENT_COL, TREATMENT_COL, DOSE_COL]].assign(
                    Metadata_task=model.task,
                    Metadata_model_scope=model.scope,
                    Metadata_split=split,
                    Metadata_true_label=labels,
                    Metadata_predicted_probability=probability[:, 1],
                )
            )
    predictions_df = pd.concat(prediction_dfs, ignore_index=True)
    predictions_df["Metadata_predicted_label"] = (
        predictions_df["Metadata_predicted_probability"] >= 0.5
    ).astype(int)
    predictions_df.to_parquet(predictions_path, index=False)

per_cell_df = predictions_df[predictions_df["Metadata_model_scope"] == PER_PATIENT]
predictions_df.groupby(
    ["Metadata_task", "Metadata_model_scope", "Metadata_split"]
).size()


# ## Precision-recall curve data
# One curve per task x split x patient, plus a pooled curve per task x split (per-patient models).

# In[ ]:


GROUP_COLS = ["Metadata_task", "Metadata_split"]


def pr_curve_frame(group: pd.DataFrame) -> pd.DataFrame:
    y_true = group["Metadata_true_label"]
    y_prob = group["Metadata_predicted_probability"]
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    return pd.DataFrame(
        {
            "recall": recall,
            "precision": precision,
            "average_precision": average_precision_score(y_true, y_prob),
        }
    )


per_patient_pr_df = (
    per_cell_df.groupby(GROUP_COLS + [PATIENT_COL])
    .apply(pr_curve_frame, include_groups=False)
    .reset_index(level=GROUP_COLS + [PATIENT_COL])
    .rename(columns={PATIENT_COL: "series"})
)
pooled_pr_df = (
    per_cell_df.groupby(GROUP_COLS)
    .apply(pr_curve_frame, include_groups=False)
    .reset_index(level=GROUP_COLS)
    .assign(series="pooled")
)
pr_curve_df = pd.concat([per_patient_pr_df, pooled_pr_df], ignore_index=True)
pr_curve_df.to_parquet(pr_curve_path, index=False)
pr_curve_df.head()


# ## Summary metrics
# Per-patient and pooled PR AUC (`average_precision`), F1 of the treated class at a probability of 0.5, balanced accuracy and Brier score per task and split. PR AUC and F1 depend on the fraction of treated cells, so each is saved with its no-skill level (`*_no_skill`, see `treatment_model_utils/scoring.py`).

# In[ ]:


def summarize(group: pd.DataFrame) -> pd.Series:
    y_true = group["Metadata_true_label"]
    y_prob = group["Metadata_predicted_probability"]
    return pd.Series(
        {
            "n_cells": len(group),
            **binary_scores(y_true, y_prob, min_cells=MIN_TEST_CELLS),
            "brier_score": brier_score_loss(y_true, y_prob),
        }
    )


per_patient_summary_df = (
    per_cell_df.groupby(GROUP_COLS + [PATIENT_COL])
    .apply(summarize, include_groups=False)
    .reset_index()
)
pooled_summary_df = (
    per_cell_df.groupby(GROUP_COLS)
    .apply(summarize, include_groups=False)
    .reset_index()
    .assign(**{PATIENT_COL: "pooled"})
)
summary_df = pd.concat([per_patient_summary_df, pooled_summary_df], ignore_index=True)
summary_df.to_parquet(summary_path, index=False)
summary_df[summary_df[PATIENT_COL] == "pooled"]
