#!/usr/bin/env python
# coding: utf-8

# This notebook evaluates the per-patient binary classifiers (`cytotoxic`: DMSO vs. Staurosporine + Digoxin; `meki`: DMSO vs. MEK1/2 inhibitors) trained in `1.train_binary_mlp_control.ipynb`.
#
# For each task and patient, the saved MLP pipeline scores that patient's train (train, the cells it was fit on) and held-out test cells. Per-cell predictions, precision-recall curve points, and per-patient/pooled summary metrics are saved as parquet, each tagged with its split so train and test performance can be compared. Plotting is done separately in `3.plot_binary_mlp_control_performance.ipynb` (R).

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
)
from treatment_model_utils import (
    binary_scores,
    get_profile_set,
    is_cached,
    load_model,
    load_profiles,
    profile_set_paths,
)

root_dir, in_notebook = init_notebook()


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET)
split_idx_file_path = paths["split_idx"].resolve(strict=True)
model_output_dir = paths["trained_models"]
model_results_dir = paths["model_results"]
model_output_dir.mkdir(parents=True, exist_ok=True)
model_results_dir.mkdir(parents=True, exist_ok=True)
predictions_path = model_results_dir / "binary_mlp_predictions.parquet"


# In[ ]:


PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
LABEL_COL = "Metadata_binary_label"

# One per-patient binary classifier per task. Each task maps the treatments
# it trains on to 0 (DMSO, negative control) or 1 (positive class); every
# other treatment is left out of training and only scored at inference.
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


# In[ ]:


indices_df = pd.read_parquet(split_idx_file_path)
df = load_profiles(pathlib.Path(root_dir), PROFILE_SET)
feature_cols = [col for col in df.columns if not col.startswith("Metadata_")]

# split indices are positions into the unfiltered profile file (see
# 0.generate_data_splits.ipynb), so iloc on the unfiltered df
split_dfs = {
    split: df.iloc[indices_df[f"{split}_idx"].dropna().astype(int).tolist()]
    for split in ("train", "test")
}
print({split: len(split_df) for split, split_df in split_dfs.items()})


# In[ ]:


def task_subset(split_df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows of split_df belonging to the task's training treatments, labeled."""
    label_map = BINARY_TASKS[task]
    subset = split_df[split_df[TREATMENT_COL].isin(label_map)].copy()
    subset[LABEL_COL] = subset[TREATMENT_COL].map(label_map).astype(np.float32)
    return subset


# ## Score train and test cells with each patient's saved model
# Patients/tasks skipped during training (a class missing from a split) have no saved model and are skipped here too. Train cells are the train cells the model was fit on.

# In[ ]:


EVAL_SPLITS = ("train", "test")
model_paths = sorted(model_output_dir.glob("binary_mlp_*.pt"))

# reuse saved predictions if they are newer than the split and every model
if is_cached([predictions_path], inputs=[split_idx_file_path, *model_paths]):
    per_cell_df = pd.read_parquet(predictions_path)
    print("Loaded cached predictions (set TREATMENT_MODEL_FORCE_RERUN=1 to recompute)")
else:
    per_cell_records = []

    for task in BINARY_TASKS:
        for split in EVAL_SPLITS:
            task_split_df = task_subset(split_dfs[split], task)
            for patient, patient_df in task_split_df.groupby(PATIENT_COL):
                model_path = model_output_dir / f"binary_mlp_{task}_{patient}.pt"
                if not model_path.exists():
                    continue
                saved = load_model(model_path)
                X = patient_df[feature_cols].values
                per_cell_records.append(
                    pd.DataFrame(
                        {
                            "Metadata_task": task,
                            "Metadata_split": split,
                            PATIENT_COL: patient,
                            TREATMENT_COL: patient_df[TREATMENT_COL].values,
                            DOSE_COL: patient_df[DOSE_COL].values,
                            "Metadata_true_label": patient_df[LABEL_COL].values,
                            "Metadata_predicted_probability": saved[
                                "model"
                            ].predict_proba(X)[:, 1],
                        }
                    )
                )

    per_cell_df = pd.concat(per_cell_records, ignore_index=True)
    per_cell_df["Metadata_predicted_label"] = (
        per_cell_df["Metadata_predicted_probability"] >= 0.5
    ).astype(int)
    per_cell_df.to_parquet(predictions_path, index=False)
per_cell_df.groupby(["Metadata_task", "Metadata_split"]).size()


# ## Precision-recall curve data
# One curve per task x split x patient, plus a pooled curve per task x split.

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
pr_curve_df.to_parquet(
    model_results_dir / "binary_mlp_pr_curve_points.parquet", index=False
)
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
            **binary_scores(y_true, y_prob),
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
summary_df.to_parquet(
    model_results_dir / "binary_mlp_evaluation_summary.parquet", index=False
)
summary_df[summary_df[PATIENT_COL] == "pooled"]
