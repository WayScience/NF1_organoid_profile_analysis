#!/usr/bin/env python
# coding: utf-8

# # Apply the cytotoxic and MEKi models to every treatment
# This notebook applies each patient's trained binary classifiers (`1.train_binary_mlp_models.ipynb`, or the elastic nets of `3.train_elastic_net_models.ipynb` with `TREATMENT_MODEL_FAMILY=elastic_net`) to every cell of that patient, across all treatments and doses - not just the treatments each task was trained on.
#
# For every cell and task (`cytotoxic`, `meki`) this produces:
# - `Metadata_predicted_probability` - the classifier's P(positive class), i.e. how cytotoxic-like (Staurosporine/Digoxin-like) or how MEKi-like the cell's morphology looks.
# - `Metadata_distance_from_dmso_centroid` - the cell's Euclidean distance, in the (already normalized) feature space, from the centroid of their DMSO training cells.
#
# Cells far from DMSO (high distance) that are not predicted cytotoxic are candidates for a treatment-specific, non-toxic morphological response. Plotting is done separately in `9.plot_binary_model_inference.ipynb` (R).
#
# Every cell in the split (train + test) is scored, so `Metadata_split` is saved with each cell: the train cells of a model's own treatments are cells it was fit on. Performance is measured on test cells only, in `6.evaluate_binary_models.ipynb`.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from treatment_model_utils import (
    CONTROL,
    PER_PATIENT,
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
inference_path = model_results_dir / "binary_all_treatments_inference.parquet"
treatment_summary_path = model_results_dir / "binary_per_treatment_summary.parquet"
patient_treatment_summary_path = (
    model_results_dir / "binary_per_patient_treatment_summary.parquet"
)

PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
TARGET_COL = "Metadata_Experiment_Target"
SPLITS = ("train", "test")


# ## Score every cell with its patient's models
# Saved scores are reused while they are newer than the split and every model.

# In[ ]:


if is_cached([inference_path], inputs=[*cache_inputs, *sorted(model_dir.glob("*.pt"))]):
    inference_df = pd.read_parquet(inference_path)
    print("Using saved scores (set TREATMENT_MODEL_FORCE_RERUN=1 to rescore)")
else:
    features, cells, _ = load_split_cells(
        pathlib.Path(root_dir), PROFILE_SET, feature_splits=SPLITS
    )
    inference_dfs = []
    for model in list_binary_models(cells["train"], cells["test"], model_dir):
        if model.scope != PER_PATIENT:
            continue
        classifier = load_model(model.path.resolve(strict=True))["model"]
        train_df = model.in_scope(cells["train"])
        dmso_cells = train_df.index[train_df[TREATMENT_COL] == CONTROL]
        dmso_centroid = features["train"][dmso_cells].mean(axis=0)
        for split in SPLITS:
            patient_df = model.in_scope(cells[split])
            X = features[split][patient_df.index]
            inference_dfs.append(
                patient_df[[PATIENT_COL, TREATMENT_COL, DOSE_COL, TARGET_COL]].assign(
                    Metadata_task=model.task,
                    Metadata_split=split,
                    Metadata_predicted_probability=classifier.predict_proba(X)[:, 1],
                    Metadata_distance_from_dmso_centroid=np.linalg.norm(
                        X - dmso_centroid, axis=1
                    ),
                )
            )
    inference_df = pd.concat(inference_dfs, ignore_index=True)
    inference_df.to_parquet(inference_path, index=False)
inference_df.head()


# ## Per-treatment summaries
# Mean/median/std predicted probability and distance-from-DMSO per task x treatment x dose, pooled across patients and per patient, for plotting in `9.plot_binary_model_inference.ipynb`.

# In[ ]:


agg_spec = {
    "Metadata_predicted_probability": ["mean", "median", "std"],
    "Metadata_distance_from_dmso_centroid": ["mean", "median", "std"],
}


def summarize_by(group_cols: list[str]) -> pd.DataFrame:
    grouped = inference_df.groupby(group_cols)
    summary = grouped.agg(agg_spec)
    summary.columns = ["_".join(col) for col in summary.columns]
    summary["n_cells"] = grouped.size()
    return summary.reset_index()


per_treatment_summary = summarize_by(["Metadata_task", TREATMENT_COL, DOSE_COL])
per_patient_treatment_summary = summarize_by(
    ["Metadata_task", PATIENT_COL, TREATMENT_COL, DOSE_COL]
)
per_treatment_summary.to_parquet(treatment_summary_path, index=False)
per_patient_treatment_summary.to_parquet(patient_treatment_summary_path, index=False)
per_treatment_summary.pivot(
    index=[TREATMENT_COL, DOSE_COL],
    columns="Metadata_task",
    values="Metadata_predicted_probability_mean",
).sort_values("cytotoxic", ascending=False)
