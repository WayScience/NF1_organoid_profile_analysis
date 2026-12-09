#!/usr/bin/env python
# coding: utf-8

# This notebook applies each patient's trained binary classifiers (`1.train_binary_mlp_control.ipynb`) to every cell for that patient, across all treatments and doses - not just the treatments each task was trained on.
#
# For every cell and task (`cytotoxic`, `meki`) this produces:
# - `Metadata_predicted_probability` - the classifier's P(positive class), i.e. how cytotoxic-like (Staurosporine/Digoxin-like) or how MEKi-like the cell's morphology looks.
# - `Metadata_distance_from_dmso_centroid` - the cell's Euclidean distance, in the (already normalized) feature space, from the centroid of their DMSO training cells.
#
# Cells far from DMSO (high distance) that are not predicted cytotoxic are candidates for a treatment-specific, non-toxic morphological response. Plotting is done separately in `5.plot_binary_mlp_control_inference.ipynb` (R).

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    get_profile_set,
    is_cached,
    load_model,
    load_profiles,
    profile_set_paths,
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
model_output_dir = paths["trained_models"]
model_results_dir = paths["model_results"]
model_output_dir.mkdir(parents=True, exist_ok=True)
model_results_dir.mkdir(parents=True, exist_ok=True)
inference_path = model_results_dir / "binary_mlp_all_treatments_inference.parquet"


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


# ## Load data
# Every cell in the split (trainidation + test, i.e. every patient except the excluded QC replicate) is scored. The DMSO training cells are used only to compute each patient's DMSO centroid.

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


score_df = pd.concat(split_dfs.values())
train_dmso_df = split_dfs["train"][split_dfs["train"][TREATMENT_COL] == "DMSO"]
print(
    f"Scoring {len(score_df)} cells across {score_df[PATIENT_COL].nunique()} patients"
)


# ## Score every cell for every patient/task with a trained model

# In[ ]:


metadata_cols = [PATIENT_COL, TREATMENT_COL, DOSE_COL, "Metadata_Experiment_Target"]
model_paths = sorted(model_output_dir.glob("binary_mlp_*.pt"))

# reuse saved scores if they are newer than the split and every model
if is_cached([inference_path], inputs=[split_idx_file_path, *model_paths]):
    inference_df = pd.read_parquet(inference_path)
    print(
        "Loaded cached inference scores (set TREATMENT_MODEL_FORCE_RERUN=1 to recompute)"
    )
else:
    per_cell_records = []

    for task in BINARY_TASKS:
        for patient in progress_bar(sorted(score_df[PATIENT_COL].unique()), desc=task):
            model_path = model_output_dir / f"binary_mlp_{task}_{patient}.pt"
            if not model_path.exists():
                print(f"Skipping {task} / {patient}: no saved model.")
                continue

            saved = load_model(model_path)
            model = saved["model"]
            patient_df = score_df[score_df[PATIENT_COL] == patient]
            X_all = patient_df[feature_cols].values
            dmso_centroid = train_dmso_df.loc[
                train_dmso_df[PATIENT_COL] == patient, feature_cols
            ].values.mean(axis=0)

            patient_records = patient_df[metadata_cols].copy()
            patient_records.insert(0, "Metadata_task", task)
            patient_records["Metadata_predicted_probability"] = model.predict_proba(
                X_all
            )[:, 1]
            patient_records["Metadata_distance_from_dmso_centroid"] = np.linalg.norm(
                X_all - dmso_centroid, axis=1
            )
            per_cell_records.append(patient_records)

    inference_df = pd.concat(per_cell_records, ignore_index=True)
    inference_df.to_parquet(inference_path, index=False)
inference_df.head()


# ## Per-treatment summaries
# Mean/median/std predicted probability and distance-from-DMSO per task x treatment x dose, pooled across patients and per patient, for plotting in `5.plot_binary_mlp_control_inference.ipynb`.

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
per_treatment_summary.to_parquet(
    model_results_dir / "binary_mlp_per_treatment_summary.parquet", index=False
)
per_patient_treatment_summary.to_parquet(
    model_results_dir / "binary_mlp_per_patient_treatment_summary.parquet",
    index=False,
)
per_treatment_summary.pivot(
    index=[TREATMENT_COL, DOSE_COL],
    columns="Metadata_task",
    values="Metadata_predicted_probability_mean",
).sort_values("cytotoxic", ascending=False)
