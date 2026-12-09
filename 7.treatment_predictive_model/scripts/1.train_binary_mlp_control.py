#!/usr/bin/env python
# coding: utf-8

# The goal of this notebook is to train per-patient binary classifiers that score how much a cell's image-based morphological profile resembles a reference phenotype, relative to DMSO (negative control). Two tasks are trained, each with one MLP per patient:
#
# - **`cytotoxic`**: DMSO (0) vs. the cytotoxic controls Staurosporine and Digoxin (1).
# - **`meki`**: DMSO (0) vs. the MEK1/2 inhibitors Binimetinib, Mirdametinib, Selumetinib, and Trametinib (1), both doses.
#
# Each model is a scikit-learn `Pipeline` with one `TorchMLPClassifier` step (`treatment_model_utils.mlp`): a multilayer perceptron (fully connected neural network) trained in PyTorch on the GPU. Features are not re-scaled - every profile set is already normalized. Its hyperparameters (number of hidden layers, first-layer width, dropout, batch norm, activation, optimizer, learning rate, SGD momentum, weight decay, batch size) are tuned with Optuna (seeded TPE sampler with a median pruner); every model trains for up to 1000 epochs on a cosine learning-rate schedule and stops early on held-out inner validation cells, each trial scored by cross-validation (`StratifiedGroupKFold` with one cell per group, i.e. random cells) on the train cells; the best trial is refit on all of them, and the held-out test cells only give the final score. The split (`0.generate_data_splits.ipynb`) is a random 70/30 single-cell split, so CV folds are random train cells too (`treatment_model_utils.cv_groups`): cells of one well are in several folds and in both train and test, so scores do not measure generalization to new wells.
#
# Applying these models to every other treatment (`4.infer_binary_mlp_control.ipynb`) measures, per cell, how cytotoxic-like and how MEKi-like each treatment's morphology is. Cells that differ from DMSO but do not resemble the cytotoxic phenotype may reflect treatment-specific, non-toxic responses.

# In[3]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    MLP_HPARAMS,
    binary_scores,
    cv_groups,
    get_profile_set,
    is_cached,
    load_model,
    load_profiles,
    profile_set_paths,
    save_model,
    tune_mlp,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[4]:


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
hparam_search_path = model_results_dir / "binary_mlp_hparam_search.parquet"
test_metrics_path = model_results_dir / "binary_mlp_test_metrics.parquet"


# ## Define the binary tasks
# A separate model is trained per patient and task, since patients are expected to differ in their baseline (DMSO) and treatment-response morphology.

# In[5]:


PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
LABEL_COL = "Metadata_binary_label"
# random-cell CV folds per Optuna trial
N_CV_FOLDS = 3
N_TRIALS = 50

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


# In[6]:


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


# In[7]:


def task_subset(split_df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows of split_df belonging to the task's training treatments, labeled."""
    label_map = BINARY_TASKS[task]
    subset = split_df[split_df[TREATMENT_COL].isin(label_map)].copy()
    subset[LABEL_COL] = subset[TREATMENT_COL].map(label_map).astype(np.float32)
    return subset


# ## Evaluation helper

# In[8]:


def evaluate_model(model, X: np.ndarray, y: np.ndarray) -> dict:
    """PR AUC, F1 and balanced accuracy, treated vs. DMSO."""
    return binary_scores(y, model.predict_proba(X)[:, 1])


# ## Train one MLP per patient and task
# Hyperparameters are tuned with Optuna on the patient's train cells, each trial scored by random-cell CV ROC AUC. A patient/task is skipped if either class is missing from its train or test cells, or has fewer than 2 train cells.

# In[9]:


per_patient_metrics = []
search_records = []
n_cached_models = 0

for task in BINARY_TASKS:
    task_splits = {
        split: task_subset(split_df, task) for split, split_df in split_dfs.items()
    }
    fit_df = task_splits["train"]
    patients = sorted(fit_df[PATIENT_COL].unique())

    for patient in progress_bar(patients, desc=f"Training {task} models"):
        patient_fit_df = fit_df[fit_df[PATIENT_COL] == patient]
        patient_test_df = task_splits["test"][
            task_splits["test"][PATIENT_COL] == patient
        ]
        if (
            patient_fit_df[LABEL_COL].nunique() < 2
            or patient_test_df[LABEL_COL].nunique() < 2
        ):
            print(f"Skipping {task} / {patient}: missing a class in train/test.")
            continue

        X_fit = patient_fit_df[feature_cols].values
        y_fit = patient_fit_df[LABEL_COL].values
        X_test = patient_test_df[feature_cols].values
        y_test = patient_test_df[LABEL_COL].values

        # a model is reused while it is newer than the data split and was
        # saved in the current format (older runs saved other keys)
        model_path = model_output_dir / f"binary_mlp_{task}_{patient}.pt"
        saved = None
        if is_cached([model_path], inputs=[split_idx_file_path]):
            saved = load_model(model_path)
            if isinstance(saved, dict) and {"model", "hparam_search"} <= saved.keys():
                n_cached_models += 1
            else:
                saved = None
        if saved is None:
            try:
                model, trials_df = tune_mlp(
                    X_fit,
                    y_fit,
                    groups=cv_groups(patient_fit_df, PROFILE_SET),
                    scoring="roc_auc",
                    n_splits=N_CV_FOLDS,
                    n_trials=N_TRIALS,
                )
            except ValueError as error:
                print(f"Skipping {task} / {patient}: {error}")
                continue
            saved = {"model": model, "hparam_search": trials_df}
            save_model(saved, model_path)
        model, trials_df = saved["model"], saved["hparam_search"]

        test_metrics = evaluate_model(model, X_test, y_test)
        test_metrics.update(
            {
                "Metadata_task": task,
                PATIENT_COL: patient,
                "n_train": len(y_fit),
                "n_test": len(y_test),
                **{
                    f"best_{name}": getattr(model.named_steps["mlp"], name)
                    for name in MLP_HPARAMS
                },
            }
        )
        per_patient_metrics.append(test_metrics)
        search_records.append(
            trials_df.assign(Metadata_task=task, **{PATIENT_COL: patient})
        )

print(
    f"Reused {n_cached_models} cached models (set TREATMENT_MODEL_FORCE_RERUN=1 to recompute)"
)
metrics_df = pd.DataFrame(per_patient_metrics)
metrics_df.to_parquet(test_metrics_path, index=False)
metrics_df


# ## Save the hyperparameter search results
# One row per patient x task x Optuna trial: hyperparameters and mean train and random-cell CV ROC AUC. Plotting is done separately in `3.plot_binary_mlp_control_performance.ipynb` (R).

# In[10]:


hparam_search_df = pd.concat(search_records, ignore_index=True)
hparam_search_df.to_parquet(hparam_search_path, index=False)
# best hyperparameters across patients: median of numeric ones, most common
# choice of categorical ones (activation, optimizer, batch norm)
best_hparam_cols = [f"best_{name}" for name in MLP_HPARAMS]
metrics_df.groupby("Metadata_task")[best_hparam_cols].agg(
    lambda values: (
        values.median()
        if pd.api.types.is_numeric_dtype(values)
        and not pd.api.types.is_bool_dtype(values)
        else values.mode().iat[0]
    )
)
