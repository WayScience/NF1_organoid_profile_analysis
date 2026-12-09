#!/usr/bin/env python
# coding: utf-8

# # Train the binary control models across all patients
# The cytotoxic and MEKi models are trained **per patient** in `1.train_binary_mlp_control.ipynb`. To compare them with models of the other scope, this notebook trains one model per task on **every patient's** cells (`cytotoxic`, `meki`), tuned exactly like the per-patient models (Optuna, random-cell CV ROC AUC, `N_CV_FOLDS` folds, `N_TRIALS` trials). The one-vs-DMSO models already have both scopes (`6.train_one_vs_dmso_models.ipynb`).
#
# All models are `TorchMLPClassifier` pipelines trained in PyTorch on the GPU, on the same split (`0.generate_data_splits.ipynb`) as their counterparts, so both scopes are scored on identical test cells. The split is a random 70/30 single-cell split, so CV folds and test cells are random cells: cells of one well are on both sides, and scores do not measure generalization to new wells. Comparison metrics are computed in `10.compile_scope_comparison.ipynb` and plotted in `11.plot_scope_comparison.ipynb`.

# In[ ]:


import pathlib

import numpy as np
import optuna
import pandas as pd
from notebook_init_utils import init_notebook
from treatment_model_utils import (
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
optuna.logging.set_verbosity(optuna.logging.WARNING)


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
binary_predictions_path = (
    model_results_dir / "scope_comparison_binary_all_patients_predictions.parquet"
)
hparam_search_path = model_results_dir / "scope_comparison_hparam_search.parquet"


# In[ ]:


PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"

# same settings as the per-patient binary models (1.train_binary_mlp_control)
N_CV_FOLDS = 3
N_TRIALS = 50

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


def load_or_tune(model_path: pathlib.Path, tune) -> dict:
    """Reuse a saved model newer than the split, otherwise tune and save one."""
    if is_cached([model_path], inputs=[split_idx_file_path]):
        return load_model(model_path)
    model, trials_df = tune()
    saved = {"model": model, "hparam_search": trials_df}
    save_model(saved, model_path)
    return saved


# ## Binary models across all patients
# One model per task on every patient's train cells. Train cells (train, what the model was fit on) and test cells are scored, in the same columns as `binary_mlp_predictions.parquet`.

# In[ ]:


binary_records, search_records = [], []
fit_df_all = split_dfs["train"]

for task, label_map in BINARY_TASKS.items():
    task_fit_df = fit_df_all[fit_df_all[TREATMENT_COL].isin(label_map)]
    y_fit = task_fit_df[TREATMENT_COL].map(label_map).to_numpy(dtype=np.float32)
    groups = cv_groups(task_fit_df, PROFILE_SET)
    saved = load_or_tune(
        model_output_dir / f"binary_mlp_{task}_all_patients.pt",
        lambda: tune_mlp(
            task_fit_df[feature_cols].to_numpy(),
            y_fit,
            groups=groups,
            scoring="roc_auc",
            n_splits=N_CV_FOLDS,
            n_trials=N_TRIALS,
        ),
    )
    search_records.append(
        saved["hparam_search"].assign(
            Metadata_task=task,
            Metadata_model_scope="all_patients",
            **{PATIENT_COL: "all"},
        )
    )
    for split, split_df in (("train", task_fit_df), ("test", split_dfs["test"])):
        split_df = split_df[split_df[TREATMENT_COL].isin(label_map)]
        probs = saved["model"].predict_proba(split_df[feature_cols].to_numpy())[:, 1]
        binary_records.append(
            pd.DataFrame(
                {
                    "Metadata_task": task,
                    "Metadata_split": split,
                    PATIENT_COL: split_df[PATIENT_COL].to_numpy(),
                    TREATMENT_COL: split_df[TREATMENT_COL].to_numpy(),
                    DOSE_COL: split_df[DOSE_COL].to_numpy(),
                    "Metadata_true_label": split_df[TREATMENT_COL]
                    .map(label_map)
                    .to_numpy(dtype=np.float32),
                    "Metadata_predicted_probability": probs,
                    "Metadata_predicted_label": (probs >= 0.5).astype(int),
                }
            )
        )

binary_predictions_df = pd.concat(binary_records, ignore_index=True)
binary_predictions_df.to_parquet(binary_predictions_path, index=False)
binary_predictions_df.groupby(["Metadata_task", "Metadata_split"]).size()


# ## Hyperparameter searches
# One row per model x Optuna trial. `mean_cv_score` is the mean random-cell CV ROC AUC.

# In[ ]:


hparam_search_df = pd.concat(search_records, ignore_index=True)
hparam_search_df.to_parquet(hparam_search_path, index=False)
hparam_search_df[hparam_search_df["is_best"]].groupby(
    ["Metadata_model_scope", "Metadata_task"]
)[["mean_train_score", "mean_cv_score"]].median()
