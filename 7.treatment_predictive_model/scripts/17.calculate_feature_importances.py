#!/usr/bin/env python
# coding: utf-8

# # Feature importances from the elastic nets
# Collects the coefficients of every elastic net (`3.train_elastic_net_models.ipynb`) in one table, for one profile set. Plotted in `18.plot_feature_importances.ipynb`.
#
# One row per model x feature (`feature_importances.parquet`):
#
# - `coefficient`: change in the log-odds of "treated" per SD of the feature in the model's train cells. Positive: higher in treated cells than in DMSO cells, given the other features. `importance` is its absolute value, and `rank` its position within the model (1 = most important; only for selected features).
# - `fold_agreement`: share of the CV folds in which the coefficient has the same sign at the chosen penalty (zero counts as a sign of its own). Low agreement means the feature is easily replaced by others.
# - `shuffled_importance`: mean absolute coefficient of the feature in the shuffled-feature versions of the model (`4.train_shuffled_models.ipynb`), and `shuffled_max_importance`: the largest absolute coefficient of any feature in a shuffled version, averaged over the shuffles. Importances below it are the size that noise reaches.
# - The model's test scores, their no-skill levels and the mean scores of its shuffled versions (`14.evaluate_shuffled_models.ipynb`). **Importances of a model that does not beat its shuffled versions mean nothing.**
#
# **How to read them.** An importance says that a feature helps to separate treated from DMSO cells, not that the treatment acts on it directly. Correlated features share their weight, or one stands in for the others, so a feature with a zero coefficient can still differ between treated and DMSO cells. Wells are in both train and test, so a feature can also reflect well effects. SAM-Med3D and MorphEm features are embedding dimensions without a meaning of their own; only their compartment and channel can be read.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    MODEL_SCORE_COLS,
    SCORE_COLS,
    describe_features,
    get_profile_set,
    list_models,
    load_model,
    load_shuffled_models,
    load_split_cells,
    profile_set_paths,
    shuffled_path,
    treatment_dose,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET, "elastic_net")
model_dir = paths["trained_models"].resolve(strict=True)
shuffled_dir = paths["shuffled_models"].resolve(strict=True)
scores_path = (paths["model_results"] / "shuffled_model_metrics.parquet").resolve(
    strict=True
)
importances_path = paths["model_results"] / "feature_importances.parquet"
patient_treatment_path = (
    paths["model_results"] / "patient_treatment_feature_importances.parquet"
)

PATIENT_COL = "Metadata_Biology_PatientTumor"
MODEL_KEYS = [
    "Metadata_model_type",
    "Metadata_task",
    "Metadata_model",
    "Metadata_model_scope",
    PATIENT_COL,
]


# ## Coefficients of every model

# In[ ]:


_, cells, feature_cols = load_split_cells(
    pathlib.Path(root_dir), PROFILE_SET, feature_splits=()
)
features_df = describe_features(feature_cols, PROFILE_SET)

importance_dfs = []
for model in progress_bar(
    list_models(cells["train"], cells["test"], model_dir), desc="Reading models"
):
    elastic_net = load_model(model.path.resolve(strict=True))["model"][-1]
    shuffled = load_shuffled_models(shuffled_path(model, shuffled_dir)).models
    if elastic_net.n_features_in_ != len(feature_cols):
        raise ValueError(f"{model.path.name} was trained on other features")
    coefficient = elastic_net.coef_
    importance = np.abs(coefficient)
    shuffled_importance = np.abs([null.coef_ for null in shuffled])
    # to_numpy: assign by position, like the arrays around it
    rank = pd.Series(importance).rank(ascending=False, method="first").to_numpy()
    importance_dfs.append(
        features_df.assign(
            Metadata_model_type=model.model_type,
            Metadata_task=model.task,
            Metadata_model=model.label,
            Metadata_model_scope=model.scope,
            **{PATIENT_COL: model.patient or "pooled"},
            coefficient=coefficient,
            importance=importance,
            rank=np.where(importance > 0, rank, np.nan),
            fold_agreement=(
                np.sign(elastic_net.cv_coefs_) == np.sign(coefficient)
            ).mean(axis=0),
            shuffled_importance=shuffled_importance.mean(axis=0),
            shuffled_max_importance=shuffled_importance.max(axis=1).mean(),
            n_selected=int((importance > 0).sum()),
            alpha=elastic_net.alpha,
            l1_ratio=elastic_net.l1_ratio,
            converged=elastic_net.converged_,
        )
    )
importances_df = pd.concat(importance_dfs, ignore_index=True)


# ## Add each model's test scores
# Per-patient models get the score of their own patient; all-patient models the score pooled over patients.

# In[ ]:


score_cols = [*SCORE_COLS, *MODEL_SCORE_COLS]
scores_df = pd.read_parquet(scores_path)
real_df, shuffled_df = (
    scores_df[scores_df["Metadata_features"] == kind]
    .groupby(MODEL_KEYS)[score_cols]
    .mean()
    for kind in ("real", "shuffled")
)
scores_df = real_df.join(shuffled_df.add_suffix("_shuffled")).reset_index()
n_rows = len(importances_df)
importances_df = importances_df.merge(
    scores_df, on=MODEL_KEYS, how="left", validate="many_to_one"
).assign(Metadata_profile_set=PROFILE_SET)
if len(importances_df) != n_rows:
    raise ValueError("Joining the scores changed the number of rows")
importances_df.to_parquet(importances_path, index=False)


# ## One table per patient, drug and dose
# The per-patient treatment + dose models only, with the drug, dose and target in columns of their own (`patient_treatment_feature_importances.parquet`, plotted in `21.plot_feature_importance_heatmap.ipynb`). `relative_coefficient` is the coefficient divided by the largest absolute coefficient of its model, because the size of the coefficients also depends on how strongly each model is penalized.

# In[ ]:


TREATMENT_COLS = [
    "Metadata_Experiment_Treatment",
    "Metadata_Experiment_Dose",
    "Metadata_Experiment_Target",
]
treatments_df = cells["train"][TREATMENT_COLS].drop_duplicates()
treatments_df = treatments_df.assign(Metadata_model=treatment_dose(treatments_df))
patient_treatment_df = importances_df[
    (importances_df["Metadata_task"] == "treatment")
    & (importances_df["Metadata_model_scope"] == "per_patient")
].merge(treatments_df, on="Metadata_model", how="left", validate="many_to_one")
if patient_treatment_df[TREATMENT_COLS].isna().any(axis=None):
    raise ValueError("A model has no drug, dose or target")
largest = patient_treatment_df.groupby([PATIENT_COL, "Metadata_model"])[
    "importance"
].transform("max")
patient_treatment_df = patient_treatment_df.assign(
    relative_coefficient=(patient_treatment_df["coefficient"] / largest).fillna(0)
)[
    [
        "Metadata_feature",
        *TREATMENT_COLS[:2],
        PATIENT_COL,
        TREATMENT_COLS[2],
        "Metadata_compartment",
        "Metadata_channel",
        "Metadata_feature_type",
        "coefficient",
        "relative_coefficient",
        "importance",
        "rank",
        "fold_agreement",
        "n_selected",
        "mean_probability",
        "mean_probability_shuffled",
        "Metadata_profile_set",
    ]
]
if patient_treatment_df.duplicated(
    ["Metadata_feature", *TREATMENT_COLS[:2], PATIENT_COL]
).any():
    raise ValueError("A feature appears twice in a model")
patient_treatment_df.to_parquet(patient_treatment_path, index=False)
print(f"{len(patient_treatment_df)} rows")


# In[ ]:


importances_df[importances_df["Metadata_model_scope"] == "all_patients"].sort_values(
    "rank"
).groupby(["Metadata_task", "Metadata_model"]).head(3)[
    ["Metadata_task", "Metadata_model", "Metadata_feature", "coefficient"]
    + ["fold_agreement", "shuffled_max_importance"]
].sort_values(["Metadata_task", "Metadata_model"])
