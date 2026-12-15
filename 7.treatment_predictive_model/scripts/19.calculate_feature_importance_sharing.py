#!/usr/bin/env python
# coding: utf-8

# # Which important features are shared, and which are unique?
# Compares the top features of the per-patient elastic nets (`17.calculate_feature_importances.ipynb`) between patients and between treatments, for one profile set. Plotted in `20.plot_feature_importance_sharing.ipynb`.
#
# Each per-patient model contributes its 25 largest coefficients, so every model has the same say however many features it selected. A top feature **recurs** in another model if that model's top features hold the same feature with the same sign, or a feature that stands in for it (|r| of at least 0.8 across the train cells, with the matching sign): an elastic net picks more or less freely between strongly correlated features. The correlation is one number per feature pair, measured on all train cells of every patient and treatment pooled, not within the patient whose model is examined: a stand-in is a pair that moves together in this dataset, which is weaker than saying the model could have swapped one for the other.
#
# A top feature of a treatment model is then placed in one of four groups:
#
# | Recurs in other patients, same treatment | Recurs in other treatments, same patient | Group |
# |---|---|---|
# | yes | yes | Shared by patients and treatments |
# | yes | no | Treatment-specific: shared by patients |
# | no | yes | Patient-specific: shared by treatments |
# | no | no | Unique to the patient x treatment |
#
# "Recurs" means in more of the other models than expected if each had picked its top features at random (binomial test, P < 0.05). With enough other models, one match alone is likely by chance. The top features of the cytotoxic and MEKi models are only compared between patients.
#
# That test is run per feature and per model, 25 features of each of dozens of models, and the P-values are **not** corrected for multiple testing: about one in twenty features of a model is expected to be labelled as recurring by chance. Read the per-feature labels of `feature_sharing.parquet` as a description of one model, not as evidence about one feature. The shares reported below do not rest on those labels: each is compared with a permutation of the same models, which carries the chance rate with it.
#
# **Limits.** All models of a patient share the same DMSO cells, so features that set these DMSO cells apart recur across the patient's treatments: "patient-specific" can reflect the patient's controls (or wells) as much as its response. "Unique" means not detected elsewhere, not proven absent: with few cells, a real feature can miss the top 25. Treatments given to fewer than 3 patients, and models that do not beat their shuffled-feature versions, are left out.
#
# - `feature_sharing.parquet`: one row per model and top feature.
# - `feature_sharing_summary.parquet`: the share of each group per model, and the share expected if the models had picked features at random.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from scipy import stats
from treatment_model_utils import get_profile_set, load_split_cells, profile_set_paths

root_dir, in_notebook = init_notebook()
root_dir = pathlib.Path(root_dir)


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(root_dir, PROFILE_SET, "elastic_net")
importances_path = (paths["model_results"] / "feature_importances.parquet").resolve(
    strict=True
)
sharing_path = paths["model_results"] / "feature_sharing.parquet"
summary_path = paths["model_results"] / "feature_sharing_summary.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
MODEL_KEYS = ["Metadata_task", "Metadata_model", PATIENT_COL]
TASKS = ("cytotoxic", "meki", "treatment")
TOP_N = 25
MIN_CORRELATION = 0.8
MIN_PATIENTS = 3
MAX_CHANCE = 0.05
N_PERMUTATIONS = 200


# ## Top features of every per-patient model

# In[ ]:


importances_df = pd.read_parquet(importances_path)
importances_df = importances_df[
    (importances_df["Metadata_model_scope"] == "per_patient")
    & importances_df["Metadata_task"].isin(TASKS)
]
score = importances_df["average_precision"].fillna(importances_df["mean_probability"])
shuffled_score = importances_df["average_precision_shuffled"].fillna(
    importances_df["mean_probability_shuffled"]
)
beats_shuffled = score > shuffled_score
n_models = importances_df.groupby(MODEL_KEYS).ngroups
importances_df = importances_df[beats_shuffled]
n_patients = importances_df.groupby(["Metadata_task", "Metadata_model"])[
    PATIENT_COL
].transform("nunique")
importances_df = importances_df[n_patients >= MIN_PATIENTS]

coefs_df = importances_df.pivot(
    index=MODEL_KEYS, columns="Metadata_feature", values="coefficient"
)
print(f"{len(coefs_df)} of {n_models} per-patient models compared")
features = coefs_df.columns
models_df = coefs_df.index.to_frame(index=False)
# +1 / -1 for the top features of each model, 0 for all others
importance = coefs_df.abs().to_numpy()
order = np.argsort(-importance, axis=1, kind="stable")
top_sign = np.zeros(importance.shape, dtype=np.int8)
top_rows = np.arange(len(coefs_df))[:, None]
top_cols = order[:, :TOP_N]
top_sign[top_rows, top_cols] = np.sign(coefs_df.to_numpy())[top_rows, top_cols]


# ## Features that stand in for each other

# In[ ]:


split_features, _, feature_cols = load_split_cells(
    root_dir, PROFILE_SET, feature_splits=("train",)
)
correlation = np.corrcoef(np.asarray(split_features["train"], dtype=float).T)
column_of = pd.Series(range(len(feature_cols)), index=feature_cols)[features]
correlation = np.nan_to_num(correlation[np.ix_(column_of, column_of)])
np.fill_diagonal(correlation, 1)
stand_in = np.sign(correlation) * (np.abs(correlation) >= MIN_CORRELATION)
print(
    f"{np.mean((stand_in != 0).sum(axis=0) > 1):.0%} of {len(features)} features have "
    "at least one stand-in"
)


# ## Where does each top feature recur?

# In[ ]:


task = models_df["Metadata_task"].to_numpy()
label = models_df["Metadata_model"].to_numpy()
patient = models_df[PATIENT_COL].to_numpy()
same_model = (task[:, None] == task) & (label[:, None] == label)
same_patient = patient[:, None] == patient
is_treatment = (task[:, None] == "treatment") & (task == "treatment")
OTHERS = {
    "patients": same_model & ~same_patient,
    "treatments": is_treatment & same_patient & ~same_model,
}
GROUPS = {
    (True, True): "shared",
    (True, False): "treatment_specific",
    (False, True): "patient_specific",
    (False, False): "unique",
}


def recurrence(signs: np.ndarray) -> dict[str, np.ndarray]:
    """Per model and feature: matches in the other models, and whether it recurs."""
    positive = ((stand_in > 0).astype(int) @ (signs > 0).T.astype(int)) + (
        (stand_in < 0).astype(int) @ (signs < 0).T.astype(int)
    )
    negative = ((stand_in > 0).astype(int) @ (signs < 0).T.astype(int)) + (
        (stand_in < 0).astype(int) @ (signs > 0).T.astype(int)
    )
    has_positive, has_negative = (
        (positive > 0).T.astype(int),
        (negative > 0).T.astype(int),
    )
    # chance that a model with random top features matches a feature
    n_top = (signs != 0).sum(axis=1).mean()
    n_matching = (stand_in != 0).sum(axis=1)
    chance = 1 - (1 - n_top / (2 * signs.shape[1])) ** n_matching
    result = {}
    for name, others in OTHERS.items():
        others = others.astype(int)
        matches = np.where(signs > 0, others @ has_positive, others @ has_negative)
        n_others = others.sum(axis=1)[:, None]
        p_value = stats.binom.sf(matches - 1, n_others, chance[None, :])
        result[f"n_{name}"] = matches
        result[f"n_other_{name}"] = np.broadcast_to(n_others, matches.shape)
        result[f"p_{name}"] = p_value
        result[f"recurs_{name}"] = (matches > 0) & (p_value < MAX_CHANCE)
    return result


def group_shares(signs: np.ndarray, found: dict[str, np.ndarray]) -> np.ndarray:
    """Share of each model's top features in each of GROUPS (models x groups)."""
    top = signs != 0
    return np.stack(
        [
            (
                top
                & (found["recurs_patients"] == in_patients)
                & (found["recurs_treatments"] == in_treatments)
            ).sum(axis=1)
            / top.sum(axis=1)
            for in_patients, in_treatments in GROUPS
        ],
        axis=1,
    )


found = recurrence(top_sign)
model_i, feature_i = np.nonzero(top_sign)
sharing_df = models_df.iloc[model_i].reset_index(drop=True)
sharing_df["Metadata_feature"] = features[feature_i].to_numpy()
for name, values in found.items():
    sharing_df[name] = values[model_i, feature_i]
sharing_df["Metadata_sharing"] = [
    GROUPS[pair]
    for pair in zip(sharing_df["recurs_patients"], sharing_df["recurs_treatments"])
]
# the cytotoxic and MEKi models are only compared between patients
control = sharing_df["Metadata_task"] != "treatment"
sharing_df.loc[control, "Metadata_sharing"] = np.where(
    sharing_df.loc[control, "recurs_patients"], "shared", "unique"
)
FEATURE_COLS = [
    "Metadata_compartment",
    "Metadata_channel",
    "Metadata_feature_type",
    "Metadata_is_embedding",
    "coefficient",
    "importance",
    "rank",
    "fold_agreement",
]
sharing_df = sharing_df.merge(
    importances_df[[*MODEL_KEYS, "Metadata_feature", *FEATURE_COLS]],
    on=[*MODEL_KEYS, "Metadata_feature"],
    validate="one_to_one",
).assign(Metadata_profile_set=PROFILE_SET)
sharing_df.to_parquet(sharing_path, index=False)


# ## Shares per model, and the shares expected by chance
# Chance: every model's top features are replaced by the same number of random features, with the same signs, and grouped again.

# In[ ]:


rng = np.random.default_rng(0)
observed = group_shares(top_sign, found)
expected = np.zeros_like(observed)
for _ in range(N_PERMUTATIONS):
    random_sign = rng.permuted(top_sign, axis=1)
    expected += group_shares(random_sign, recurrence(random_sign)) / N_PERMUTATIONS

summary_df = pd.concat(
    [
        models_df.assign(
            Metadata_sharing=group,
            share=observed[:, i],
            share_expected=expected[:, i],
            n_top_features=(top_sign != 0).sum(axis=1),
            n_other_patients=OTHERS["patients"].sum(axis=1),
            n_other_treatments=OTHERS["treatments"].sum(axis=1),
        )
        for i, group in enumerate(GROUPS.values())
    ],
    ignore_index=True,
).assign(Metadata_profile_set=PROFILE_SET)
# cytotoxic and MEKi: without other treatments, "treatment_specific" is "shared"
control = summary_df["Metadata_task"] != "treatment"
summary_df.loc[
    control & (summary_df["Metadata_sharing"] == "treatment_specific"),
    "Metadata_sharing",
] = "shared_by_patients"
summary_df = summary_df[
    ~control | summary_df["Metadata_sharing"].isin(["shared_by_patients", "unique"])
].replace({"Metadata_sharing": {"shared_by_patients": "shared"}})
summary_df.to_parquet(summary_path, index=False)
summary_df.groupby(["Metadata_task", "Metadata_sharing"])[
    ["share", "share_expected"]
].mean().round(3)
