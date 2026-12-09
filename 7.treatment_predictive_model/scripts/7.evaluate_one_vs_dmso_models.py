#!/usr/bin/env python
# coding: utf-8

# # Test every one-vs-DMSO model on every treatment
# Each model of `6.train_one_vs_dmso_models.ipynb` was trained on one positive class (a drug at one dose, or a target) vs. DMSO. Here it scores the held-out test cells of **every** treatment and dose, including a drug's other dose, which it never saw in training.
#
# For each model and tested treatment:
#
# - **`average_precision_vs_dmso`** (PR AUC) and **`f1_vs_dmso`**: the tested treatment's cells (positive) vs. DMSO cells. How well the model, unchanged, separates *this* treatment from DMSO. High = it shares the phenotype the model learned. For the trained treatment this is the model's own test score.
# - **`average_precision_vs_trained`** and **`f1_vs_trained`**: the trained class's cells (positive) vs. the tested treatment's cells. How specific the model is.
# - `*_no_skill_*`: the level each score has without any skill. It depends on the fraction of positive cells, so it differs between tested treatments: a PR AUC at its no-skill level means that the model cannot tell the two groups apart. F1 uses a probability threshold of 0.5.
# - `mean_probability` and `fraction_predicted_treated` (probability of at least 0.5).
#
# **Same patients on both sides.** A model is tested only on patients it was trained on, and each score uses only patients that have both groups of cells, so drugs given to few patients are not compared with DMSO cells of other patients. A score needs 5 cells on both sides.
#
# **Scopes.** All-patient models are scored per patient and on all patients' cells pooled. Per-patient models are scored on their own patient; their pooled score joins the predictions of all patients' models.
#
# Test cells are random held-out cells from wells that are also in training, so a model's score on its **own** treatment can include well effects. Plotted in `8.plot_one_vs_dmso_models.ipynb`.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    CONTROL,
    MIN_TEST_CELLS,
    SCORES,
    binary_scores,
    get_profile_set,
    is_cached,
    list_one_vs_dmso_models,
    load_model,
    load_profiles,
    one_vs_dmso_cells,
    positive_class,
    profile_set_paths,
    treatment_dose,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET)
split_idx_path = paths["split_idx"].resolve(strict=True)
model_dir = (paths["trained_models"] / "one_vs_dmso").resolve(strict=True)
model_results_dir = paths["model_results"]
predictions_path = model_results_dir / "one_vs_dmso_predictions.parquet"
cross_test_path = model_results_dir / "one_vs_dmso_cross_test.parquet"
performance_path = model_results_dir / "one_vs_dmso_performance.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
TARGET_COL = "Metadata_Experiment_Target"
MODEL_COLS = ["Metadata_task", "Metadata_model", "Metadata_model_scope"]
# each score and its no-skill level
CROSS_TEST_SCORES = [*SCORES, *(f"{score}_no_skill" for score in SCORES)]


# ## Score the test cells with every model
# Saved predictions are reused while they are newer than the split and every model.

# In[ ]:


if is_cached(
    [predictions_path], inputs=[split_idx_path, *sorted(model_dir.glob("*.pt"))]
):
    print("Using saved predictions (set TREATMENT_MODEL_FORCE_RERUN=1 to rescore)")
    predictions_df = pd.read_parquet(predictions_path)
else:
    indices_df = pd.read_parquet(split_idx_path)
    df = load_profiles(pathlib.Path(root_dir), PROFILE_SET)
    feature_cols = [col for col in df.columns if not col.startswith("Metadata_")]
    class_cols = [PATIENT_COL, TREATMENT_COL, DOSE_COL, TARGET_COL]
    train_idx, test_idx = (
        indices_df[f"{split}_idx"].dropna().astype(int).to_numpy()
        for split in ("train", "test")
    )
    train_df = df[class_cols].iloc[train_idx].reset_index(drop=True)
    # cell_idx is the cell's position in the unfiltered profile file
    test_df = df[class_cols].iloc[test_idx].assign(cell_idx=test_idx)
    test_df = test_df.reset_index(drop=True)
    X_test = df[feature_cols].to_numpy(dtype=np.float32)[test_idx]
    del df

    prediction_dfs = []
    models = list_one_vs_dmso_models(train_df, test_df, model_dir)
    for model in progress_bar(models, desc="Scoring models"):
        trained_patients = model.cells(train_df)[0][PATIENT_COL].unique()
        scored_df = test_df[test_df[PATIENT_COL].isin(trained_patients)]
        pipeline = load_model(model.path)["model"]
        prediction_dfs.append(
            scored_df.assign(
                Metadata_task=model.task,
                Metadata_model=model.label,
                Metadata_model_scope=model.scope,
                probability=pipeline.predict_proba(X_test[scored_df.index])[:, 1],
            )
        )
    predictions_df = pd.concat(prediction_dfs, ignore_index=True)
    predictions_df.to_parquet(predictions_path, index=False)
predictions_df.groupby(["Metadata_task", "Metadata_model_scope"])["Metadata_model"].agg(
    ["nunique", "size"]
)


# ## Scores of each model on each treatment

# In[ ]:


def group_scores(
    positive: pd.DataFrame, negative: pd.DataFrame, suffix: str
) -> dict[str, float]:
    """Scores of two groups of cells, using the patients that have both."""
    shared = set(positive[PATIENT_COL]) & set(negative[PATIENT_COL])
    pos, neg = (
        group.loc[group[PATIENT_COL].isin(shared), "probability"].to_numpy()
        for group in (positive, negative)
    )
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    scores = binary_scores(labels, np.r_[pos, neg], min_cells=MIN_TEST_CELLS)
    return {f"{score}_{suffix}": scores[score] for score in CROSS_TEST_SCORES}


def relation_to_model(tested: pd.Series, task: str, label: str, target: str) -> str:
    """How a tested treatment relates to the class the model was trained on."""
    if tested[TREATMENT_COL] == CONTROL:
        return "dmso"
    if task == "target":
        return "trained" if tested[TARGET_COL] == label else "other"
    if tested["Metadata_tested"] == label:
        return "trained"
    if tested[TREATMENT_COL] == label.rsplit("_", 1)[0]:
        return "other_dose"
    return "same_target" if tested[TARGET_COL] == target else "other"


def cross_test_rows(preds: pd.DataFrame, task: str, label: str) -> list[dict]:
    """One row per tested treatment, for one model and one group of patients."""
    is_control = preds[TREATMENT_COL] == CONTROL
    control = preds[is_control]
    trained = preds[(positive_class(preds, task) == label) & ~is_control]
    rows = []
    for _, tested_df in preds.groupby("Metadata_tested"):
        tested = tested_df.iloc[0]
        relation = relation_to_model(tested, task, label, targets.get(label))
        rows.append(
            {
                "Metadata_tested": tested["Metadata_tested"],
                TREATMENT_COL: tested[TREATMENT_COL],
                DOSE_COL: tested[DOSE_COL],
                TARGET_COL: tested[TARGET_COL],
                "Metadata_relation": relation,
                "n_cells": len(tested_df),
                "n_patients": tested_df[PATIENT_COL].nunique(),
                "mean_probability": tested_df["probability"].mean(),
                "fraction_predicted_treated": (tested_df["probability"] >= 0.5).mean(),
                # a group of cells is not scored against itself (NaN)
                **(
                    {}
                    if relation == "dmso"
                    else group_scores(tested_df, control, "vs_dmso")
                ),
                **(
                    {}
                    if relation == "trained"
                    else group_scores(trained, tested_df, "vs_trained")
                ),
            }
        )
    return rows


def performance_row(preds: pd.DataFrame, task: str, label: str) -> dict:
    """The model's score on its own task: trained class vs. DMSO."""
    cells, y_true = one_vs_dmso_cells(preds, task, label)
    return {
        "n_test_treated": int(y_true.sum()),
        "n_test_dmso": int((y_true == 0).sum()),
        **binary_scores(y_true, cells["probability"], min_cells=MIN_TEST_CELLS),
    }


predictions_df["Metadata_tested"] = treatment_dose(predictions_df)
targets = predictions_df.groupby("Metadata_tested")[TARGET_COL].first().to_dict()

cross_test_rows_all, performance_rows = [], []
for keys, preds in progress_bar(
    predictions_df.groupby(MODEL_COLS), desc="Computing scores"
):
    task, label, _ = keys
    for patient, group in [("pooled", preds), *preds.groupby(PATIENT_COL)]:
        row_keys = {**dict(zip(MODEL_COLS, keys)), PATIENT_COL: patient}
        cross_test_rows_all += [
            {**row_keys, **row} for row in cross_test_rows(group, task, label)
        ]
        performance_rows.append({**row_keys, **performance_row(group, task, label)})

cross_test_df = pd.DataFrame(cross_test_rows_all).assign(
    Metadata_profile_set=PROFILE_SET
)
cross_test_df.to_parquet(cross_test_path, index=False)


# ## One row per model
# The model's own scores, plus the means over unrelated treatments (a different target) of each score and its no-skill level: `mean_<score>_other_vs_dmso` (how much other treatments look like the trained class) and `mean_<score>_trained_vs_other` (how well the model separates the trained class from them).

# In[ ]:


other_cols = {
    f"{score}_{comparison}": f"mean_{score}_{name}"
    for comparison, name in (
        ("vs_dmso", "other_vs_dmso"),
        ("vs_trained", "trained_vs_other"),
    )
    for score in CROSS_TEST_SCORES
}
other_df = (
    cross_test_df[cross_test_df["Metadata_relation"] == "other"]
    .groupby([*MODEL_COLS, PATIENT_COL])[list(other_cols)]
    .mean()
    .rename(columns=other_cols)
    .reset_index()
)
performance_df = (
    pd.DataFrame(performance_rows)
    .merge(other_df, on=[*MODEL_COLS, PATIENT_COL], how="left", validate="one_to_one")
    .assign(Metadata_profile_set=PROFILE_SET)
)
performance_df.to_parquet(performance_path, index=False)

# a model's own score must be the same in both tables
own_df = cross_test_df[
    (cross_test_df["Metadata_task"] == "treatment")
    & (cross_test_df["Metadata_relation"] == "trained")
].merge(performance_df, on=[*MODEL_COLS, PATIENT_COL], validate="one_to_one")
for score in SCORES:
    if not np.allclose(own_df[f"{score}_vs_dmso"], own_df[score], equal_nan=True):
        raise ValueError(f"Cross-test and performance tables disagree on {score}")

performance_df[performance_df[PATIENT_COL] == "pooled"].groupby(
    ["Metadata_task", "Metadata_model_scope"]
)[CROSS_TEST_SCORES].describe().round(2).T
