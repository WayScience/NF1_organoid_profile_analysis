#!/usr/bin/env python
# coding: utf-8

# # Test every one-vs-DMSO model on every treatment
# Each one-vs-DMSO model (`2.train_one_vs_dmso_mlp_models.ipynb`, or the elastic nets of `3.train_elastic_net_models.ipynb` with `TREATMENT_MODEL_FAMILY=elastic_net`) was trained on one positive class (a drug at one dose, or a target) vs. DMSO. Here it scores the held-out test cells of **every** treatment and dose, including a drug's other dose, which it never saw in training.
#
# Each model is binary, but the models of one task (`treatment` or `target`) are many binary models, not one classifier. They are therefore scored as a group, and by their own probability, instead of by a treated-vs-DMSO PR AUC:
#
# - **`p_predicted`**: the models of a task and scope together call each test cell: the class of the model with the highest probability, or DMSO if no model gives a probability above 0.5 (`Metadata_called`). `p_predicted` is the share of a group of cells called the model's class. For the trained class it is that class's recall; for another treatment it is how often that treatment is mistaken for the model's class. The models are calibrated separately, and a drug's two doses compete with each other for the same cells.
# - **`mean_probability`**: the model's own mean probability of its class on a group of cells.
# - `*_no_skill`: the level each score has without any skill. For `p_predicted`, the share of **every** cell the model scored (all treatments and DMSO, same patients) that is called the model's class, i.e. a random call at the same rate. For `mean_probability`, the model's mean probability on DMSO cells of the same patients.
# - `fraction_predicted_treated`: the share of cells the model alone gives a probability of at least 0.5.
#
# **Same patients on both sides.** A model is tested only on patients it was trained on. Each score uses only patients that have cells of both the scored treatment and DMSO, so drugs given to few patients are not compared with DMSO cells of other patients. A score needs 5 cells of the treatment and of DMSO.
#
# **Scopes.** All-patient models are scored per patient and on all patients' cells pooled. Per-patient models are scored on their own patient (each cell is called by its own patient's models); their pooled score joins the predictions of all patients' models.
#
# Test cells are random held-out cells from wells that are also in training, so a model's score on its **own** treatment can include well effects. Plotted in `11.plot_one_vs_dmso_models.ipynb`.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    CALLED_COL,
    CONTROL,
    MIN_TEST_CELLS,
    MODEL_COLS,
    MODEL_SCORE_COLS,
    ensemble_calls,
    get_model_family,
    get_profile_set,
    is_cached,
    list_one_vs_dmso_models,
    load_model,
    load_split_cells,
    model_performance,
    model_scores,
    per_patient_model_coverage,
    profile_set_paths,
    treatment_dose,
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
model_dir = (paths["trained_models"] / "one_vs_dmso").resolve(strict=True)
model_results_dir = paths["model_results"]
predictions_path = model_results_dir / "one_vs_dmso_predictions.parquet"
cross_test_path = model_results_dir / "one_vs_dmso_cross_test.parquet"
performance_path = model_results_dir / "one_vs_dmso_performance.parquet"
confusion_path = model_results_dir / "one_vs_dmso_target_confusion.parquet"
# which per-patient models were trained, and why the others were not
coverage_path = model_results_dir / "one_vs_dmso_per_patient_coverage.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
TARGET_COL = "Metadata_Experiment_Target"


# ## Score the test cells with every model
# Saved predictions are reused while they are newer than the split and every model.

# In[ ]:


if is_cached(
    [predictions_path], inputs=[*cache_inputs, *sorted(model_dir.glob("*.pt"))]
):
    print("Using saved predictions (set TREATMENT_MODEL_FORCE_RERUN=1 to rescore)")
    predictions_df = pd.read_parquet(predictions_path)
else:
    features, cells, _ = load_split_cells(
        pathlib.Path(root_dir), PROFILE_SET, feature_splits=("test",)
    )
    class_cols = [PATIENT_COL, TREATMENT_COL, DOSE_COL, TARGET_COL]
    train_df = cells["train"][class_cols]
    # cell_idx is the cell's position in the unfiltered profile file
    test_df = cells["test"][[*class_cols, "cell_idx"]]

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
                probability=pipeline.predict_proba(features["test"][scored_df.index])[
                    :, 1
                ],
            )
        )
    predictions_df = pd.concat(prediction_dfs, ignore_index=True)
    predictions_df.to_parquet(predictions_path, index=False)
predictions_df.groupby(["Metadata_task", "Metadata_model_scope"])["Metadata_model"].agg(
    ["nunique", "size"]
)


# ## Which per-patient models exist
# A patient has no model of a class when it was not given those drugs, or when it has too few train or test cells of the class or of DMSO. Drawn as labelled gaps in `23.assembled_figure.ipynb`.

# In[ ]:


if is_cached([coverage_path], inputs=cache_inputs):
    coverage_df = pd.read_parquet(coverage_path)
else:
    # only the class columns are needed, so no features are loaded
    _, split_cells, _ = load_split_cells(
        pathlib.Path(root_dir), PROFILE_SET, feature_splits=()
    )
    coverage_df = per_patient_model_coverage(
        split_cells["train"], split_cells["test"]
    ).assign(Metadata_profile_set=PROFILE_SET)
    coverage_df.to_parquet(coverage_path, index=False)
coverage_df.groupby(["Metadata_task", "Metadata_coverage"]).size()


# ## Scores of each model on each treatment

# In[ ]:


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
    control_patients = set(preds.loc[preds[TREATMENT_COL] == CONTROL, PATIENT_COL])
    rows = []
    for _, tested_df in preds.groupby("Metadata_tested"):
        tested = tested_df.iloc[0]
        # patients with cells of both the tested treatment and DMSO
        in_shared = preds[PATIENT_COL].isin(
            control_patients & set(tested_df[PATIENT_COL])
        )
        scored = preds[in_shared]
        # the scores below see only these cells, so the counts must too
        scored_tested = scored[scored["Metadata_tested"] == tested["Metadata_tested"]]
        rows.append(
            {
                "Metadata_tested": tested["Metadata_tested"],
                TREATMENT_COL: tested[TREATMENT_COL],
                DOSE_COL: tested[DOSE_COL],
                TARGET_COL: tested[TARGET_COL],
                "Metadata_relation": relation_to_model(
                    tested, task, label, targets.get(label)
                ),
                "n_cells": len(scored_tested),
                "n_patients": scored_tested[PATIENT_COL].nunique(),
                "fraction_predicted_treated": (
                    scored_tested["probability"] >= 0.5
                ).mean(),
                **model_scores(
                    scored_tested,
                    scored[scored[TREATMENT_COL] == CONTROL],
                    scored,
                    label,
                    min_cells=MIN_TEST_CELLS,
                ),
            }
        )
    return rows


predictions_df["Metadata_tested"] = treatment_dose(predictions_df)
predictions_df[CALLED_COL] = ensemble_calls(predictions_df)
targets = predictions_df.groupby("Metadata_tested")[TARGET_COL].first().to_dict()

cross_test_rows_all = []
for keys, preds in progress_bar(
    predictions_df.groupby(MODEL_COLS), desc="Computing scores"
):
    task, label, _ = keys
    for patient, group in [("pooled", preds), *preds.groupby(PATIENT_COL)]:
        row_keys = {**dict(zip(MODEL_COLS, keys)), PATIENT_COL: patient}
        cross_test_rows_all += [
            {**row_keys, **row} for row in cross_test_rows(group, task, label)
        ]

cross_test_df = pd.DataFrame(cross_test_rows_all).assign(
    Metadata_profile_set=PROFILE_SET
)
cross_test_df.to_parquet(cross_test_path, index=False)


# ## One row per model
# The model's own scores on its trained class, plus the mean over unrelated treatments (a different target) of each score and its no-skill level (`mean_<score>_other`): how often, or how strongly, the model's class is predicted for treatments it should not recognize. Lower is more specific.

# In[ ]:


other_cols = {col: f"mean_{col}_other" for col in MODEL_SCORE_COLS}
other_df = (
    cross_test_df[cross_test_df["Metadata_relation"] == "other"]
    .groupby([*MODEL_COLS, PATIENT_COL])[list(other_cols)]
    .mean()
    .rename(columns=other_cols)
    .reset_index()
)
performance_df = (
    model_performance(predictions_df, min_cells=MIN_TEST_CELLS)
    .merge(other_df, on=[*MODEL_COLS, PATIENT_COL], how="left", validate="one_to_one")
    .assign(Metadata_profile_set=PROFILE_SET)
)
performance_df.to_parquet(performance_path, index=False)

# a model's own score must be the same in both tables
own_df = cross_test_df[
    (cross_test_df["Metadata_task"] == "treatment")
    & (cross_test_df["Metadata_relation"] == "trained")
].merge(performance_df, on=[*MODEL_COLS, PATIENT_COL], validate="one_to_one")
for score in MODEL_SCORE_COLS:
    if not np.allclose(own_df[f"{score}_x"], own_df[f"{score}_y"], equal_nan=True):
        raise ValueError(f"Cross-test and performance tables disagree on {score}")

performance_df[performance_df[PATIENT_COL] == "pooled"].groupby(
    ["Metadata_task", "Metadata_model_scope"]
)[list(MODEL_SCORE_COLS)].describe().round(2).T


# ## Target vs. target confusion matrix
# The true target of each test cell against the target that the target models together call it, patients pooled. Each cell counts once. A cell can only be called a target that was tested in its patient, so cells whose own target has no model in their patient are left out: no call could be correct. The diagonal is therefore the target models' `p_predicted`.

# In[ ]:


target_df = predictions_df[predictions_df["Metadata_task"] == "target"]
target_df = target_df.assign(
    Metadata_true=target_df[TARGET_COL].where(
        target_df[TREATMENT_COL] != CONTROL, CONTROL
    )
)
# one row per cell: that of its own target's model (DMSO cells: any model)
own_model = target_df["Metadata_model"] == target_df["Metadata_true"]
called_df = target_df[own_model | (target_df["Metadata_true"] == CONTROL)]
called_df = called_df.drop_duplicates(["Metadata_model_scope", "cell_idx"])

confusion_rows = []
for scope, scope_df in called_df.groupby("Metadata_model_scope"):
    classes = [CONTROL, *sorted(set(scope_df["Metadata_true"]) - {CONTROL})]
    counts = pd.crosstab(scope_df["Metadata_true"], scope_df[CALLED_COL]).reindex(
        index=classes, columns=classes, fill_value=0
    )
    if counts.to_numpy().sum() != len(scope_df):
        raise ValueError("Cells were called a target that has no test cells")
    confusion_rows.append(
        counts.rename_axis(columns=CALLED_COL)
        .stack()
        .rename("n_cells")
        .reset_index()
        .assign(Metadata_model_scope=scope)
    )
confusion_df = pd.concat(confusion_rows, ignore_index=True)
confusion_df["n_true_cells"] = confusion_df.groupby(
    ["Metadata_model_scope", "Metadata_true"]
)["n_cells"].transform("sum")
confusion_df["fraction"] = confusion_df["n_cells"] / confusion_df["n_true_cells"]
confusion_df = confusion_df.assign(Metadata_profile_set=PROFILE_SET)
confusion_df.to_parquet(confusion_path, index=False)

# the diagonal must be the p_predicted of the performance table
diagonal_df = confusion_df[
    confusion_df["Metadata_true"] == confusion_df[CALLED_COL]
].merge(
    performance_df[
        (performance_df["Metadata_task"] == "target")
        & (performance_df[PATIENT_COL] == "pooled")
    ],
    left_on=["Metadata_model_scope", "Metadata_true"],
    right_on=["Metadata_model_scope", "Metadata_model"],
    validate="one_to_one",
)
if not np.allclose(diagonal_df["fraction"], diagonal_df["p_predicted"]):
    raise ValueError("Confusion matrix and performance table disagree")
print(f"{len(diagonal_df)} diagonal values match the performance table")
