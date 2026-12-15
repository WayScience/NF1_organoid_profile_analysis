#!/usr/bin/env python
# coding: utf-8

# # Score the all-patient models on patients they never saw
# Scores the leave-one-patient-out models (`5.train_leave_one_patient_out_models.ipynb`) of one model family (`TREATMENT_MODEL_FAMILY`) on the patient each was trained without. Plotted in `16.plot_leave_one_patient_out.ipynb`.
#
# Three kinds of models are compared **on the same test cells of the same patient**:
#
# | `Metadata_model_scope` | Trained on |
# |---|---|
# | `leave_one_patient_out` | Every other patient |
# | `all_patients` | Every patient, including train cells of this one |
# | `per_patient` | Train cells of this patient only |
#
# `all_patients` against `leave_one_patient_out` shows how much an all-patient model depends on having seen the patient. Only patient and model pairs that exist in all three scopes are compared.
#
# **Scores.** ROC AUC (treated vs. DMSO) is reported for every task: it needs no threshold, 0.5 is always chance, and it does not depend on which other models exist. The scores of the rest of the module are saved too: PR AUC and F1 for the cytotoxic and MEKi models, `p_predicted` and `mean_probability` for the one-vs-DMSO models. For `p_predicted`, the models of a scope call each cell together, so every scope calls with the same set of models. Only the models that exist in all three scopes compete here, which is fewer than in `10.evaluate_one_vs_dmso_models.ipynb`: a share of calls rises as competitors are removed, so do not compare a `p_predicted` of this table with one of that table. ROC AUC does not depend on which other models exist, which is why it is the score to read here.
#
# - `leave_one_patient_out_predictions.parquet`: one row per model and test cell of its held-out patient.
# - `leave_one_patient_out_metrics.parquet`: one row per model, tumor and scope.
# - `leave_one_patient_out_tests.parquet`: per task and score, paired two-sided Wilcoxon signed-rank tests across tumors on the mean over models. NF0014_T1 and NF0014_T2 come from one patient and are counted as two. P-values are not corrected for multiple testing.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from scipy import stats
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    ALL_PATIENTS,
    BINARY_TASKS,
    CALLED_COL,
    CONTROL,
    HELD_OUT_COL,
    LEAVE_ONE_PATIENT_OUT,
    MIN_TEST_CELLS,
    MODEL_SCORE_COLS,
    MODEL_SCORES,
    SCORE_COLS,
    SCORES,
    binary_scores,
    ensemble_calls,
    get_model_family,
    get_profile_set,
    is_cached,
    list_leave_one_patient_out_models,
    load_model,
    load_split_cells,
    model_scores,
    positive_class,
    profile_set_paths,
)

root_dir, in_notebook = init_notebook()
root_dir = pathlib.Path(root_dir)
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set and model family to run - set
# TREATMENT_MODEL_PROFILE_SET / TREATMENT_MODEL_FAMILY to override; default to
# the MLPs of the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
MODEL_FAMILY = get_model_family()
print(f"Profile set: {PROFILE_SET}, model family: {MODEL_FAMILY}")

paths = profile_set_paths(root_dir, PROFILE_SET, MODEL_FAMILY)
split_idx_path = paths["split_idx"].resolve(strict=True)
# a model is stale when its split or its profiles changed: the split file
# keeps its modification time when the stratification is unchanged
cache_inputs = [split_idx_path, paths["profiles"].resolve(strict=True)]
results_dir = paths["model_results"]
binary_predictions_path = results_dir / "binary_predictions.parquet"
one_vs_dmso_predictions_path = results_dir / "one_vs_dmso_predictions.parquet"
predictions_path = results_dir / f"{LEAVE_ONE_PATIENT_OUT}_predictions.parquet"
metrics_path = results_dir / f"{LEAVE_ONE_PATIENT_OUT}_metrics.parquet"
tests_path = results_dir / f"{LEAVE_ONE_PATIENT_OUT}_tests.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
TARGET_COL = "Metadata_Experiment_Target"
SCOPE_COL = "Metadata_model_scope"
PAIR_COLS = ["Metadata_task", "Metadata_model", PATIENT_COL]
ALL_SCORES = ("roc_auc", *SCORES, *MODEL_SCORES)


# ## Score each held-out patient's test cells
# Saved predictions are reused while they are newer than the split and every model.

# In[ ]:


_, cells, _ = load_split_cells(root_dir, PROFILE_SET, feature_splits=())
models = list_leave_one_patient_out_models(
    cells["train"], cells["test"], paths["trained_models"]
)
if is_cached(
    [predictions_path],
    inputs=[*cache_inputs, *sorted({model.path for model in models})],
):
    print("Using saved predictions (set TREATMENT_MODEL_FORCE_RERUN=1 to rescore)")
    lopo_df = pd.read_parquet(predictions_path)
else:
    features, cells, _ = load_split_cells(
        root_dir, PROFILE_SET, feature_splits=("test",)
    )
    test_df = cells["test"][
        [PATIENT_COL, TREATMENT_COL, DOSE_COL, TARGET_COL, "cell_idx"]
    ]
    prediction_dfs = []
    for model in progress_bar(models, desc="Scoring models"):
        _, y_fit = model.fit_cells(cells["train"])
        scored_df = model.held_out_cells(test_df)
        pipeline = load_model(model.path.resolve(strict=True))["model"]
        prediction_dfs.append(
            scored_df.assign(
                Metadata_model_type=model.model.model_type,
                Metadata_task=model.model.task,
                Metadata_model=model.model.label,
                Metadata_model_scope=LEAVE_ONE_PATIENT_OUT,
                probability=pipeline.predict_proba(features["test"][scored_df.index])[
                    :, 1
                ],
                **{HELD_OUT_COL: model.held_out},
            )
        )
    lopo_df = pd.concat(prediction_dfs, ignore_index=True)
    lopo_df.to_parquet(predictions_path, index=False)


# ## Add the other two scopes

# In[ ]:


binary_df = pd.read_parquet(binary_predictions_path.resolve(strict=True)).rename(
    columns={"Metadata_predicted_probability": "probability"}
)
binary_df = binary_df[binary_df["Metadata_split"] == "test"]
binary_df = binary_df.assign(
    Metadata_model_type="binary", Metadata_model=binary_df["Metadata_task"]
)
one_vs_dmso_df = pd.read_parquet(
    one_vs_dmso_predictions_path.resolve(strict=True)
).assign(Metadata_model_type="one_vs_dmso")
shared_cols = [
    "Metadata_model_type",
    *PAIR_COLS,
    SCOPE_COL,
    TREATMENT_COL,
    DOSE_COL,
    "probability",
]
extra_cols = [TARGET_COL, "cell_idx"]
predictions_df = pd.concat(
    [
        lopo_df[shared_cols + extra_cols],
        binary_df[shared_cols],
        one_vs_dmso_df[shared_cols + extra_cols],
    ],
    ignore_index=True,
)
# 1 = treated, 0 = DMSO, missing = a treatment the model was not trained on
label_parts = []
for task, task_df in predictions_df.groupby("Metadata_task"):
    if task in BINARY_TASKS:
        label_parts.append(task_df[TREATMENT_COL].map(BINARY_TASKS[task]))
    else:
        is_control = task_df[TREATMENT_COL] == CONTROL
        is_trained = positive_class(task_df, task) == task_df["Metadata_model"]
        label_parts.append(
            is_trained.astype(float).where(is_trained | is_control).mask(is_control, 0)
        )
predictions_df["Metadata_true_label"] = pd.concat(label_parts)


# ## Keep the pairs that every scope has, with enough test cells

# In[ ]:


own_df = predictions_df.dropna(subset=["Metadata_true_label"])
cell_counts = (
    own_df.groupby([*PAIR_COLS, SCOPE_COL])["Metadata_true_label"]
    .agg(["size", "sum"])
    .unstack(SCOPE_COL)
)
n_cells, n_treated = cell_counts["size"], cell_counts["sum"]
complete = n_cells.notna().all(axis=1)
# the binary predictions carry no cell_idx, so the scopes are compared by
# cell and class counts; equal counts do not prove the same cells
for counts in (n_cells[complete], n_treated[complete]):
    if not (counts.nunique(axis=1) == 1).all():
        raise ValueError("The scopes scored different numbers of cells")
smallest_class = np.minimum(n_treated, n_cells - n_treated)
enough = (smallest_class >= MIN_TEST_CELLS).all(axis=1)
pairs_df = cell_counts.index[complete & enough].to_frame(index=False)
n_lopo_pairs = int((smallest_class[LEAVE_ONE_PATIENT_OUT] >= MIN_TEST_CELLS).sum())
print(
    f"{len(pairs_df)} model and tumor pairs compared; "
    f"{n_lopo_pairs - len(pairs_df)} dropped for want of the same model in "
    "every scope, or too few test cells there"
)
predictions_df = predictions_df.merge(pairs_df, on=PAIR_COLS)


# ## Scores

# In[ ]:


is_one_vs_dmso = predictions_df["Metadata_model_type"] == "one_vs_dmso"
calls = ensemble_calls(predictions_df[is_one_vs_dmso])
predictions_df[CALLED_COL] = calls.reindex(predictions_df.index)

metric_rows = []
for (model_type, scope, task, label, patient), group in predictions_df.groupby(
    ["Metadata_model_type", SCOPE_COL, *PAIR_COLS]
):
    own = group.dropna(subset=["Metadata_true_label"])
    y_true = own["Metadata_true_label"].astype(int)
    row = {
        "Metadata_model_type": model_type,
        "Metadata_task": task,
        "Metadata_model": label,
        PATIENT_COL: patient,
        SCOPE_COL: scope,
        "n_cells": len(own),
        "n_treated_cells": int(y_true.sum()),
        "roc_auc": roc_auc_score(y_true, own["probability"]),
    }
    if model_type == "binary":
        row |= binary_scores(y_true, own["probability"], min_cells=MIN_TEST_CELLS)
    else:
        row |= model_scores(
            own[y_true == 1], own[y_true == 0], group, label, min_cells=MIN_TEST_CELLS
        )
    metric_rows.append(row)
metrics_df = pd.DataFrame(metric_rows).assign(
    Metadata_profile_set=PROFILE_SET, Metadata_model_family=MODEL_FAMILY
)

# how many tumors each leave-one-patient-out model was trained on
train_rows = [
    {
        "Metadata_task": model.model.task,
        "Metadata_model": model.model.label,
        HELD_OUT_COL: model.held_out,
        "n_train_tumors": model.fit_cells(cells["train"])[0][PATIENT_COL].nunique(),
    }
    for model in models
]
metrics_df[HELD_OUT_COL] = metrics_df[PATIENT_COL].map(
    lopo_df.drop_duplicates(PATIENT_COL).set_index(PATIENT_COL)[HELD_OUT_COL]
)
metrics_df = metrics_df.merge(
    pd.DataFrame(train_rows),
    on=["Metadata_task", "Metadata_model", HELD_OUT_COL],
    how="left",
    validate="many_to_one",
)
metrics_df.to_parquet(metrics_path, index=False)
metrics_df.groupby(["Metadata_task", SCOPE_COL])[
    ["roc_auc", *SCORE_COLS, *MODEL_SCORE_COLS]
].mean().round(3)


# ## Paired tests across tumors
# A tumor's score is the mean over the models of a task.

# In[ ]:


tumor_df = (
    metrics_df.groupby(["Metadata_task", SCOPE_COL, PATIENT_COL])[list(ALL_SCORES)]
    .mean()
    .reset_index()
)
test_rows = []
for task, task_df in tumor_df.groupby("Metadata_task"):
    for metric in ALL_SCORES:
        paired = task_df.pivot(
            index=PATIENT_COL, columns=SCOPE_COL, values=metric
        ).dropna()
        if paired.empty:
            continue
        for other in (ALL_PATIENTS, "per_patient"):
            # a scope can be missing altogether, e.g. a task with no
            # per-patient model in this profile set
            if other not in paired or LEAVE_ONE_PATIENT_OUT not in paired:
                continue
            difference = paired[LEAVE_ONE_PATIENT_OUT] - paired[other]
            test_rows.append(
                {
                    "Metadata_task": task,
                    "Metadata_metric": metric,
                    "Metadata_compared_with": other,
                    "n_tumors": len(paired),
                    "median_leave_one_patient_out": paired[
                        LEAVE_ONE_PATIENT_OUT
                    ].median(),
                    "median_compared_with": paired[other].median(),
                    "median_difference": difference.median(),
                    "n_leave_one_patient_out_better": int((difference > 0).sum()),
                    "wilcoxon_p": (
                        stats.wilcoxon(difference).pvalue
                        if len(paired) >= 2 and (difference != 0).any()
                        else np.nan
                    ),
                }
            )
tests_df = pd.DataFrame(test_rows).assign(
    Metadata_profile_set=PROFILE_SET, Metadata_model_family=MODEL_FAMILY
)
tests_df.to_parquet(tests_path, index=False)
tests_df
