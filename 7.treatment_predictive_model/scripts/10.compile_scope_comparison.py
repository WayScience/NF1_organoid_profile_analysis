#!/usr/bin/env python
# coding: utf-8

# # Compile the per-patient vs. all-patient model comparison
# Every classifier exists in two scopes:
#
# | Models | Per patient | All patients |
# |---|---|---|
# | `cytotoxic`, `meki` (control models) | `1.train_binary_mlp_control` | `9.train_scope_comparison_models` |
# | `treatment`, `target` (one-vs-DMSO models) | `6.train_one_vs_dmso_models` | `6.train_one_vs_dmso_models` |
#
# Both scopes use the same split. Each model is scored **per patient** on that patient's cells (an all-patient model is scored on one patient's cells at a time) and on all patients' cells pooled. Scores are PR AUC (`average_precision`), F1 of the treated class at a probability of 0.5, and balanced accuracy, always treated vs. DMSO. The no-skill levels of PR AUC and F1 are saved with them (`*_no_skill`).
#
# The `treatment` and `target` tasks have many models each (one per treatment + dose, one per target), so their score is the **mean over models**. Only model and patient pairs that have both scopes are used, so the two scopes are always compared on the same models and the same test cells.
#
# The scopes are compared per task with a paired Wilcoxon signed-rank test across patients, once on the test PR AUC and once on the test F1. Results are plotted in `11.plot_scope_comparison.ipynb`.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from scipy import stats
from sklearn.metrics import roc_auc_score
from treatment_model_utils import (
    CONTROL,
    MIN_TEST_CELLS,
    SCORE_COLS,
    SCORES,
    binary_scores,
    get_profile_set,
    positive_class,
    profile_set_paths,
)

root_dir, in_notebook = init_notebook()


# In[ ]:


PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

model_results_dir = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET)[
    "model_results"
]
control_prediction_paths = {
    "per_patient": model_results_dir / "binary_mlp_predictions.parquet",
    "all_patients": model_results_dir
    / "scope_comparison_binary_all_patients_predictions.parquet",
}
one_vs_dmso_predictions_path = model_results_dir / "one_vs_dmso_predictions.parquet"
hparam_search_path = model_results_dir / "one_vs_dmso_hparam_search.parquet"
metrics_path = model_results_dir / "scope_comparison_metrics.parquet"
tests_path = model_results_dir / "scope_comparison_tests.parquet"
tuning_vs_test_path = model_results_dir / "scope_comparison_tuning_vs_test.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
MODEL_COLS = ["Metadata_model_type", "Metadata_task", "Metadata_model"]


# ## Load every model's predictions in one table
# One-vs-DMSO models are scored here on their own task only (trained class vs. DMSO); their scores on other treatments are in `7.evaluate_one_vs_dmso_models.ipynb`.

# In[ ]:


control_df = pd.concat(
    [
        pd.read_parquet(path.resolve(strict=True)).assign(Metadata_model_scope=scope)
        for scope, path in control_prediction_paths.items()
    ],
    ignore_index=True,
).rename(columns={"Metadata_predicted_probability": "probability"})
control_df = control_df.assign(
    Metadata_model_type="binary", Metadata_model=control_df["Metadata_task"]
)

one_vs_dmso_df = pd.read_parquet(one_vs_dmso_predictions_path.resolve(strict=True))
label_parts = []
for task, task_df in one_vs_dmso_df.groupby("Metadata_task"):
    is_control = task_df[TREATMENT_COL] == CONTROL
    is_trained = (
        positive_class(task_df, task) == task_df["Metadata_model"]
    ) & ~is_control
    label_parts.append(
        task_df[is_control | is_trained].assign(
            Metadata_true_label=is_trained.astype(int)
        )
    )
one_vs_dmso_df = pd.concat(label_parts).assign(
    Metadata_model_type="one_vs_dmso", Metadata_split="test"
)

shared_cols = [
    *MODEL_COLS,
    "Metadata_model_scope",
    "Metadata_split",
    PATIENT_COL,
    "Metadata_true_label",
    "probability",
]
predictions_df = pd.concat(
    [control_df[shared_cols], one_vs_dmso_df[shared_cols]], ignore_index=True
)
predictions_df["Metadata_true_label"] = predictions_df["Metadata_true_label"].astype(
    int
)


# ## Keep model and patient pairs that have both scopes

# In[ ]:


pair_cols = [*MODEL_COLS, PATIENT_COL]
n_scopes = predictions_df.groupby(pair_cols)["Metadata_model_scope"].transform(
    "nunique"
)
dropped_df = predictions_df.loc[n_scopes < 2, pair_cols].drop_duplicates()
print(f"Dropping {len(dropped_df)} model and patient pairs with only one scope")
predictions_df = predictions_df[n_scopes == 2]

# both scopes must score the same cells
cell_counts = predictions_df.pivot_table(
    index=[*pair_cols, "Metadata_split"],
    columns="Metadata_model_scope",
    values="Metadata_true_label",
    aggfunc=["size", "sum"],
)
for count in ("size", "sum"):
    if not cell_counts[count, "per_patient"].equals(
        cell_counts[count, "all_patients"].rename((count, "per_patient"))
    ):
        raise ValueError("The two scopes scored different cells")


# ## Scores per model, then the mean over the models of a task

# In[ ]:


def score(group: pd.DataFrame) -> dict:
    """Treated vs. DMSO scores of one group of cells."""
    y_true, probability = group["Metadata_true_label"], group["probability"]
    scores = binary_scores(y_true, probability, min_cells=MIN_TEST_CELLS)
    return {
        "n_cells": len(group),
        **scores,
        # only for the tuning check below: the models were tuned on ROC AUC
        "roc_auc": (
            np.nan
            if np.isnan(scores["average_precision"])
            else roc_auc_score(y_true, probability)
        ),
    }


group_cols = [*MODEL_COLS, "Metadata_model_scope", "Metadata_split"]
model_rows = []
for keys, group in predictions_df.groupby(group_cols):
    for patient, cells in [("pooled", group), *group.groupby(PATIENT_COL)]:
        model_rows.append(
            {**dict(zip(group_cols, keys)), PATIENT_COL: patient, **score(cells)}
        )
model_metrics_df = pd.DataFrame(model_rows)

task_cols = [col for col in group_cols if col != "Metadata_model"] + [PATIENT_COL]
metrics_df = (
    model_metrics_df.dropna(subset=list(SCORES))
    .groupby(task_cols)
    .agg(
        n_models=("Metadata_model", "nunique"),
        n_cells=("n_cells", "sum"),
        **{col: (col, "mean") for col in SCORE_COLS},
    )
    .reset_index()
)
metrics_df.to_parquet(metrics_path, index=False)
metrics_df[metrics_df[PATIENT_COL] == "pooled"].pivot_table(
    index=["Metadata_model_type", "Metadata_task"],
    columns=["Metadata_split", "Metadata_model_scope"],
    values=list(SCORES),
).round(3)


# ## Paired test across patients (test split)
# Per task and score (`Metadata_metric`: PR AUC or F1), `per_patient - all_patients` for each patient, with a two-sided Wilcoxon signed-rank test. P-values are not corrected for testing two scores.

# In[ ]:


test_rows = []
patient_df = metrics_df[
    (metrics_df[PATIENT_COL] != "pooled") & (metrics_df["Metadata_split"] == "test")
]
for (model_type, task), group in patient_df.groupby(
    ["Metadata_model_type", "Metadata_task"]
):
    for metric in SCORES:
        paired = group.pivot_table(
            index=PATIENT_COL, columns="Metadata_model_scope", values=metric
        ).dropna()
        difference = paired["per_patient"] - paired["all_patients"]
        test_rows.append(
            {
                "Metadata_model_type": model_type,
                "Metadata_task": task,
                "Metadata_metric": metric,
                "n_patients": len(paired),
                "median_per_patient": paired["per_patient"].median(),
                "median_all_patients": paired["all_patients"].median(),
                "median_difference": difference.median(),
                "n_per_patient_better": int((difference > 0).sum()),
                "wilcoxon_p": (
                    stats.wilcoxon(paired["per_patient"], paired["all_patients"]).pvalue
                    if len(paired) >= 2 and (difference != 0).any()
                    else np.nan
                ),
            }
        )
tests_df = pd.DataFrame(test_rows)
tests_df.to_parquet(tests_path, index=False)
tests_df


# ## One-vs-DMSO models: tuning score vs. test score
# The best trial's random-cell CV ROC AUC against the test ROC AUC of the same model shows how well the tuning score predicts the test score. This check stays on ROC AUC, because ROC AUC is what Optuna maximized.

# In[ ]:


tuning_df = pd.read_parquet(hparam_search_path.resolve(strict=True)).query("is_best")
tuning_df = tuning_df[
    ["Metadata_task", "Metadata_model", "Metadata_model_scope", PATIENT_COL]
    + ["mean_cv_score"]
].replace({PATIENT_COL: {"all": "pooled"}})
tuning_vs_test_df = tuning_df.rename(columns={"mean_cv_score": "cv_roc_auc"}).merge(
    model_metrics_df[model_metrics_df["Metadata_split"] == "test"].rename(
        columns={"roc_auc": "test_roc_auc"}
    )[
        ["Metadata_task", "Metadata_model", "Metadata_model_scope", PATIENT_COL]
        + ["test_roc_auc"]
    ],
    on=["Metadata_task", "Metadata_model", "Metadata_model_scope", PATIENT_COL],
    validate="one_to_one",
)
tuning_vs_test_df.to_parquet(tuning_vs_test_path, index=False)
tuning_vs_test_df.groupby(["Metadata_task", "Metadata_model_scope"])[
    ["cv_roc_auc", "test_roc_auc"]
].median()
