#!/usr/bin/env python
# coding: utf-8

# # Compare the MLPs with the elastic nets
# Every model exists as an MLP and as an elastic net, trained on the same cells with the same CV folds and scored on the same test cells. This notebook stacks their test scores for every profile (featurization) set and compares them. Plotted in `31.plot_model_family_comparison.ipynb`.
#
# An elastic net is linear, so the comparison shows how much of the signal needs interactions or non-linear effects. Where the elastic net does as well as the MLP, its feature importances (`17.calculate_feature_importances.ipynb`) summarize what can be predicted; where it does worse, they cover only the linear part.
#
# - `model_scores.parquet`: the real and shuffled-feature scores of every model in both families (`14.evaluate_shuffled_models.ipynb`; shuffled scores are the mean over shuffles), per patient and pooled.
# - `family_tests.parquet`: per profile set, task, model scope and score, a two-sided Wilcoxon signed-rank test across patients of `elastic_net - mlp`. For the treatment and target tasks, a patient's score is the mean over the models. P-values are not corrected for the number of tests.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from scipy import stats
from treatment_model_utils import (
    MODEL_FAMILIES,
    MODEL_SCORE_COLS,
    MODEL_SCORES,
    PROFILE_SETS,
    SCORE_COLS,
    SCORES,
    module_subdir,
    profile_set_paths,
)

root_dir, in_notebook = init_notebook()
root_dir = pathlib.Path(root_dir)


# In[ ]:


comparison_dir = module_subdir(root_dir, "model_results", "model_family_comparison")
comparison_dir.mkdir(parents=True, exist_ok=True)
scores_path = comparison_dir / "model_scores.parquet"
tests_path = comparison_dir / "family_tests.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
MODEL_KEYS = [
    "Metadata_profile_set",
    "Metadata_model_type",
    "Metadata_task",
    "Metadata_model",
    "Metadata_model_scope",
    PATIENT_COL,
]
# the scores of each kind of model
SCORES_BY_TYPE = {"binary": SCORES, "one_vs_dmso": MODEL_SCORES}


# ## Collect the scores
# A profile set that has not been run for both families is reported and skipped.

# In[ ]:


score_dfs = []
for profile_set in PROFILE_SETS:
    family_paths = {
        family: profile_set_paths(root_dir, profile_set, family)["model_results"]
        / "shuffled_model_metrics.parquet"
        for family in MODEL_FAMILIES
    }
    if not all(path.exists() for path in family_paths.values()):
        print(f"{profile_set}: not run for both families, skipped")
        continue
    score_dfs += [pd.read_parquet(path) for path in family_paths.values()]

scores_df = (
    pd.concat(score_dfs, ignore_index=True)
    .groupby([*MODEL_KEYS, "Metadata_model_family", "Metadata_features"])[
        ["n_cells", *SCORE_COLS, *MODEL_SCORE_COLS]
    ]
    .mean()
    .reset_index()
)
real_df = scores_df[scores_df["Metadata_features"] == "real"]
n_cells = real_df.pivot(
    index=MODEL_KEYS, columns="Metadata_model_family", values="n_cells"
)
# the saved metrics hold counts, not cell indices: equal counts are a check,
# not a proof that the families scored the same cells
if not n_cells["mlp"].equals(n_cells["elastic_net"].rename("mlp")):
    raise ValueError("The two model families scored different models or cells")
scores_df.to_parquet(scores_path, index=False)


# ## Paired tests across patients

# In[ ]:


test_rows = []
patient_df = real_df[real_df[PATIENT_COL] != "pooled"]
for keys, group in patient_df.groupby(
    [
        "Metadata_profile_set",
        "Metadata_model_type",
        "Metadata_task",
        "Metadata_model_scope",
    ]
):
    profile_set, model_type, task, scope = keys
    for metric in SCORES_BY_TYPE[model_type]:
        paired = group.pivot_table(
            index=PATIENT_COL, columns="Metadata_model_family", values=metric
        ).dropna()
        difference = paired["elastic_net"] - paired["mlp"]
        test_rows.append(
            {
                "Metadata_profile_set": profile_set,
                "Metadata_task": task,
                "Metadata_model_scope": scope,
                "Metadata_metric": metric,
                "n_patients": len(paired),
                "median_mlp": paired["mlp"].median(),
                "median_elastic_net": paired["elastic_net"].median(),
                "median_difference": difference.median(),
                "n_elastic_net_better": int((difference > 0).sum()),
                "wilcoxon_p": (
                    stats.wilcoxon(paired["elastic_net"], paired["mlp"]).pvalue
                    if len(paired) >= 2 and (difference != 0).any()
                    else np.nan
                ),
            }
        )
tests_df = pd.DataFrame(test_rows)
tests_df.to_parquet(tests_path, index=False)
tests_df
