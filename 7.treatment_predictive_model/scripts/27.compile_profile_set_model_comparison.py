#!/usr/bin/env python
# coding: utf-8

# # Compile every model's performance across profile sets
# Every task has per-patient and all-patient MLPs for every profile (featurization) set (`12.compile_scope_comparison.ipynb`). All are scored on the test split:
#
# | Task | Models | Scores |
# |---|---|---|
# | `cytotoxic` | Staurosporine + Digoxin vs. DMSO | PR AUC (`average_precision`) and F1, treated vs. DMSO |
# | `meki` | MEK1/2 inhibitors vs. DMSO | the same |
# | `treatment` | one per treatment + dose vs. DMSO; mean over models | `p_predicted` and `mean_probability` |
# | `target` | one per target / MOA vs. DMSO; mean over models | the same |
#
# The treatment and target models are many binary models, so they are scored as a group (`10.evaluate_one_vs_dmso_models.ipynb`): `p_predicted` is the share of a class's cells that the task's models together call that class, and `mean_probability` is the model's own mean probability of its class.
#
# Profile sets cover three featurization families:
#
# - **3D hand-engineered**: ZEDProfiler single-cell (all cells, two z-depth subsets, and before feature selection),
# - **3D deep learning**: SAM-Med3D single-cell, MorphEm nucleocentric and SAM-Med3D nucleocentric embeddings,
# - **2D hand-engineered**: CellProfiler single-cell on the max projection, the middle slice, and the middle n slices.
#
# This notebook stacks each set's `scope_comparison_metrics.parquet` (scored per patient and pooled across patients) into one table, and ranks the profile sets per task, model scope and score (`Metadata_metric`) on the test split. The ranking test is a Friedman test across patients (patients scored by every set are the blocks), since each set is scored on the same patients' held-out data. Every set uses the same kind of random 70/30 single-cell split. Plotted in `28.plot_profile_set_model_comparison.ipynb`.
#
# **Caveat.** No score has a fixed chance level: PR AUC and F1 rise with the fraction of treated cells, and the no-skill level of `p_predicted` with how often a class is called. These differ between sets, so compare each score with its no-skill level. Sets also differ in how many `treatment` and `target` models have enough cells (`n_models`), most of all the z >= 25 subset, so part of a difference in their means can come from which treatments are included. `26.plot_featurization_comparison.ipynb` compares sets on matched models.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from scipy import stats
from treatment_model_utils import (
    MODEL_SCORES,
    PROFILE_SETS,
    SCORES,
    module_subdir,
    profile_set_paths,
)

# every reported score; each task has either the first two or the last two
ALL_SCORES = [*SCORES, *MODEL_SCORES]

root_dir, in_notebook = init_notebook()
root_dir = pathlib.Path(root_dir)


# In[ ]:


comparison_dir = module_subdir(root_dir, "model_results", "profile_set_comparison")
comparison_dir.mkdir(parents=True, exist_ok=True)

metrics_path = comparison_dir / "model_metrics.parquet"
ranks_path = comparison_dir / "profile_set_ranks.parquet"
friedman_path = comparison_dir / "friedman_tests.parquet"

# this comparison is the MLPs of every set; the family is passed explicitly,
# so an elastic-net run cannot change which files are read
MODEL_FAMILY = "mlp"
PATIENT_COL = "Metadata_Biology_PatientTumor"
GROUP_COLS = ["Metadata_model_type", "Metadata_task", "Metadata_model_scope"]


# ## Collect each profile set's metrics
# A profile set whose scope comparison has not been run yet is reported and skipped.

# In[ ]:


metric_parts = []
for profile_set in PROFILE_SETS:
    set_metrics_path = (
        profile_set_paths(root_dir, profile_set, MODEL_FAMILY)["model_results"]
        / "scope_comparison_metrics.parquet"
    )
    if not set_metrics_path.exists():
        print(f"Skipping {profile_set}: scope comparison not run yet")
        continue
    metric_parts.append(
        pd.read_parquet(set_metrics_path).assign(
            Metadata_profile_set=profile_set,
        )
    )

if not metric_parts:
    raise ValueError("No profile set has a scope comparison: run the per-set steps")
metrics_df = pd.concat(metric_parts, ignore_index=True)
metrics_df.to_parquet(metrics_path, index=False)
print(f"{metrics_df['Metadata_profile_set'].nunique()} profile sets compiled")

metrics_df[
    (metrics_df[PATIENT_COL] == "pooled") & (metrics_df["Metadata_split"] == "test")
].pivot_table(
    index="Metadata_profile_set",
    columns=["Metadata_task", "Metadata_model_scope"],
    values=ALL_SCORES,
).round(3)


# ## Rank profile sets per patient (test split)
# Within each task x model scope x patient, profile sets are ranked by each of the task's scores separately (1 = best, ties share the mean rank). Some sets cannot score every patient - e.g. the z >= 25 subset has almost no deep cells for the cytotoxic treatments (they kill the cells), so its cytotoxic scores are undefined for most patients. Sets that score fewer than `MIN_PATIENT_COVERAGE` of a task's patients are therefore left out of that task's ranking (listed in `excluded_profile_sets`; their scores are still plotted), and only patients scored by every remaining set are kept, so the ranked sets are compared on the same patients. The Friedman test asks whether any ranked set scores consistently higher than the others across those patients.
#
# Read that P-value as descriptive. The test treats a patient as a block of exchangeable scores, but for the treatment and target tasks a patient's score is a mean over the models that exist in each set, and the sets do not hold the same models; matching on patients does not fix that. The matched-model comparison of `25.compile_featurization_comparison.ipynb` compares like with like and is the cleaner test.

# In[ ]:


test_patient_df = metrics_df[
    (metrics_df["Metadata_split"] == "test") & (metrics_df[PATIENT_COL] != "pooled")
].melt(
    id_vars=[*GROUP_COLS, PATIENT_COL, "Metadata_profile_set"],
    value_vars=ALL_SCORES,
    var_name="Metadata_metric",
    value_name="score",
)
test_patient_df = test_patient_df.dropna(subset=["score"])
RANK_COLS = [*GROUP_COLS, "Metadata_metric"]

# a set must score at least this fraction of a task's patients to be ranked
MIN_PATIENT_COVERAGE = 0.75

rank_parts, friedman_rows = [], []
for keys, group in test_patient_df.groupby(RANK_COLS):
    wide = group.pivot_table(
        index=PATIENT_COL, columns="Metadata_profile_set", values="score"
    )
    coverage = wide.notna().mean()
    excluded_sets = sorted(coverage.index[coverage < MIN_PATIENT_COVERAGE])
    wide = wide.drop(columns=excluded_sets).dropna()
    ranks = wide.rank(axis=1, ascending=False)
    rank_parts.append(
        ranks.reset_index()
        .melt(id_vars=PATIENT_COL, var_name="Metadata_profile_set", value_name="rank")
        .assign(**dict(zip(RANK_COLS, keys)))
    )
    friedman = (
        stats.friedmanchisquare(*[wide[col] for col in wide.columns])
        if wide.shape[0] >= 2 and wide.shape[1] >= 3
        else None
    )
    friedman_rows.append(
        {
            **dict(zip(RANK_COLS, keys)),
            "n_patients": wide.shape[0],
            "n_profile_sets": wide.shape[1],
            "excluded_profile_sets": ", ".join(excluded_sets),
            "friedman_statistic": friedman.statistic if friedman else np.nan,
            "friedman_p": friedman.pvalue if friedman else np.nan,
            "best_profile_set": ranks.mean().idxmin() if len(ranks) else None,
        }
    )

ranks_df = pd.concat(rank_parts, ignore_index=True)
ranks_df.to_parquet(ranks_path, index=False)
friedman_df = pd.DataFrame(friedman_rows)
friedman_df.to_parquet(friedman_path, index=False)
friedman_df


# In[ ]:


ranks_df.groupby(RANK_COLS[1:] + ["Metadata_profile_set"])["rank"].mean().unstack(
    "Metadata_profile_set"
).round(2)
