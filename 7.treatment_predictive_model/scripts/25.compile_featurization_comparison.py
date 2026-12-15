#!/usr/bin/env python
# coding: utf-8

# # Compile 2D vs. 3D featurization performance
# Every classifier in this module (the MLPs: the per-patient cytotoxic / MEKi models, and the one-vs-DMSO models of every treatment and target) is trained and evaluated separately on each profile (featurization) set by `run_training_locally.sh`:
#
# - **3D ZEDProfiler** single-cell profiles (Figure 5), also before feature selection,
# - **3D ZEDProfiler, first 25 z slices** and **3D ZEDProfiler, z slice 25 and deeper**: the same profiles split by cell centroid depth, to test whether 3D profiles break down deeper in the organoid,
# - **3D SAM-Med3D** single-cell profiles,
# - **3D MorphEm** nucleocentric profiles,
# - **3D SAM-Med3D** nucleocentric profiles (the same nucleocentric crops as MorphEm, scored on the same split),
# - **2D CellProfiler** single-cell profiles from three projections: max projection, middle slice, and middle n slices.
#
# This notebook gathers each set's saved scores into shared tables for `26.plot_featurization_comparison.ipynb` (R). Each set has its own split (the sets contain different collections of cells), stratified by patient x treatment x dose.
#
# Every set uses the same kind of split (a random 70/30 single-cell split, `0.generate_data_splits.ipynb`), so differences between sets reflect featurization, not split design.

# In[ ]:


import pathlib

import pandas as pd
from notebook_init_utils import init_notebook
from treatment_model_utils import (
    MODEL_SCORES,
    PROFILE_SETS,
    SCORES,
    module_subdir,
    profile_set_paths,
)

root_dir, in_notebook = init_notebook()
root_dir = pathlib.Path(root_dir)


# In[ ]:


comparison_dir = module_subdir(root_dir, "model_results", "featurization_comparison")
comparison_dir.mkdir(parents=True, exist_ok=True)

# output table -> each profile set's input file
# these comparisons are the MLPs of every set; the family is passed explicitly,
# so an elastic-net run cannot change which files are read
MODEL_FAMILY = "mlp"
TABLES = {
    "binary_summary": "binary_evaluation_summary.parquet",
    "one_vs_dmso_performance": "one_vs_dmso_performance.parquet",
    "one_vs_dmso_cross_test": "one_vs_dmso_cross_test.parquet",
}


# ## Collect each profile set's results
# A profile set whose results are missing (not yet run) is reported and skipped.

# In[ ]:


table_parts = {table: [] for table in TABLES}
for profile_set in PROFILE_SETS:
    results_dir = profile_set_paths(root_dir, profile_set, MODEL_FAMILY)[
        "model_results"
    ]
    missing = [name for name in TABLES.values() if not (results_dir / name).exists()]
    if missing:
        print(f"Skipping {profile_set}: missing {missing}")
        continue
    for table, file_name in TABLES.items():
        table_df = pd.read_parquet(results_dir / file_name)
        # the tables already name their set; disagreement means the directory
        # holds results of another set, which must not be compiled silently
        saved_sets = set(table_df.get("Metadata_profile_set", pd.Series(dtype=str)))
        if saved_sets - {profile_set}:
            raise ValueError(f"{file_name} of {profile_set} holds {saved_sets}")
        table_parts[table].append(table_df.assign(Metadata_profile_set=profile_set))


# ## Save the combined tables

# In[ ]:


if not all(table_parts.values()):
    raise ValueError("No profile set has every table: run the per-set steps first")
tables = {
    table: pd.concat(parts, ignore_index=True) for table, parts in table_parts.items()
}
print(f"{len(table_parts['binary_summary'])} profile sets compiled")
for table, table_df in tables.items():
    table_df.to_parquet(comparison_dir / f"{table}.parquet", index=False)

performance_df = tables["one_vs_dmso_performance"]
performance_df[performance_df["Metadata_Biology_PatientTumor"] == "pooled"].pivot_table(
    index=["Metadata_task", "Metadata_model_scope"],
    columns="Metadata_profile_set",
    values=list(MODEL_SCORES),
    aggfunc="median",
).round(3)


# In[ ]:


binary_df = tables["binary_summary"]
binary_df[binary_df["Metadata_Biology_PatientTumor"] == "pooled"].pivot_table(
    index=["Metadata_task", "Metadata_split"],
    columns="Metadata_profile_set",
    values=list(SCORES),
).round(3)
