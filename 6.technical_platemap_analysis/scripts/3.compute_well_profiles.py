#!/usr/bin/env python
# coding: utf-8

# # Well profiles and plate positions
# Module 7 shows that each well has a recognizable morphology of its own. Steps 3-6 ask where that comes from:
#
# - **A position effect** - a systematic effect of where the well sits on the plate (edge vs. center, a gradient across rows or columns, a row or column effect). This could be regressed out.
# - **Random well-to-well variation** - wells differ, but not in a way their position predicts. Then the question is how large it is, and whether it is larger in some patients or treatments.
#
# **Every plate has the same layout** (each treatment + dose sits in the same wells on every plate), so position and treatment are confounded *between* treatments: a difference between two treatments' wells could be either. A position effect can only be identified from **replicate wells of the same patient x treatment x dose (stratum) that sit in different positions** - e.g. DMSO in column 4 (rows C-F) and column 9 (rows D-G), or Staurosporine in the four corners. Every analysis in steps 3-6 therefore works on **replicate residuals**: a well's mean profile minus the mean of its stratum's wells, which removes patient, treatment, and dose entirely.
#
# This notebook builds the per-well table that steps 4-6 use: mean profile, plate position, cell count, and the expected cell-sampling noise of the mean. Runs on one profile set at a time (`TREATMENT_MODEL_PROFILE_SET`, default 3D ZEDProfiler); `NF0037_T1_CQ1` (a re-image of `NF0037_T1`) is excluded, as in module 7, and so are wells with fewer than `MIN_CELLS_PER_WELL` cells: their mean profile is dominated by single outlier cells.

# In[1]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from treatment_model_utils import (
    WELL_COL,
    filter_profile_rows,
    get_profile_set,
    load_profiles,
)

root_dir, in_notebook = init_notebook()


# In[2]:


PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

module_dir = (pathlib.Path(root_dir) / "6.technical_platemap_analysis").resolve(
    strict=True
)
results_dir = module_dir / "results" / PROFILE_SET
results_dir.mkdir(parents=True, exist_ok=True)
well_profiles_path = results_dir / "well_profiles.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
PLATE_COL = "Metadata_Experiment_PlateID"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
EXCLUDED_PATIENTS = ["NF0037_T1_CQ1"]
# a mean over fewer cells is dominated by single outlier
# cells, and its sampling-noise estimate is unreliable
MIN_CELLS_PER_WELL = 10


# In[3]:


df = load_profiles(pathlib.Path(root_dir), PROFILE_SET)
df = df[~df[PATIENT_COL].isin(EXCLUDED_PATIENTS)]
df = filter_profile_rows(df, PROFILE_SET)
feature_cols = [col for col in df.columns if not col.startswith("Metadata_")]
prior_rows = len(df)
df = df.dropna(
    subset=feature_cols + [PATIENT_COL, PLATE_COL, WELL_COL, TREATMENT_COL, DOSE_COL]
)
print(f"Dropped {prior_rows - len(df)} rows with missing values.")

# every plate must hold one patient
patients_per_plate = df.groupby(PLATE_COL)[PATIENT_COL].nunique()
if (patients_per_plate > 1).any():
    raise ValueError(
        f"Plates with several patients: {patients_per_plate[patients_per_plate > 1]}"
    )


# ## One row per well
# - `Metadata_row` / `Metadata_col`: row (A = 1) and column number on the plate.
# - `Metadata_edge`: the well is on the outer ring of the wells used on its plate.
# - `Metadata_sampling_var`: expected variance of the well's mean profile from cell sampling alone, summed over features (`sum_f var_f / n_cells`). It lets later notebooks separate true well-to-well variation from the noise of averaging a finite number of cells.

# In[4]:


group_cols = [PLATE_COL, PATIENT_COL, WELL_COL]
grouped = df.groupby(group_cols)
well_df = grouped.agg(
    **{
        TREATMENT_COL: (TREATMENT_COL, "first"),
        DOSE_COL: (DOSE_COL, "first"),
        "Metadata_n_cells": (TREATMENT_COL, "size"),
    }
)
if (grouped[TREATMENT_COL].nunique() > 1).any():
    raise ValueError("Some wells hold more than one treatment")
well_df["Metadata_sampling_var"] = (
    grouped[feature_cols].var(ddof=1).sum(axis=1) / well_df["Metadata_n_cells"]
)
well_df = well_df.reset_index()

well_df["Metadata_row"] = well_df[WELL_COL].str[0].map(lambda r: ord(r) - ord("A") + 1)
well_df["Metadata_col"] = well_df[WELL_COL].str[1:].astype(int)
plate_bounds = well_df.groupby(PLATE_COL).agg(
    row_min=("Metadata_row", "min"),
    row_max=("Metadata_row", "max"),
    col_min=("Metadata_col", "min"),
    col_max=("Metadata_col", "max"),
)
bounds = plate_bounds.loc[well_df[PLATE_COL]].reset_index(drop=True)
well_df["Metadata_edge"] = (
    (well_df["Metadata_row"] == bounds["row_min"])
    | (well_df["Metadata_row"] == bounds["row_max"])
    | (well_df["Metadata_col"] == bounds["col_min"])
    | (well_df["Metadata_col"] == bounds["col_max"])
)
n_small = (well_df["Metadata_n_cells"] < MIN_CELLS_PER_WELL).sum()
well_df = well_df[well_df["Metadata_n_cells"] >= MIN_CELLS_PER_WELL].reset_index(
    drop=True
)
print(f"Dropped {n_small} wells with < {MIN_CELLS_PER_WELL} cells")
well_df["Metadata_treatment_dose"] = (
    well_df[TREATMENT_COL].astype(str) + "_" + well_df[DOSE_COL].astype(str)
)
well_df["Metadata_stratum"] = (
    well_df[PATIENT_COL].astype(str) + "_" + well_df["Metadata_treatment_dose"]
)
well_df["Metadata_n_replicate_wells"] = well_df.groupby("Metadata_stratum")[
    WELL_COL
].transform("size")


well_means = grouped[feature_cols].mean().reset_index()
well_profiles_df = well_df.merge(well_means, on=group_cols, how="left")
# total feature variance across all cells, for expressing variances as shares
well_profiles_df["Metadata_total_cell_var"] = float(df[feature_cols].var(ddof=1).sum())
well_profiles_df.to_parquet(well_profiles_path, index=False)

print(
    f"{len(well_profiles_df)} wells on {well_profiles_df[PLATE_COL].nunique()} plates, "
    f"{len(feature_cols)} features; "
    f"{(well_profiles_df['Metadata_n_replicate_wells'] >= 2).mean():.1%} of wells have "
    "a replicate"
)
well_profiles_df.groupby("Metadata_n_replicate_wells")["Metadata_stratum"].nunique()
