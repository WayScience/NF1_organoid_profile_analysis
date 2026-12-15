#!/usr/bin/env python
# coding: utf-8

# This notebook generates the single-cell train/test split shared by every classifier in this module: the MLPs (`1.train_binary_mlp_models.ipynb`, `2.train_one_vs_dmso_mlp_models.ipynb`), the elastic nets (`3.train_elastic_net_models.ipynb`) and the shuffled-feature models (`4.train_shuffled_models.ipynb`).
#
# It runs on one profile (featurization) set at a time - 3D ZEDProfiler, 3D SAM-Med3D (single-cell or nucleocentric), 3D MorphEm, 2D CellProfiler (max projection, middle slice or middle n slices), or one of two depth subsets of 3D ZEDProfiler (cells whose centroid is in the first 25 z slices, or in slice 25 and deeper) - chosen with the `TREATMENT_MODEL_PROFILE_SET` environment variable (default: 3D ZEDProfiler, the Figure 5 profiles; `run_training_locally.sh` runs all of them). Each set gets its own split, since each set contains a different collection of cells. Features encoding an object's location (image coordinates, bounding-box corners, intensity-weighted centers), object IDs, and neighbor relationships are dropped when a set is loaded (`treatment_model_utils.load_profiles`), so models learn from morphology only - this only affects the 2D CellProfiler set.
#
# **Split.** Every model uses single-cell profiles (none are aggregated) and one random split: within every patient + treatment + dose stratum, 30% of the cells go to test and 70% to train. No well or organoid is held out, so cells of one well are on both sides: test scores measure how well a model recognizes treatments in cells from wells it trained on, **not** generalization to new wells. There is no separate validation set: hyperparameters are tuned by random-cell cross-validation on the train cells (`treatment_model_utils.tune_mlp`, `tune_elastic_net`), and the test cells are only used for the final score. `NF0037_T1_CQ1` is a re-imaged QC replicate of `NF0037_T1` - the same physical cells imaged twice - so it is excluded: keeping it would put copies of the same cells in both train and test.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from notebook_init_utils import init_notebook
from treatment_model_utils import (
    PROFILE_SETS,
    filter_profile_rows,
    get_profile_set,
    load_profiles,
    profile_set_paths,
    write_parquet_if_changed,
)

root_dir, in_notebook = init_notebook()


# In[ ]:


PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET)
paths["data_splits_dir"].mkdir(parents=True, exist_ok=True)
split_idx_file_path = paths["split_idx"]
split_counts_file_path = paths["split_counts"]


# In[ ]:


PATIENT_COL = "Metadata_Biology_PatientTumor"
TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
STRATA_COL = "Metadata_patient_treatment_dose"
EXCLUDED_PATIENTS = ["NF0037_T1_CQ1"]

df = load_profiles(pathlib.Path(root_dir), PROFILE_SET)
# the saved split holds index labels, and every step downstream reads them as
# row positions in the profile file, so the two must be the same thing
if not df.index.equals(pd.RangeIndex(len(df))):
    raise ValueError("The profiles do not carry the profile file's row numbers")
df = df[~df[PATIENT_COL].isin(EXCLUDED_PATIENTS)]
# z-depth subsets of ZEDProfiler keep only cells in their z range
df = filter_profile_rows(df, PROFILE_SET)
df = df.assign(
    **{
        STRATA_COL: df[PATIENT_COL].astype(str)
        + "_"
        + df[TREATMENT_COL].astype(str)
        + "_"
        + df[DOSE_COL].astype(str)
    }
)

# Drop rows with missing values in the morphology feature columns, or in the
# columns used to build the stratification key above. Several other
# Metadata_* columns (e.g. Metadata_Experiment_ViabilityPercentage, which is
# normalized relative to DMSO and therefore undefined for DMSO itself) are
# NaN by design for some treatments - a blanket dropna() would silently
# remove every DMSO (negative control) row.
feature_cols = [col for col in df.columns if not col.startswith("Metadata_")]
prior_rows = len(df)
df = df.dropna(subset=feature_cols + [PATIENT_COL, TREATMENT_COL, DOSE_COL])
print(f"Dropped {prior_rows - len(df)} rows with missing values.")
# z-depth subsets leave some strata with too few cells to stratify into
# train/test - drop those (full profile sets are left untouched)
min_cells_per_stratum = PROFILE_SETS[PROFILE_SET].get("min_cells_per_stratum")
if min_cells_per_stratum is not None:
    stratum_sizes = df[STRATA_COL].map(df[STRATA_COL].value_counts())
    small_strata = df.loc[stratum_sizes < min_cells_per_stratum, STRATA_COL].unique()
    df = df[stratum_sizes >= min_cells_per_stratum]
    print(
        f"Dropped {len(small_strata)} strata with < {min_cells_per_stratum} cells: "
        f"{sorted(small_strata)}"
    )
print(f"{len(df)} cells across {df[PATIENT_COL].nunique()} patients")


# ## Data splitting
# Within every patient + treatment + dose stratum, cells are shuffled and 30% go to test, the rest to train. Strata too small to give a test cell go entirely to train.
#
# A profile set with a `split_from` entry (e.g. `zedprofiler_sc_3D_norm`, the same cells before feature selection) reuses that set's split instead, so the two are scored on exactly the same test cells; cells it drops for missing values are left out.

# In[ ]:


TEST_FRAC = 0.3
rng = np.random.RandomState(0)

split_of_cell = pd.Series("train", index=df.index)
# a set that shares its cells with another set (same profile file rows) reuses
# that set's split, so both are scored on exactly the same test cells
split_from = PROFILE_SETS[PROFILE_SET].get("split_from")
if split_from is not None:
    reference_paths = profile_set_paths(pathlib.Path(root_dir), split_from)
    # the reused indices are row positions in the profile file, so the two
    # files must hold the same cells in the same order
    cell_key_cols = [
        "Metadata_Experiment_WellFOV",
        "Metadata_Location_Cell_CenterX",
        "Metadata_Location_Cell_CenterY",
        "Metadata_Location_Cell_CenterZ",
    ]
    set_keys, reference_keys = (
        pq.read_table(path, columns=cell_key_cols).to_pandas()
        for path in (paths["profiles"], reference_paths["profiles"])
    )
    if not set_keys.equals(reference_keys):
        raise ValueError(
            f"{PROFILE_SET} and {split_from} do not hold the same cells in the "
            "same order, so the split cannot be reused by row position"
        )
    ref_split_idx = pd.read_parquet(reference_paths["split_idx"])
    ref_split_of_cell = pd.concat(
        [
            pd.Series(split, index=ref_split_idx[f"{split}_idx"].dropna().astype(int))
            for split in ("train", "test")
        ]
    )
    not_in_ref = df.index.difference(ref_split_of_cell.index)
    df = df.drop(index=not_in_ref)
    split_of_cell = ref_split_of_cell.loc[df.index]
    print(
        f"Reusing the {split_from} split; dropped {len(not_in_ref)} cells "
        "missing from it"
    )
else:
    for _, stratum_df in df.groupby(STRATA_COL):
        cells = rng.permutation(stratum_df.index.to_numpy())
        # round() is half-to-even, so a stratum of 15 cells gives 4 test cells
        # and one of 25 gives 8; changing this changes the saved split, and
        # every model trained on it, so it stays as it is
        split_of_cell[cells[: round(TEST_FRAC * len(cells))]] = "test"

train_df, test_df = (df[split_of_cell == split] for split in ("train", "test"))
missing_classes = set(test_df[STRATA_COL]) - set(train_df[STRATA_COL])
if missing_classes:
    raise ValueError(
        f"Test strata with no training cells: {sorted(missing_classes)[:5]}"
    )

# df keeps the profile file's RangeIndex, so these index labels are
# positions into the unfiltered profile file
split_idx = {
    "train": train_df.index.astype(int),
    "test": test_df.index.astype(int),
}
for split, idx in split_idx.items():
    print(f"{split}: {len(idx)} cells ({len(idx) / len(df):.1%})")
if sum(len(idx) for idx in split_idx.values()) != len(df):
    raise ValueError("The train and test sets do not add up to the full dataframe.")


# In[ ]:


split_idx_df = pd.DataFrame(
    {f"{split}_idx": pd.Series(idx) for split, idx in split_idx.items()}
)
# only rewrite the split when it changes: an untouched file keeps its
# modification time, so models trained on it stay cached downstream
if not write_parquet_if_changed(split_idx_df, split_idx_file_path):
    print("Split unchanged - keeping the saved file")


# ## Cells per split
# Counts per patient x treatment x dose x split, for plotting the split itself.

# In[ ]:


split_cells_df = pd.concat(
    [
        split_df.assign(Metadata_split=split)
        for split, split_df in (("train", train_df), ("test", test_df))
    ]
)
count_cols = [PATIENT_COL, TREATMENT_COL, DOSE_COL, "Metadata_split"]
split_counts_df = split_cells_df.groupby(count_cols).size().reset_index(name="n_cells")
if not write_parquet_if_changed(split_counts_df, split_counts_file_path):
    print("Cell counts unchanged; the saved file is kept")
split_counts_df.pivot_table(
    index=PATIENT_COL, columns="Metadata_split", values="n_cells", aggfunc="sum"
)
