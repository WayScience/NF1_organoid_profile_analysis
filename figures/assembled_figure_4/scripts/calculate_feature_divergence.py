#!/usr/bin/env python
# coding: utf-8

# # Single-cell feature divergence across DMSO, MEKi, and staurosporine
#
# Ranks the single-cell features by how far apart the cell distributions of the three treatment groups are, for panels K-M of `assembled_figure.r` (K: the top features, L: their per-cell distributions, M: example cells from `select_example_cells.py`).
#
# 1. **Divergence.** Within each patient, the two-sample Kolmogorov-Smirnov (KS) distance between the cells of each pair of groups: MEKi (any MEK drug or dose) vs DMSO, staurosporine vs DMSO, and MEKi vs staurosporine. Each is signed by the direction of the median shift (first group higher: positive). The KS distance compares the whole distributions, so it is not driven by a few extreme cells, and it is on the same 0-1 scale for every feature.
# 2. **Three-group separation.** Per patient, the smallest of the three unsigned pairwise distances: it is high only when all three groups are apart from each other (MEKi differs from DMSO and from staurosporine, and staurosporine from DMSO).
# 3. **Selection.** Intensity features (EXCLUDED_FEATURE_TYPES) are left out. The others are ranked by the median three-group separation across patients; near-duplicates (the same measurement in another compartment, or at another texture offset) are collapsed to their strongest member. The feature types then take turns (the best feature of each type, then the second best of each, ...), so the selection mixes feature types. K shows the FOCUS_FEATURES (nuclear volume and equivalent diameter, cell ER granularity, cell DNA-Mito colocalization; also shown in L and M) first, then the top-ranked other feature families, TOP_N_FAMILIES features in all.
#
# Outputs (`results/`): `feature_divergence_per_patient.parquet` (one row per patient x feature) and `feature_divergence.parquet` (one row per feature, with the rank and selection flags).

# In[1]:


import numpy as np
import pandas as pd
from notebook_init_utils.notebook_init_utils import init_notebook
from scipy import stats

root_dir, in_notebook = init_notebook()


# In[2]:


profile_path = (
    root_dir
    / "data"
    / "profiles_3D"
    / "all_patients"
    / "0.normalized_profiles"
    / "sc_norm_norm_profile.parquet"
)
results_dir = root_dir / "figures" / "assembled_figure_4.5" / "results"
patient_divergence_path = results_dir / "feature_divergence_per_patient.parquet"
divergence_path = results_dir / "feature_divergence.parquet"
results_dir.mkdir(parents=True, exist_ok=True)

EXCLUDED_PATIENT = "NF0037_T1_CQ1"  # re-imaged QC replicate
MEK_DRUGS = ["Binimetinib", "Mirdametinib", "Trametinib", "Selumetinib"]
# smallest number of cells per group for a patient's KS distance
MIN_CELLS = 20
# feature types left out: intensity features mostly track stain brightness
EXCLUDED_FEATURE_TYPES = ["Intensity"]
TOP_N_FAMILIES = 10  # features shown in K
# features shown in L and M, and first in K: nuclear volume and equivalent
# diameter, the cell ER granularity, and the cell DNA-Mito colocalization
FOCUS_FEATURES = [
    "Nuclei_NoChannel_VolumeSizeShape_Volume",
    "Nuclei_NoChannel_VolumeSizeShape_EquivalentDiameter",
    "Cell_ER_Granularity_1",
    "Cell_DNA-Mito_Colocalization_Correlation",
]


# ## Per-patient divergence

# In[3]:


profile_df = pd.read_parquet(profile_path)
profile_df = profile_df.loc[
    (profile_df["Metadata_Biology_PatientTumor"] != EXCLUDED_PATIENT)
    & profile_df["Metadata_Experiment_Treatment"].isin(
        MEK_DRUGS + ["DMSO", "Staurosporine"]
    )
]
feature_columns = [c for c in profile_df.columns if not c.startswith("Metadata_")]
# DMSO, MEKi (any MEK drug or dose), Staurosporine
profile_df["group"] = profile_df["Metadata_Experiment_Treatment"].where(
    ~profile_df["Metadata_Experiment_Treatment"].isin(MEK_DRUGS), "MEKi"
)


def signed_ks(treated: np.ndarray, control: np.ndarray) -> float:
    # KS distance of the two distributions, signed by the median shift; NaN
    # when either group has fewer than MIN_CELLS cells
    treated, control = treated[~np.isnan(treated)], control[~np.isnan(control)]
    if len(treated) < MIN_CELLS or len(control) < MIN_CELLS:
        return np.nan
    distance = stats.ks_2samp(treated, control).statistic
    return distance * np.sign(np.median(treated) - np.median(control))


rows = []
for patient, patient_df in profile_df.groupby("Metadata_Biology_PatientTumor"):
    values = {
        group: patient_df.loc[patient_df["group"] == group, feature_columns].to_numpy(
            float
        )
        for group in ["DMSO", "MEKi", "Staurosporine"]
    }
    for j, feature in enumerate(feature_columns):
        rows.append(
            {
                "patient": patient,
                "feature": feature,
                "ks_meki": signed_ks(values["MEKi"][:, j], values["DMSO"][:, j]),
                "ks_staurosporine": signed_ks(
                    values["Staurosporine"][:, j], values["DMSO"][:, j]
                ),
                "ks_meki_vs_staurosporine": signed_ks(
                    values["MEKi"][:, j], values["Staurosporine"][:, j]
                ),
                "n_dmso": len(values["DMSO"]),
                "n_meki": len(values["MEKi"]),
                "n_staurosporine": len(values["Staurosporine"]),
            }
        )
patient_divergence_df = pd.DataFrame(rows)
pair_columns = ["ks_meki", "ks_staurosporine", "ks_meki_vs_staurosporine"]
# three-group separation: the smallest unsigned pairwise distance (NaN when
# any pair is missing)
patient_divergence_df["ks_min_pair"] = (
    patient_divergence_df[pair_columns].abs().min(axis=1, skipna=False)
)
patient_divergence_df.to_parquet(patient_divergence_path, index=False)
patient_divergence_df.head()


# ## Rank the features

# In[4]:


summary_df = (
    patient_divergence_df.dropna(subset=["ks_min_pair"])
    .groupby("feature", as_index=False)
    .agg(
        median_ks_min_pair=("ks_min_pair", "median"),
        median_ks_meki=("ks_meki", "median"),
        median_ks_staurosporine=("ks_staurosporine", "median"),
        median_ks_meki_vs_staurosporine=("ks_meki_vs_staurosporine", "median"),
        n_patients=("ks_min_pair", "size"),
    )
)
summary_df["Feature_type"] = summary_df["feature"].str.split("_").str[2]
summary_df["family"] = (
    summary_df["feature"]
    .str.replace(r"^(Cell|Cytoplasm|Nuclei)_", "", regex=True)
    .str.replace(r"-[0-9]+-[0-9]+-[0-9]+$", "", regex=True)
)
# rank by the three-group separation, one (the strongest) per feature family,
# intensity features left out. The feature types take turns (the best of each
# type, then the second best of each type, ...), so K, L, and M show a mixture
# of feature types
ranked = (
    summary_df.loc[~summary_df["Feature_type"].isin(EXCLUDED_FEATURE_TYPES)]
    .sort_values("median_ks_min_pair", ascending=False, kind="stable")
    .drop_duplicates("family")
)
ranked = ranked.assign(
    type_rank=ranked.groupby("Feature_type").cumcount() + 1
).sort_values(
    ["type_rank", "median_ks_min_pair"], ascending=[True, False], kind="stable"
)
summary_df["family_rank"] = summary_df["feature"].map(
    pd.Series(np.arange(1, len(ranked) + 1), index=ranked["feature"])
)
# K: the FOCUS_FEATURES first (also shown in L and M), then the top-ranked
# other feature families, TOP_N_FAMILIES features in all
missing_features = set(FOCUS_FEATURES) - set(summary_df["feature"])
assert not missing_features, missing_features
other_features = ranked.loc[~ranked["feature"].isin(FOCUS_FEATURES), "feature"].head(
    TOP_N_FAMILIES - len(FOCUS_FEATURES)
)
k_order = list(FOCUS_FEATURES) + list(other_features)
summary_df["k_order"] = summary_df["feature"].map(
    pd.Series(np.arange(1, len(k_order) + 1), index=k_order)
)
summary_df["shown_in_k"] = summary_df["k_order"].notna()
summary_df["shown_in_l_m"] = summary_df["feature"].isin(FOCUS_FEATURES)
summary_df = summary_df.sort_values(["k_order", "family_rank", "feature"]).reset_index(
    drop=True
)
summary_df.to_parquet(divergence_path, index=False)
summary_df.loc[
    summary_df["shown_in_k"],
    [
        "k_order",
        "family_rank",
        "feature",
        "Feature_type",
        "median_ks_min_pair",
        "median_ks_meki",
        "median_ks_staurosporine",
        "median_ks_meki_vs_staurosporine",
    ],
]
