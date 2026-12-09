#!/usr/bin/env python
# coding: utf-8

# # Figure 3: PCA loadings and baseline (DMSO) feature differences
#
# Calculates the tables behind Figure 3 panels B-E:
#
# 1. **PCA** of three sets of profiles, with the loading of every feature and how much of every component lies between tumor types, between patients of one tumor type, and within patients: the consensus profiles (the same samples and features as the heatmaps), the untreated (DMSO) wells before normalization, and the single cells.
# 2. **Baseline differences**: how untreated (DMSO) organoids differ between tumor types, between patients of the same tumor type, and between wells of the same patient.
# 3. **UMAP of the untreated (DMSO) cells**, from the same features as the baseline part.
#
# The baseline part cannot use the normalized profiles. They are standardized to each patient's own DMSO cells, so every patient's mean DMSO profile is zero. For the same reason, the PCAs of the consensus profiles and of the single cells cannot show baseline differences between patients, only differences in response and spread; the PCA of the DMSO wells can. The baseline part uses the features from before normalization (`4.qc_profiles`), for exactly the cells in the pooled feature-selected profile.
#
# Each patient was imaged on their own plate. Baseline differences between patients therefore include staining and imaging differences between plates.

# In[ ]:


import numpy as np
import pandas as pd
import umap
from notebook_init_utils import init_notebook
from scipy.stats import f_oneway, kruskal
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

root_dir, in_notebook = init_notebook()


# ## Paths and settings

# In[ ]:


profiles_dir = root_dir / "data" / "profiles_3D"
pooled_dir = profiles_dir / "all_patients"
sc_fs_path = (
    pooled_dir / "1.feature_selected_profiles" / "sc_norm_fs_profiles.parquet"
).resolve(strict=True)
consensus_path = (
    pooled_dir / "3.consensus_profiles" / "sc_norm_consensus_from_fs.parquet"
).resolve(strict=True)

results_dir = root_dir / "figures" / "assembled_figure_3" / "results"
results_dir.mkdir(parents=True, exist_ok=True)
pca_scores_path = results_dir / "pca_scores.parquet"
baseline_pca_scores_path = results_dir / "baseline_pca_scores.parquet"
sc_pca_scores_path = results_dir / "sc_pca_scores.parquet"
dmso_umap_path = results_dir / "dmso_umap.parquet"
pca_drivers_path = results_dir / "pca_drivers.parquet"
pca_loadings_path = results_dir / "pca_loadings.parquet"
baseline_patient_means_path = results_dir / "baseline_patient_means.parquet"
baseline_variance_path = results_dir / "baseline_variance_components.parquet"
baseline_within_type_path = results_dir / "baseline_within_tumor_type.parquet"

PATIENT = "Metadata_Biology_PatientTumor"
TUMOR_TYPE = "Metadata_Biology_TumorType"
TREATMENT = "Metadata_Experiment_Treatment"
WELL = "Metadata_Experiment_Well"
CELL_KEYS = [PATIENT, "Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID"]
DEBRIS_FLAG = "Metadata_cqc_debris"
# a separate analysis, excluded everywhere (as in 1.EDA)
EXCLUDED_PATIENT = "NF0037_T1_CQ1"
N_COMPONENTS = 10
# single cells: scaled feature values are limited to this many SD, because a few cells have
# values of hundreds of SD that would otherwise define components
SC_CLIP_SD = 5
# as in 1.EDA/0.generate_umap, so that the DMSO UMAP and the UMAP of all cells compare
UMAP_SETTINGS = {
    "n_neighbors": 50,
    "min_dist": 0.0,
    "metric": "cosine",
    "repulsion_strength": 2,
}
N_PERMUTATIONS = 9999
SEED = 0


# ## Load the cells that passed QC

# In[ ]:


cells = pd.read_parquet(sc_fs_path)
if DEBRIS_FLAG not in cells.columns:
    raise ValueError(
        f"The pooled single-cell profiles have no {DEBRIS_FLAG} column, so they are from "
        "before the debris filter. Update data/ with 0.download_data first."
    )
feature_columns = [c for c in cells.columns if not c.startswith("Metadata_")]
cells = cells[cells[PATIENT] != EXCLUDED_PATIENT]
sc_features = cells[CELL_KEYS + feature_columns].dropna(subset=feature_columns)
cells = cells[CELL_KEYS + [TUMOR_TYPE, TREATMENT, DEBRIS_FLAG]]
if cells.duplicated(CELL_KEYS).any():
    raise ValueError("Cells are not unique by patient, well-FOV and object ID.")
tumor_types = cells.drop_duplicates(PATIENT).set_index(PATIENT)[TUMOR_TYPE]

# patients whose cells have no debris flag were never filtered
unfiltered = cells.groupby(PATIENT)[DEBRIS_FLAG].apply(lambda flag: flag.isna().all())
print("Patients without the debris filter:", list(unfiltered[unfiltered].index))


# ## Helpers
# `nested_variance` gives the nested variance components of every column: between tumor types, between patients of one tumor type, and within patients. Raw sums of squares would favour the patient level by chance, because it has more groups than the tumor-type level. The components (method of moments, negative estimates set to zero) correct for the number of groups and samples.
#
# `run_pca` adds a test of tumor type for every component. The patient is the replicate: the F statistic of the patients' mean scores between tumor types is compared with those after shuffling the tumor types over the patients (Benjamini-Hochberg corrected over the components of one PCA).

# In[ ]:


def nested_variance(values: pd.DataFrame, patient: np.ndarray) -> pd.DataFrame:
    """Shares (summing to 1) of each column's variance per level of the nested design."""
    values = values.reset_index(drop=True)
    values = values - values.mean()
    patient = pd.Series(np.asarray(patient))
    type_means = values.groupby(patient.map(tumor_types)).transform("mean")
    patient_means = values.groupby(patient).transform("mean")
    n = len(values)
    n_per_patient = patient.value_counts()
    patient_type = n_per_patient.index.map(tumor_types)
    n_per_type = n_per_patient.groupby(patient_type).sum()
    n_patients, n_types = len(n_per_patient), len(n_per_type)

    ms_type = (type_means**2).sum() / (n_types - 1)
    ms_patient = ((patient_means - type_means) ** 2).sum() / (n_patients - n_types)
    ms_within = ((values - patient_means) ** 2).sum() / (n - n_patients)

    # expected mean squares of an unbalanced nested design
    patient_sq_by_type = (n_per_patient**2).groupby(patient_type).sum() / n_per_type
    patient_sq_total = (n_per_patient**2).sum() / n
    k_patient = (n - patient_sq_by_type.sum()) / (n_patients - n_types)
    k_patient_in_type = (patient_sq_by_type.sum() - patient_sq_total) / (n_types - 1)
    k_type = (n - (n_per_type**2).sum() / n) / (n_types - 1)

    var_patient = ((ms_patient - ms_within) / k_patient).clip(lower=0)
    var_type = ((ms_type - ms_within - k_patient_in_type * var_patient) / k_type).clip(
        lower=0
    )
    shares = pd.DataFrame(
        {"tumor_type": var_type, "patient": var_patient, "within_patient": ms_within}
    )
    return shares.div(shares.sum(axis=1), axis=0)


def tumor_type_p_values(scores: pd.DataFrame, patient: np.ndarray) -> np.ndarray:
    """Permutation p-value of tumor type for each column, with patients as replicates."""
    means = scores.groupby(np.asarray(patient)).mean()
    types = means.index.map(tumor_types).to_numpy()
    rng = np.random.default_rng(SEED)

    def f_statistic(labels):
        groups = [means.to_numpy()[labels == t] for t in np.unique(types)]
        return f_oneway(*groups, axis=0).statistic

    observed = f_statistic(types)
    shuffled = np.array(
        [f_statistic(rng.permutation(types)) for _ in range(N_PERMUTATIONS)]
    )
    # the tolerance counts a shuffle that only renames the groups as a tie
    return (1 + (shuffled >= observed * (1 - 1e-9)).sum(axis=0)) / (1 + N_PERMUTATIONS)


def run_pca(profile: str, scaled: np.ndarray, features: list, patient: np.ndarray):
    """PCA of samples x features (features scaled to unit variance). Returns the scores, the
    loadings (correlation of each feature with each component, so -1 to 1) and the table
    of what each component separates."""
    pca = PCA(n_components=N_COMPONENTS, svd_solver="full")
    components = [f"PC{i + 1}" for i in range(N_COMPONENTS)]
    scores = pd.DataFrame(pca.fit_transform(scaled), columns=components)
    correlations = (
        pca.components_.T
        * scores.std(ddof=0).to_numpy()
        / np.std(scaled, axis=0)[:, None]
    )
    loadings = (
        pd.DataFrame(correlations, index=features, columns=components)
        .rename_axis("feature")
        .reset_index()
        .melt(id_vars="feature", var_name="component", value_name="loading")
        .assign(profile=profile)
    )
    drivers = nested_variance(scores, patient).rename_axis("component").reset_index()
    drivers.insert(0, "profile", profile)
    drivers["explained_variance_ratio"] = pca.explained_variance_ratio_
    drivers["tumor_type_p"] = tumor_type_p_values(scores, patient)
    drivers["tumor_type_p_adj_bh"] = multipletests(
        drivers["tumor_type_p"], method="fdr_bh"
    )[1]
    print(drivers.round(3).to_string())
    return scores, loadings, drivers


# ## PCA of the consensus profiles
# Features are scaled to unit variance first. Otherwise a few ER intensity features, whose variance is many times that of a typical feature, would define the components. The loading saved is the correlation between the feature and the component, so it runs from -1 to 1 and compares across components.

# In[ ]:


consensus = pd.read_parquet(consensus_path)
consensus = consensus[
    (consensus[PATIENT] != EXCLUDED_PATIENT) & consensus[TREATMENT].notna()
].dropna(subset=feature_columns)

consensus_scores, consensus_loadings, consensus_drivers = run_pca(
    "consensus",
    StandardScaler().fit_transform(consensus[feature_columns]),
    feature_columns,
    consensus[PATIENT].to_numpy(),
)
pca_scores = pd.concat(
    [
        consensus[[c for c in consensus if c.startswith("Metadata_")]].reset_index(
            drop=True
        ),
        consensus_scores,
    ],
    axis=1,
)
pca_scores[TUMOR_TYPE] = pca_scores[PATIENT].map(tumor_types)
pca_scores.to_parquet(pca_scores_path, index=False)


# ## Baseline: DMSO well medians of the features before normalization
# The well is the replicate: each well is the median of its cells, then each feature is z-scored across all DMSO wells so that features share one scale.

# In[ ]:


dmso_cells = cells.loc[cells[TREATMENT] == "DMSO", CELL_KEYS]
raw_dmso = pd.concat(
    [
        pd.read_parquet(
            profiles_dir / patient / "4.qc_profiles" / "sc_flagged_outliers.parquet",
            columns=CELL_KEYS + [WELL] + feature_columns,
        )
        .dropna(subset=CELL_KEYS)  # rows without metadata match no cell
        .merge(patient_cells, on=CELL_KEYS, validate="one_to_one")
        for patient, patient_cells in dmso_cells.groupby(PATIENT)
    ],
    ignore_index=True,
)
if len(raw_dmso) != len(dmso_cells):
    raise ValueError(
        f"Only {len(raw_dmso)} of {len(dmso_cells)} DMSO cells were found in 4.qc_profiles."
    )

wells = raw_dmso.groupby([PATIENT, WELL])[feature_columns].median().astype(float)
wells = wells.dropna(axis=1)
wells = wells.loc[:, wells.std() > 0]
baseline_features = list(wells.columns)
wells = (wells - wells.mean()) / wells.std(ddof=0)
well_patient = wells.index.get_level_values(PATIENT)
well_tumor_type = well_patient.map(tumor_types)
print(f"{len(wells)} DMSO wells, {len(baseline_features)} features")

patient_means = wells.groupby(level=PATIENT).mean()
(
    patient_means.rename_axis("feature", axis=1)
    .stack()
    .rename("mean_z")
    .reset_index()
    .assign(
        **{
            TUMOR_TYPE: lambda df: df[PATIENT].map(tumor_types),
            "n_wells": lambda df: df[PATIENT].map(well_patient.value_counts()),
        }
    )
    .to_parquet(baseline_patient_means_path, index=False)
)


# ## Baseline variance components
# For each feature: between tumor types, between patients of one tumor type, and between wells of one patient.

# In[ ]:


variance = nested_variance(wells, well_patient).rename(
    columns={"within_patient": "well"}
)
variance.rename_axis("feature").reset_index().to_parquet(
    baseline_variance_path, index=False
)
print(variance.median().round(3))


# ## PCA of the DMSO wells
# The wells are from before normalization, so this PCA shows what separates untreated organoids.

# In[ ]:


baseline_scores, baseline_loadings, baseline_drivers = run_pca(
    "baseline_wells", wells.to_numpy(), baseline_features, well_patient.to_numpy()
)
baseline_scores = pd.concat(
    [wells.index.to_frame(index=False), baseline_scores], axis=1
)
baseline_scores[TUMOR_TYPE] = baseline_scores[PATIENT].map(tumor_types)
baseline_scores.to_parquet(baseline_pca_scores_path, index=False)


# ## UMAP of the DMSO cells
# One UMAP of the untreated cells only, from the features before normalization, so that it shows how patients and tumor types differ at baseline. Features are scaled over all DMSO cells and limited to `SC_CLIP_SD`, as for the PCA of the single cells.

# In[ ]:


umap_cells = raw_dmso.dropna(subset=feature_columns)
dmso_scaled = StandardScaler().fit_transform(umap_cells[feature_columns].astype(float))
dmso_embedding = umap.UMAP(**UMAP_SETTINGS, random_state=SEED).fit_transform(
    np.clip(dmso_scaled, -SC_CLIP_SD, SC_CLIP_SD)
)
dmso_umap = umap_cells[CELL_KEYS + [WELL]].reset_index(drop=True)
dmso_umap[["UMAP1", "UMAP2"]] = dmso_embedding
dmso_umap[TUMOR_TYPE] = dmso_umap[PATIENT].map(tumor_types)
dmso_umap.to_parquet(dmso_umap_path, index=False)
print(f"{len(dmso_umap)} of {len(raw_dmso)} DMSO cells in the UMAP")


# ## PCA of the single cells
# All treatments. The scores place the crops of panel D.

# In[ ]:


sc_scaled = StandardScaler().fit_transform(sc_features[feature_columns])
sc_scores, sc_loadings, sc_drivers = run_pca(
    "single_cells",
    np.clip(sc_scaled, -SC_CLIP_SD, SC_CLIP_SD),
    feature_columns,
    sc_features[PATIENT].to_numpy(),
)
sc_scores = pd.concat(
    [sc_features[CELL_KEYS].reset_index(drop=True), sc_scores], axis=1
)
sc_scores[TUMOR_TYPE] = sc_scores[PATIENT].map(tumor_types)
sc_scores.to_parquet(sc_pca_scores_path, index=False)

pd.concat([consensus_loadings, baseline_loadings, sc_loadings]).to_parquet(
    pca_loadings_path, index=False
)
pd.concat([consensus_drivers, baseline_drivers, sc_drivers]).to_parquet(
    pca_drivers_path, index=False
)


# ## Baseline differences between the patients of each tumor type
# For each tumor type and feature: a Kruskal-Wallis test between its patients (wells as replicates, Benjamini-Hochberg corrected over all features and tumor types) and the largest difference between two patient means, in SD.

# In[ ]:


within_type = []
for tumor_type in sorted(tumor_types.unique()):
    patients = sorted(tumor_types.index[tumor_types == tumor_type])
    groups = [wells.xs(patient, level=PATIENT).to_numpy() for patient in patients]
    # a feature with one value in all wells of the tumor type cannot differ: p = 1
    varies = np.ptp(np.vstack(groups), axis=0) > 0
    p_values = np.ones(len(baseline_features))
    p_values[varies] = kruskal(*[g[:, varies] for g in groups], axis=0).pvalue
    within_type.append(
        pd.DataFrame(
            {
                TUMOR_TYPE: tumor_type,
                "feature": baseline_features,
                "n_patients": len(patients),
                "max_difference": np.ptp(
                    patient_means.loc[patients].to_numpy(), axis=0
                ),
                "p_value": p_values,
            }
        )
    )
within_type = pd.concat(within_type, ignore_index=True)
within_type["p_adj_bh"] = multipletests(within_type["p_value"], method="fdr_bh")[1]
within_type.to_parquet(baseline_within_type_path, index=False)
print(
    within_type.assign(significant=within_type["p_adj_bh"] < 0.05)
    .groupby(TUMOR_TYPE)[["significant", "max_difference"]]
    .agg({"significant": "mean", "max_difference": "median"})
    .round(3)
)
