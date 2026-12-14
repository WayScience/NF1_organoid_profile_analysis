#!/usr/bin/env python
# coding: utf-8

# # How large is the well-to-well variation, and where is it largest?
# `4.test_position_effect.ipynb` tests whether replicate wells differ because of where they sit on the plate. This notebook measures the size of the variation between replicate wells and whether it differs between patients and treatments. **The variation is not adjusted for position:** the residuals are used as they are, also when step 4 recommends a position model, so every variance here is random variation plus any position effect.
#
# **Per stratum** (patient x treatment x dose with `k >= 2` wells), from the replicate residuals `r_w` (well mean minus stratum mean):
#
# - `observed_var = sum_w ||r_w||^2 / (k - 1)` - variance of the well means, summed over features.
# - `sampling_var` - the part of that expected from averaging a finite number of cells (mean over the stratum's wells of `sum_f var_f / n_cells`, from `3.compute_well_profiles.ipynb`).
# - `well_var = observed_var - sampling_var` - the **true well-to-well variance** (can be slightly negative by chance when it is near zero).
# - `well_var_share = well_var / total cell variance` - comparable across strata and with the variance decomposition in module 7 (`19.calculate_well_variance_decomposition.ipynb`).
# - `noise_ratio = observed_var / sampling_var` - about 1 when wells differ only by cell sampling.
# - `well_icc = well_var / (well_var + within-well cell variance)` - share of a cell's variance (beyond its condition) that is shared with its well.
#
# **Comparisons.** Each stratum is one observation. `well_var_share` is heavy-tailed (most strata have 2 wells, so 1 degree of freedom), so every comparison is rank-based: Kruskal-Wallis tests per factor, and a two-way model on the ranks (`rank(well_var_share) ~ patient + treatment_dose`, type-II ANOVA; the Conover-Iman rank transform), so a patient difference is not just a different treatment mix and vice versa. Overall size is summarized by medians. Per-patient and per-treatment medians get bootstrap 95% CIs (resampling strata).
#
# **Cell count check.** Replicate wells often differ in cell count. If wells with more or fewer cells than their replicates deviate more, part of the well-to-well variation is a density effect that could be regressed out with the cell count.

# In[1]:


import pathlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from notebook_init_utils import init_notebook
from scipy import stats
from treatment_model_utils import WELL_COL, get_profile_set

root_dir, in_notebook = init_notebook()


# In[2]:


PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

module_dir = (pathlib.Path(root_dir) / "6.technical_platemap_analysis").resolve(
    strict=True
)
results_dir = module_dir / "results" / PROFILE_SET
residuals_path = (results_dir / "replicate_residuals.parquet").resolve(strict=True)
stratum_variation_path = results_dir / "stratum_variation.parquet"
by_patient_path = results_dir / "variation_by_patient.parquet"
by_treatment_path = results_dir / "variation_by_treatment.parquet"
variation_tests_path = results_dir / "variation_tests.parquet"
cell_count_path = results_dir / "variation_cell_count_check.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
STRATUM_COL = "Metadata_stratum"
TREATMENT_DOSE_COL = "Metadata_treatment_dose"
N_BOOTSTRAP = 2000
RNG_SEED = 0


# In[3]:


residuals_df = pd.read_parquet(residuals_path)
feature_cols = [col for col in residuals_df.columns if not col.startswith("Metadata_")]
residuals_df["Metadata_residual_ss"] = (residuals_df[feature_cols] ** 2).sum(axis=1)
residuals_df["Metadata_within_var"] = (
    residuals_df["Metadata_sampling_var"] * residuals_df["Metadata_n_cells"]
)
total_cell_var = residuals_df["Metadata_total_cell_var"].iat[0]


# ## Well-to-well variance per stratum

# In[4]:


stratum_df = (
    residuals_df.groupby(STRATUM_COL)
    .agg(
        **{
            PATIENT_COL: (PATIENT_COL, "first"),
            TREATMENT_DOSE_COL: (TREATMENT_DOSE_COL, "first"),
            "n_wells": (WELL_COL, "size"),
            "mean_n_cells": ("Metadata_n_cells", "mean"),
            "residual_ss": ("Metadata_residual_ss", "sum"),
            "sampling_var": ("Metadata_sampling_var", "mean"),
            "within_var": ("Metadata_within_var", "mean"),
        }
    )
    .reset_index()
)
stratum_df["df"] = stratum_df["n_wells"] - 1
stratum_df["observed_var"] = stratum_df["residual_ss"] / stratum_df["df"]
stratum_df["well_var"] = stratum_df["observed_var"] - stratum_df["sampling_var"]
stratum_df["well_var_share"] = stratum_df["well_var"] / total_cell_var
stratum_df["noise_ratio"] = stratum_df["observed_var"] / stratum_df["sampling_var"]
stratum_df["well_icc"] = stratum_df["well_var"] / (
    stratum_df["well_var"] + stratum_df["within_var"]
)
stratum_df.to_parquet(stratum_variation_path, index=False)

sign_test_p = stats.binomtest(
    (stratum_df["noise_ratio"] > 1).sum(), len(stratum_df)
).pvalue
print(
    f"{len(stratum_df)} strata; observed variance exceeds cell-sampling noise in "
    f"{(stratum_df['noise_ratio'] > 1).mean():.1%} of them "
    f"(sign test p = {sign_test_p:.2g}); "
    f"median noise ratio {stratum_df['noise_ratio'].median():.2f}"
)
print(
    "Median well-to-well variance (not adjusted for position): "
    f"{stratum_df['well_var_share'].median():.2%} of total cell variance; "
    f"median well ICC {stratum_df['well_icc'].median():.3f}"
)
stratum_df[["well_var_share", "noise_ratio", "well_icc"]].describe().round(4)


# ## Per patient and per treatment + dose
# Median `well_var_share` over strata with a bootstrap 95% CI.

# In[5]:


rng = np.random.default_rng(RNG_SEED)


def summarize(group: pd.DataFrame) -> pd.Series:
    values = group["well_var_share"].to_numpy()
    boot = np.median(
        rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True), axis=1
    )
    return pd.Series(
        {
            "n_strata": len(values),
            "median_well_var_share": np.median(values),
            "ci_low": np.quantile(boot, 0.025),
            "ci_high": np.quantile(boot, 0.975),
            "median_noise_ratio": group["noise_ratio"].median(),
            "median_well_icc": group["well_icc"].median(),
        }
    )


by_patient_df = (
    stratum_df.groupby(PATIENT_COL)
    .apply(summarize, include_groups=False)
    .reset_index()
    .sort_values("median_well_var_share", ascending=False)
)
by_treatment_df = (
    stratum_df.groupby(TREATMENT_DOSE_COL)
    .apply(summarize, include_groups=False)
    .reset_index()
    .sort_values("median_well_var_share", ascending=False)
)
by_patient_df.to_parquet(by_patient_path, index=False)
by_treatment_df.to_parquet(by_treatment_path, index=False)
by_patient_df.round(4)


# In[6]:


by_treatment_df.round(4)


# ## Do patients or treatments differ?

# In[7]:


test_rows = []
for factor in (PATIENT_COL, TREATMENT_DOSE_COL):
    groups = [g["well_var_share"].to_numpy() for _, g in stratum_df.groupby(factor)]
    kw = stats.kruskal(*groups)
    test_rows.append(
        {
            "test": "kruskal_wallis",
            "factor": factor,
            "statistic": kw.statistic,
            "p_value": kw.pvalue,
        }
    )

model = smf.ols(
    f"well_var_share_rank ~ C({PATIENT_COL}) + C({TREATMENT_DOSE_COL})",
    data=stratum_df.assign(well_var_share_rank=stratum_df["well_var_share"].rank()),
).fit()
anova = sm.stats.anova_lm(model, typ=2)
for term, factor in (
    (f"C({PATIENT_COL})", PATIENT_COL),
    (f"C({TREATMENT_DOSE_COL})", TREATMENT_DOSE_COL),
):
    test_rows.append(
        {
            "test": "two_way_rank_type2",
            "factor": factor,
            "statistic": anova.loc[term, "F"],
            "p_value": anova.loc[term, "PR(>F)"],
            # share of the variation in well_var_share each factor explains
            "partial_eta_sq": anova.loc[term, "sum_sq"]
            / (anova.loc[term, "sum_sq"] + anova.loc["Residual", "sum_sq"]),
        }
    )
variation_tests_df = pd.DataFrame(test_rows)
variation_tests_df.to_parquet(variation_tests_path, index=False)
variation_tests_df.round(5)


# ## Cell count check
# Spearman correlation, across strata, of how much the replicates' cell counts differ (standard deviation of `log n_w`) with how much their profiles differ. Each stratum is one observation, because residuals within a stratum depend on each other: in a stratum of two wells, both have the same residual size and the same cell count deviation. The observed variance grows with fewer cells from sampling noise alone, so the same is shown for the noise-corrected `well_var`.
#
# The sizes per well are saved as well: the residual size `||r_w||^2`, and the same minus the part expected from cell sampling. With `v_w` the sampling variance of well `w`, a residual (well mean minus the mean of `k` wells) has a sampling part of `v_w (1 - 2/k) + sum(v) / k^2`.

# In[8]:


log_n = np.log(residuals_df["Metadata_n_cells"])
residuals_df["Metadata_log_n_cells_deviation"] = np.abs(
    log_n - log_n.groupby(residuals_df[STRATUM_COL]).transform("mean")
)
sampling_var = residuals_df["Metadata_sampling_var"]
sampling_by_stratum = sampling_var.groupby(residuals_df[STRATUM_COL])
k = sampling_by_stratum.transform("size")
residuals_df["Metadata_residual_ss_minus_noise"] = residuals_df[
    "Metadata_residual_ss"
] - (sampling_var * (1 - 2 / k) + sampling_by_stratum.transform("sum") / k**2)

log_n_sd = stratum_df[STRATUM_COL].map(log_n.groupby(residuals_df[STRATUM_COL]).std())
cell_count_rows = []
for measure in ("observed_var", "well_var"):
    rho = stats.spearmanr(log_n_sd, stratum_df[measure])
    cell_count_rows.append(
        {
            "measure": measure,
            "n_strata": len(stratum_df),
            "spearman_rho": rho.statistic,
            "p_value": rho.pvalue,
        }
    )
cell_count_df = pd.DataFrame(cell_count_rows)
cell_count_df.to_parquet(cell_count_path, index=False)
residuals_df[
    [
        PATIENT_COL,
        WELL_COL,
        STRATUM_COL,
        "Metadata_n_cells",
        "Metadata_log_n_cells_deviation",
        "Metadata_residual_ss",
        "Metadata_residual_ss_minus_noise",
    ]
].to_parquet(results_dir / "well_residual_sizes.parquet", index=False)
cell_count_df.round(4)
