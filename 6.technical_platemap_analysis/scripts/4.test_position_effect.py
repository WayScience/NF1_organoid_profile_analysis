#!/usr/bin/env python
# coding: utf-8

# # Is there a position effect on the plate?
# Works on **replicate residuals** (`3.compute_well_profiles.ipynb`): a well's mean profile minus the mean of the wells of its stratum (patient x treatment x dose). Only strata with >= 2 wells are used. A residual is what is left of a well once its patient, treatment, and dose are removed - replicate-well variation plus cell-sampling noise.
#
# Three tests. The first two use a **sign-flip null: all residuals of a stratum are multiplied by one random sign** (`N_PERMUTATIONS` times). Replicate wells are not exchangeable: a well with fewer cells has a noisier mean, so shuffling wells would move its sampling variance to another position. Flipping a whole stratum keeps every well's variance, and the correlation between replicates, in place. It only assumes that, without a position effect, a stratum's residuals are as likely as their mirror image (errors symmetric around zero) and that strata are independent. For strata of two wells it is the same as swapping the wells:
#
# 1. **Position models, per plate and pooled.** The residuals are regressed on positional covariates, centered within stratum (the within-stratum estimator, since residuals are centered the same way). The statistic is the share of residual variance (summed over features) explained. Models:
#    - `edge`: outer ring of the wells used on the plate vs. inner wells
#    - `gradient`: linear in row and column
#    - `quadratic`: row, column, their squares and product (edge-to-center bowls and saddles)
#    - `row_col`: a separate effect for every row and every column
#
#    The pooled test fits one shared effect across all plates (they have the same layout).
# 2. **Spatial autocorrelation, per plate.** Mean correlation (across features) between the residuals of adjacent wells (rook neighbors). A position effect that is smooth but not captured by the models above still makes neighbors alike.
# 3. **Reproducibility across plates (leave-one-plate-out).** Each model's shared effect is fit on 11 plates and used to predict the held-out plate's residuals. CV R2 > 0 means the position effect generalizes to a new plate, which is what regressing it out requires.
#
# Outputs (parquet): the tests, the leave-one-plate-out scores, the fitted position effect per well and feature for the recommended model, and position-corrected cell profiles.

# In[1]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from statsmodels.stats.multitest import multipletests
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
well_profiles_path = (results_dir / "well_profiles.parquet").resolve(strict=True)
model_tests_path = results_dir / "position_model_tests.parquet"
autocorrelation_path = results_dir / "position_autocorrelation_tests.parquet"
lopo_path = results_dir / "position_leave_one_plate_out.parquet"
residuals_path = results_dir / "replicate_residuals.parquet"
effects_path = results_dir / "position_effects.parquet"
corrected_profiles_path = results_dir / "position_corrected_profiles.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
PLATE_COL = "Metadata_Experiment_PlateID"
STRATUM_COL = "Metadata_stratum"
N_PERMUTATIONS = 1000
FDR_ALPHA = 0.05
RNG_SEED = 0
MODELS = ("edge", "gradient", "quadratic", "row_col")


# In[3]:


well_df = pd.read_parquet(well_profiles_path)
feature_cols = [col for col in well_df.columns if not col.startswith("Metadata_")]
well_df = well_df[well_df["Metadata_n_replicate_wells"] >= 2].reset_index(drop=True)
well_df[PLATE_COL] = well_df[PLATE_COL].astype(str)

# replicate residual: well mean minus the mean of its stratum's wells
means = well_df[feature_cols].to_numpy()
stratum_means = well_df.groupby(STRATUM_COL)[feature_cols].transform("mean").to_numpy()
R = means - stratum_means
print(
    f"{len(well_df)} replicate wells in {well_df[STRATUM_COL].nunique()} strata on "
    f"{well_df[PLATE_COL].nunique()} plates"
)
pd.concat(
    [
        well_df.drop(columns=feature_cols),
        pd.DataFrame(R, columns=feature_cols),
    ],
    axis=1,
).to_parquet(residuals_path, index=False)


# ## Positional covariates
# Row and column are centered on the middle of a 96-well plate (row 4.5, column 6.5) so the quadratic terms are bowls around the plate center.

# In[4]:


def design(wells: pd.DataFrame, model: str) -> np.ndarray:
    """Positional covariates (uncentered) for each well."""
    row = wells["Metadata_row"].to_numpy(dtype=float) - 4.5
    col = wells["Metadata_col"].to_numpy(dtype=float) - 6.5
    if model == "edge":
        return wells[["Metadata_edge"]].to_numpy(dtype=float)
    if model == "gradient":
        return np.column_stack([row, col])
    if model == "quadratic":
        return np.column_stack([row, col, row**2, col**2, row * col])
    if model == "row_col":
        dummies = pd.get_dummies(
            wells[["Metadata_row", "Metadata_col"]].astype(str), drop_first=True
        )
        return dummies.to_numpy(dtype=float)
    raise ValueError(f"Unknown model {model!r}")


def center_within(X: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Subtract each stratum's mean (the within-stratum estimator)."""
    return X - pd.DataFrame(X).groupby(strata).transform("mean").to_numpy()


def explained_share(Xc: np.ndarray, R_: np.ndarray) -> float:
    """Share of the residuals' total variance explained by a least-squares fit."""
    fitted = Xc @ np.linalg.lstsq(Xc, R_, rcond=None)[0]
    return float((fitted**2).sum() / (R_**2).sum())


def stratum_sign_flips(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random sign per stratum, as a column with a row per well.

    Keeps each well's own sampling variance, unlike shuffling the wells.
    """
    codes, uniques = pd.factorize(strata)
    return rng.choice([-1.0, 1.0], size=len(uniques))[codes][:, None]


# ## 1. Position models, per plate and pooled

# In[5]:


rng = np.random.default_rng(RNG_SEED)
test_rows = []
scopes = [
    (plate, well_df[PLATE_COL] == plate)
    for plate in sorted(well_df[PLATE_COL].unique())
]
scopes.append(("all_plates", pd.Series(True, index=well_df.index)))

for scope, mask in scopes:
    wells = well_df[mask]
    strata = wells[STRATUM_COL].to_numpy()
    R_scope = R[mask.to_numpy()]
    for model in MODELS:
        Xc = center_within(design(wells, model), strata)
        Xc = Xc[
            :, np.abs(Xc).sum(axis=0) > 1e-12
        ]  # drop covariates constant within every stratum
        if Xc.shape[1] == 0:
            continue
        observed = explained_share(Xc, R_scope)
        null = np.array(
            [
                explained_share(Xc, R_scope * stratum_sign_flips(strata, rng))
                for _ in range(N_PERMUTATIONS)
            ]
        )
        test_rows.append(
            {
                "scope": scope,
                "model": model,
                "n_wells": len(wells),
                "n_covariates": Xc.shape[1],
                "explained_share": observed,
                "null_mean_explained_share": null.mean(),
                "excess_explained_share": observed - null.mean(),
                "z_score": (observed - null.mean()) / null.std(),
                "p_value": (1 + (null >= observed).sum()) / (1 + N_PERMUTATIONS),
            }
        )
model_tests_df = pd.DataFrame(test_rows)
per_plate = model_tests_df["scope"] != "all_plates"
model_tests_df.loc[per_plate, "q_value"] = multipletests(
    model_tests_df.loc[per_plate, "p_value"], method="fdr_bh"
)[1]
model_tests_df.loc[~per_plate, "q_value"] = multipletests(
    model_tests_df.loc[~per_plate, "p_value"], method="fdr_bh"
)[1]
model_tests_df.to_parquet(model_tests_path, index=False)

print("Pooled (shared across plates):")
print(model_tests_df[~per_plate].round(4).to_string(index=False))
print(
    f"\nPer plate: plates with a significant position model (BH q < {FDR_ALPHA}): "
    f"{model_tests_df[per_plate].groupby('scope')['q_value'].min().lt(FDR_ALPHA).sum()} "
    f"of {model_tests_df.loc[per_plate, 'scope'].nunique()}"
)
model_tests_df[per_plate].pivot(index="scope", columns="model", values="q_value").round(
    3
)


# ## 2. Spatial autocorrelation of residuals, per plate
# Neighbors are wells sharing an edge (rook adjacency) on the same plate. The statistic is the mean Pearson correlation (across features) between neighbors' residuals. Flipping whole strata leaves the correlation between replicates of a stratum unchanged (it is negative, as their residuals sum to zero), so the null accounts for neighboring replicates and the test rests on neighbors from different strata.

# In[6]:


def neighbor_correlation(R_: np.ndarray, pairs: np.ndarray) -> float:
    Z = R_ - R_.mean(axis=1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    return float((Z[pairs[:, 0]] * Z[pairs[:, 1]]).sum(axis=1).mean())


autocorrelation_rows = []
for plate in sorted(well_df[PLATE_COL].unique()):
    mask = (well_df[PLATE_COL] == plate).to_numpy()
    wells = well_df[mask]
    rows, cols = wells["Metadata_row"].to_numpy(), wells["Metadata_col"].to_numpy()
    i, j = np.triu_indices(len(wells), k=1)
    adjacent = (np.abs(rows[i] - rows[j]) + np.abs(cols[i] - cols[j])) == 1
    pairs = np.column_stack([i[adjacent], j[adjacent]])
    R_plate, strata = R[mask], wells[STRATUM_COL].to_numpy()
    observed = neighbor_correlation(R_plate, pairs)
    null = np.array(
        [
            neighbor_correlation(R_plate * stratum_sign_flips(strata, rng), pairs)
            for _ in range(N_PERMUTATIONS)
        ]
    )
    autocorrelation_rows.append(
        {
            "scope": plate,
            PATIENT_COL: wells[PATIENT_COL].iat[0],
            "n_neighbor_pairs": len(pairs),
            "neighbor_correlation": observed,
            "null_mean": null.mean(),
            "z_score": (observed - null.mean()) / null.std(),
            "p_value": (1 + (null >= observed).sum()) / (1 + N_PERMUTATIONS),
        }
    )
autocorrelation_df = pd.DataFrame(autocorrelation_rows)
autocorrelation_df["q_value"] = multipletests(
    autocorrelation_df["p_value"], method="fdr_bh"
)[1]
autocorrelation_df.to_parquet(autocorrelation_path, index=False)
autocorrelation_df.round(4)


# ## 3. Does a shared position effect predict a new plate?
# For each model and held-out plate: fit the shared effect on the other plates' residuals, predict the held-out plate's residuals from its positions. `cv_r2 = 1 - SS(residual - prediction) / SS(residual)`, summed over features. An effect that only fits noise gives `cv_r2 < 0`.

# In[7]:


lopo_rows = []
plates = sorted(well_df[PLATE_COL].unique())
for model in MODELS:
    X_all = design(well_df, model)
    Xc_all = center_within(X_all, well_df[STRATUM_COL].to_numpy())
    for plate in plates:
        held_out = (well_df[PLATE_COL] == plate).to_numpy()
        B = np.linalg.lstsq(Xc_all[~held_out], R[~held_out], rcond=None)[0]
        prediction = Xc_all[held_out] @ B
        lopo_rows.append(
            {
                "model": model,
                "held_out_plate": plate,
                PATIENT_COL: well_df.loc[held_out, PATIENT_COL].iat[0],
                "cv_r2": 1
                - ((R[held_out] - prediction) ** 2).sum() / (R[held_out] ** 2).sum(),
            }
        )
lopo_df = pd.DataFrame(lopo_rows)
lopo_df.to_parquet(lopo_path, index=False)
lopo_summary = lopo_df.groupby("model")["cv_r2"].agg(
    ["mean", "median", lambda s: (s > 0).sum()]
)
lopo_summary.columns = ["mean_cv_r2", "median_cv_r2", "n_plates_cv_r2_gt_0"]
lopo_summary


# ## Recommended position model and correction
# The recommended model is the one with the highest mean leave-one-plate-out R2, **if** that is above 0, it improves the prediction of a majority of held-out plates (`cv_r2 > 0`), and its pooled sign-flip test is significant; otherwise there is no reproducible position effect and none is recommended (step 5 then treats well-to-well variation as random, `5.quantify_well_variation.ipynb`).
#
# The position effect of a well is `(x_well - x_plate_mean) @ B`, with `B` fit on all plates' replicate residuals (shared effect) and `x` the model's covariates. To regress it out, subtract a well's effect from each of its cells' features. The effects table (one row per well, one column per feature) is saved for every model, labeled with the recommended one; corrected cell profiles are written only for a recommended model.

# In[8]:


# a model without a pooled test has no q-value (NaN) and is never recommended
pooled_q_values = (
    model_tests_df[~per_plate].set_index("model")["q_value"].reindex(lopo_summary.index)
)
candidates = lopo_summary[
    (lopo_summary["mean_cv_r2"] > 0)
    & (lopo_summary["n_plates_cv_r2_gt_0"] > len(plates) / 2)
    & (pooled_q_values < FDR_ALPHA)
]
recommended_model = candidates["mean_cv_r2"].idxmax() if len(candidates) else None
print(f"Recommended position model: {recommended_model}")

# effects for every well (including unreplicated ones), from the shared fit
all_wells_df = pd.read_parquet(well_profiles_path)
all_wells_df[PLATE_COL] = all_wells_df[PLATE_COL].astype(str)
effect_frames = []
for model in MODELS:
    Xc_fit = center_within(design(well_df, model), well_df[STRATUM_COL].to_numpy())
    B = np.linalg.lstsq(Xc_fit, R, rcond=None)[0]
    if model == "row_col":
        # dummy columns must line up between the fit and all wells
        fit_cols = pd.get_dummies(
            well_df[["Metadata_row", "Metadata_col"]].astype(str), drop_first=True
        ).columns
        X_wells = (
            pd.get_dummies(all_wells_df[["Metadata_row", "Metadata_col"]].astype(str))
            .reindex(columns=fit_cols, fill_value=0)
            .to_numpy(dtype=float)
        )
    else:
        X_wells = design(all_wells_df, model)
    X_wells = (
        X_wells
        - pd.DataFrame(X_wells)
        .groupby(all_wells_df[PLATE_COL].to_numpy())
        .transform("mean")
        .to_numpy()
    )
    effect_frames.append(
        pd.concat(
            [
                all_wells_df[
                    [PLATE_COL, PATIENT_COL, WELL_COL, "Metadata_row", "Metadata_col"]
                ],
                pd.DataFrame(X_wells @ B, columns=feature_cols),
            ],
            axis=1,
        ).assign(
            Metadata_position_model=model,
            Metadata_recommended=model == recommended_model,
        )
    )
effects_df = pd.concat(effect_frames, ignore_index=True)
effects_df.to_parquet(effects_path, index=False)

if recommended_model is not None:
    df = load_profiles(pathlib.Path(root_dir), PROFILE_SET)
    df = filter_profile_rows(df, PROFILE_SET)
    df = df[df[WELL_COL].notna()].copy()
    df["_plate"] = df[PLATE_COL].astype(str)
    effects = effects_df[
        effects_df["Metadata_position_model"] == recommended_model
    ].set_index([PLATE_COL, WELL_COL])[feature_cols]
    keys = pd.MultiIndex.from_arrays([df["_plate"], df[WELL_COL]])
    has_effect = keys.isin(effects.index)
    df = df[has_effect]
    df[feature_cols] = (
        df[feature_cols].to_numpy() - effects.loc[keys[has_effect]].to_numpy()
    )
    df.drop(columns="_plate").to_parquet(corrected_profiles_path, index=False)
    print(f"Wrote position-corrected profiles for {len(df)} cells")
else:
    # remove corrected profiles left by an earlier run with a recommended model
    corrected_profiles_path.unlink(missing_ok=True)
    print("No reproducible position effect - no corrected profiles written")
