#!/usr/bin/env python
# coding: utf-8

# # mAP against every treatment-dose as the reference
#
# Scores how consistently each treatment-dose retrieves its own replicates
# against every other treatment-dose as the reference, including DMSO
# (negative control) and Digoxin and Staurosporine (positive controls, the
# two most lethal treatments).
# Uses the same mAP calculation as `2.2d_vs_3d_analysis` notebook 4, with
# all patients pooled (inter-patient); only the reference group changes.
# Notebook 18 plots the DMSO mAP against each positive-control mAP, and the
# full treatment-dose by treatment-dose mAP heatmaps.
#

# In[1]:


import logging
import pathlib
import warnings
from typing import Union

import numpy as np
import pandas as pd
from copairs import map
from copairs.matching import assign_reference_index
from notebook_init_utils.notebook_init_utils import init_notebook
from tqdm.std import TqdmExperimentalWarning

warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)

logging.getLogger("copairs").setLevel(logging.WARNING)

root_dir, in_notebook = init_notebook()
if in_notebook:
    import tqdm.notebook as tqdm
else:
    import tqdm


# In[ ]:


REFERENCE_COL = "reference_index"
PATIENT_COL = "Metadata_patient"

# In[3]:


path_2d_organoid = pathlib.Path(
    f"{root_dir}/data/profiles_2D/all_patients/max_projection/organoid_agg_profiles.parquet"
).resolve(strict=True)
path_2d_sc = pathlib.Path(
    f"{root_dir}/data/profiles_2D/all_patients/max_projection/sc_agg_profiles.parquet"
).resolve(strict=True)
dir_3d_agg = pathlib.Path(
    f"{root_dir}/data/profiles_3D/all_patients/2.aggregated_profiles"
).resolve(strict=True)

# (label, slug, path) for every profile type in the 2D + 3D combinatorics
profile_types = [
    ("2D Organoid", "2D_organoid", path_2d_organoid),
    ("2D Single-cell", "2D_sc", path_2d_sc),
    (
        "3D Organoid - Handcrafted",
        "3D_organoid_handcrafted",
        dir_3d_agg / "organoid_norm_agg_from_norm.parquet",
    ),
    (
        "3D Organoid - DL (SAM-Med3D)",
        "3D_organoid_sammed",
        dir_3d_agg / "sammed_organoid_norm_agg_from_norm.parquet",
    ),
    (
        "3D Single-cell - Handcrafted",
        "3D_sc_handcrafted",
        dir_3d_agg / "sc_norm_agg_from_norm.parquet",
    ),
    (
        "3D Single-cell - DL (SAM-Med3D)",
        "3D_sc_sammed",
        dir_3d_agg / "sammed_sc_norm_agg_from_norm.parquet",
    ),
    (
        "3D Single-cell - Nucleocentric DL (SAM-Med3D)",
        "3D_sc_sammed_nucleocentric",
        dir_3d_agg / "sammed_nucleocentric_norm_agg_from_norm.parquet",
    ),
    (
        "3D Single-cell - Nucleocentric DL (MorphEM)",
        "3D_sc_nucleocentric_morphem",
        dir_3d_agg / "nucleocentric_morphem_norm_agg_from_norm.parquet",
    ),
]

# (label, slug, path) for every profile type in the 2D + 3D combinatorics
profile_types = [
    ("2D Organoid", "2D_organoid", path_2d_organoid),
    ("2D Single-cell", "2D_sc", path_2d_sc),
]
for _label, _slug, _stem in base_3d_profile_types:
    for _mode in MODES:
        profile_types.append(
            (
                f"{_label} ({MODE_LABELS[_mode]})",
                f"{_slug}_{_mode}",
                dir_3d_agg / f"{_stem}_{_mode}.parquet",
            )
        )

results_dir = pathlib.Path(
    f"{root_dir}/1.EDA/results/mAP_vs_positive_controls"
).resolve()
results_dir.mkdir(parents=True, exist_ok=True)


def convert_2d_metadata_to_3d_metadata_style(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize 2D/3D metadata column names and derive analysis columns.

    The 3D pipeline's naming convention (Metadata_Biology_PatientTumor,
    Metadata_Experiment_{Well,Treatment,Dose}) is the canonical one; 2D data
    is renamed up to match it here rather than the other way around.
    """
    if "Metadata_patient_tumor" in df.columns:
        df = df.rename(
            columns={
                "Metadata_patient_tumor": "Metadata_Biology_PatientTumor",
                "Metadata_Well": "Metadata_Experiment_Well",
                "Metadata_treatment": "Metadata_Experiment_Treatment",
                "Metadata_dose": "Metadata_Experiment_Dose",
            }
        )
    # Keep the full patient_tumor value: some patients (e.g. NF0014) have multiple
    # tumor samples, so stripping to bare patient would merge distinct tumors together.
    df["Metadata_patient"] = df["Metadata_Biology_PatientTumor"]
    # Drop rows with no treatment recorded (e.g. failed wells with all-NaN
    # experiment metadata) rather than letting NaN propagate into
    # Metadata_treatment_dose and break downstream sorting/grouping.
    df = df.dropna(subset=["Metadata_Experiment_Treatment"]).reset_index(drop=True)
    df["Metadata_treatment_dose"] = (
        df["Metadata_Experiment_Treatment"]
        + "_"
        + df["Metadata_Experiment_Dose"].fillna(0).astype(float).astype(int).astype(str)
    )
    return df


def load_and_harmonize(path: pathlib.Path) -> pd.DataFrame:
    """Load a profile parquet and harmonize its metadata columns."""
    return convert_2d_metadata_to_3d_metadata_style(pd.read_parquet(path))


# In[4]:


def calculate_mAP(
    df: pd.DataFrame,
    metadata_columns: list,
    col_for_reference: str = "Metadata_Experiment_Treatment",
    reference_group: str = "DMSO",
) -> Union[None, pd.DataFrame]:
    """
    Calculate mean Average Precision (mAP) for a given DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the profiles and metadata.
    metadata_columns : list
        List of metadata columns to be used for grouping.
    col_for_reference : str
        Column name to be used for reference profiles.
    reference_group : str
        The value in col_for_reference that indicates reference profiles.

    Returns
    ----------
    Union[None, pd.DataFrame]
        DataFrame with mAP results, or None if calculation fails.
    """
    df = assign_reference_index(
        df,
        f"{col_for_reference} == '{reference_group}'",
        reference_col=REFERENCE_COL,
        default_value=-1,
    )
    feature_cols = [
        col
        for col in df.columns
        if not col.startswith("Metadata_") and col != REFERENCE_COL
    ]
    df = df.drop(columns=[col for col in feature_cols if df[col].isna().any()])
    metadata_columns_with_ref = metadata_columns + [REFERENCE_COL]
    metadata = df[metadata_columns_with_ref]
    profiles = df.drop(columns=metadata_columns_with_ref).values

    pos_sameby = [col_for_reference, REFERENCE_COL]
    pos_diffby = []
    neg_sameby = []
    neg_diffby = [col_for_reference, REFERENCE_COL]

    try:
        df_ap = map.average_precision(
            metadata, profiles, pos_sameby, pos_diffby, neg_sameby, neg_diffby
        )
        df_ap = df_ap.query(f"{col_for_reference} != '{reference_group}'")
        activity_map = map.mean_average_precision(
            df_ap, pos_sameby, null_size=1000000, threshold=0.05, seed=0
        )
        activity_map["-log10(p-value)"] = -activity_map["corrected_p_value"].apply(
            np.log10
        )
        return activity_map
    except Exception as e:
        print(f"Error calculating mAP: {e}")
        return None


def calculate_inter_patient_mAP(
    df: pd.DataFrame,
    metadata_columns: list,
    col_for_reference: str = "Metadata_Experiment_Treatment",
    reference_group: str = "DMSO",
    output_path: Union[None, pathlib.Path] = None,
) -> Union[None, pd.DataFrame]:
    """
    Calculate inter-patient mAP across all patients pooled, for every
    treatment-dose against a single reference group.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the profiles and metadata.
    metadata_columns : list
        List of metadata columns to exclude from profiles.
    col_for_reference : str
        Column name for treatment grouping.
    reference_group : str
        Reference treatment-dose label (e.g., "DMSO_1").
    output_path : Union[None, pathlib.Path]
        Path to save results as parquet.

    Returns
    ----------
    Union[None, pd.DataFrame]
        DataFrame with mAP results per treatment-dose across all patients.
    """
    mAP = calculate_mAP(
        df,
        metadata_columns=metadata_columns,
        col_for_reference=col_for_reference,
        reference_group=reference_group,
    )
    if mAP is None:
        print("No mAP results computed.")
        return None

    mAP[PATIENT_COL] = "all_patients"
    if output_path is not None:
        mAP.to_parquet(output_path, index=False)
    return mAP


def calculate_intra_patient_mAP(
    df: pd.DataFrame,
    metadata_columns: list,
    col_for_reference: str = "Metadata_Experiment_Treatment",
    reference_group: str = "DMSO",
    output_path: Union[None, pathlib.Path] = None,
) -> Union[None, pd.DataFrame]:
    """
    Calculate per-patient mAP for every treatment-dose against a single
    reference group, with each patient's hypotheses corrected separately.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the profiles and metadata.
    metadata_columns : list
        List of metadata columns to exclude from profiles.
    col_for_reference : str
        Column name for treatment grouping.
    reference_group : str
        Reference treatment-dose label (e.g., "DMSO_1").
    output_path : Union[None, pathlib.Path]
        Path to save results as parquet.

    Returns
    ----------
    Union[None, pd.DataFrame]
        DataFrame with mAP results per treatment-dose per patient.
    """
    list_of_dfs = []
    for patient in df[PATIENT_COL].unique():
        patient_df = df.loc[df[PATIENT_COL] == patient].copy()
        if reference_group not in patient_df[col_for_reference].unique():
            continue
        mAP = calculate_mAP(
            patient_df,
            metadata_columns=metadata_columns,
            col_for_reference=col_for_reference,
            reference_group=reference_group,
        )
        if mAP is not None:
            mAP[PATIENT_COL] = patient
            list_of_dfs.append(mAP)

    if len(list_of_dfs) == 0:
        print("No mAP results computed.")
        return None

    output_df = pd.concat(list_of_dfs, ignore_index=True)
    if output_path is not None:
        output_df.to_parquet(output_path, index=False)
    return output_df


# In[5]:


# Inter-patient mAP by treatment and dose, with every treatment-dose taking a
# turn as the reference group, for every profile type
for label, slug, path in tqdm.tqdm(
    profile_types, total=len(profile_types), desc="Profile Types"
):
    df = load_and_harmonize(path)
    n_null = df["Metadata_treatment_dose"].isna().sum()
    if n_null:
        warnings.warn(f"Dropping {n_null} row(s) with null Metadata_treatment_dose.")
        df = df.loc[df["Metadata_treatment_dose"].notna()].reset_index(drop=True)
    metadata_cols = [c for c in df.columns if c.startswith("Metadata_")]

    for reference_group in tqdm.tqdm(
        df["Metadata_treatment_dose"].unique(),
        total=len(df["Metadata_treatment_dose"].unique()),
        desc="Reference Groups",
        leave=False,
    ):
        inter_patient_output_file = (
            results_dir
            / f"{slug}_inter_patient_mAP_ref_group_{reference_group}.parquet"
        )
        intra_patient_output_file = (
            results_dir
            / f"{slug}_intra_patient_mAP_ref_group_{reference_group}.parquet"
        )
        if inter_patient_output_file.exists() and intra_patient_output_file.exists():
            continue
        print("===", label, "Reference Group:", reference_group, "===")
        if not inter_patient_output_file.exists():
            calculate_inter_patient_mAP(
                df=df,
                metadata_columns=metadata_cols,
                col_for_reference="Metadata_treatment_dose",
                reference_group=reference_group,
                output_path=inter_patient_output_file,
            )
        if not intra_patient_output_file.exists():
            calculate_intra_patient_mAP(
                df=df,
                metadata_columns=metadata_cols,
                col_for_reference="Metadata_treatment_dose",
                reference_group=reference_group,
                output_path=intra_patient_output_file,
            )
