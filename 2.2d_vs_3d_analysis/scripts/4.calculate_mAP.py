#!/usr/bin/env python
# coding: utf-8

# Run via script to avoid large notebook files due to the tqdm contamination from copairs

# In[ ]:


import pathlib
import warnings

import numpy as np
import pandas as pd
from copairs import map
from copairs.matching import assign_reference_index
from eda_helper_utils.mAP_utils import (
    PATIENT_COL,
    REFERENCE_COL,
    calculate_inter_patient_mAP,
    calculate_intra_patient_mAP,
    calculate_mAP,
)
from notebook_init_utils.notebook_init_utils import init_notebook
from tqdm.std import TqdmExperimentalWarning

warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)

root_dir, in_notebook = init_notebook()
if in_notebook:
    import tqdm.notebook as tqdm
else:
    import tqdm


# In[ ]:


path_2d_organoid = pathlib.Path(
    f"{root_dir}/data/profiles_2D/all_patients/max_projection/organoid_agg_profiles.parquet"
).resolve(strict=True)
path_2d_sc = pathlib.Path(
    f"{root_dir}/data/profiles_2D/all_patients/max_projection/sc_agg_profiles.parquet"
).resolve(strict=True)
dir_3d_agg = pathlib.Path(
    f"{root_dir}/data/profiles_3D/all_patients/2.aggregated_profiles"
).resolve(strict=True)

# Each 3D aggregated profile is derived two ways -- aggregated from the
# feature-selected single cells (``from_fs``) and from the normalized single
# cells (``from_norm``) -- so both variants are scored for every profile type.
MODES = ["from_fs", "from_norm"]
MODE_LABELS = {"from_fs": "from FS", "from_norm": "from norm"}

# (label, slug, filename stem) base specs for every 3D profile type; the
# ``_from_fs`` / ``_from_norm`` suffix is appended per mode below.
base_3d_profile_types = [
    ("3D Organoid - Handcrafted", "3D_organoid_handcrafted", "organoid_norm_agg"),
    ("3D Organoid - DL (SAM-Med3D)", "3D_organoid_sammed", "sammed_organoid_norm_agg"),
    ("3D Single-cell - Handcrafted", "3D_sc_handcrafted", "sc_norm_agg"),
    ("3D Single-cell - DL (SAM-Med3D)", "3D_sc_sammed", "sammed_sc_norm_agg"),
    (
        "3D Single-cell - Nucleocentric DL (SAM-Med3D)",
        "3D_sc_sammed_nucleocentric",
        "sammed_nucleocentric_norm_agg",
    ),
    (
        "3D Single-cell - Nucleocentric DL (MorphEM)",
        "3D_sc_nucleocentric_morphem",
        "nucleocentric_morphem_norm_agg",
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

results_dir = pathlib.Path(f"{root_dir}/2.2d_vs_3d_analysis/results/mAP").resolve()
results_dir.mkdir(parents=True, exist_ok=True)


def load_profile(path: pathlib.Path) -> pd.DataFrame:
    """Load a profile parquet."""
    return pd.read_parquet(path)


def harmonize_metadata(df: pd.DataFrame) -> pd.DataFrame:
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
    df["Metadata_treatment_dose"] = (
        df["Metadata_Experiment_Treatment"]
        + "_"
        + df["Metadata_Experiment_Dose"].fillna(0).astype(float).astype(int).astype(str)
    )
    # Some upstream Texture features contain corrupted inf values; treat like NaN
    # so the existing NaN-handling in calculate_mAP covers them too.
    feature_cols = [c for c in df.columns if not c.startswith("Metadata_")]
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    return df


def drop_empty_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that cannot be scored.

    Some upstream aggregated profiles carry a row with no patient/treatment
    metadata (SAM-Med3D) or a well whose features are all NaN (nucleocentric,
    e.g. NF0055_T1 F3). Neither row can be grouped or compared, and the
    metadata-null row makes copairs refuse the whole profile.
    """
    feature_cols = [c for c in df.columns if not c.startswith("Metadata_")]
    keep = df[["Metadata_patient", "Metadata_Experiment_Treatment"]].notna().all(
        axis=1
    ) & df[feature_cols].notna().any(axis=1)
    n_dropped = int((~keep).sum())
    if n_dropped:
        print(f"Dropped {n_dropped} empty profile row(s)")
    return df.loc[keep].reset_index(drop=True)


def load_and_harmonize(path: pathlib.Path) -> pd.DataFrame:
    """Load a profile parquet, harmonize its metadata, and drop empty rows."""
    return drop_empty_profiles(harmonize_metadata(load_profile(path)))


# In[ ]:


# Intra and inter patient mAP by treatment and dose, for every profile type
for label, slug, path in tqdm.tqdm(
    profile_types, total=len(profile_types), desc="Profile Types"
):
    inter_patient_output_file = (
        results_dir / f"{slug}_inter_patient_mAP_by_dose.parquet"
    )
    intra_patient_output_file = (
        results_dir / f"{slug}_intra_patient_mAP_by_dose.parquet"
    )
    if inter_patient_output_file.exists() and intra_patient_output_file.exists():
        continue
    print("===", label, "===")
    df = load_and_harmonize(path)
    metadata_cols = [c for c in df.columns if c.startswith("Metadata_")]

    if not inter_patient_output_file.exists():
        calculate_inter_patient_mAP(
            df=df,
            metadata_columns=metadata_cols,
            col_for_reference="Metadata_treatment_dose",
            reference_group="DMSO_1",
            output_path=inter_patient_output_file,
        )
    if not intra_patient_output_file.exists():
        calculate_intra_patient_mAP(
            df=df,
            metadata_columns=metadata_cols,
            col_for_reference="Metadata_treatment_dose",
            reference_group="DMSO_1",
            output_path=intra_patient_output_file,
        )
