"""Tumor type of each patient, from the ``Metadata_Biology_TumorType`` column."""

import pathlib

import pandas as pd

TUMOR_TYPE_COL = "Metadata_Biology_TumorType"
# display order, matching tumor_type_order in utils/r_plot_themes.r
TUMOR_TYPE_ORDER = [
    "cNF",
    "Neurofibroma",
    "pNF",
    "MPNST",
    "Schwannoma",
    "Sarcoma",
    "Myopericytoma",
]


def _tumor_type_of(patient: str, root_dir: pathlib.Path) -> str:
    """The single tumor type in the patient's own 3D single-cell profile."""
    path = pathlib.Path(
        root_dir,
        "data/profiles_3D",
        patient,
        "6.feature_selected_profiles/sc_fs.parquet",
    )
    if not path.exists():
        raise FileNotFoundError(
            f"No 3D single-cell profile with a tumor type for {patient}"
        )
    tumor_types = (
        pd.read_parquet(path, columns=[TUMOR_TYPE_COL])[TUMOR_TYPE_COL]
        .dropna()
        .unique()
    )
    if len(tumor_types) != 1:
        raise ValueError(
            f"{patient} has {len(tumor_types)} tumor types in its 3D profile"
        )
    return str(tumor_types[0])


def add_tumor_type(
    df: pd.DataFrame,
    root_dir: pathlib.Path,
    patient_col: str = "Metadata_Biology_PatientTumor",
    tumor_type_col: str = TUMOR_TYPE_COL,
) -> pd.DataFrame:
    """Return ``df`` with a tumor type column joined by ``patient_col``.

    For tables that lack ``Metadata_Biology_TumorType`` (the 2D profiles, the
    aggregated / consensus profiles and results made from them). The values come
    from that column of each patient's own 3D profile, because the pooled 3D
    profiles leave out NF0037_T1. Mirrors ``add_tumor_type`` in
    utils/r_plot_funcs.r.
    """
    tumor_types = {
        patient: _tumor_type_of(patient, root_dir)
        for patient in df[patient_col].dropna().unique()
    }
    return df.assign(**{tumor_type_col: df[patient_col].map(tumor_types)})
