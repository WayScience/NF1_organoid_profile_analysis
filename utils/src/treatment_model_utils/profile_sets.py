"""Profile (featurization) sets used by 7.treatment_predictive_model.

Every train/evaluate notebook in that module runs on one profile set at a
time. The set is chosen with the ``TREATMENT_MODEL_PROFILE_SET`` environment
variable (``run_training_locally.sh`` loops over all of them) and defaults to
the 3D ZEDProfiler single-cell profiles used for Figure 5, so running a
notebook interactively reproduces the main-figure models.
"""

import os
import pathlib
import re

import numpy as np
import pandas as pd

PROFILE_SET_ENV_VAR = "TREATMENT_MODEL_PROFILE_SET"
MODEL_FAMILY_ENV_VAR = "TREATMENT_MODEL_FAMILY"
# every profile set has this column after load_profiles (2D is renamed onto it)
WELL_COL = "Metadata_Experiment_Well"
PATIENT_COL = "Metadata_Biology_PatientTumor"
# an organoid is identified by its image (well + field) and its id in that image
WELL_FOV_COL = "Metadata_Experiment_WellFOV"
ORGANOID_COL = "Metadata_Object_ParentOrganoid"
DEFAULT_PROFILE_SET = "zedprofiler_sc_3D"

# model family -> display label. Every model exists in both families, trained
# on the same cells.
MODEL_FAMILIES = {"mlp": "MLP", "elastic_net": "Elastic net"}
DEFAULT_MODEL_FAMILY = "mlp"

# cell centroid z slice, used to split ZEDProfiler cells by depth
Z_CENTER_COL = "Metadata_Location_Cell_CenterZ"

# profile set -> display label and parquet path relative to the git root
PROFILE_SETS = {
    "zedprofiler_sc_3D": {
        "label": "3D ZEDProfiler (single-cell)",
        "path": "data/profiles_3D/all_patients/1.feature_selected_profiles/sc_norm_fs_profiles.parquet",
    },
    # The same ZEDProfiler cells before feature selection (normalized only),
    # to test whether feature selection (2586 -> 397 features) removes
    # treatment signal. Features that are NaN for every cell (the Mito-AGP
    # colocalization features) are dropped on load.
    "zedprofiler_sc_3D_norm": {
        "label": "3D ZEDProfiler (single-cell, normalized, no feature selection)",
        "path": "data/profiles_3D/all_patients/0.normalized_profiles/sc_norm_norm_profile.parquet",
        "drop_all_nan_features": True,
        # same cells as zedprofiler_sc_3D: score on exactly the same test wells
        "split_from": "zedprofiler_sc_3D",
    },
    "sammed_sc_3D": {
        "label": "3D SAM-Med3D (single-cell)",
        "path": "data/profiles_3D/all_patients/1.feature_selected_profiles/sammed_sc_norm_fs_profiles.parquet",
    },
    "morphem_nucleocentric_3D": {
        "label": "3D MorphEm (nucleocentric)",
        "path": "data/profiles_3D/all_patients/1.feature_selected_profiles/nucleocentric_morphem_norm_fs_profiles.parquet",
    },
    # SAM-Med3D embeddings of the same nucleocentric crops as MorphEm (the two
    # files share rows in the same order), so both deep-learning
    # nucleocentric sets are scored on exactly the same test wells.
    "sammed_nucleocentric_3D": {
        "label": "3D SAM-Med3D (nucleocentric)",
        "path": "data/profiles_3D/all_patients/1.feature_selected_profiles/sammed_nucleocentric_norm_fs_profiles.parquet",
        "split_from": "morphem_nucleocentric_3D",
    },
    # ZEDProfiler cells split by depth into the organoid, to test whether 3D
    # profiles break down for cells imaged deeper in the z stack. "z" is the
    # cell centroid's z slice (0-based), so "< 25" is the first 25 slices.
    # Subsets drop strata (patient x treatment x dose) too small to split.
    "zedprofiler_sc_3D_z_lt25": {
        "label": "3D ZEDProfiler (single-cell, first 25 z slices)",
        "path": "data/profiles_3D/all_patients/1.feature_selected_profiles/sc_norm_fs_profiles.parquet",
        "z_range": (None, 25),
        "min_cells_per_stratum": 9,
    },
    "zedprofiler_sc_3D_z_ge25": {
        "label": "3D ZEDProfiler (single-cell, z slice 25 and deeper)",
        "path": "data/profiles_3D/all_patients/1.feature_selected_profiles/sc_norm_fs_profiles.parquet",
        "z_range": (25, None),
        "min_cells_per_stratum": 9,
    },
    "cellprofiler_sc_2D": {
        "label": "2D CellProfiler (single-cell, max projection)",
        "path": "data/profiles_2D/all_patients/max_projection/sc_fs_profiles.parquet",
    },
    # the other two 2D projections of the same z stacks
    "cellprofiler_sc_2D_middle_slice": {
        "label": "2D CellProfiler (single-cell, middle slice)",
        "path": "data/profiles_2D/all_patients/middle_slice/sc_fs_profiles.parquet",
    },
    "cellprofiler_sc_2D_middle_n_slice": {
        "label": "2D CellProfiler (single-cell, middle n slices)",
        "path": "data/profiles_2D/all_patients/middle_n_slice/sc_fs_profiles.parquet",
    },
}

# The 2D profiles use the older metadata naming - map it onto the 3D names
# every notebook in the module expects.
METADATA_2D_RENAME = {
    "Metadata_patient_tumor": "Metadata_Biology_PatientTumor",
    "Metadata_treatment": "Metadata_Experiment_Treatment",
    "Metadata_dose": "Metadata_Experiment_Dose",
    "Metadata_target": "Metadata_Experiment_Target",
    "Metadata_Well": "Metadata_Experiment_Well",
}


# Features that encode where an object is (image coordinates, bounding-box
# corners, intensity-weighted centers), object IDs, or neighbor relationships
# rather than its morphology. They are dropped from every profile set before
# modeling. Only the 2D CellProfiler profiles contain any: ZEDProfiler keeps
# locations and neighbor counts as Metadata_ columns, and the SAM-Med3D /
# MorphEm features are embedding dimensions.
NON_MORPHOLOGY_FEATURE_PATTERN = re.compile(
    r"_Location_"  # Location_Center_*, Location_CenterMassIntensity_*, Location_MaxIntensity_*
    r"|_AreaShape_Center_"  # object center coordinates
    r"|_AreaShape_BoundingBox(Minimum|Maximum)_"  # bounding-box corner coordinates
    r"|_Number_Object_Number"  # object ID
    r"|_Neighbors_"  # neighbor IDs, distances, angles, counts
)


def is_non_morphology_feature(column: str) -> bool:
    return bool(NON_MORPHOLOGY_FEATURE_PATTERN.search(column))


def get_profile_set() -> str:
    """The profile set to run, from the environment (default: 3D ZEDProfiler)."""
    profile_set = os.environ.get(PROFILE_SET_ENV_VAR, DEFAULT_PROFILE_SET)
    if profile_set not in PROFILE_SETS:
        raise ValueError(
            f"Unknown profile set {profile_set!r}; expected one of {list(PROFILE_SETS)}"
        )
    return profile_set


def get_model_family() -> str:
    """The model family to evaluate, from the environment (default: MLP)."""
    family = os.environ.get(MODEL_FAMILY_ENV_VAR, DEFAULT_MODEL_FAMILY)
    if family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unknown model family {family!r}; expected one of {list(MODEL_FAMILIES)}"
        )
    return family


def cv_groups(df: pd.DataFrame, profile_set: str) -> np.ndarray:
    """Cross-validation group of each cell: every cell is its own group.

    All models use one random 70/30 single-cell split (no wells or organoids
    are held out), so tuning folds are random cells too. ``profile_set`` is
    kept so callers need not change if a grouped design is added back.
    """
    return np.arange(len(df))


def profile_source(profile_set: str) -> str:
    """Name of the profile file a set is built from (all are single-cell)."""
    path = pathlib.PurePosixPath(PROFILE_SETS[profile_set]["path"])
    if "profiles_2D" in path.parts:
        return f"2D {path.parent.name}/{path.stem}"
    return path.stem


def load_profiles(root_dir: pathlib.Path, profile_set: str) -> pd.DataFrame:
    """Load a profile set with harmonized metadata column names.

    Location / coordinate / object-ID / neighbor features are dropped (see
    NON_MORPHOLOGY_FEATURE_PATTERN). Rows are never filtered or reordered
    here: the module's split indices are positions into this exact frame.
    """
    profile_path = (root_dir / PROFILE_SETS[profile_set]["path"]).resolve(strict=True)
    df = pd.read_parquet(profile_path).rename(columns=METADATA_2D_RENAME)
    dropped = [
        col
        for col in df.columns
        if not col.startswith("Metadata_") and is_non_morphology_feature(col)
    ]
    df = df.drop(columns=dropped)
    print(
        f"{profile_set}: dropped {len(dropped)} location/coordinate/ID/neighbor features"
    )
    if PROFILE_SETS[profile_set].get("drop_all_nan_features"):
        all_nan = [
            col
            for col in df.columns
            if not col.startswith("Metadata_") and df[col].isna().all()
        ]
        df = df.drop(columns=all_nan)
        print(
            f"{profile_set}: dropped {len(all_nan)} features that are NaN for every cell"
        )
    df["Metadata_Experiment_Dose"] = df["Metadata_Experiment_Dose"].astype(float)
    return df


def filter_profile_rows(df: pd.DataFrame, profile_set: str) -> pd.DataFrame:
    """Rows of a loaded profile set that the set models (z-depth subsets only).

    Index labels are kept, so they remain positions into the unfiltered frame
    returned by ``load_profiles`` (the module's split indices rely on this).
    Profile sets without a ``z_range`` are returned unchanged.
    """
    z_range = PROFILE_SETS[profile_set].get("z_range")
    if z_range is None:
        return df
    z_min, z_max = z_range
    keep = pd.Series(True, index=df.index)
    if z_min is not None:
        keep &= df[Z_CENTER_COL] >= z_min
    if z_max is not None:
        keep &= df[Z_CENTER_COL] < z_max
    print(
        f"{profile_set}: kept {int(keep.sum())} of {len(df)} cells in z range {z_range}"
    )
    return df[keep]


def load_split_cells(
    root_dir: pathlib.Path, profile_set: str, feature_splits: tuple[str, ...]
) -> tuple[dict[str, np.ndarray], dict[str, pd.DataFrame], list[str]]:
    """The cells of a profile set's train / test split.

    Parameters
    ----------
    root_dir : pathlib.Path
        Git root directory.
    profile_set : str
        Name of the profile set.
    feature_splits : tuple of str
        Splits to return features for. Training steps pass ``("train",)``, so
        they never hold the features of a test cell.

    Returns
    -------
    (dict, dict, list of str)
        Features per split in ``feature_splits`` (cells, features); metadata
        of both splits, whose index is the row in the feature array and whose
        ``cell_idx`` is the position in the unfiltered profile file; and the
        feature names.
    """
    split_idx = pd.read_parquet(
        profile_set_paths(root_dir, profile_set)["split_idx"].resolve(strict=True)
    )
    df = load_profiles(root_dir, profile_set)
    is_metadata = df.columns.str.startswith("Metadata_")
    feature_cols = df.columns[~is_metadata].tolist()
    features, cells = {}, {}
    for split in ("train", "test"):
        positions = split_idx[f"{split}_idx"].dropna().astype(int).to_numpy()
        # .loc before .iloc, so metadata stays a narrow table
        cells[split] = (
            df.loc[:, is_metadata]
            .iloc[positions]
            .assign(cell_idx=positions)
            .reset_index(drop=True)
        )
        if split in feature_splits:
            features[split] = (
                df.loc[:, ~is_metadata].iloc[positions].to_numpy(dtype=np.float32)
            )
    return features, cells, feature_cols


def module_subdir(root_dir: pathlib.Path, kind: str, *parts: str) -> pathlib.Path:
    """An output folder of 7.treatment_predictive_model.

    ``kind`` is data_splits, trained_models, model_results or figures.
    """
    module_dir = (root_dir / "7.treatment_predictive_model").resolve(strict=True)
    return (module_dir / kind).joinpath(*parts)


def profile_set_paths(
    root_dir: pathlib.Path, profile_set: str, family: str = DEFAULT_MODEL_FAMILY
) -> dict:
    """Output locations of a profile set (and model family) of the module.

    The data split is shared by both families; models and results are not.
    ``profiles`` is the set's profile parquet: pass it to ``is_cached`` so that
    re-normalizing or re-featurizing a set invalidates the models trained on it,
    which the split file alone does not (its modification time is kept when the
    stratification is unchanged).
    """
    if family not in MODEL_FAMILIES:
        raise ValueError(f"Unknown model family {family!r}")
    data_splits_dir = module_subdir(root_dir, "data_splits", profile_set)
    trained_models = module_subdir(root_dir, "trained_models", profile_set, family)
    return {
        "module_dir": (root_dir / "7.treatment_predictive_model").resolve(strict=True),
        "profiles": root_dir / PROFILE_SETS[profile_set]["path"],
        "data_splits_dir": data_splits_dir,
        "split_idx": data_splits_dir / "split_idx.parquet",
        "split_counts": data_splits_dir / "split_counts.parquet",
        "trained_models": trained_models,
        "shuffled_models": trained_models / "shuffled",
        "model_results": module_subdir(root_dir, "model_results", profile_set, family),
    }
