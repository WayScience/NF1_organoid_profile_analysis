"""Dataset registry, loading and metadata harmonization for the interactive_dashboard app.

Every results table the app can show is registered here with its path. Metadata
columns are renamed to canonical names (e.g. ``Metadata_Experiment_Treatment``
and ``Metadata_treatment`` both become ``treatment``) so one set of filters
works across every module.

Data lives in an HF Bucket (see ``sync_data.py``). Two ways to get it into a
running app, picked automatically:

- An HF Space with the bucket mounted as a storage volume (Space Settings ->
  Storage Buckets) -- set ``DATA_DIR`` to that mount path.
- Anywhere else (e.g. Streamlit Community Cloud, which can't mount buckets):
  this module downloads it with ``sync_bucket()`` into ``DATA_DIR`` every
  time the process starts, via ``st.cache_resource`` so it only actually
  transfers once per process (``sync_bucket`` also diffs, so even that one
  call is cheap if ``DATA_DIR`` already matches). The bucket (see
  ``HF_BUCKET`` below) is **private**, so this requires an ``HF_TOKEN``
  secret/env var with read access to it -- without one, the download fails,
  every section shows "no results", and a sidebar warning names the error.
"""

import os
import pathlib

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st
from memory_trace import trace_memory
from palettes import TREATMENT_MOA_MAP

DATA_DIR = pathlib.Path(
    os.environ.get("DATA_DIR", pathlib.Path(__file__).resolve().parent / "data")
)

# default matches sync_data.py's push target, so this works with zero extra
# config beyond HF_TOKEN (the bucket is private) once deployed.
HF_BUCKET = os.environ.get("HF_BUCKET", "lippincm/NF1_3D_organoid_data_viewing-storage")


@st.cache_resource(show_spinner="Downloading precomputed results from the HF Bucket...")
def _sync_bucket_once(bucket: str, dest: str) -> None:
    """Download ``hf://buckets/<bucket>/data`` into ``dest``, once per process.

    Always attempts the sync rather than skipping when ``dest`` already has
    *some* files: a previous attempt (e.g. before ``HF_TOKEN`` was set) can
    leave it partially populated -- missing just one subfolder was exactly
    that bug -- and ``sync_bucket`` only transfers what's actually missing
    or changed, so a fully-up-to-date ``dest`` costs one cheap diff, not a
    re-download. ``st.cache_resource`` only caches a *successful* call, so a
    failure (e.g. bad ``HF_TOKEN``) retries on the next process start rather
    than silently staying broken for its lifetime.
    """
    from huggingface_hub import sync_bucket

    pathlib.Path(dest).mkdir(parents=True, exist_ok=True)
    sync_bucket(f"hf://buckets/{bucket}/data", dest)


BUCKET_SYNC_ERROR: str | None = None
try:
    _sync_bucket_once(HF_BUCKET, str(DATA_DIR))
except Exception as err:  # no/bad HF_TOKEN, offline, unreachable, ...
    from huggingface_hub import get_token

    token_state = "an HF_TOKEN is set" if get_token() else "no HF_TOKEN is set"
    BUCKET_SYNC_ERROR = (
        f"Could not sync data from the HF Bucket `{HF_BUCKET}` ({token_state}): {err}"
    )


EDA_RESULTS = DATA_DIR / "eda"
TUMOR_TYPE_SOURCE = (
    EDA_RESULTS / "umap" / "patient_specific" / "patient_specific_3D_scfs_umap.parquet"
)
VIABILITY_RESULTS = DATA_DIR / "viability_models"
LINEAR_MODELING_DIR = DATA_DIR / "linear_modeling"
LINEAR_MODELING_RESULTS = LINEAR_MODELING_DIR / "models"
VARIATE_IMPORTANCE_RESULTS = LINEAR_MODELING_DIR / "variate_importance"
# 4.linear_modeling steps 4, 7 and 9 (variance decomposition, variate-class
# UpSets/clustermaps, and the "haystack" exploration figures)
DECOMPOSED_VARIANCE_RESULTS = LINEAR_MODELING_DIR / "decomposed_variance"
RESIDUAL_DIAGNOSTICS_RESULTS = LINEAR_MODELING_DIR / "residual_diagnostics"
VARIATE_VS_RESIDUAL_RESULTS = LINEAR_MODELING_DIR / "variate_vs_residual"
TOP_MODELS_RESULTS = LINEAR_MODELING_DIR / "top_models"
VARIATE_CLASS_RESULTS = LINEAR_MODELING_DIR / "variate_class_plots"
EXPLORE_LM_RESULTS = LINEAR_MODELING_DIR / "explore_linear_models"
DIFFERENTIAL_RESULTS = DATA_DIR / "differential_analysis"
TWO_D_VS_THREE_D_RESULTS = DATA_DIR / "2d_vs_3d"
TREATMENT_MODEL_RESULTS = DATA_DIR / "treatment_predictive_model"
PLATEMAP_CONFIG_DIR = DATA_DIR / "platemaps"
PLATEMAPS = PLATEMAP_CONFIG_DIR / "combined_platemaps.parquet"

# ---------------------------------------------------------------------------
# Canonical metadata names
# ---------------------------------------------------------------------------
# raw column name -> canonical name. Anything else with a ``Metadata_`` prefix
# just has the prefix stripped.
CANONICAL_COLUMNS = {
    "Metadata_Biology_PatientTumor": "patient_tumor",
    "Metadata_patient_tumor": "patient_tumor",
    "Metadata_held_out_group": "held_out_group",
    "Metadata_Experiment_Treatment": "treatment",
    "Metadata_treatment": "treatment",
    "Metadata_Experiment_Dose": "dose",
    "Metadata_dose": "dose",
    "Metadata_Experiment_Unit": "dose_unit",
    "Metadata_dose_unit": "dose_unit",
    "Metadata_Experiment_Class": "class",
    "Metadata_class": "class",
    "Metadata_Experiment_Target": "target",
    "Metadata_target": "target",
    "Metadata_Experiment_TherapeuticCategories": "therapeutic_category",
    "Metadata_therapeutic_categories": "therapeutic_category",
    "Metadata_Experiment_Well": "well",
    "Metadata_Well": "well",
    "Metadata_modality": "modality",
    "Metadata_image_mode": "image_mode",
    # 5.differential_analysis tables
    "Metadata_Biology_TumorType": "tumor_type",
    "Metadata_Viability_Percentage": "viability_percent",
    "Metadata_Plate_Row": "plate_row",
    "Metadata_Plate_Column": "plate_column",
    "Metadata_Plate_Position": "plate_position",
    # linear-modeling / platemap tables use un-prefixed names
    "patient": "patient",
    "patient_id": "patient_tumor",
    "Treatment": "treatment",
    "Dose": "dose",
}

# NF0037_T1_CQ1 is a separate analysis (see interactive_dashboard/background.py's
# PROFILE_GLOSSARY) and must never show up alongside the pooled patients, in
# any module -- dropped here so every table is covered, not just the ones an
# upstream script already excludes it from.
EXCLUDED_PATIENTS = {"NF0037_T1_CQ1"}

# Metadata fields offered in the shared sidebar filters (when present in a table).
GLOBAL_FILTER_COLUMNS = [
    "patient_tumor",
    "treatment",
    "dose",
    "class",
    "target",
    "therapeutic_category",
    "moa",
    "tumor_type",
    "well",
    "image_mode",
    "modality",
]


def canonicalize_columns(columns: list[str]) -> dict[str, str]:
    """Map raw column names to canonical names, avoiding duplicate targets."""
    mapping: dict[str, str] = {}
    taken: set[str] = set()
    # explicit canonical names first so they win over prefix-stripped ones
    for col in columns:
        if col in CANONICAL_COLUMNS and CANONICAL_COLUMNS[col] not in taken:
            mapping[col] = CANONICAL_COLUMNS[col]
            taken.add(mapping[col])
    for col in columns:
        if col in mapping:
            continue
        new = col.removeprefix("Metadata_")
        if new in taken or new in columns and new != col:
            new = col  # keep the raw name rather than collide
        mapping[col] = new
        taken.add(new)
    return mapping


@st.cache_data(show_spinner=False)
def _patient_tumor_types() -> pd.Series:
    """Tumor type by patient, from the ``Metadata_Biology_TumorType`` column of the
    per-patient 3D UMAP table (the one shipped table that has every patient)."""
    columns = ["Metadata_Biology_PatientTumor", "Metadata_Biology_TumorType"]
    if not TUMOR_TYPE_SOURCE.exists():
        return pd.Series(dtype=str)
    pairs = pd.read_parquet(TUMOR_TYPE_SOURCE, columns=columns).dropna()
    return pairs.astype(str).drop_duplicates().set_index(columns[0])[columns[1]]


def add_tumor_type(df: pd.DataFrame, patient_col: str) -> pd.DataFrame:
    """Join ``tumor_type`` by patient, for tables without a tumor type column."""
    df["tumor_type"] = df[patient_col].astype(str).map(_patient_tumor_types())
    return df


def _add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``moa`` (lookup from the R theme) and ``tumor_type`` where missing."""
    if "treatment" in df.columns and "moa" not in df.columns:
        df["moa"] = df["treatment"].astype(str).map(TREATMENT_MOA_MAP)
    if "patient_tumor" in df.columns and "tumor_type" not in df.columns:
        df = add_tumor_type(df, "patient_tumor")
    return df


def _exclude_patients(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows for ``EXCLUDED_PATIENTS`` wherever a patient column is present."""
    for col in ("patient_tumor", "patient"):
        if col in df.columns:
            df = df[~df[col].astype(str).isin(EXCLUDED_PATIENTS)]
    return df


def _tidy_dose(df: pd.DataFrame) -> pd.DataFrame:
    """Whole-number doses become ``Int64`` (``1`` instead of ``1.0``).

    The sidebar dose filter compares values as strings, and the other tables
    store doses as int64, so a float (or object-dtype, e.g. from a parquet
    column with mixed int/float/NaN) column would otherwise silently match
    nothing, or display as "1.0" instead of "1".
    """
    if "dose" not in df.columns:
        return df
    dose = df["dose"]
    if dose.dtype == object:
        numeric = pd.to_numeric(dose, errors="coerce")
        if numeric.notna().sum() == dose.notna().sum():
            # every non-null value parsed as a number: safe to use it as such
            dose = numeric
        else:
            # genuinely mixed (e.g. a real text annotation) -- mixed-type
            # object columns break filtering/plotting, so fall back to text
            dose = dose.astype(str)
    if pd.api.types.is_float_dtype(dose) and (dose.dropna() % 1 == 0).all():
        dose = dose.astype("Int64")
    df["dose"] = dose
    return df


def _shrink(df: pd.DataFrame) -> pd.DataFrame:
    """Halve the size of float columns (float64 -> float32). Text columns are
    left alone: categorical text breaks string operations such as ``+ " mean"``."""
    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")
    return df


def _harmonize(df: pd.DataFrame) -> pd.DataFrame:
    mapping = canonicalize_columns(list(df.columns))
    df = df.rename(columns=mapping)
    # mixed-type object columns break filtering/plotting; dose gets its own
    # numeric-aware handling in _tidy_dose (below) so "1.0" collapses to "1"
    if "well" in df.columns and df["well"].dtype == object:
        df["well"] = df["well"].astype(str)
    return _shrink(_exclude_patients(_tidy_dose(_add_derived(df))))


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------
class Dataset:
    """A parquet file this viewer can load."""

    def __init__(self, label: str, path: pathlib.Path):
        self.label = label
        self.path = path

    @property
    def exists(self) -> bool:
        return self.path.exists()


def _glob(directory: pathlib.Path, pattern: str) -> dict[str, Dataset]:
    files = sorted(directory.glob(pattern)) if directory.exists() else []
    return {f.stem: Dataset(f.stem, f) for f in files}


def load_dataset(path: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Read a parquet file (optionally a column subset) and harmonize metadata."""
    with trace_memory(f"load {pathlib.Path(path).name}"):
        df = pd.read_parquet(path, columns=list(columns) if columns else None)
        return _harmonize(df)


def parquet_columns(path: str) -> list[str]:
    return pq.ParquetFile(path).schema_arrow.names


def global_filter_options(paths: tuple[str, ...]) -> dict[str, list[str]]:
    """Union of values for each global filter column across the given files."""
    values: dict[str, set[str]] = {c: set() for c in GLOBAL_FILTER_COLUMNS}
    for path in paths:
        raw_cols = pq.ParquetFile(path).schema_arrow.names
        mapping = canonicalize_columns(raw_cols)
        wanted = [r for r, c in mapping.items() if c in GLOBAL_FILTER_COLUMNS]
        if not wanted:
            continue
        df = _exclude_patients(
            _tidy_dose(
                _add_derived(
                    pd.read_parquet(path, columns=wanted).rename(columns=mapping)
                )
            )
        )
        for col in df.columns:
            values[col].update(df[col].dropna().astype(str).unique())
    return {c: sorted(v, key=_natural_key) for c, v in values.items() if v}


def _natural_key(value: str):
    try:
        return (0, float(value), value)
    except ValueError:
        return (1, 0.0, value)


# 5.differential_analysis: the result file stems this viewer knows how to load
DIFFERENTIAL_STEMS = [
    "organoid_log2fc",
    "single_cell_log2fc",
    "log2fc_summary",
    "viability_log2fc",
    "viability_log2fc_by_patient_tumor_type",
    "viability_log2fc_by_tumor_type",
    "plate_position_wells",
    "plate_position_global_test",
    "plate_position_null",
    "plate_position_feature_tests",
    "dmso_column_pair_correlations",
    "dmso_column_tests",
    "well_dmso_correlation",
    "mek_contrast_feature_tests",
    "mek_contrast_level_tests",
    "mek_contrast_patient_values",
    "mek_condition_feature_means",
]


def _differential_datasets() -> dict[str, Dataset]:
    """The 5.differential_analysis tables that exist, keyed by file stem."""
    return {
        stem: Dataset(stem, DIFFERENTIAL_RESULTS / f"{stem}.parquet")
        for stem in DIFFERENTIAL_STEMS
        if (DIFFERENTIAL_RESULTS / f"{stem}.parquet").exists()
    }


def registry() -> dict[str, dict[str, Dataset]]:
    """All datasets grouped by analysis type key."""
    return {
        "differential": _differential_datasets(),
        "umap": {
            **_glob(EDA_RESULTS / "umap", "*.parquet"),
            **_glob(EDA_RESULTS / "umap" / "patient_specific", "*.parquet"),
        },
        "pca": _glob(EDA_RESULTS / "pca", "*_embeddings.parquet"),
        "cell_counts": _glob(EDA_RESULTS / "cell_counts", "*.parquet"),
        "neighbors": _glob(EDA_RESULTS / "neighbors", "*.parquet"),
        "intensity": _glob(EDA_RESULTS / "intensity", "*.parquet"),
        # 10.calculate_count_viability_join.py writes into cell_counts/
        "count_viability": _glob(EDA_RESULTS / "cell_counts", "*_joined.parquet"),
        "area_volume": {
            k: v
            for k, v in _glob(EDA_RESULTS / "area_vs_volume", "*.parquet").items()
            if "dropped_patients" not in k
        },
        "correlation_viability": _glob(
            EDA_RESULTS / "correlation", "*_with_meta_and_viability.parquet"
        ),
        "viability_models": _glob(VIABILITY_RESULTS, "combined_*.parquet"),
        "linear_modeling": {
            k: v
            for k, v in _glob(LINEAR_MODELING_RESULTS, "*.parquet").items()
            if "feature_name_mapping" not in k
        },
        "variate_importance": _glob(
            VARIATE_IMPORTANCE_RESULTS, "variate_hit_*_all_scopes.parquet"
        ),
    }


def load_platemaps() -> dict[str, pd.DataFrame]:
    """Named well -> treatment layouts (``config/platemaps/platemap*.csv``),
    keyed by file stem (``platemap1``, ``platemap2``, ...)."""
    if not PLATEMAP_CONFIG_DIR.exists():
        return {}
    files = sorted(PLATEMAP_CONFIG_DIR.glob("platemap[0-9]*.csv"))
    return {f.stem: pd.read_csv(f) for f in files}


def load_barcode_platemap() -> pd.DataFrame:
    """Which named platemap each patient was run on, plus its tumor type."""
    path = PLATEMAP_CONFIG_DIR / "barcode_platemap.csv"
    if not path.exists():
        return pd.DataFrame(columns=["patient_tumor", "platemap_number", "tumor_type"])
    df = pd.read_csv(path).rename(columns={"patient_tumor_barcode": "patient_tumor"})
    df = df[~df["patient_tumor"].astype(str).isin(EXCLUDED_PATIENTS)]
    df = add_tumor_type(df, "patient_tumor")
    return df.reset_index(drop=True)


def all_filterable_paths() -> tuple[str, ...]:
    """Files scanned to populate the shared sidebar filters (small/medium ones)."""
    reg = registry()
    keep = []
    for group in (
        "umap",
        "cell_counts",
        "neighbors",
        "count_viability",
    ):
        keep += [str(d.path) for d in reg[group].values()]
    keep += [
        str(d.path)
        for k, d in reg["viability_models"].items()
        if k in ("combined_fold_metrics", "combined_summary_metrics")
    ]
    keep += [
        str(d.path)
        for k, d in reg["differential"].items()
        if k
        in (
            "log2fc_summary",
            "viability_log2fc_by_patient_tumor_type",
            "well_dmso_correlation",
        )
    ]
    return tuple(keep)


def load_explained_variance(embeddings_path: pathlib.Path) -> pd.Series | None:
    """Explained variance ratio per component (index ``PC0``, ``PC1``, ...) for a
    PCA embeddings file, or None if its ``*_explained_variance`` file is missing."""
    path = embeddings_path.with_name(
        embeddings_path.name.replace("_embeddings", "_explained_variance")
    )
    if not path.exists():
        return None
    variance = pd.read_parquet(path).iloc[0]
    return variance.rename(lambda name: name.removesuffix("_explained_variance"))


def pc_label(pc: str, explained: pd.Series | None) -> str:
    """Component name with its share of variance, e.g. ``PC0 (12.3% var)``; just the
    name if the share is unknown. Kept short so it fits on faceted panels."""
    if explained is None or pc not in explained:
        return pc
    return f"{pc} ({explained[pc]:.1%} var)"
