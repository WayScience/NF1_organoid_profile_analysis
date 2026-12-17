#!/usr/bin/env python
# coding: utf-8

# # Calculate Mutual Information Between 2D and 3D Profiles
#
# Mutual information (MI) is a measure of the amount of information that one random variable contains about another.
# It quantifies the reduction in uncertainty about one variable given knowledge of the other.
#
# Here we want to know **whether 2D and 3D profiles measure the same or different things**, i.e. how much redundant information exists between them.
#
# - The overlap $I(\text{2D}; \text{3D})$ quantifies the amount of information shared between the 2D and 3D profiles.
# - What is *not* shared would be the conditional entropies $H(\text{3D} \mid \text{2D})$ and $H(\text{2D} \mid \text{3D})$.
#   For continuous features these are differential entropies, which depend on units and can be negative (see below),
#   so we don't report them. Instead we put $I$ on a 0–1 scale ($r_I$) and, per feature, report the fraction of features
#   that are *not* matched by any feature in the other modality.
#
# We run two separate analyses:
#
# 1. **Whole-profile MI**: one number per 2D × 3D comparison, pairing level and null, computed on the top principal components of each profile.
# 2. **Per-feature MI**: a matrix of MI between every 2D feature and every 3D feature, which shows *which* features are redundant.
#
# Both use the Kraskov–Stögbauer–Grassberger (KSG) $k$-nearest-neighbour estimator rather than histogram binning.
#
# Two **control comparisons** run through the same pipeline, to show how much MI two profiles of the *same* objects share:
#
# - **MIP vs. Middle Slice**: two 2D projections of the same image stack.
# - **ZedProfiler vs. SAM-Med3D**: two 3D feature extractors applied to the same segmented (masked) objects.
#
# A 2D ↔ 3D value well below the controls means 2D and 3D share less information than two views or two feature sets of the same data do.
#
# All other pairs of methods (e.g. MIP vs Middle N Slices, ZedProfiler vs Nucleocentric MorphEM) are run too, as `comparison_type = "Method vs method"`,
# so notebook 7b can compare every method with every other one.

# ## Mutual information
#
# For two random variables $X$ (2D profile) and $Y$ (3D profile) with joint density $f(x, y)$:
#
# $$
# I(X;Y) = \iint f(x,y)\,\log\frac{f(x,y)}{f(x)\,f(y)}\,dx\,dy
# = D_{\mathrm{KL}}\!\big(f_{XY}\,\|\,f_X f_Y\big)
# $$
#
# i.e. how far the joint distribution is from what it would be if 2D and 3D were independent. Equivalently:
#
# $$
# I(X;Y) = H(X) - H(X\mid Y) = H(X) + H(Y) - H(X,Y)
# $$
#
# Two properties matter for this comparison:
#
# - $I(X;Y) \ge 0$, with equality only when 2D and 3D are independent.
# - MI is unchanged by any invertible transform of $X$ or $Y$ (rescaling, standardizing, change of units).
#   Differential entropy $H$ is *not*: rescaling a feature by $a$ shifts its entropy by $\log|a|$.
#
# ### Why not $I/H(\text{2D})$ and $I/H(\text{3D})$?
#
# For continuous features, $H$ is a differential entropy. It depends on units and can be negative, so ratios like $I/H$ are not meaningful
# (the histogram entropies from notebook 6 depend on the bin count in the same way).
# Instead we report the **information coefficient of correlation**:
#
# $$
# r_I = \sqrt{1 - 2^{-2I}} \in [0, 1]
# $$
#
# with $I$ in bits. For jointly Gaussian variables this recovers $|\rho|$ exactly, so it can be read like a correlation: 0 means 2D and 3D share nothing, and values near 1 mean they measure the same thing.

# ## Pairing 2D and 3D profiles
#
# MI needs **paired** observations: the same unit measured in both 2D and 3D. Every comparison is run at several **pairing levels**, from coarsest to finest:
#
# | Level | Unit | Stages | How 2D and 3D are matched |
# |---|---|---|---|
# | `group` | patient/tumor × treatment × dose | all | median of every feature per group, inner-joined on the keys |
# | `well` | one replicate well | all | median per well, joined on the group keys plus the well |
# | `fov` | one field of view | normal, fs (organoid only) | median per FOV, joined on the well keys plus the FOV |
# | `object` | one organoid | normal, fs (organoid only) | individual organoids matched by position within each FOV (below) |
#
# The `group` level pools all replicates, so any heterogeneity *within* a patient × treatment × dose (between wells, FOVs or organoids) is averaged away.
# The finer levels keep it, so they show whether 2D and 3D agree on that heterogeneity too, not only on the group-level phenotype.
#
# - The `agg` stage files are aggregated per well upstream, so they can be paired at the `group` and `well` levels only.
# - Single-cell 2D profiles have no FOV column, so single cells are paired at the `group` and `well` levels only.
#   Single cells are not matched one to one: a 2D projection overlays cells from many z-planes, so a 2D cell has no unique 3D partner.
# - 2D and 3D are only compared at the same resolution (organoid ↔ organoid, single cell ↔ single cell) and the same stage.
#   The 2D `agg` stage is compared with both 3D aggregation modes (`from_fs`, `from_norm`).
# - Controls are paired the same way. In a control, the first profile (MIP, ZedProfiler) fills the "2D" slot of the output tables
#   and the second (Middle Slice, SAM-Med3D) the "3D" slot. The `comparison_type` column in the combined tables tells them apart.
#   ZedProfiler and SAM-Med3D `agg` profiles are only compared within the same aggregation mode.
#
# ### Object-level matching
#
# The 2D projections are made from the same image stacks as the 3D profiles, on the same pixel grid, so an organoid has nearly the same $(x, y)$ centre in both.
# Within each field of view, a 2D and a 3D organoid are paired when each is the other's nearest neighbour and their centres are at most
# `MAX_MATCH_DISTANCE_PX` apart. The 2D centres come from the per-patient annotated files (the `all_patients` profiles hold normalized
# centres), and SAM-Med3D organoids take their centres from the ZedProfiler file, which uses the same object IDs.
# 2D segmentation finds more (often smaller) objects than 3D, so only part of each side is matched.
#
# > **Check the join keys.** `JOIN_KEY_CANDIDATES` below lists the column names tried for each key. The pairing report prints how many units matched at each level.
# > A low count usually means the 2D and 3D files spell patient, treatment or FOV values differently. FOV names are normalized (`C2-1` → `C2_1`) before joining,
# > and rows with a missing key value are dropped rather than matched as the text `"nan"`.

# In[1]:


import hashlib
import inspect
import os
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from notebook_init_utils.notebook_init_utils import init_notebook
from notebook_init_utils.result_cache import FORCE_ENV_VAR, is_fresh, mark_fresh
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import false_discovery_control
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from tqdm.auto import tqdm

root_dir, in_notebook = init_notebook()


# In[2]:


_2d_profiles_dir = root_dir / "data" / "profiles_2D"
_2d_base_dir = _2d_profiles_dir / "all_patients"
_3d_dir = root_dir / "data" / "profiles_3D" / "all_patients"
_3d_stage_dirs = {
    "normal": _3d_dir / "0.normalized_profiles",
    "fs": _3d_dir / "1.feature_selected_profiles",
    "agg": _3d_dir / "2.aggregated_profiles",
}
_mi_dir = root_dir / "2.2d_vs_3d_analysis" / "results" / "mutual_information"
_agg_dir = _mi_dir / "_aggregated"  # per-file median profiles, reused across runs
# Caching: an output is skipped when it was built from unchanged inputs and code.
# Each layer is keyed on only the functions and parameters it depends on (see
# `code_text`), so editing one analysis does not force the others to rerun.
CACHE_STEP = "6b.calculate_mutual_information"
AGG_CACHE_STEP = f"{CACHE_STEP}.aggregate"
PROFILE_CACHE_STEP = f"{CACHE_STEP}.profile"
FEATURE_CACHE_STEP = f"{CACHE_STEP}.feature"
# By default an output is reused only when its fingerprint (code, parameters
# and input files) matches; anything else is recomputed. Setting
# MI_SKIP_EXISTING=1 instead reuses every output file that exists, even if the
# code or inputs changed since, so it can return STALE results. Use it only to
# resume an interrupted run. RESULTS_CACHE_FORCE=1 recomputes everything.
SKIP_EXISTING = os.environ.get("MI_SKIP_EXISTING", "") == "1"
CODE_PATH = (
    root_dir / "2.2d_vs_3d_analysis" / "scripts" / "6b.calculate_mutual_information.py"
).resolve(strict=True)
results_root = (root_dir / "2.2d_vs_3d_analysis" / "results").resolve()

# 2D has three separate projection methods, each in its own directory.
# (label, all_patients directory, per-patient annotated file prefix)
_2d_projections = [
    ("MIP", "max_projection", "max_projected"),
    ("Middle Slice", "middle_slice", "middle_slice"),
    ("Middle N Slices", "middle_n_slice", "middle_n_slice"),
]

# (resolution, stage, filename) for each 2D type x stage
_2d_stage_filenames = [
    ("organoid", "normal", "organoid_profiles.parquet"),
    ("organoid", "fs", "organoid_fs_profiles.parquet"),
    ("organoid", "agg", "organoid_agg_profiles.parquet"),
    ("sc", "normal", "sc_profiles.parquet"),
    ("sc", "fs", "sc_fs_profiles.parquet"),
    ("sc", "agg", "sc_agg_profiles.parquet"),
]

# (slug, group_label, resolution, file_prefix) for each 3D type
_3d_types = [
    ("organoid_handcrafted", "ZedProfiler", "organoid", "organoid"),
    ("organoid_sammed", "SAM-Med3D", "organoid", "sammed_organoid"),
    ("sc_handcrafted", "ZedProfiler", "sc", "sc"),
    ("sc_sammed", "SAM-Med3D", "sc", "sammed_sc"),
    (
        "sc_sammed_nucleocentric",
        "Nucleocentric SAM-Med3D",
        "sc",
        "sammed_nucleocentric",
    ),
    (
        "sc_nucleocentric_morphem",
        "Nucleocentric MorphEM",
        "sc",
        "nucleocentric_morphem",
    ),
]
# 3D organoid types whose objects can be placed in (x, y) for object-level
# matching. Both take centres from the ZedProfiler normalized file (SAM-Med3D
# uses the same object IDs).
_3d_object_types = {"organoid_handcrafted", "organoid_sammed"}

profiles_2d: Dict[str, dict] = {}
for proj_label, proj_dir_name, annotated_prefix in _2d_projections:
    proj_dir = _2d_base_dir / proj_dir_name
    for resolution, stage, filename in _2d_stage_filenames:
        suffix = "" if stage == "normal" else f"_{stage}"
        path_2d = proj_dir / filename
        if not path_2d.is_file():
            raise FileNotFoundError(f"Missing 2D profile: {path_2d.name}")
        has_objects = resolution == "organoid" and stage in ("normal", "fs")
        profiles_2d[f"2D_{proj_dir_name}_{resolution}{suffix}"] = {
            "input": path_2d,
            "group_label": proj_label,
            "resolution": resolution,
            "stage": stage,
            "agg_mode": None,
            "position_source": "2d_annotated" if has_objects else None,
            "annotated_prefix": annotated_prefix,
        }

profiles_3d: Dict[str, dict] = {}
for slug, group_label, resolution, file_prefix in _3d_types:
    for stage, stage_dir in _3d_stage_dirs.items():
        # agg stage is written two ways (from_fs / from_norm); keep both
        modes = ["from_fs", "from_norm"] if stage == "agg" else [None]
        for mode in modes:
            matches = sorted(
                f
                for f in stage_dir.glob("*.parquet")
                if f.name.startswith(f"{file_prefix}_")
                and (mode is None or f.stem.endswith(mode))
            )
            if not matches:
                raise FileNotFoundError(
                    f"No 3D file for prefix {file_prefix!r}, mode {mode} in {stage_dir.name}"
                )
            if len(matches) > 1:
                print(
                    f"Warning: {len(matches)} 3D files match {file_prefix!r} "
                    f"(mode {mode}) in {stage_dir.name}; using {matches[0].name}"
                )
            path = matches[0]
            mode_suffix = f"_{mode}" if mode is not None else ""
            suffix = ("" if stage == "normal" else f"_{stage}") + mode_suffix
            has_objects = slug in _3d_object_types and stage in ("normal", "fs")
            profiles_3d[f"3D_{slug}{suffix}"] = {
                "input": path,
                "group_label": group_label,
                "resolution": resolution,
                "stage": stage,
                "agg_mode": mode,
                "position_source": "3d_zedprofiler" if has_objects else None,
            }

# Organoid centres for the 3D object-level matching
ZEDPROFILER_POSITIONS_PATH = profiles_3d["3D_organoid_handcrafted"]["input"]

COMPARISON_2D_VS_3D = "2D vs 3D"
# Controls: (comparison_type, profiles, label in the 2D slot, label in the 3D slot)
CONTROLS = [
    ("Control: MIP vs Middle Slice", "2d", "MIP", "Middle Slice"),
    ("Control: ZedProfiler vs SAM-Med3D", "3d", "ZedProfiler", "SAM-Med3D"),
]


def make_comparison(
    key_2d: str, cfg_2d: dict, key_3d: str, cfg_3d: dict, comparison_type: str
) -> dict:
    name = f"{key_2d}__vs__{key_3d}"
    return {
        "name": name,
        "comparison_type": comparison_type,
        "key_2d": key_2d,
        "key_3d": key_3d,
        "cfg_2d": cfg_2d,
        "cfg_3d": cfg_3d,
        # v3: one file per pairing level, with several nulls and both
        # missing-data modes
        "profile_outputs": {
            level: _mi_dir / f"{name}__{level}_profile_mi_v3.parquet"
            for level in ("group", "well", "fov", "object")
        },
        # v3: sklearn estimator, global and within-patient nulls, BH-adjusted
        # redundancy calls
        "feature_output": _mi_dir / f"{name}_feature_mi_v3.parquet",
        "feature_summary_output": _mi_dir / f"{name}_feature_mi_summary_v3.parquet",
    }


# Every 2D x 3D comparison at matching resolution and stage
comparisons: List[dict] = [
    make_comparison(key_2d, cfg_2d, key_3d, cfg_3d, COMPARISON_2D_VS_3D)
    for key_2d, cfg_2d in profiles_2d.items()
    for key_3d, cfg_3d in profiles_3d.items()
    if (cfg_2d["resolution"], cfg_2d["stage"])
    == (cfg_3d["resolution"], cfg_3d["stage"])
]

# Control comparisons at matching resolution, stage and aggregation mode
_profile_sets = {"2d": profiles_2d, "3d": profiles_3d}
for comparison_type, profile_set, label_a, label_b in CONTROLS:
    profiles = _profile_sets[profile_set]
    for key_a, cfg_a in profiles.items():
        for key_b, cfg_b in profiles.items():
            if (cfg_a["group_label"], cfg_b["group_label"]) != (label_a, label_b):
                continue
            match_on = ("resolution", "stage", "agg_mode")
            if all(cfg_a[m] == cfg_b[m] for m in match_on):
                comparisons.append(
                    make_comparison(key_a, cfg_a, key_b, cfg_b, comparison_type)
                )

# Every remaining pair of methods within 2D and within 3D (at matching
# resolution, stage and aggregation mode), so that all methods can be
# compared against each other, not only 2D against 3D
COMPARISON_METHOD_PAIR = "Method vs method"
_done_pairs = {(c["key_2d"], c["key_3d"]) for c in comparisons}
_done_pairs |= {(b, a) for a, b in _done_pairs}
for profiles in (profiles_2d, profiles_3d):
    keys = list(profiles)
    for i, key_a in enumerate(keys):
        for key_b in keys[i + 1 :]:
            cfg_a, cfg_b = profiles[key_a], profiles[key_b]
            if cfg_a["group_label"] == cfg_b["group_label"]:
                continue
            match_on = ("resolution", "stage", "agg_mode")
            if (key_a, key_b) in _done_pairs or not all(
                cfg_a[m] == cfg_b[m] for m in match_on
            ):
                continue
            comparisons.append(
                make_comparison(key_a, cfg_a, key_b, cfg_b, COMPARISON_METHOD_PAIR)
            )

print(pd.Series([c["comparison_type"] for c in comparisons]).value_counts().to_string())


# In[3]:


# --- Pairing ---------------------------------------------------------------
# canonical key -> column names to try, in order. 2D and 3D use different
# patient/tumor column names; patient_tumor columns are preferred because some
# patients (e.g. NF0014) have multiple tumors.
JOIN_KEY_CANDIDATES: Dict[str, List[str]] = {
    "Metadata_patient": [
        "Metadata_patient_tumor",
        "Metadata_Biology_PatientTumor",
        "Metadata_patient",
    ],
    "Metadata_treatment": [
        "Metadata_treatment",
        "Metadata_Treatment",
        "Metadata_Biology_Treatment",
        "Metadata_Experiment_Treatment",
    ],
    "Metadata_dose": [
        "Metadata_dose",
        "Metadata_Dose",
        "Metadata_Biology_Dose",
        "Metadata_Experiment_Dose",
    ],
    "Metadata_well": ["Metadata_Well", "Metadata_Experiment_Well"],
    "Metadata_fov": ["Metadata_Well_FOV", "Metadata_Experiment_WellFOV"],
    "Metadata_object": [
        "Metadata_Organoid_Number_Object_Number",
        "Metadata_Object_ObjectID",
    ],
}
REQUIRED_KEYS = ["Metadata_patient", "Metadata_treatment"]
# Group keys; dose is used when both files have it
CONDITION_KEYS = ["Metadata_patient", "Metadata_treatment", "Metadata_dose"]
# Keys added on top of the group keys at each pairing level. The object level
# is matched by position (see `pair_objects`), not by a shared key.
LEVEL_EXTRA_KEYS = {
    "group": [],
    "well": ["Metadata_well"],
    "fov": ["Metadata_well", "Metadata_fov"],
    "object": ["Metadata_well", "Metadata_fov"],
}
LEVELS = list(LEVEL_EXTRA_KEYS)
MAX_NAN_FRACTION = 0.1  # drop features missing in >10% of paired units
# Missing-data handling, each run separately for the whole-profile MI:
# "median_impute": fill the remaining missing values with the feature median.
# "complete_case": no imputation; drop every paired unit with a missing value.
# Imputed values are identical across units, which can create spurious
# neighbours for KSG, so the complete-case run checks that the signal persists.
MISSING_DATA_MODES = ["median_impute", "complete_case"]
MAX_MATCH_DISTANCE_PX = 50  # object level: max 2D-3D centre distance (pixels)

# --- KSG estimator ---------------------------------------------------------
K_NEIGHBORS = 3  # k in KSG; 3-10 is typical, smaller = less bias, more variance
SEED = 0

# --- Nulls -----------------------------------------------------------------
# Each null shuffles the 3D rows only *within* strata defined by these keys,
# which keeps any information 2D and 3D share through the stratum and breaks
# the rest. "global" is an unrestricted shuffle. A null is used at a level
# only when its keys are a strict subset of that level's keys.
NULL_STRATA: Dict[str, List[str]] = {
    "global": [],
    "patient": ["Metadata_patient"],
    "condition": CONDITION_KEYS,
    "well": CONDITION_KEYS + ["Metadata_well"],
}

# --- Whole-profile MI ------------------------------------------------------
PCA_COMPONENTS = [2, 5, 10]  # PCs kept per side; several values = sensitivity check
# Permutations per null. Finer levels have many more units, so each estimate
# is slower and the null is much tighter; fewer permutations are needed.
N_PERMUTATIONS = {"group": 200, "well": 200, "fov": 100, "object": 30}

# --- Per-feature MI --------------------------------------------------------
# Computed at the group level with median imputation only (p_2d x p_3d KSG
# estimates per matrix make the finer levels too slow). One shuffled copy of
# the matrix per null gives p_3d null best-match values for the 3D features
# (and p_2d for the 2D ones), because the null of the *max* is pooled across
# features.
FEATURE_LEVEL = "group"
# Only the within-patient null: every per-feature figure uses it, and each
# null costs a full p_2d x p_3d matrix (several minutes per comparison)
FEATURE_NULLS = ["patient"]
REDUNDANCY_ALPHA = 0.05  # BH-adjusted level for calling a feature redundant
# Worker processes. The work is CPU-bound, so physical cores (half of the
# logical CPUs on SMT machines) is the useful maximum.
N_JOBS = max(1, (os.cpu_count() or 2) // 2)


# In[4]:


def code_text(*funcs, **params) -> str:
    # Source of `funcs` plus parameter values: the cache fingerprint of a result
    sources = [inspect.getsource(f) for f in funcs]
    values = [f"{name}={value!r}" for name, value in sorted(params.items())]
    return "\n".join(sources + values)


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    # Same rule as notebook 6: numeric columns without the Metadata_ prefix
    return [
        col
        for col in df.columns
        if not col.startswith("Metadata_") and pd.api.types.is_numeric_dtype(df[col])
    ]


def resolve_join_keys(columns: List[str]) -> Dict[str, str]:
    # Map each canonical key to the first candidate column present in the file
    resolved = {}
    for canonical, candidates in JOIN_KEY_CANDIDATES.items():
        for col in candidates:
            if col in columns:
                resolved[canonical] = col
                break
    return resolved


def format_key(canonical: str, col: pd.Series) -> pd.Series:
    # Canonical string form of a join key. Missing values stay missing (<NA>),
    # so they are dropped instead of matching each other as the text "nan".
    if pd.api.types.is_numeric_dtype(col):
        # 2D stores dose as int (1), 3D as float (1.0); format both as "1".
        # 15 significant digits so distinct values (long IDs, small doses)
        # are never rounded together, as 6-digit `:g` formatting would.
        col = col.map(lambda v: format(float(v), ".15g") if pd.notna(v) else pd.NA)
    col = col.astype("string").str.strip()
    if canonical == "Metadata_fov":
        col = col.str.replace("-", "_", regex=False)  # 2D "C2-1", 3D "C2_1"
    return col


def read_keyed(path: pathlib.Path, keys: List[str]) -> pd.DataFrame:
    # Read a profile with canonical key columns; rows missing a key are dropped
    df = pd.read_parquet(path)
    key_map = resolve_join_keys(list(df.columns))
    for canonical in keys:
        df[canonical] = format_key(canonical, df[key_map[canonical]])
    n_before = len(df)
    df = df.dropna(subset=keys)
    if len(df) < n_before:
        print(f"{path.name}: dropped {n_before - len(df)} rows with a missing key")
    features = get_feature_columns(df)
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    return df


_agg_cache: Dict[Tuple[str, Tuple[str, ...]], pd.DataFrame] = {}


def load_aggregated(path: pathlib.Path, keys: List[str]) -> pd.DataFrame:
    # Load a profile and take the median of every feature per group of `keys`
    cache_key = (str(path), tuple(keys))
    if cache_key in _agg_cache:
        return _agg_cache[cache_key]

    # Disk cache: one file per input x join keys; several 2D inputs share a name
    tag = hashlib.md5(
        f"{path.relative_to(root_dir)}|{','.join(keys)}".encode()
    ).hexdigest()[:10]
    agg_path = _agg_dir / f"{path.stem}__{tag}.parquet"
    agg_code = code_text(
        load_aggregated,
        read_keyed,
        format_key,
        resolve_join_keys,
        get_feature_columns,
        JOIN_KEY_CANDIDATES=JOIN_KEY_CANDIDATES,
    )
    if is_fresh(AGG_CACHE_STEP, results_root, CODE_PATH, [agg_path], [path], agg_code):
        _agg_cache[cache_key] = pd.read_parquet(agg_path)
        return _agg_cache[cache_key]

    df = read_keyed(path, keys)
    agg = df.groupby(keys)[get_feature_columns(df)].median()

    _agg_dir.mkdir(parents=True, exist_ok=True)
    agg.to_parquet(agg_path)
    mark_fresh(AGG_CACHE_STEP, results_root, CODE_PATH, [agg_path], [path], agg_code)
    _agg_cache[cache_key] = agg
    return agg


def level_keys(path_2d: pathlib.Path, path_3d: pathlib.Path, level: str) -> List[str]:
    # Join keys for a level, or [] when either file lacks a key the level needs
    keys_2d = resolve_join_keys(pq.read_schema(path_2d).names)
    keys_3d = resolve_join_keys(pq.read_schema(path_3d).names)
    shared = [k for k in JOIN_KEY_CANDIDATES if k in keys_2d and k in keys_3d]
    missing = [k for k in REQUIRED_KEYS if k not in shared]
    if missing:
        raise KeyError(
            f"Required join keys {missing} not found in both files. "
            f"Update JOIN_KEY_CANDIDATES.\n2D: {path_2d.name}\n3D: {path_3d.name}"
        )
    extra = LEVEL_EXTRA_KEYS[level]
    if any(k not in shared for k in extra):
        return []
    return [k for k in CONDITION_KEYS if k in shared] + extra


def pair_profiles(
    path_2d: pathlib.Path, path_3d: pathlib.Path, keys: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Aggregated 2D and 3D feature tables with identical, aligned rows.
    # Not cleaned yet: see `prepare_pair`.
    agg_2d = load_aggregated(path_2d, keys)
    agg_3d = load_aggregated(path_3d, keys)
    common = agg_2d.index.intersection(agg_3d.index)
    return agg_2d.loc[common], agg_3d.loc[common]


def object_positions(cfg: dict) -> pd.DataFrame:
    # (patient, fov, object) -> (x, y) centre in pixels
    keys = ["Metadata_patient", "Metadata_fov", "Metadata_object"]
    if cfg["position_source"] == "2d_annotated":
        frames = []
        pattern = f"*/4.annotated/{cfg['annotated_prefix']}_organoid.parquet"
        for path in sorted(_2d_profiles_dir.glob(pattern)):
            df = pd.read_parquet(
                path,
                columns=[
                    "Metadata_Well_FOV",
                    "Metadata_Organoid_Number_Object_Number",
                    "Organoid_AreaShape_Center_X",
                    "Organoid_AreaShape_Center_Y",
                ],
            )
            frames.append(df.assign(Metadata_patient_tumor=path.parent.parent.name))
        df = pd.concat(frames, ignore_index=True)
        x_col, y_col = "Organoid_AreaShape_Center_X", "Organoid_AreaShape_Center_Y"
    elif cfg["position_source"] == "3d_zedprofiler":
        x_col = "Metadata_Location_Organoid_CenterX"
        y_col = "Metadata_Location_Organoid_CenterY"
        df = pd.read_parquet(
            ZEDPROFILER_POSITIONS_PATH,
            columns=[
                "Metadata_Biology_PatientTumor",
                "Metadata_Experiment_WellFOV",
                "Metadata_Object_ObjectID",
                x_col,
                y_col,
            ],
        )
    else:
        raise ValueError(f"No object positions for {cfg['input'].name}")
    key_map = resolve_join_keys(list(df.columns))
    out = pd.DataFrame(
        {k: format_key(k, df[key_map[k]]) for k in keys}
        | {"x": df[x_col].to_numpy(), "y": df[y_col].to_numpy()}
    ).dropna()
    return out.drop_duplicates(keys, keep=False)


def position_files(cfg: dict) -> List[pathlib.Path]:
    # Files `object_positions(cfg)` reads (keep in sync), so the object-level
    # cache is invalidated when they change
    if cfg["position_source"] == "2d_annotated":
        pattern = f"*/4.annotated/{cfg['annotated_prefix']}_organoid.parquet"
        return sorted(_2d_profiles_dir.glob(pattern))
    if cfg["position_source"] == "3d_zedprofiler":
        return [ZEDPROFILER_POSITIONS_PATH]
    return []


def mutual_nearest_pairs(
    pos_a: pd.DataFrame, pos_b: pd.DataFrame, max_distance: float
) -> pd.DataFrame:
    # Rows of a and b that are each other's nearest neighbour within one FOV
    by_fov = ["Metadata_patient", "Metadata_fov"]
    groups_b = {key: g for key, g in pos_b.groupby(by_fov)}
    pairs = []
    for key, g_a in pos_a.groupby(by_fov):
        g_b = groups_b.get(key)
        if g_b is None:
            continue
        xy_a, xy_b = g_a[["x", "y"]].to_numpy(), g_b[["x", "y"]].to_numpy()
        d_ab, i_ab = cKDTree(xy_b).query(xy_a)
        _, i_ba = cKDTree(xy_a).query(xy_b)
        keep = (i_ba[i_ab] == np.arange(len(xy_a))) & (d_ab <= max_distance)
        pairs.append(
            pd.DataFrame(
                {
                    "row_a": g_a.index[keep],
                    "row_b": g_b.index[i_ab[keep]],
                    "distance_px": d_ab[keep],
                }
            )
        )
    return pd.concat(pairs, ignore_index=True)


def pair_objects(
    cfg_2d: dict, cfg_3d: dict, keys: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Individual organoids matched by position; same output shape as
    # `pair_profiles`, with one row per matched pair (no aggregation)
    obj_keys = keys + ["Metadata_object"]
    tables, positions = [], []
    for cfg in (cfg_2d, cfg_3d):
        df = read_keyed(cfg["input"], obj_keys)
        features = get_feature_columns(df)
        df = df.drop_duplicates(obj_keys, keep=False).reset_index(drop=True)
        pos = df[obj_keys].merge(
            object_positions(cfg),
            on=["Metadata_patient", "Metadata_fov", "Metadata_object"],
            how="left",
        )
        pos.index = df.index
        tables.append(df[obj_keys + features])
        positions.append(pos.dropna(subset=["x", "y"]))
    pairs = mutual_nearest_pairs(*positions, MAX_MATCH_DISTANCE_PX)
    meta_2d = tables[0].loc[pairs["row_a"], keys].reset_index(drop=True)
    meta_3d = tables[1].loc[pairs["row_b"], keys].reset_index(drop=True)
    # same FOV, so the condition should agree; drop any pair where it doesn't
    agree = (meta_2d == meta_3d).all(axis=1).to_numpy()
    pairs, meta_2d = pairs.loc[agree], meta_2d.loc[agree]
    index = pd.MultiIndex.from_frame(
        meta_2d.assign(Metadata_pair=np.arange(len(meta_2d)))
    )
    x_2d = tables[0].loc[pairs["row_a"]].drop(columns=obj_keys).set_axis(index)
    x_3d = tables[1].loc[pairs["row_b"]].drop(columns=obj_keys).set_axis(index)
    return x_2d, x_3d


def drop_uninformative(df: pd.DataFrame) -> pd.DataFrame:
    # Drop constant or overflowing features
    with np.errstate(over="ignore", invalid="ignore"):
        std = df.std()
    return df.loc[:, np.isfinite(std) & (std > 0)].astype(float)


def prepare_pair(
    x_2d: pd.DataFrame, x_3d: pd.DataFrame, missing_data: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Drop mostly missing features, then impute or drop the remaining gaps
    x_2d = x_2d.loc[:, x_2d.isna().mean() <= MAX_NAN_FRACTION]
    x_3d = x_3d.loc[:, x_3d.isna().mean() <= MAX_NAN_FRACTION]
    if missing_data == "median_impute":
        x_2d, x_3d = x_2d.fillna(x_2d.median()), x_3d.fillna(x_3d.median())
    elif missing_data == "complete_case":
        complete = x_2d.notna().all(axis=1) & x_3d.notna().all(axis=1)
        x_2d, x_3d = x_2d.loc[complete], x_3d.loc[complete]
    else:
        raise ValueError(f"Unknown missing_data mode {missing_data!r}")
    return drop_uninformative(x_2d), drop_uninformative(x_3d)


# ## The KSG estimator
#
# Histogram estimates of MI need a bin size, are biased, and break down beyond a few dimensions.
# The KSG estimator (Kraskov et al., 2004, estimator 1) works directly on the $N$ paired samples $(x_i, y_i)$:
#
# 1. For each point, find the distance $\varepsilon_i$ to its $k$-th nearest neighbour in the **joint** $(x, y)$ space, using the max-norm
#    $\lVert (x,y) \rVert = \max(\lVert x \rVert_\infty, \lVert y \rVert_\infty)$.
# 2. Count the neighbours *within that same distance* in each marginal space separately:
#    $n_x(i) = \#\{j \ne i : \lVert x_j - x_i \rVert < \varepsilon_i\}$, and $n_y(i)$ likewise.
# 3. Estimate
#
# $$
# \hat I(X;Y) = \psi(k) + \psi(N) - \big\langle \psi(n_x + 1) + \psi(n_y + 1) \big\rangle \quad \text{(nats)}
# $$
#
# where $\psi$ is the digamma function and $\langle\cdot\rangle$ averages over all points. Divide by $\ln 2$ for bits.
#
# **Intuition:** if 2D and 3D are strongly dependent, a point's joint neighbours are also its neighbours in each marginal space.
# The joint ball is then small relative to the marginal crowds, so $n_x$ and $n_y$ stay small and $\hat I$ is large.
# If they're independent, the joint ball has to reach out a long way, it sweeps up many marginal neighbours, and $\hat I \approx 0$.
#
# Features are z-scored first, which doesn't change MI but keeps the max-norm from being dominated by one large-scale feature.
# A $10^{-10}$ jitter breaks ties between identical values.
#
# **Which implementation.** scikit-learn's `mutual_info_regression` is the same KSG estimator, but only for one feature on each side.
# The per-feature analysis uses it (Analysis 2). The whole-profile analysis needs KSG between two *multi-dimensional* variables,
# which scikit-learn does not offer, so it uses the short implementation below. Both are checked against the Gaussian closed form.

# In[5]:


LN2 = np.log(2.0)


def _standardize(a: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # z-score each column and add a tiny jitter to break ties
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    a = (a - a.mean(axis=0)) / a.std(axis=0)
    return a + 1e-10 * rng.standard_normal(a.shape)


def ksg_mi(
    x: np.ndarray, y: np.ndarray, k: int = 3, rng: np.random.Generator = None
) -> float:
    # KSG estimator 1 of I(X;Y) in bits; x is (N, p), y is (N, q)
    rng = rng if rng is not None else np.random.default_rng(SEED)
    x, y = _standardize(x, rng), _standardize(y, rng)
    n = x.shape[0]

    # 1) distance to the k-th neighbour in the joint space (k+1: includes self)
    joint = np.hstack([x, y])
    eps = cKDTree(joint).query(joint, k=k + 1, p=np.inf)[0][:, -1]

    # 2) marginal neighbours strictly closer than eps (minus self)
    r = np.nextafter(eps, 0)
    n_x = cKDTree(x).query_ball_point(x, r=r, p=np.inf, return_length=True) - 1
    n_y = cKDTree(y).query_ball_point(y, r=r, p=np.inf, return_length=True) - 1

    # 3) KSG formula
    mi_nats = digamma(k) + digamma(n) - np.mean(digamma(n_x + 1) + digamma(n_y + 1))
    return mi_nats / LN2


def info_correlation(mi_bits: float) -> float:
    # Information coefficient of correlation r_I = sqrt(1 - 2^(-2I))
    return float(np.sqrt(1.0 - 2.0 ** (-2.0 * max(mi_bits, 0.0))))


# ### Sanity check against the Gaussian closed form
#
# For jointly Gaussian $X \in \mathbb{R}^p$, $Y \in \mathbb{R}^q$ with canonical correlations $\rho_1, \dots, \rho_{\min(p,q)}$, MI has an exact value:
#
# $$
# I(X;Y) = -\tfrac{1}{2}\sum_i \log_2\!\big(1 - \rho_i^2\big)
# $$
#
# We simulate data with known canonical correlations and check that the estimator recovers it.
# The per-feature function defined further down is checked against the same values.
#
# In one dimension the estimates scatter around the true value (at $N = 1000$ the standard deviation is a few hundredths of a bit,
# at $N = 300$ closer to 0.1 bits, so a single run can land above the truth).
# In several dimensions KSG is biased **downward** when the MI or the dimension is large relative to $N$.
# The second check below uses the real sample size of the `group` level ($N \approx 290$):
# with 10 PCs per side the estimate is a fraction of the true MI, and $r_I$ approaches 1 for any strong dependence, so 10-PC values separate comparisons poorly.
# Compare estimates made with the same number of principal components $c$ (introduced in Analysis 1) and similar $N$, and give most weight to $c = 2$ and $c = 5$.

# In[6]:


def simulate_gaussian(rhos: List[float], n: int, rng: np.random.Generator):
    # X, Y with canonical correlations `rhos`, then mixed by random linear maps
    # (invertible, so MI is unchanged)
    d = len(rhos)
    z_x = rng.standard_normal((n, d))
    noise = rng.standard_normal((n, d))
    z_y = z_x * np.array(rhos) + noise * np.sqrt(1 - np.array(rhos) ** 2)
    return z_x @ rng.standard_normal((d, d)), z_y @ rng.standard_normal((d, d))


rng = np.random.default_rng(SEED)
for rhos in ([0.0], [0.5], [0.9], [0.9, 0.5, 0.0]):
    x_sim, y_sim = simulate_gaussian(rhos, n=1000, rng=rng)
    true_mi = -0.5 * np.sum(np.log2(1 - np.array(rhos) ** 2))
    est_mi = ksg_mi(x_sim, y_sim, k=K_NEIGHBORS, rng=rng)
    print(f"rhos={rhos}: true MI = {true_mi:.3f} bits, KSG = {est_mi:.3f} bits")

# Bias at the group-level sample size, c canonical correlations of 0.5
print("\nN = 290, all canonical correlations 0.5:")
for c in PCA_COMPONENTS:
    true_mi = -0.5 * c * np.log2(1 - 0.25)
    est_mi = np.mean(
        [
            ksg_mi(
                *simulate_gaussian([0.5] * c, n=290, rng=rng), k=K_NEIGHBORS, rng=rng
            )
            for _ in range(5)
        ]
    )
    print(
        f"c={c:2d}: true MI = {true_mi:.2f} bits (r_I {info_correlation(true_mi):.3f}), "
        f"KSG = {est_mi:.2f} bits (r_I {info_correlation(est_mi):.3f})"
    )


# ## Analysis 1: whole-profile MI
#
# Profiles have hundreds to thousands of features but only as many paired rows as there are paired units.
# KSG needs the number of samples to be large relative to the dimension, so each side is first reduced to its top $c$ principal components:
#
# $$
# X \in \mathbb{R}^{N \times p_{2D}} \;\to\; X_c \in \mathbb{R}^{N \times c}, \qquad
# Y \in \mathbb{R}^{N \times p_{3D}} \;\to\; Y_c \in \mathbb{R}^{N \times c}
# $$
#
# and we estimate $I(X_c; Y_c)$. Using the same $c$ on both sides also takes care of 2D and 3D having different numbers of features.
# By the data processing inequality, the *population* MI of the top PCs cannot exceed that of the full profiles: $I(X_c; Y_c) \le I(X; Y)$.
# The *estimates* carry no such guarantee. $\hat I$, and the null-corrected value `mi_corrected_bits`, have their own finite-sample bias and variance
# (and the PCs are fitted on the same samples), so a reported value can lie above or below the population MI of either the PCs or the full profiles.
# We repeat it for several values of $c$ to check that the conclusions don't hinge on that choice.
#
# ### Nulls: what is shared beyond patient (or condition, or well)?
#
# KSG has finite-sample bias, so even independent data give $\hat I$ a little above or below 0. We estimate it by shuffling the 3D rows $B$ times and re-estimating:
#
# $$
# p = \frac{1 + \#\{b : \hat I_b^{\text{null}} \ge \hat I\}}{B + 1}, \qquad
# \hat I_{\text{corrected}} = \max\!\big(\hat I - \overline{\hat I^{\text{null}}},\, 0\big)
# $$
#
# and $r_I$ is computed from $\hat I_{\text{corrected}}$. Each pairing unit belongs to a patient, so an unrestricted shuffle (`null_type = "global"`) answers
# "do 2D and 3D share *any* information?", and part of that can be both modalities telling patients apart.
# A **stratified** shuffle moves 3D rows only among units with the same stratum, which keeps the shared stratum information in the null:
#
# | `null_type` | 3D rows shuffled within | $\hat I_{\text{corrected}}$ is the information shared beyond… | Levels |
# |---|---|---|---|
# | `global` | everything | nothing (any shared information) | all |
# | `patient` | the same patient/tumor | patient identity | all |
# | `condition` | the same patient × treatment × dose | the condition: shared heterogeneity between replicates | `well`, `fov`, `object` |
# | `well` | the same well | the well | `fov`, `object` |
#
# `patient` is the main null for the 2D ↔ 3D question: it removes the information that 2D and 3D share only because both distinguish patients.
# At the finer levels, `condition` asks whether 2D and 3D agree on how replicates of the *same* condition differ from each other.
#
# When a profile has fewer features or units than $c$, fewer PCs are used; `n_components` is the requested $c$ and
# `n_components_2d` / `n_components_3d` are the numbers actually used.

# In[7]:


def strata_codes(index: pd.MultiIndex) -> Dict[str, np.ndarray]:
    # Integer stratum per row for every null that applies to this index
    names = list(index.names)
    meta = index.to_frame(index=False).astype(str)
    codes, seen = {}, set()
    for null_type, keys in NULL_STRATA.items():
        keys = tuple(k for k in keys if k in names)
        # a null that stratifies on every key would leave the rows in place
        if len(keys) >= len(names) or keys in seen:
            continue
        seen.add(keys)
        if keys:
            codes[null_type] = pd.factorize(meta[list(keys)].agg("|".join, axis=1))[0]
        else:
            codes[null_type] = np.zeros(len(index), dtype=int)
    return codes


def stratified_permutation(groups: List[np.ndarray], n: int, rng) -> np.ndarray:
    # Permutation of range(n) that moves rows only within each group
    perm = np.arange(n)
    for members in groups:
        perm[members] = rng.permutation(members)
    return perm


def _null_ksg(pcs_2d, pcs_3d, groups, seed, k) -> float:
    rng = np.random.default_rng(seed)
    perm = stratified_permutation(groups, len(pcs_3d), rng)
    return ksg_mi(pcs_2d, pcs_3d[perm], k=k, rng=rng)


def profile_mi(
    x_2d: pd.DataFrame,
    x_3d: pd.DataFrame,
    n_components: int,
    strata: Dict[str, np.ndarray],
    k: int = 3,
    n_permutations: int = 200,
    rng: np.random.Generator = None,
    n_jobs: int = 1,
) -> List[dict]:
    # MI between the top-n_components PCs of the 2D and 3D profiles, with one
    # output row per null in `strata`
    rng = rng if rng is not None else np.random.default_rng(SEED)
    n = len(x_2d)
    c_2d = min(n_components, x_2d.shape[1], n - 2)
    c_3d = min(n_components, x_3d.shape[1], n - 2)

    def to_pcs(df, c):
        z = (df.values - df.values.mean(axis=0)) / df.values.std(axis=0)
        pca = PCA(n_components=c, random_state=SEED).fit(z)
        return pca.transform(z), pca.explained_variance_ratio_.sum()

    pcs_2d, var_2d = to_pcs(x_2d, c_2d)
    pcs_3d, var_3d = to_pcs(x_3d, c_3d)
    mi = ksg_mi(pcs_2d, pcs_3d, k=k, rng=rng)

    rows = []
    for null_type, codes in strata.items():
        groups = [np.flatnonzero(codes == g) for g in np.unique(codes)]
        seeds = rng.integers(0, 2**63 - 1, size=n_permutations)
        null = np.array(
            Parallel(n_jobs=n_jobs)(
                delayed(_null_ksg)(pcs_2d, pcs_3d, groups, s, k) for s in seeds
            )
        )
        mi_corrected = max(mi - null.mean(), 0.0)
        rows.append(
            {
                "n_components": n_components,
                "n_components_2d": c_2d,
                "n_components_3d": c_3d,
                "explained_variance_2d": var_2d,
                "explained_variance_3d": var_3d,
                "mi_bits": mi,
                "null_type": null_type,
                "n_strata": len(groups),
                "n_permutations": n_permutations,
                "null_mean_bits": null.mean(),
                "null_sd_bits": null.std(),
                "null_p95_bits": np.quantile(null, 0.95),
                "p_value": (1 + np.sum(null >= mi)) / (n_permutations + 1),
                "mi_corrected_bits": mi_corrected,
                "info_correlation": info_correlation(mi_corrected),
            }
        )
    return rows


# ### Sanity check: the patient null removes a pure patient effect
#
# We simulate 13 patients × 22 conditions where 2D and 3D share **only** a patient effect.
# The global null calls this highly significant; the within-patient null should not.

# In[8]:


rng = np.random.default_rng(SEED)
sim_index = pd.MultiIndex.from_product(
    [[f"P{i}" for i in range(13)], [f"T{j}" for j in range(22)]],
    names=["Metadata_patient", "Metadata_treatment"],
)
patient_effect = rng.standard_normal((13, 5)).repeat(22, axis=0)
sim_2d = pd.DataFrame(patient_effect + rng.standard_normal((len(sim_index), 5)))
sim_3d = pd.DataFrame(
    patient_effect @ rng.standard_normal((5, 5))
    + rng.standard_normal((len(sim_index), 5))
)
for row in profile_mi(
    sim_2d,
    sim_3d,
    n_components=2,
    strata=strata_codes(sim_index),
    k=K_NEIGHBORS,
    n_permutations=100,
    rng=rng,
    n_jobs=N_JOBS,
):
    print(
        f"{row['null_type']:>8}: p = {row['p_value']:.3f}, "
        f"r_I = {row['info_correlation']:.3f}"
    )


# ## Analysis 2: per-feature MI
#
# For every 2D feature $a$ and 3D feature $b$, we estimate $M_{ab} = \hat I(X_a; Y_b)$ with KSG in one dimension per side,
# using scikit-learn's `mutual_info_regression` (it clips negative estimates to 0).
# That's $p_{2D} \times p_{3D}$ estimates (millions for the larger comparisons), so the 3D features are split across `N_JOBS` worker processes.
# This analysis runs at the `group` level only.
#
# **Summary.** For each feature we record its best-matching feature in the other modality, $\max_a M_{ab}$ for a 3D feature $b$ (and $\max_b M_{ab}$ for a 2D feature $a$).
#
# **Null.** The whole matrix is recomputed with the 3D rows shuffled, giving a null matrix $M^{\text{null}}$, once for each null in `FEATURE_NULLS`
# (the within-`patient` shuffle, as in Analysis 1; a global null would cost another full matrix and is not used downstream).
# The test statistic is a *maximum* over many candidates, so the null applies the same maximum: for each 3D feature $b$ the null statistic is
# $\max_a M^{\text{null}}_{ab}$ over all 2D features, i.e. the best match the shuffled 3D feature finds by chance.
# (A single-pair null would be wrong: the best of $p_{2D}$ independent null pairs almost always beats the single-pair 95th percentile.)
# These null maxima are pooled across the 3D features of the comparison, so even one shuffled matrix gives $p_{3D}$ null values.
# Each feature then gets an empirical p-value against that pooled distribution,
#
# $$
# p_b = \frac{1 + \#\{b' : \max_a M^{\text{null}}_{ab'} \ge \max_a M_{ab}\}}{p_{3D} + 1},
# $$
#
# and the p-values are BH-adjusted across the features of each comparison, modality and null.
# A 3D feature is labelled **redundant with 2D** when its adjusted p-value is below `REDUNDANCY_ALPHA`; 2D features are handled the same way.
# Pooling assumes that the null maxima of different features are exchangeable (comparable in distribution), which holds roughly because every feature is z-scored and has the same $N$.
#
# The best-match MI is inflated by the same selection effect, so `max_mi_corrected_bits` subtracts the mean null maximum
# (the analogue of the profile-level correction), and `max_info_correlation` is computed from that corrected value.
# The fraction of redundant 3D features is a feature-level answer to the question of how much of what 3D measures 2D also measures.
# This is pairwise only: a 3D feature that is predictable from a *combination* of 2D features but not from any single one won't be flagged.

# In[9]:


def _feature_mi_block(x_2d: np.ndarray, y_block: np.ndarray, k: int) -> np.ndarray:
    # (p_2d, block) MI in nats between every 2D feature and each 3D feature
    return np.column_stack(
        [
            mutual_info_regression(
                x_2d, y_block[:, j], n_neighbors=k, random_state=SEED
            )
            for j in range(y_block.shape[1])
        ]
    )


def pairwise_feature_mi(
    x_2d: np.ndarray,
    x_3d: np.ndarray,
    k: int = 3,
    n_jobs: int = 1,
    desc: str = None,
) -> np.ndarray:
    # (p_2d, p_3d) matrix of 1D-1D KSG MI in bits, computed in parallel over
    # blocks of 3D features. A fixed random_state per call makes the result
    # independent of n_jobs.
    x_2d = np.asarray(x_2d, dtype=float)
    x_3d = np.asarray(x_3d, dtype=float)
    p_3d = x_3d.shape[1]
    block = max(1, -(-p_3d // (4 * n_jobs)))  # ~4 blocks per worker
    starts = list(range(0, p_3d, block))
    tasks = (
        delayed(_feature_mi_block)(x_2d, x_3d[:, s : s + block], k) for s in starts
    )
    mi = np.empty((x_2d.shape[1], p_3d))
    # one tick per 3D feature; no bar when desc is None
    with tqdm(total=p_3d, desc=desc, leave=False, disable=desc is None) as progress:
        results = Parallel(n_jobs=n_jobs, return_as="generator")(tasks)
        for s, cols in zip(starts, results):
            mi[:, s : s + cols.shape[1]] = cols
            progress.update(cols.shape[1])
    return mi / LN2


# check against the multivariate estimator and the Gaussian truth
rng = np.random.default_rng(SEED)
x_sim, y_sim = simulate_gaussian([0.9], n=300, rng=rng)
x_ind = rng.standard_normal((300, 1))
m = pairwise_feature_mi(np.hstack([x_sim, x_ind]), y_sim, k=K_NEIGHBORS)
print(f"true MI = {-0.5 * np.log2(1 - 0.81):.3f} bits")
print(f"KSG (ksg_mi) = {ksg_mi(x_sim, y_sim, k=K_NEIGHBORS, rng=rng):.3f} bits")
print(f"KSG (sklearn) dependent pair = {m[0, 0]:.3f}, independent pair = {m[1, 0]:.3f}")

# parallel and serial results must match exactly
x_par = rng.standard_normal((120, 40))
y_par = rng.standard_normal((120, 30))
assert np.array_equal(
    pairwise_feature_mi(x_par, y_par, k=K_NEIGHBORS, n_jobs=1),
    pairwise_feature_mi(x_par, y_par, k=K_NEIGHBORS, n_jobs=min(N_JOBS, 4)),
)


# In[ ]:


def best_match_summary(
    mi: np.ndarray,
    null: np.ndarray,
    names_2d: np.ndarray,
    names_3d: np.ndarray,
    null_type: str,
) -> pd.DataFrame:
    # Per-feature best match, tested against the null of the same maximum
    frames = []
    for modality, axis, names, partners in (
        ("3D", 0, names_3d, names_2d),
        ("2D", 1, names_2d, names_3d),
    ):
        observed = mi.max(axis=axis)
        null_max = np.sort(null.max(axis=axis))  # pooled null best matches
        n_null_ge = len(null_max) - np.searchsorted(null_max, observed, side="left")
        p_value = (1 + n_null_ge) / (len(null_max) + 1)
        q_value = false_discovery_control(p_value, method="bh")
        frames.append(
            pd.DataFrame(
                {
                    "modality": modality,
                    "null_type": null_type,
                    "feature_name": names,
                    "best_match": partners[mi.argmax(axis=axis)],
                    "max_mi_bits": observed,
                    "null_max_mean_bits": null_max.mean(),
                    "null_max_p95_bits": np.quantile(null_max, 1 - REDUNDANCY_ALPHA),
                    "p_value": p_value,
                    "q_value": q_value,
                    "redundant": q_value < REDUNDANCY_ALPHA,
                }
            )
        )
    summary = pd.concat(frames, ignore_index=True)
    summary["max_mi_corrected_bits"] = (
        summary["max_mi_bits"] - summary["null_max_mean_bits"]
    ).clip(lower=0.0)
    summary["max_info_correlation"] = [
        info_correlation(v) for v in summary["max_mi_corrected_bits"]
    ]
    return summary


def feature_mi_tables(
    x_2d: pd.DataFrame, x_3d: pd.DataFrame, rng: np.random.Generator
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Long-format MI matrix plus a per-feature best-match summary per null
    mi = pairwise_feature_mi(
        x_2d.values, x_3d.values, k=K_NEIGHBORS, n_jobs=N_JOBS, desc="Feature MI"
    )
    names_2d, names_3d = np.array(x_2d.columns), np.array(x_3d.columns)
    long_df = pd.DataFrame(
        {
            "feature_2d": np.repeat(names_2d, len(names_3d)),
            "feature_3d": np.tile(names_3d, len(names_2d)),
            "mi_bits": mi.ravel(),
        }
    )
    strata = strata_codes(x_2d.index)
    summaries = []
    for null_type in FEATURE_NULLS:
        if null_type not in strata:
            continue
        codes = strata[null_type]
        groups = [np.flatnonzero(codes == g) for g in np.unique(codes)]
        perm = stratified_permutation(groups, len(x_3d), rng)
        null = pairwise_feature_mi(
            x_2d.values,
            x_3d.values[perm],
            k=K_NEIGHBORS,
            n_jobs=N_JOBS,
            desc=f"Feature MI null ({null_type})",
        )
        summaries.append(best_match_summary(mi, null, names_2d, names_3d, null_type))
    return long_df, pd.concat(summaries, ignore_index=True)


# ## Run all comparisons
#
# For each comparison (2D × 3D and controls), the cell below:
#
# 1. Computes the per-feature MI matrix and summary at the `group` level.
# 2. For each pairing level that both profiles support, pairs the profiles and computes the whole-profile MI
#    for every missing-data mode, value in `PCA_COMPONENTS` and null.
#
# Results are cached as described above. A level is skipped when it has fewer than `MIN_PAIRED_GROUPS` paired units
# or when either side has no usable features after cleaning; any output left from an earlier run is then deleted, so the combined tables
# only hold comparisons that are valid now. The pairing report printed after the loop lists the units and features of every comparison it paired.

# In[10]:


_mi_dir.mkdir(parents=True, exist_ok=True)
MIN_PAIRED_GROUPS = 10
pairing_report = []
# In-memory aggregates are only reused within one run of this cell, so a
# rerun after the inputs change reads them again (the disk cache is validated)
_agg_cache.clear()


def comparison_meta(comp: dict, level: str) -> dict:
    # Columns identifying the comparison, attached to every output row
    return {
        "comparison": comp["name"],
        "comparison_type": comp["comparison_type"],
        "profile_2d": comp["key_2d"],
        "profile_3d": comp["key_3d"],
        "group_label_2d": comp["cfg_2d"]["group_label"],
        "group_label_3d": comp["cfg_3d"]["group_label"],
        "resolution": comp["cfg_2d"]["resolution"],
        "stage": comp["cfg_2d"]["stage"],
        "agg_mode_3d": comp["cfg_3d"]["agg_mode"] or "none",
        "level": level,
    }


def comparison_levels(comp: dict) -> Dict[str, List[str]]:
    # Pairing levels this comparison supports, with their join keys
    paths = comp["cfg_2d"]["input"], comp["cfg_3d"]["input"]
    levels = {}
    for level in LEVELS:
        if level == "object" and not (
            comp["cfg_2d"]["position_source"] and comp["cfg_3d"]["position_source"]
        ):
            continue
        keys = level_keys(*paths, level)
        if keys:
            levels[level] = keys
    return levels


def usable(x_2d: pd.DataFrame, x_3d: pd.DataFrame) -> str:
    # Reason a paired table can't be analysed, or "" when it can
    if len(x_2d) < MIN_PAIRED_GROUPS:
        return f"{len(x_2d)} paired units (minimum {MIN_PAIRED_GROUPS})"
    empty = [side for side, x in (("2D", x_2d), ("3D", x_3d)) if x.shape[1] == 0]
    if empty:
        return f"no usable features on the {' and '.join(empty)} side"
    return ""


def remove_outputs(paths: List[pathlib.Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


# Cache fingerprints: the code and parameters each analysis depends on.
# N_JOBS is left out because it does not change results.
_pairing_code = code_text(
    pair_profiles,
    pair_objects,
    object_positions,
    mutual_nearest_pairs,
    level_keys,
    read_keyed,
    format_key,
    prepare_pair,
    drop_uninformative,
    load_aggregated,
    resolve_join_keys,
    get_feature_columns,
    comparison_meta,
    usable,
    _standardize,
    info_correlation,
    strata_codes,
    stratified_permutation,
    JOIN_KEY_CANDIDATES=JOIN_KEY_CANDIDATES,
    REQUIRED_KEYS=REQUIRED_KEYS,
    CONDITION_KEYS=CONDITION_KEYS,
    LEVEL_EXTRA_KEYS=LEVEL_EXTRA_KEYS,
    MAX_NAN_FRACTION=MAX_NAN_FRACTION,
    MAX_MATCH_DISTANCE_PX=MAX_MATCH_DISTANCE_PX,
    MIN_PAIRED_GROUPS=MIN_PAIRED_GROUPS,
    NULL_STRATA=NULL_STRATA,
    K_NEIGHBORS=K_NEIGHBORS,
    SEED=SEED,
)
profile_code = _pairing_code + code_text(
    profile_mi,
    _null_ksg,
    ksg_mi,
    PCA_COMPONENTS=PCA_COMPONENTS,
    N_PERMUTATIONS=N_PERMUTATIONS,
    MISSING_DATA_MODES=MISSING_DATA_MODES,
)
feature_code = _pairing_code + code_text(
    feature_mi_tables,
    best_match_summary,
    pairwise_feature_mi,
    _feature_mi_block,
    FEATURE_LEVEL=FEATURE_LEVEL,
    FEATURE_NULLS=FEATURE_NULLS,
    REDUNDANCY_ALPHA=REDUNDANCY_ALPHA,
)


def is_done(step: str, outputs: List[pathlib.Path], inputs, code: str) -> bool:
    # Whether `outputs` can be reused (see SKIP_EXISTING)
    if os.environ.get(FORCE_ENV_VAR, "") == "1":
        return False
    if SKIP_EXISTING and all(path.exists() for path in outputs):
        return True
    return is_fresh(step, results_root, CODE_PATH, outputs, inputs, code)


def run_feature_analysis(comp: dict, keys: List[str], inputs) -> None:
    # Analysis 2 at FEATURE_LEVEL, with median imputation
    outputs = [comp["feature_output"], comp["feature_summary_output"]]
    if is_done(FEATURE_CACHE_STEP, outputs, inputs, feature_code):
        return
    x_2d, x_3d = prepare_pair(*pair_profiles(*inputs, keys), "median_impute")
    reason = usable(x_2d, x_3d)
    if reason:
        tqdm.write(f"Skipped feature MI for {comp['name']}: {reason}")
        remove_outputs(outputs)
        return
    rng = np.random.default_rng([SEED, 1])
    feature_df, feature_summary = feature_mi_tables(x_2d, x_3d, rng)
    meta = comparison_meta(comp, FEATURE_LEVEL) | {
        "n_paired_groups": len(x_2d),
        "n_features_2d": x_2d.shape[1],
        "n_features_3d": x_3d.shape[1],
    }
    for col, val in meta.items():
        feature_summary[col] = val
    feature_df.to_parquet(comp["feature_output"], index=False)
    feature_summary.to_parquet(comp["feature_summary_output"], index=False)
    mark_fresh(
        FEATURE_CACHE_STEP, results_root, CODE_PATH, outputs, inputs, feature_code
    )


def run_profile_analysis(comp: dict, level: str, keys: List[str], inputs) -> None:
    # Analysis 1 at one pairing level, for every missing-data mode
    output = comp["profile_outputs"][level]
    if level == "object":
        # object pairing also reads the position files
        inputs = list(inputs) + [
            path
            for cfg in (comp["cfg_2d"], comp["cfg_3d"])
            for path in position_files(cfg)
        ]
    if is_done(PROFILE_CACHE_STEP, [output], inputs, profile_code):
        return
    if level == "object":
        x_2d_raw, x_3d_raw = pair_objects(comp["cfg_2d"], comp["cfg_3d"], keys)
    else:
        x_2d_raw, x_3d_raw = pair_profiles(*inputs, keys)
    rows = []
    for mode_index, missing_data in enumerate(MISSING_DATA_MODES):
        x_2d, x_3d = prepare_pair(x_2d_raw, x_3d_raw, missing_data)
        reason = usable(x_2d, x_3d)
        pairing_report.append(
            {
                "comparison": comp["name"],
                "level": level,
                "missing_data": missing_data,
                "join_keys": ", ".join(keys),
                "n_paired_units": len(x_2d),
                "n_features_2d": x_2d.shape[1],
                "n_features_3d": x_3d.shape[1],
                "skipped": reason,
            }
        )
        if reason:
            tqdm.write(f"Skipped {comp['name']} ({level}, {missing_data}): {reason}")
            continue
        # own seed stream per level and mode, so results don't depend on
        # which other analyses run in the same session
        rng = np.random.default_rng([SEED, 0, LEVELS.index(level), mode_index])
        meta = comparison_meta(comp, level) | {
            "missing_data": missing_data,
            "n_paired_groups": len(x_2d),
            "n_paired_units_before_missing": len(x_2d_raw),
            "n_features_2d": x_2d.shape[1],
            "n_features_3d": x_3d.shape[1],
        }
        strata = strata_codes(x_2d.index)
        for c in PCA_COMPONENTS:
            for row in profile_mi(
                x_2d,
                x_3d,
                n_components=c,
                strata=strata,
                k=K_NEIGHBORS,
                n_permutations=N_PERMUTATIONS[level],
                rng=rng,
                n_jobs=N_JOBS,
            ):
                rows.append(meta | row)
    if not rows:
        remove_outputs([output])
        return
    pd.DataFrame(rows).to_parquet(output, index=False)
    mark_fresh(
        PROFILE_CACHE_STEP, results_root, CODE_PATH, [output], inputs, profile_code
    )


comparison_levels_used = {}
for comp in tqdm(comparisons, desc="Comparisons", unit="comp", leave=True):
    inputs = [comp["cfg_2d"]["input"], comp["cfg_3d"]["input"]]
    levels = comparison_levels(comp)
    comparison_levels_used[comp["name"]] = list(levels)
    # outputs of levels this comparison no longer supports are stale
    remove_outputs(
        [path for lvl, path in comp["profile_outputs"].items() if lvl not in levels]
    )
    run_feature_analysis(comp, levels[FEATURE_LEVEL], inputs)
    for level, keys in tqdm(levels.items(), desc="Levels", leave=False):
        run_profile_analysis(comp, level, keys, inputs)

# Pairing report: only levels recomputed in this run (cached ones are not
# re-paired). A low n_paired_units usually means mismatched key spellings.
if pairing_report:
    print(pd.DataFrame(pairing_report).to_string(index=False))
else:
    print("Pairing report: all comparisons were cached, nothing was re-paired.")


# In[11]:


# Combine results across comparisons. Only outputs of the current comparisons
# and levels are read (outputs of skipped comparisons were deleted above).
# Skipped when no per-comparison output has changed, so the combined files
# keep their mtime and notebook 7b's cache stays valid.
all_profile_path = _mi_dir / "all_profile_mi.parquet"
all_feature_summary_path = _mi_dir / "all_feature_mi_summary.parquet"
combined_outputs = [all_profile_path, all_feature_summary_path]
profile_inputs = [
    c["profile_outputs"][level]
    for c in comparisons
    for level in comparison_levels_used[c["name"]]
    if c["profile_outputs"][level].exists()
]
summary_inputs = [
    c["feature_summary_output"]
    for c in comparisons
    if c["feature_summary_output"].exists()
]
combined_inputs = profile_inputs + summary_inputs
n_expected = sum(len(levels) for levels in comparison_levels_used.values())
n_missing_profile = n_expected - len(profile_inputs)
n_missing_feature = len(comparisons) - len(summary_inputs)
if n_missing_profile or n_missing_feature:
    print(
        f"Note: no results for {n_missing_profile} comparison x level profile and "
        f"{n_missing_feature} feature analyses (skipped for too few units or no "
        "features, or the run above did not finish)."
    )

if is_fresh(CACHE_STEP, results_root, CODE_PATH, combined_outputs, combined_inputs):
    print("Using cached result: combined MI tables")
    profile_results = pd.read_parquet(all_profile_path)
    feature_summaries = pd.read_parquet(all_feature_summary_path)
else:
    profile_results = pd.concat(
        [
            pd.read_parquet(path)
            for path in tqdm(profile_inputs, desc="Combine profile MI")
        ],
        ignore_index=True,
    )
    feature_summaries = pd.concat(
        [
            pd.read_parquet(path)
            for path in tqdm(summary_inputs, desc="Combine feature MI")
        ],
        ignore_index=True,
    )
    profile_results.to_parquet(all_profile_path, index=False)
    feature_summaries.to_parquet(all_feature_summary_path, index=False)
    mark_fresh(CACHE_STEP, results_root, CODE_PATH, combined_outputs, combined_inputs)

redundancy = (
    feature_summaries.groupby(["comparison", "null_type", "modality"])["redundant"]
    .mean()
    .unstack("modality")
    .rename(
        columns={"2D": "frac_2d_redundant_with_3d", "3D": "frac_3d_redundant_with_2d"}
    )
)

# r_I at 5 PCs, median-imputed, by level and null
profile_results.loc[
    (profile_results["missing_data"] == "median_impute")
    & (profile_results["n_components"] == 5)
].pivot_table(
    index=[
        "comparison_type",
        "resolution",
        "stage",
        "group_label_2d",
        "group_label_3d",
        "agg_mode_3d",
    ],
    columns=["level", "null_type"],
    values="info_correlation",
).round(3)


# In[12]:


redundancy.round(3)


# In[ ]:


# Imputation sensitivity: r_I with median imputation vs complete cases
# (5 PCs, patient null), and the units each mode kept
sensitivity = profile_results.loc[
    (profile_results["n_components"] == 5) & (profile_results["null_type"] == "patient")
].pivot_table(
    index=["comparison", "level"],
    columns="missing_data",
    values=["info_correlation", "n_paired_groups"],
)
sensitivity.describe().round(3)


# ## Reading the results
#
# **Whole profile (`all_profile_mi.parquet`)**: one row per comparison × `level` × `missing_data` × `n_components` × `null_type`.
#
# - `mi_corrected_bits` is the shared information between the top-$c$ PCs of 2D and 3D, after subtracting the mean of the chosen null.
# - `info_correlation` ($r_I$) is the same quantity on a 0–1 scale. Near 0: 2D and 3D measure different things. Near 1: they measure the same thing.
# - `null_type` says what the value is *beyond*: `global` (anything), `patient` (patient identity), `condition` (the patient × treatment × dose phenotype), `well`.
#   Read `patient` as the main 2D ↔ 3D result; `global` minus `patient` is roughly the part of the shared information that is patient identity.
# - `level` is the pairing unit (`group`, `well`, `fov`, `object`). At the finer levels the `condition` null shows whether 2D and 3D agree on
#   heterogeneity between replicates of the same condition.
# - `missing_data` is `median_impute` or `complete_case`. A result worth reporting should hold under both.
# - `p_value` tests whether there is *any* shared information beyond the null's strata, not whether it is large.
# - If $r_I$ changes a lot across `n_components`, the result depends on how many PCs you keep. Compare it with `explained_variance_2d/3d`.
#
# **Per feature (`all_feature_mi_summary.parquet`)**: one row per feature × `null_type`, at the `group` level.
#
# - `frac_3d_redundant_with_2d`: the fraction of 3D features whose best-matching 2D feature shares more information than the best match
#   would by chance (BH-adjusted `q_value` < `REDUNDANCY_ALPHA`). `frac_2d_redundant_with_3d` is the reverse. The two fractions need not be equal.
#   A low value means most 3D features capture something no single 2D feature captures.
# - `max_mi_corrected_bits` / `max_info_correlation`: the strength of each feature's best match after subtracting the mean null best match.
# - `null_type` is `patient`: matches are tested against the best match a feature finds when shuffled within patients.
# - The full matrix (`*_feature_mi_v3.parquet`) can be clustered or plotted as a heatmap to see *which* feature groups overlap.
#
# **Caveats**
#
# - At the `group` and `well` levels, aggregation averages out variation within the unit; the `object` level keeps it but covers only matched organoids.
# - With few paired units, MI estimates are noisy. Trust the null-corrected values and the comparisons between levels and stages more than any single number.
# - The normal and fs stages are aggregated here by median, while the agg stage files keep their own upstream aggregation. Differences between stages partly reflect that.
# - If a 2D projection is derived from the same 3D image stack, high MI is partly guaranteed by construction (data processing inequality). The more informative signal is how much of 3D is **not** shared.
