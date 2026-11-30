#!/usr/bin/env python
# coding: utf-8

# # Example cell crops for Figure 4 panel M (with human review)
#
# Pick example single cells for DMSO, MEKi, and staurosporine in every tumor type
# on the features of L and M, crop them from the z-stack images, let a person
# review the crops, and save the crops plus a selection table for
# `assembled_figure.r` (panel M, laid out like L: features in rows, tumor types
# in columns; the chosen cells are also marked on their violins in L).
#
# 1. **Features.** The starred features of panel K (`shown_in_l_m` in
#    `results/feature_divergence.parquet` from `calculate_feature_divergence`,
#    its `FOCUS_FEATURES`).
# 2. **Patient.** For each feature and tumor type, one patient with images on the
#    mount and DMSO, MEKi, and staurosporine cells: those where MEKi moves in the
#    median direction first, then the largest three-group separation.
# 3. **Candidates.** In that patient's per-object normalized profile, a random
#    sample (MAX_CANDIDATES, seed SAMPLE_SEED) of each group's cells near the
#    group's median (MEDIAN_BANDS, the same rule for every group and tumor type,
#    so the examples are typical cells). When a band gives fewer than REVIEW_POOL
#    usable crops, the search widens to the next band. Cells marked good or use
#    earlier under this rule are always kept; picks made under the earlier rule
#    (tails) stay in the reviews file but are not used. Quality filters
#    (AGENTS.md), on the shown z-slice: the largest mask piece holds at least
#    MIN_LARGEST_PIECE_FRACTION of the mask, solidity at least MIN_SOLIDITY, the
#    nucleus covers at least MIN_NUCLEUS_FRACTION of the cell, and the median DNA
#    intensity in the nucleus is at least MIN_DNA_SIGNAL_RATIO x the median
#    outside all cells. The cell must also span Z_SLICES_RANGE z-slices. Up to
#    REVIEW_POOL candidates per feature x tumor type x group are cropped for
#    review, and cells marked bad are skipped.
# 4. **Review.** In the notebook, every candidate crop is shown with buttons:
#    *good*, *bad* (never offered again), or *use* (the crop shown in M; one per
#    feature x group). Every click is saved to
#    `results/example_cell_reviews.parquet`, a rejected crop is replaced by the
#    next candidate, and the crops of M are written again. **Undo** reverts the
#    last click. The script (`scripts/select_example_cells.py`) skips the widget
#    and uses the saved reviews.
# 5. **Selection.** Cells are picked by eye. Per feature x tumor type x group:
#    the cell marked *use* is always shown, also when it illustrates another
#    feature too. Otherwise the sharpest cell marked *good*, otherwise the
#    automatic pick (the sharpest candidate); for these, no two examples of a
#    treatment group come from the same image.
# 6. **Crops** (the single-cell crop style of AGENTS.md). One z-slice through the
#    centre of the cell's nucleus, in a CROP_PX square centred on the cell's
#    bounding box in that slice, at the images' native pixel size (zero-padded
#    outside the image). Each crop shows the stain(s) the feature measures with
#    DNA, of the deconvolved images. Contrast is set per crop and channel (the
#    BLACK_PERCENTILE of the non-zero pixels of the crop to the WHITE_PERCENTILE
#    inside the cell), so brightness cannot be compared between crops. Pixels
#    outside the cell are dimmed to OUTSIDE_DIM, and the cell outline is white,
#    1 px, on the inner mask boundary. The channels are blended and the
#    SCALE_BAR_UM scale bar of every crop is drawn with `microfilm`. Text and the
#    stain legend are drawn by the montage and by `assembled_figure.r`.
# 7. **Cache.** The crop of every checked cell (and every rejection) is saved in
#    `data/example_cells_cache/`, so the images on the mount are read once per
#    cell. Changing a crop setting or quality filter makes new cache entries.
#    After the images on the mount change, set REBUILD_CACHE to True for one run.
#
# **Workflow:** run every cell once, then click the buttons in the review widget.
# No cell has to be run again.

# In[ ]:


import functools
import hashlib
import io
import json
import os
import pathlib
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skimage.filters
import skimage.io
import skimage.measure
import skimage.segmentation
import tifffile
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from microfilm import colorify
from microfilm.microplot import microshow
from notebook_init_utils.notebook_init_utils import bandicoot_check, init_notebook
from PIL import Image
from tqdm.auto import tqdm

root_dir, in_notebook = init_notebook()

images_base_dir = bandicoot_check(
    bandicoot_mount_path=pathlib.Path(os.path.expanduser("~/mnt/bandicoot")),
    root_dir=root_dir,
)


# In[ ]:


figure_dir = root_dir / "figures" / "assembled_figure_4.5"
# the K-M feature selection and per-patient divergence, from
# calculate_feature_divergence
divergence_path = figure_dir / "results" / "feature_divergence.parquet"
patient_divergence_path = (
    figure_dir / "results" / "feature_divergence_per_patient.parquet"
)
profiles_3d_dir = root_dir / "data" / "profiles_3D"
crops_dir = figure_dir / "data" / "example_cells"
selection_path = figure_dir / "results" / "example_cells.parquet"
# every patient's tumor type
all_patients_profile_path = (
    profiles_3d_dir
    / "all_patients"
    / "0.normalized_profiles"
    / "sc_norm_norm_profile.parquet"
)
# the reviewer's verdict per candidate crop (good / bad / use)
reviews_path = figure_dir / "results" / "example_cell_reviews.parquet"
# image data of the checked cells, one parquet file per cell
cache_dir = figure_dir / "data" / "example_cells_cache"
crops_dir.mkdir(parents=True, exist_ok=True)
cache_dir.mkdir(parents=True, exist_ok=True)
selection_path.parent.mkdir(parents=True, exist_ok=True)

EXCLUDED_PATIENT = "NF0037_T1_CQ1"  # re-imaged QC replicate
MEK_DRUGS = ["Binimetinib", "Mirdametinib", "Trametinib", "Selumetinib"]
GROUPS = ["DMSO", "MEKi", "Staurosporine"]
# the columns of L and M, in order
TUMOR_TYPES = ["cNF", "pNF", "MPNST", "Other"]
# saved with every verdict; good / use verdicts of another sampling rule are
# kept in the reviews file but not used
SAMPLING_RULE = "median"
# deconvolved images: much less noise than the raw z-stacks, same geometry
IMAGE_STAGE = "deconvolved_images"
# stain of each channel (405, 488, 555, 640) and its color, blended additively
CHANNEL_NAMES = ["DNA", "ER", "AGP", "Mito"]
CHANNEL_RGB = np.array(
    [[0.0, 0.65, 0.84], [0.0, 0.65, 0.32], [0.8, 0.0, 0.8], [0.84, 0.1, 0.11]]
)
# side (image pixels) of every crop; not resized, so all crops share one scale
CROP_PX = 320
# xy pixel size (Metadata_Microscopy_XResolutionUm of the profiles)
PIXEL_SIZE_UM = 0.101
SCALE_BAR_UM = 10
# scale bar of every crop (microfilm): its label size in points at CROP_DPI, and
# its thickness as a fraction of the crop
SCALE_BAR_FONT_SIZE = 20
SCALE_BAR_THICKNESS = 0.025
# resolution of the canvas microfilm draws on; with CROP_PX it keeps one image
# pixel per output pixel
CROP_DPI = 100
# contrast per crop and channel: black at this percentile of the crop's non-zero
# pixels, white at this percentile of the pixels inside the cell
BLACK_PERCENTILE = 25.0
WHITE_PERCENTILE = 99.5
# brightness of the pixels outside the cell, relative to inside
OUTSIDE_DIM = 0.4
OUTLINE_RGB = (255, 255, 255)
# quantile bands the candidate cells are sampled from, around each group's
# median: the first band, then wider ones, used only while a group has fewer
# than REVIEW_POOL usable crops (e.g. a patient with few staurosporine cells)
MEDIAN_BANDS = ((0.45, 0.55), (0.35, 0.65), (0.25, 0.75), (0.0, 1.0))
# cells sampled at random from each band step (all of them when fewer)
MAX_CANDIDATES = 100
SAMPLE_SEED = 0
# True reads every cell from the mount again and overwrites its cache file
REBUILD_CACHE = False
# part of every cache key: raise it when the code that loads a cell changes
CACHE_VERSION = 2
# usable candidate crops per feature x tumor type x group shown for review
REVIEW_POOL = 6
# size (pixels) of a candidate crop in the review widget
REVIEW_TILE_PX = 240
# quality filters on the shown z-slice: smallest share of the cell mask in its
# largest piece, smallest solidity (area / convex hull area), smallest share of
# the cell covered by its nucleus, and smallest ratio of the median DNA
# intensity in the nucleus to the median outside all cells
MIN_LARGEST_PIECE_FRACTION = 0.97
MIN_SOLIDITY = 0.8
MIN_NUCLEUS_FRACTION = 0.15
MIN_DNA_SIGNAL_RATIO = 3.0
# number of z-slices the cell may span (inclusive)
Z_SLICES_RANGE = (3, 30)


# ## Features of L and M

# In[ ]:


# the starred features of panel K, strongest first, and their per-patient
# MEKi vs DMSO divergence (used to choose the patient shown for each feature)
divergence_df = pd.read_parquet(divergence_path)
top_features_df = (
    divergence_df.loc[divergence_df["shown_in_l_m"]]
    .sort_values("k_order")
    .reset_index(drop=True)
)
assert not top_features_df.empty, "no feature selected for L and M"
patient_tumor_type = (
    pd.read_parquet(
        all_patients_profile_path,
        columns=["Metadata_Biology_PatientTumor", "Metadata_Biology_TumorType"],
    )
    .drop_duplicates("Metadata_Biology_PatientTumor")
    .set_index("Metadata_Biology_PatientTumor")["Metadata_Biology_TumorType"]
    .to_dict()
)
assert set(patient_tumor_type.values()) <= set(TUMOR_TYPES)
patient_divergence_df = pd.read_parquet(patient_divergence_path)
patient_divergence_df = patient_divergence_df.loc[
    patient_divergence_df["patient"] != EXCLUDED_PATIENT
]
top_features_df[
    [
        "feature",
        "median_ks_min_pair",
        "median_ks_meki",
        "median_ks_staurosporine",
        "median_ks_meki_vs_staurosporine",
    ]
]


# ## Candidate cells per group

# In[ ]:


location_cols = [
    f"Metadata_Location_Cell_{axis}"
    for axis in ["CenterX", "CenterY", "CenterZ", "MinZ", "MaxZ"]
]
metadata_cols = [
    "Metadata_Biology_PatientTumor",
    "Metadata_Experiment_Treatment",
    "Metadata_Experiment_Dose",
    "Metadata_Experiment_Unit",
    "Metadata_Experiment_WellFOV",
    "Metadata_Object_ObjectID",
] + location_cols


def treatment_group(treatment: pd.Series) -> pd.Series:
    # DMSO, MEKi (any MEK drug or dose), Staurosporine; anything else is NaN
    group = treatment.where(treatment.isin(["DMSO", "Staurosporine"]))
    return group.mask(treatment.isin(MEK_DRUGS), "MEKi")


def load_patient_cells(patient: str, features: list) -> pd.DataFrame:
    path = profiles_3d_dir / patient / "5.normalized_profiles" / "sc_norm.parquet"
    df = pd.read_parquet(path, columns=metadata_cols + features)
    df["group"] = treatment_group(df["Metadata_Experiment_Treatment"])
    return df.dropna(subset=["group"])


REVIEW_KEY = ["feature", "group", "patient", "well_fov", "object_id"]


def load_reviews() -> pd.DataFrame:
    # every saved verdict, or an empty table before the first review; verdicts
    # saved before the sampling rule was recorded were made on the tails
    if not reviews_path.exists():
        return pd.DataFrame(columns=REVIEW_KEY + ["verdict", "sampling"])
    reviews = pd.read_parquet(reviews_path)
    if "sampling" not in reviews:
        reviews["sampling"] = "tails"
    return reviews.fillna({"sampling": "tails"})


def is_active(reviews: pd.DataFrame) -> pd.Series:
    # verdicts in use: those of the current sampling rule, and every "bad" (a
    # judgement of the crop's quality)
    return (reviews["sampling"] == SAMPLING_RULE) | (reviews["verdict"] == "bad")


# cells reviewed good or use earlier, per feature, group, and patient
kept_cells = {}
saved_reviews = load_reviews()
for review in saved_reviews.loc[is_active(saved_reviews)].itertuples():
    if review.verdict in ("good", "use"):
        kept_cells.setdefault(
            (review.feature, review.group, review.patient), set()
        ).add((review.well_fov, int(review.object_id)))

selections = []
feature_tumor_types = [
    (rec, tumor_type)
    for rec in top_features_df.itertuples()
    for tumor_type in TUMOR_TYPES
]
for rec, tumor_type in tqdm(
    feature_tumor_types, desc="Candidate cells per feature and tumor type"
):
    feature_divergence = patient_divergence_df.loc[
        (patient_divergence_df["feature"] == rec.feature)
        & (patient_divergence_df["patient"].map(patient_tumor_type) == tumor_type)
    ].copy()
    # MEKi moves in the same direction as in the median over all patients
    feature_divergence["aligned"] = (
        feature_divergence["ks_meki"] * np.sign(rec.median_ks_meki) > 0
    )
    # aligned patients first, then those whose three groups are furthest apart
    ranked = feature_divergence.sort_values(
        ["aligned", "ks_min_pair"], ascending=False, na_position="last"
    )
    for patient in ranked["patient"]:
        # a patient without images on the mount or cached cells cannot be cropped
        if not (images_base_dir / "data" / patient / IMAGE_STAGE).exists() and not any(
            cache_dir.glob(f"{patient}__*.parquet")
        ):
            continue
        cells = load_patient_cells(patient, [rec.feature]).dropna(subset=[rec.feature])
        if set(GROUPS) <= set(cells["group"]):
            break
    else:
        print(f"No {tumor_type} patient has all three groups for {rec.feature}")
        continue
    patient_ks = feature_divergence.loc[
        feature_divergence["patient"] == patient, "ks_min_pair"
    ].iloc[0]
    for group in GROUPS:
        group_cells = cells.loc[cells["group"] == group]
        group_median = group_cells[rec.feature].median()
        # cells reviewed good or use earlier stay candidates, also outside the
        # band or the sample
        kept_ids = kept_cells.get((rec.feature, group, patient), set())
        is_kept = pd.Series(
            [
                (fov, int(obj)) in kept_ids
                for fov, obj in zip(
                    group_cells["Metadata_Experiment_WellFOV"],
                    group_cells["Metadata_Object_ObjectID"],
                )
            ],
            index=group_cells.index,
        )
        # step 0: the reviewed cells, each with the narrowest band holding its
        # value (for the figure legend); step i: a sample of the cells in the
        # i-th band that are not in an earlier (narrower) band
        kept = group_cells.loc[is_kept]
        kept_bands = np.array(
            [
                next(
                    (
                        band
                        for band in MEDIAN_BANDS
                        if pd.Series(value).between(
                            *group_cells[rec.feature].quantile(band)
                        )[0]
                    ),
                    (np.nan, np.nan),
                )
                for value in kept[rec.feature]
            ],
            dtype=float,
        ).reshape(-1, 2)
        steps = [
            kept.assign(
                search_step=0, band_low=kept_bands[:, 0], band_high=kept_bands[:, 1]
            )
        ]
        seen = is_kept.copy()
        for step, band in enumerate(MEDIAN_BANDS, start=1):
            band_values = group_cells[rec.feature].quantile(band).to_numpy()
            new = group_cells[rec.feature].between(*band_values) & ~seen
            seen |= new
            steps.append(
                group_cells.loc[new]
                .sample(n=min(MAX_CANDIDATES, int(new.sum())), random_state=SAMPLE_SEED)
                .assign(search_step=step, band_low=band[0], band_high=band[1])
            )
        sampled = pd.concat(steps)
        for candidate_rank, cell in enumerate(sampled.itertuples()):
            selections.append(
                {
                    "feature": rec.feature,
                    "feature_type": rec.Feature_type,
                    "median_ks_meki": rec.median_ks_meki,
                    "median_ks_min_pair": rec.median_ks_min_pair,
                    "tumor_type": tumor_type,
                    "patient": patient,
                    "patient_ks_min_pair": patient_ks,
                    "group": group,
                    "treatment": cell.Metadata_Experiment_Treatment,
                    "dose": cell.Metadata_Experiment_Dose,
                    "unit": cell.Metadata_Experiment_Unit,
                    "well_fov": cell.Metadata_Experiment_WellFOV,
                    "object_id": int(cell.Metadata_Object_ObjectID),
                    "value": sampled.loc[cell.Index, rec.feature],
                    "group_median": group_median,
                    "search_step": cell.search_step,
                    "band_low": cell.band_low,
                    "band_high": cell.band_high,
                    "center_x": cell.Metadata_Location_Cell_CenterX,
                    "center_y": cell.Metadata_Location_Cell_CenterY,
                    "center_z": cell.Metadata_Location_Cell_CenterZ,
                    "min_z": cell.Metadata_Location_Cell_MinZ,
                    "max_z": cell.Metadata_Location_Cell_MaxZ,
                    "candidate_rank": candidate_rank,
                }
            )
candidates_df = pd.DataFrame(selections)
candidates_df.groupby(["feature", "tumor_type", "group"], sort=False).size()


# ## Crop helpers

# In[ ]:


def channel_paths_for(image_dir: pathlib.Path) -> list:
    # fluorescence channels in wavelength order (405, 488, 555, 640)
    return [
        p
        for p in sorted(image_dir.glob("*.tif*"))
        if "TRANS" not in p.name and "mask" not in p.name.lower()
    ]


def mask_path_for(patient: str, well_fov: str, name: str) -> pathlib.Path:
    # name: "cell" or "nuclei"
    return (
        images_base_dir
        / "data"
        / patient
        / "segmentation_masks"
        / well_fov
        / f"{name}_mask.tiff"
    )


@functools.lru_cache(maxsize=None)
def mask_shape(patient: str, well_fov: str):
    # (z, y, x) size of a field of view's 3D cell segmentation, from the TIFF
    # header only, or None without a mask
    path = mask_path_for(patient, well_fov, "cell")
    if not path.exists():
        return None
    with tifffile.TiffFile(path) as tiff:
        return (len(tiff.pages), *tiff.pages[0].shape)


def load_slices(path: pathlib.Path, z0: int, z1: int) -> np.ndarray:
    # z-slices z0..z1-1 of a 3D image (one TIFF page per slice); reading only
    # these slices is much faster than reading the whole stack
    with tifffile.TiffFile(path) as tiff:
        slices = tiff.asarray(key=range(z0, z1))
    return slices.reshape(-1, *slices.shape[-2:])


def cell_geometry(row):
    # The z-slice through the centre of the cell's nucleus, with the full-field
    # cell and nucleus masks on it, or None if the cell spans a z-range outside
    # Z_SLICES_RANGE, is not in the mask, has no nucleus, or fails a mask filter
    well_fov = row["well_fov"].replace("_", "-")
    shape = mask_shape(row["patient"], well_fov)
    if shape is None:
        return None
    # the cell's z-range (bounding box), inclusive of its last slice
    z0 = max(int(np.floor(row["min_z"])), 0)
    z1 = min(int(np.ceil(row["max_z"])) + 1, shape[0])
    if not (Z_SLICES_RANGE[0] <= z1 - z0 <= Z_SLICES_RANGE[1]):
        return None
    cell_labels = load_slices(mask_path_for(row["patient"], well_fov, "cell"), z0, z1)
    cell_3d = cell_labels == row["object_id"]
    if not cell_3d.any():
        return None
    nuclei_labels = load_slices(
        mask_path_for(row["patient"], well_fov, "nuclei"), z0, z1
    )
    # the cell's nucleus: the nucleus label with the most voxels inside it
    inside = nuclei_labels[cell_3d]
    ids, counts = np.unique(inside[inside != 0], return_counts=True)
    if ids.size == 0:
        return None
    nucleus_3d = cell_3d & (nuclei_labels == ids[counts.argmax()])
    z = int(round(np.nonzero(nucleus_3d)[0].mean()))
    cell_mask, nucleus_mask = cell_3d[z], nucleus_3d[z]
    if not cell_mask.any() or not nucleus_mask.any():
        return None
    area = cell_mask.sum()
    pieces = np.bincount(skimage.measure.label(cell_mask).ravel())[1:]
    if pieces.max() / area < MIN_LARGEST_PIECE_FRACTION:
        return None
    if (
        skimage.measure.regionprops(cell_mask.astype(np.uint8))[0].solidity
        < MIN_SOLIDITY
    ):
        return None
    if nucleus_mask.sum() / area < MIN_NUCLEUS_FRACTION:
        return None
    return {
        "well_fov": well_fov,
        "z_slice": z0 + z,
        "cell_mask": cell_mask,
        "nucleus_mask": nucleus_mask,
        "outside_cells": cell_labels[z] == 0,
    }


def crop_window(image: np.ndarray, center_y: int, center_x: int) -> np.ndarray:
    # CROP_PX square around the centre, zero-padded where it leaves the image
    window = np.zeros((CROP_PX, CROP_PX), dtype=image.dtype)
    y0, x0 = center_y - CROP_PX // 2, center_x - CROP_PX // 2
    top, left = max(y0, 0), max(x0, 0)
    bottom = min(y0 + CROP_PX, image.shape[0])
    right = min(x0 + CROP_PX, image.shape[1])
    window[top - y0 : bottom - y0, left - x0 : right - x0] = image[
        top:bottom, left:right
    ]
    return window


def load_cell(row, geometry):
    # Crop every channel of the z-slice around the cell's bounding box. Returns
    # None without all channels, each with as many z-slices as the cell mask.
    # "dna_passes" is the nuclear DNA filter.
    image_dir = images_base_dir / "data" / row["patient"] / IMAGE_STAGE
    channel_paths = channel_paths_for(image_dir / geometry["well_fov"])
    if len(channel_paths) != len(CHANNEL_NAMES):
        return None
    n_slices = mask_shape(row["patient"], geometry["well_fov"])[0]
    for path in channel_paths:
        with tifffile.TiffFile(path) as tiff:
            if len(tiff.pages) != n_slices:
                print(
                    f"Broken image, cell skipped: {row['patient']} / {path.name} has "
                    f"{len(tiff.pages)} z-slice(s), the cell mask {n_slices}"
                )
                return None
    z = geometry["z_slice"]
    planes = [load_slices(path, z, z + 1)[0] for path in channel_paths]
    dna = planes[0]
    nucleus_dna = np.median(dna[geometry["nucleus_mask"]])
    background_dna = (
        np.median(dna[geometry["outside_cells"]])
        if geometry["outside_cells"].any()
        else np.inf
    )
    ys, xs = np.nonzero(geometry["cell_mask"])
    center_y = (ys.min() + ys.max() + 1) // 2
    center_x = (xs.min() + xs.max() + 1) // 2
    return {
        "channels": np.stack(
            [crop_window(plane, center_y, center_x) for plane in planes]
        ).astype(np.float32),
        "mask": crop_window(geometry["cell_mask"], center_y, center_x),
        "z_slice": z,
        "dna_passes": bool(
            nucleus_dna > 0 and nucleus_dna >= MIN_DNA_SIGNAL_RATIO * background_dna
        ),
    }


def crop_contrast(cell: dict, shown: np.ndarray) -> float:
    # In-focus detail of the shown channels inside the cell: the spread of the
    # Laplacian, averaged over the channels, so a blurry, flat, or dim crop
    # scores low (not divided by the brightness, which would favor dim, noisy
    # crops)
    inside = cell["mask"]
    values = [
        skimage.filters.laplace(channel)[inside].std()
        for channel in cell["channels"][shown]
    ]
    return float(np.mean(values)) if values else 0.0


def feature_channels(feature: str) -> np.ndarray:
    # channels shown for a feature: DNA plus the stain(s) it measures (the
    # second part of the name, e.g. "ER" or "DNA-Mito")
    stains = set(feature.split("_")[1].split("-")) | {"DNA"}
    return np.array([name in stains for name in CHANNEL_NAMES])


def render_crop(
    channels: np.ndarray, cell_mask: np.ndarray, shown: np.ndarray
) -> np.ndarray:
    # The AGENTS.md composite, in its order: contrast-stretch each shown
    # channel for this crop and blend the colors additively (microfilm), dim
    # the pixels outside the cell, draw the outline, then add the scale bar
    images, limits, cmaps = [], [], []
    for index in np.flatnonzero(shown):
        channel = channels[index]
        nonzero = channel[channel != 0]
        low = np.percentile(nonzero, BLACK_PERCENTILE) if nonzero.size else 0.0
        high = np.percentile(channel[cell_mask], WHITE_PERCENTILE)
        images.append(channel)
        limits.append([float(low), float(max(high, low + 1e-6))])
        cmaps.append(
            LinearSegmentedColormap.from_list(
                CHANNEL_NAMES[index], [(0.0, 0.0, 0.0), tuple(CHANNEL_RGB[index])]
            )
        )
    blended = colorify.multichannel_to_rgb(
        images, cmaps=cmaps, rescale_type="limits", limits=limits, proj_type="sum"
    )[0]
    rgb = np.clip(blended[..., :3], 0.0, 1.0)
    rgb[~cell_mask] *= OUTSIDE_DIM
    rgb[skimage.segmentation.find_boundaries(cell_mask, mode="inner")] = np.divide(
        OUTLINE_RGB, 255
    )
    return add_scale_bar(rgb)


def add_scale_bar(rgb: np.ndarray) -> np.ndarray:
    # the finished composite on a canvas of its own pixel size, with the scale
    # bar drawn by microfilm; returned as an 8-bit RGB image
    figure = Figure(figsize=(CROP_PX / CROP_DPI, CROP_PX / CROP_DPI), dpi=CROP_DPI)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    # the red, green, and blue planes with pure colormaps give the composite back
    microshow(
        images=[rgb[..., plane] for plane in range(3)],
        cmaps=["pure_red", "pure_green", "pure_blue"],
        rescale_type="limits",
        limits=[[0.0, 1.0]] * 3,
        proj_type="sum",
        ax=axes,
        unit="um",
        scalebar_unit_per_pix=PIXEL_SIZE_UM,
        scalebar_size_in_units=SCALE_BAR_UM,
        scalebar_thickness=SCALE_BAR_THICKNESS,
        scalebar_font_size=SCALE_BAR_FONT_SIZE,
        # space between the bar and the crop's edges
        scalebar_kwargs={"pad": 0.2, "border_pad": 0.3},
    )
    axes.get_images()[0].set_interpolation("none")
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def annotation_text(row) -> str:
    # treatment and dose, then sample ID (top left of a crop)
    unit = {"uM": " µM", "%": "%"}.get(row["unit"], f" {row['unit']}")
    return f"{row['treatment']} {float(row['dose']):g}{unit}\n{row['patient']}"


def review_key(feature: str, group: str, row) -> tuple:
    return (feature, group, row["patient"], row["well_fov"], int(row["object_id"]))


def cache_path_for(row) -> pathlib.Path:
    # one file per cell; the digest covers everything that changes what is
    # loaded or whether the cell passes the quality filters
    settings = [
        CACHE_VERSION,
        IMAGE_STAGE,
        CROP_PX,
        MIN_LARGEST_PIECE_FRACTION,
        MIN_SOLIDITY,
        MIN_NUCLEUS_FRACTION,
        MIN_DNA_SIGNAL_RATIO,
        list(Z_SLICES_RANGE),
        float(row["min_z"]),
        float(row["max_z"]),
    ]
    digest = hashlib.sha1(json.dumps(settings).encode()).hexdigest()[:12]
    name = f"{row['patient']}__{row['well_fov']}__cell{int(row['object_id'])}"
    return cache_dir / f"{name}__{digest}.parquet"


def write_cache(path: pathlib.Path, cell) -> None:
    # cell is None for a cell rejected by the quality filters
    record = {"usable": cell is not None}
    if cell is not None:
        record["z_slice"] = int(cell["z_slice"])
        for name in ["channels", "mask"]:
            record[name] = cell[name].tobytes()
            record[f"{name}_shape"] = list(cell[name].shape)
            record[f"{name}_dtype"] = str(cell[name].dtype)
    # written to a temporary file first, so an interrupted run leaves no
    # partial cache file; the process ID keeps the notebook and the script,
    # run at the same time, from using the same temporary file
    temporary_path = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    pd.DataFrame([record]).to_parquet(temporary_path, index=False, compression="zstd")
    temporary_path.replace(path)


def read_cache(path: pathlib.Path):
    record = pd.read_parquet(path).iloc[0]
    if not record["usable"]:
        return None
    cell = {"z_slice": int(record["z_slice"])}
    for name in ["channels", "mask"]:
        cell[name] = np.frombuffer(record[name], dtype=record[f"{name}_dtype"]).reshape(
            tuple(record[f"{name}_shape"])
        )
    return cell


# cells already read in this session, by cache path
loaded_cells = {}


def get_cell(row):
    # The cell's crop from memory, the cache, or the mount (in this order), or
    # None if it cannot be cropped. Missing images are not cached, so an
    # unmounted drive does not mark cells as rejected.
    path = cache_path_for(row)
    if path in loaded_cells:
        return loaded_cells[path]
    if path.exists() and not REBUILD_CACHE:
        cell = read_cache(path)
    else:
        if mask_shape(row["patient"], row["well_fov"].replace("_", "-")) is None:
            return None
        geometry = cell_geometry(row)
        cell = None
        if geometry is not None:
            cell = load_cell(row, geometry)
            if cell is None:
                return None
            if not cell.pop("dna_passes"):
                cell = None
        write_cache(path, cell)
    loaded_cells[path] = cell
    return cell


# ## Crop the candidate cells for review

# In[ ]:


# Per feature x tumor type x group: the cells already marked good or use first,
# then the sampled band cells, until REVIEW_POOL usable crops are loaded. Cells
# marked bad are skipped. The automatic pick is the sharpest crop.
# the verdicts in use, by cell; the review widget edits this and saves it
saved_reviews = load_reviews()
verdicts = {
    review_key(r["feature"], r["group"], r): r["verdict"]
    for _, r in saved_reviews.loc[is_active(saved_reviews)].iterrows()
}
candidate_groups = {
    key: group_df
    for key, group_df in candidates_df.groupby(
        ["feature", "tumor_type", "group"], sort=False
    )
}


def fill_pool(feature: str, tumor_type: str, group: str) -> list:
    # the candidate crops of one feature x tumor type x group, given the current
    # verdicts
    group_df = candidate_groups[(feature, tumor_type, group)]
    keys = [review_key(feature, group, row) for _, row in group_df.iterrows()]
    pinned = np.array([verdicts.get(key, "") in ("good", "use") for key in keys])
    # reviewed good / use first, then the sampled cells band by band (narrow
    # first), in sample order; wider bands only fill a short pool
    ordered = group_df.assign(
        level=np.where(pinned, 0, group_df["search_step"].clip(lower=1)),
        key=keys,
    ).sort_values(["level", "candidate_rank"])
    n_wanted = max(REVIEW_POOL, int(pinned.sum()))
    entries = []
    for _, row in tqdm(
        ordered.iterrows(), total=len(ordered), desc="Checking cells", leave=False
    ):
        if len(entries) == n_wanted:
            break
        if verdicts.get(row["key"], "") == "bad":
            continue
        cell = get_cell(row)
        if cell is None:
            if verdicts.get(row["key"], "") in ("good", "use"):
                print(
                    f"{feature} / {tumor_type} / {group}: reviewed cell {row['well_fov']} / "
                    f"{row['object_id']} fails a quality filter or has no images"
                )
            continue
        entries.append(
            {
                "row": row,
                "cell": cell,
                "crop_contrast": crop_contrast(cell, feature_channels(feature)),
            }
        )
    if not entries:
        print(f"No croppable cell for {feature} / {tumor_type} / {group}")
        return entries
    # automatic pick: the sharpest crop of the narrowest band with a usable
    # cell (the reviewed cells when there are no others)
    band_levels = [e["row"]["level"] for e in entries if e["row"]["level"] > 0]
    auto_level = min(band_levels) if band_levels else 0
    if auto_level > 1:
        print(
            f"{feature} / {tumor_type} / {group}: "
            f"search widened to band step {auto_level}"
        )
    auto = max(
        (e for e in entries if e["row"]["level"] == auto_level),
        key=lambda e: e["crop_contrast"],
    )
    for entry in entries:
        entry["auto_pick"] = entry is auto
    return entries


review_pool = {
    key: fill_pool(*key) for key in tqdm(candidate_groups, desc="Cropping candidates")
}
pd.DataFrame(
    [
        {
            "feature": feature,
            "tumor_type": tumor_type,
            "group": group,
            "n_candidates": len(entries),
            "n_reviewed": sum(e["row"]["key"] in verdicts for e in entries),
        }
        for (feature, tumor_type, group), entries in review_pool.items()
    ]
)


# ## Selection of the crops for M

# In[ ]:


# per feature x tumor type x group: the crop marked use (always); else the sharpest marked
# good, else the automatic pick, from an image no other example of the group uses
SOURCE_RANK = {"use": 0, "good": 1, "auto": 2, "": 3}


def selection_source(entry: dict) -> str:
    # why a candidate would be picked: its verdict, or the automatic pick
    verdict = verdicts.get(entry["row"]["key"], "")
    if verdict in ("use", "good"):
        return verdict
    return "auto" if entry["auto_pick"] else ""


def image_key(entry: dict) -> tuple:
    row = entry["row"]
    return (row["group"], row["patient"], row["well_fov"])


def select_entries() -> dict:
    # the chosen candidate per feature x group
    selected = {
        key: entry
        for key, entries in review_pool.items()
        for entry in entries
        if verdicts.get(entry["row"]["key"], "") == "use"
    }
    used_images = {image_key(entry) for entry in selected.values()}
    for key, entries in review_pool.items():
        if key in selected:
            continue
        usable = [e for e in entries if image_key(e) not in used_images]
        if not usable:
            print(f"No usable crop for {' / '.join(key)}")
            continue
        # ties: the narrowest band, then the sharpest crop
        selected[key] = min(
            usable,
            key=lambda e: (
                SOURCE_RANK[selection_source(e)],
                e["row"]["level"],
                -e["crop_contrast"],
            ),
        )
        used_images.add(image_key(selected[key]))
    # in the order of the features and groups
    return {key: selected[key] for key in review_pool if key in selected}


def export_selection() -> pd.DataFrame:
    # render the chosen crops and save them with the selection table
    selected = select_entries()
    chosen = []
    for (feature, _, _), entry in selected.items():
        row = entry["row"]
        shown = feature_channels(feature)
        stains = "-".join(np.array(CHANNEL_NAMES)[shown])
        # the stains are part of the name: a cell can illustrate two features
        crop_name = (
            f"{row['patient']}__{row['well_fov']}__cell{row['object_id']}__{stains}.png"
        )
        # written to a temporary file first: the notebook and the script, run at
        # the same time, never read a half-written crop
        temporary_path = crops_dir / f"{crop_name}.{os.getpid()}.tmp"
        Image.fromarray(
            render_crop(entry["cell"]["channels"], entry["cell"]["mask"], shown)
        ).save(temporary_path, format="png")
        temporary_path.replace(crops_dir / crop_name)
        chosen.append(
            row.drop(["candidate_rank", "level", "key"]).to_dict()
            | {
                "crop_file": crop_name,
                "z_slice": entry["cell"]["z_slice"],
                "crop_contrast": entry["crop_contrast"],
                "selected_by": selection_source(entry) or "sharpest remaining",
                "channels_shown": "+".join(np.array(CHANNEL_NAMES)[shown]),
                "annotation": annotation_text(row),
            }
        )
    # remove crops of earlier selections, so the folder holds only the crops of M
    for stale in {p.name for p in crops_dir.glob("*.png")} - {
        s["crop_file"] for s in chosen
    }:
        (crops_dir / stale).unlink()

    # the crop settings and filters, for the figure legend
    selection_df = pd.DataFrame(chosen).assign(
        scale_bar_um=SCALE_BAR_UM,
        pixel_size_um=PIXEL_SIZE_UM,
        crop_px=CROP_PX,
        black_percentile=BLACK_PERCENTILE,
        white_percentile=WHITE_PERCENTILE,
        outside_dim=OUTSIDE_DIM,
        min_largest_piece_fraction=MIN_LARGEST_PIECE_FRACTION,
        min_solidity=MIN_SOLIDITY,
        min_nucleus_fraction=MIN_NUCLEUS_FRACTION,
        min_dna_signal_ratio=MIN_DNA_SIGNAL_RATIO,
        min_z_slices=Z_SLICES_RANGE[0],
        max_z_slices=Z_SLICES_RANGE[1],
    )
    temporary_path = selection_path.with_name(
        f"{selection_path.stem}.{os.getpid()}.tmp"
    )
    selection_df.to_parquet(temporary_path, index=False)
    temporary_path.replace(selection_path)
    return selection_df


def montage_figure(selection_df: pd.DataFrame):
    # laid out like L: features in rows, tumor types in columns, and in each
    # DMSO, MEKi, and staurosporine side by side; a blank tile has no croppable
    # cell. Every crop carries its scale bar; one stain legend below
    features = list(top_features_df["feature"])
    # inches: tile side, gap between tiles and between tumor types, and margins
    # for the column titles, feature labels (right, as in L), and legend
    tile, gap, block_gap = 1.4, 0.03, 0.14
    left, right, top, bottom = 0.05, 1.7, 0.65, 0.65
    block = len(GROUPS) * tile + (len(GROUPS) - 1) * gap
    width = left + len(TUMOR_TYPES) * (block + block_gap) - block_gap + right
    height = top + len(features) * (tile + gap) - gap + bottom
    fig = plt.figure(figsize=(width, height))
    for row, feature in enumerate(features):
        y = height - top - row * (tile + gap) - tile
        fig.text(
            (width - right + 0.1) / width,
            (y + tile / 2) / height,
            textwrap.fill(feature.replace("_", " "), 22),
            va="center",
            fontsize=7,
        )
        for column, tumor_type in enumerate(TUMOR_TYPES):
            block_left = left + column * (block + block_gap)
            if row == 0:
                fig.text(
                    (block_left + block / 2) / width,
                    1 - 0.22 / height,
                    tumor_type,
                    ha="center",
                    fontsize=11,
                    fontweight="bold",
                )
            for position, group in enumerate(GROUPS):
                x = block_left + position * (tile + gap)
                ax = fig.add_axes([x / width, y / height, tile / width, tile / height])
                ax.axis("off")
                if row == 0:
                    ax.set_title(group, fontsize=7)
                match = selection_df.loc[
                    (selection_df["feature"] == feature)
                    & (selection_df["tumor_type"] == tumor_type)
                    & (selection_df["group"] == group)
                ]
                if match.empty:
                    continue
                ax.imshow(
                    Image.open(crops_dir / match["crop_file"].iloc[0]),
                    interpolation="antialiased",
                )
                ax.text(
                    0.03,
                    0.97,
                    match["annotation"].iloc[0],
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    color="white",
                    fontsize=5.5,
                )
    shown = set("+".join(selection_df["channels_shown"]).split("+"))
    fig.legend(
        handles=[
            Patch(color=color, label=name)
            for name, color in zip(CHANNEL_NAMES, CHANNEL_RGB)
            if name in shown
        ],
        loc="lower center",
        ncols=len(shown),
        frameon=False,
        fontsize=8,
    )
    return fig


# ## Review the candidate crops
#
# Choose a feature and a tumor type (the rows and columns of M), then click
# **good**, **bad**, or **use** (the crop shown in M; one per feature x tumor type
# x group) under a crop. Click **-** to clear a verdict. The crop with the green
# frame is the one in M now. Every click is saved, a **bad** crop is replaced by
# the next candidate, and the crops of M and the montage below are updated.
# **Undo** reverts the last click. The automatic pick is marked *auto*. Rows are
# DMSO, MEKi, and staurosporine. Contrast is set per crop, so brightness cannot be
# compared between crops.

# In[ ]:


if in_notebook:
    import ipywidgets as widgets
    from IPython.display import display

    VERDICT_OPTIONS = [("-", ""), ("good", "good"), ("bad", "bad"), ("use", "use")]
    SELECTED_BORDER = "4px solid #2e7d32"
    UNSELECTED_BORDER = "4px solid transparent"

    feature_select = widgets.Dropdown(
        options=[(f.replace("_", " "), f) for f in top_features_df["feature"]],
        description="Feature",
        layout=widgets.Layout(width="600px"),
    )
    tumor_type_select = widgets.ToggleButtons(
        options=TUMOR_TYPES, description="Tumor type"
    )
    group_boxes = {group: widgets.VBox() for group in GROUPS}
    # the image frame of every shown candidate, to mark the selected one
    frames = {}
    # verdicts before each click, for Undo
    history = []
    status = widgets.HTML()
    montage_image = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
    log = widgets.Output()
    undo_button = widgets.Button(description="Undo", icon="undo", disabled=True)

    def preview_png(entry: dict, feature: str) -> bytes:
        buffer = io.BytesIO()
        Image.fromarray(
            render_crop(
                entry["cell"]["channels"],
                entry["cell"]["mask"],
                feature_channels(feature),
            )
        ).save(buffer, format="png")
        return buffer.getvalue()

    def candidate_tile(entry: dict) -> widgets.VBox:
        row = entry["row"]
        key = row["key"]
        toggle = widgets.ToggleButtons(
            options=VERDICT_OPTIONS,
            value=verdicts.get(key, ""),
            style={"button_width": "38px"},
            layout=widgets.Layout(width=f"{REVIEW_TILE_PX + 10}px"),
        )
        toggle.observe(
            lambda change, owner=key: set_verdict(owner, change["new"]), names="value"
        )
        band_text = (
            f"band q{row['band_low']:g}-{row['band_high']:g}"
            if row["search_step"] > 0
            else "reviewed earlier"
        )
        mask = entry["cell"]["mask"]
        # the cell reaches the window's edge: it may be cut by the crop
        touches_edge = np.concatenate(
            [mask[0], mask[-1], mask[:, 0], mask[:, -1]]
        ).any()
        caption = (
            f"<small>{row['treatment']} {row['dose']:g} {row['unit']}"
            f"<br>{row['well_fov']} / cell {int(row['object_id'])}"
            f"<br>value {row['value']:.2f} ({band_text})"
            f"<br>z-slice {entry['cell']['z_slice']}, "
            f"sharpness {entry['crop_contrast']:.3g}"
            f"{' <b>cut by window</b>' if touches_edge else ''}"
            f"{' <b>auto</b>' if entry['auto_pick'] else ''}</small>"
        )
        frames[key] = widgets.Box(
            [
                widgets.Image(
                    value=preview_png(entry, key[0]),
                    format="png",
                    width=REVIEW_TILE_PX,
                    height=REVIEW_TILE_PX,
                )
            ],
            layout=widgets.Layout(
                border=UNSELECTED_BORDER, width=f"{REVIEW_TILE_PX + 8}px"
            ),
        )
        return widgets.VBox([frames[key], widgets.HTML(caption), toggle])

    def pool_key(key: tuple) -> tuple:
        # the review pool (feature, tumor type, group) of a verdict's cell
        return (key[0], patient_tumor_type[key[2]], key[1])

    def draw_view() -> None:
        # (re)build the tiles of the chosen feature and tumor type
        frames.clear()
        for group in GROUPS:
            view = (feature_select.value, tumor_type_select.value, group)
            entries = sorted(
                review_pool.get(view, []), key=lambda e: -e["crop_contrast"]
            )
            patient = entries[0]["row"]["patient"] if entries else "no candidate"
            group_boxes[group].children = [
                widgets.HTML(f"<b>{group}</b> ({patient})"),
                widgets.HBox(
                    [candidate_tile(entry) for entry in entries],
                    layout=widgets.Layout(flex_flow="row wrap"),
                ),
            ]

    def highlight_selected() -> None:
        selected_keys = {e["row"]["key"] for e in select_entries().values()}
        for key, frame in frames.items():
            frame.layout.border = (
                SELECTED_BORDER if key in selected_keys else UNSELECTED_BORDER
            )

    def change_view(_) -> None:
        with log:
            log.clear_output()
            draw_view()
            highlight_selected()

    def update_selection() -> None:
        # save the crops of M, move the green frames, and redraw the montage
        selection_df = export_selection()
        highlight_selected()
        fig = montage_figure(selection_df)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=130)
        plt.close(fig)
        montage_image.value = buffer.getvalue()
        counts = pd.Series(list(verdicts.values()), dtype=str).value_counts().to_dict()
        status.value = (
            f"Saved. Verdicts: {counts}. Crops of M picked by eye: "
            f"{selection_df['selected_by'].isin(['use', 'good']).sum()} "
            f"of {len(selection_df)}"
        )

    def save_reviews() -> None:
        # the verdicts of earlier sampling rules are kept; written to a
        # temporary file first, so the saved decisions are never left half
        # written
        saved = load_reviews()
        current = pd.DataFrame(
            [dict(zip(REVIEW_KEY, key), verdict=v) for key, v in verdicts.items()],
            columns=REVIEW_KEY + ["verdict"],
        ).assign(sampling=SAMPLING_RULE)
        temporary_path = reviews_path.with_name(
            f"{reviews_path.stem}.{os.getpid()}.tmp"
        )
        pd.concat([saved.loc[~is_active(saved)], current], ignore_index=True).astype(
            {"object_id": "int64"}
        ).to_parquet(temporary_path, index=False)
        temporary_path.replace(reviews_path)

    def apply_verdicts(changed_pools: set) -> None:
        save_reviews()
        for key in changed_pools & set(review_pool):
            review_pool[key] = fill_pool(*key)
        draw_view()
        update_selection()
        undo_button.disabled = not history

    def set_verdict(key: tuple, verdict: str) -> None:
        # callback errors and messages are shown in the log below the widget
        with log:
            log.clear_output()
            status.value = "Updating..."
            history.append(dict(verdicts))
            if verdict == "use":
                # one "use" per feature x tumor type x group: the previous one
                # becomes good
                for other, other_verdict in list(verdicts.items()):
                    if other_verdict == "use" and pool_key(other) == pool_key(key):
                        verdicts[other] = "good"
            if verdict:
                verdicts[key] = verdict
            else:
                verdicts.pop(key, None)
            apply_verdicts({pool_key(key)})

    def undo(_) -> None:
        with log:
            log.clear_output()
            if not history:
                return
            status.value = "Updating..."
            previous = history.pop()
            changed = {
                pool_key(key)
                for key in set(previous) | set(verdicts)
                if previous.get(key) != verdicts.get(key)
            }
            verdicts.clear()
            verdicts.update(previous)
            apply_verdicts(changed)

    undo_button.on_click(undo)
    feature_select.observe(change_view, names="value")
    tumor_type_select.observe(change_view, names="value")
    draw_view()
    update_selection()
    display(
        widgets.VBox(
            [
                feature_select,
                tumor_type_select,
                *group_boxes.values(),
                widgets.HBox([undo_button, status]),
                log,
                widgets.HTML("<b>Crops in M</b>"),
                montage_image,
            ]
        )
    )


# ## Save the crops for M

# In[ ]:


# written here too, so a run without clicks (and the script) saves the crops
selection_df = export_selection()
selection_df[
    [
        "feature",
        "tumor_type",
        "group",
        "patient",
        "treatment",
        "dose",
        "well_fov",
        "object_id",
        "value",
        "selected_by",
        "crop_file",
    ]
]


# In[ ]:


# the selected example cells as a quick little montage (in the notebook, the
# review widget shows it and keeps it up to date)
if not in_notebook:
    montage_figure(selection_df)
    plt.show()
