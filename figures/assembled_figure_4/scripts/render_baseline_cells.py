#!/usr/bin/env python
# coding: utf-8

# # 3D renders of untreated single cells for Figure 4 (baseline montage)
#
# Pick typical DMSO cells of every tumor type in fields of view (FOVs) without much
# debris, and render the cell's organoid and an inset of the cell as tilted 3D volumes.
# The images and the selection table are used by `assembled_figure.r`.
#
# 1. **Candidates.** DMSO cells that pass every QC flag, in tumor samples with
#    deconvolved images. Within each sample, cells are ordered by the Euclidean
#    distance to the mean profile of the sample's candidates (feature-selected
#    single-cell profile).
# 2. **Typical cells.** In every sample: the first IMAGES_PER_SAMPLE cells in order,
#    each from another FOV, that pass the quality filters of AGENTS.md (on the z-slice
#    through the centre of the nucleus), lie in a segmented organoid there, and fit in
#    a crop. Only the more typical half of the cells is searched. A sample without any
#    usable cell there is not shown.
# 3. **Least debris.** These FOVs are ordered by the area of bright signal outside the
#    cell and organoid masks, in the maximum projection of every DEBRIS_SLICE_STEP-th
#    z-slice. CELLS_PER_TUMOR_TYPE cells are taken in turn from the tumor type's
#    samples, least debris first. No cell or FOV is picked by eye.
# 4. **Render.** The background of every z-slice (median outside all cells) is
#    levelled to the median over the slices, which removes the signal of the well
#    bottom. The volume is interpolated linearly in z, tilted, and shown as a maximum
#    projection per channel (orthographic). No volume is cut open. In the crops,
#    everything outside the cell is dimmed to OUTSIDE_DIM and fades out towards the
#    sides. Contrast is set per image and channel. White line: outline of the cell
#    in this view. The organoid images are centred on the organoid of the cell, all
#    at one scale. Both images have the same viewing angle, so a square marks the
#    region of the inset exactly; its position is saved with the selection and
#    `assembled_figure.r` draws it. The context is for display only: no measurement
#    in the figure uses these images.
# 5. **Scale bars** are drawn with microfilm on every image. They hold along
#    horizontal lines, which lie in the x-y plane.
#
# **Cache.** Reading the images takes most of the time, so everything read from them is
# kept in `data/image_cache` (not in git): the measurements behind the filters, the
# debris areas, the organoid positions, and the crops and binned FOVs of the montage. Entries are tied to the
# size and modification time of the image files, so changed images are read again;
# new profiles, filter thresholds, and display settings reuse the cache. An
# interrupted run continues where it stopped. Delete the folder to start afresh.

# In[ ]:


import functools
import hashlib
import os
import pathlib
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skimage.measure
import skimage.segmentation
import tifffile
from microfilm.microplot import Microimage
from notebook_init_utils.notebook_init_utils import bandicoot_check, init_notebook
from scipy import ndimage
from scipy.spatial.transform import Rotation

root_dir, in_notebook = init_notebook()

images_base_dir = bandicoot_check(
    bandicoot_mount_path=pathlib.Path(os.path.expanduser("~/mnt/bandicoot")),
    root_dir=root_dir,
)

# In[ ]:


profiles_3d_dir = root_dir / "data" / "profiles_3D"
figure_dir = root_dir / "figures" / "assembled_figure_4"
renders_dir = figure_dir / "data" / "baseline_cells"
selection_path = figure_dir / "results" / "baseline_cells.parquet"
cache_dir = figure_dir / "data" / "image_cache"
measurements_path = cache_dir / "cell_measurements.parquet"
debris_path = cache_dir / "debris_areas.parquet"
organoids_path = cache_dir / "organoid_bounds.parquet"
cache_dir.mkdir(parents=True, exist_ok=True)
renders_dir.mkdir(parents=True, exist_ok=True)
selection_path.parent.mkdir(parents=True, exist_ok=True)

# tumor samples of the figure, grouped as by tumor_type_lookup in
# utils/r_plot_themes.r (the profiles hold the diagnoses); the re-imaged QC
# replicate NF0037_T1_CQ1 is left out
TUMOR_TYPE_LOOKUP = {
    "NF0014_T1": "cNF",
    "NF0014_T2": "pNF",
    "NF0016_T1": "pNF",
    "NF0018_T6": "cNF",
    "NF0021_T1": "cNF",
    "NF0030_T1": "Other",
    "NF0035_T1": "cNF",
    "NF0037_T1": "cNF",
    "NF0040_T1": "Other",
    "NF0055_T1": "pNF",
    "SARCO361_T1": "MPNST",
}
TUMOR_TYPES = ["cNF", "pNF", "MPNST", "Other"]
CELLS_PER_TUMOR_TYPE = 2
# typical cells per sample (one per FOV) among which the least debris decides
IMAGES_PER_SAMPLE = 5
TYPICAL_FRACTION = 0.5
# deconvolved images: much less noise than the raw z-stacks, same geometry
IMAGE_STAGE = "deconvolved_images"
# stain of each channel, its wavelength, and its color, blended additively
CHANNEL_NAMES = ["DNA", "ER", "AGP", "Mito"]
WAVELENGTHS = [405, 488, 555, 640]
CHANNEL_RGB = np.array(
    [[0.0, 0.65, 0.84], [0.0, 0.65, 0.32], [0.8, 0.0, 0.8], [0.84, 0.1, 0.11]],
    dtype=np.float32,
)
# crop: xy side in pixels (one scale for every crop) and z-slices of context
CROP_PX = 320
CONTEXT_SLICES = 2
# most z-slices of a crop, so that it is no deeper than it is wide (32 um)
MAX_CROP_SLICES = 32
PIXEL_SIZE_UM = 0.101
Z_STEP_UM = 1.0
CROP_SCALE_BAR_UM = 10
ORGANOID_SCALE_BAR_UM = 20
# saved size of every image: about its size in the figure, so that the scale bar
# text (points) matches the labels added in assembled_figure.r
IMAGE_INCHES = 3.8
IMAGE_DPI = 400
SCALE_BAR_FONT_SIZE = 16
# view: rotation about the optical axis, then tilt. A moderate tilt keeps the sharp
# x-y plane towards the viewer; z is blurred and sampled 10x more coarsely.
AZIMUTH_DEG = 20.0
TILT_DEG = 35.0
# side of the rendered images, and the side of the region they show (pixels of
# PIXEL_SIZE_UM): the largest organoid of the montage fits in the organoid view, and
# the crops are zoomed in on the cells. Each side is the same for all images of a row.
VIEW_PX = 1000
CROP_VIEW_SIDE = 320
ORGANOID_VIEW_SIDE = 800
# interpolated planes per z-step
CROP_PLANES_PER_SLICE = 5
FOV_PLANES_PER_SLICE = 3
# contrast per image and channel; the black point is higher than in AGENTS.md
# because a projection adds up the brightest background of all slices
BLACK_PERCENTILE = 50.0
WHITE_PERCENTILE = 99.5
GAMMA = 1.3
# brightness of everything outside the cell in the crops
OUTSIDE_DIM = 0.4
# debris: smoothed signal above this fraction of the contrast range, farther than
# the margin from every cell and organoid mask
DEBRIS_SLICE_STEP = 3
DEBRIS_SIGNAL = 0.2
DEBRIS_SMOOTHING_PX = 5
DEBRIS_MARGIN_PX = 30
# binning of the FOVs in x-y, to keep them small
FOV_BINNING = 2
# parallel reads from the image mount
N_THREADS = 12
# cells rendered at once (up to about 4 GB of memory each when not cached)
N_RENDER_THREADS = 4
# quality filters on the nucleus-centre z-slice (AGENTS.md)
MIN_LARGEST_PIECE_FRACTION = 0.97
MIN_SOLIDITY = 0.8
MIN_NUCLEUS_FRACTION = 0.15
MIN_DNA_SIGNAL_RATIO = 3.0
# part of the nucleus inside a segmented organoid
MIN_IN_ORGANOID_FRACTION = 0.5

KEY_COLS = ["Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID"]
LOCATION_COLS = [
    f"Metadata_Location_Cell_{side}{axis}" for axis in "XYZ" for side in ["Min", "Max"]
] + ["Metadata_Location_Nuclei_CenterZ"]

# ## Candidate cells, most typical first

# In[ ]:


def load_candidates(patient: str) -> pd.DataFrame:
    # DMSO cells of one tumor sample that pass every QC flag, ordered by the
    # distance to their mean feature profile
    patient_dir = profiles_3d_dir / patient
    qc_df = pd.read_parquet(
        patient_dir / "4.qc_profiles" / "sc_flagged_outliers.parquet"
    )
    flag_cols = [c for c in qc_df.columns if c.startswith("Metadata_cqc_")]
    # a flag is missing only where Metadata_cqc_nan_detected is True
    passing = qc_df.loc[
        (qc_df["Metadata_Experiment_Treatment"] == "DMSO")
        & ~qc_df[flag_cols].eq(True).any(axis=1),
        KEY_COLS + LOCATION_COLS,
    ]
    profile_df = pd.read_parquet(
        patient_dir / "6.feature_selected_profiles" / "sc_fs.parquet"
    )
    features = [c for c in profile_df.columns if not c.startswith("Metadata_")]
    cells = passing.merge(
        profile_df[KEY_COLS + features], on=KEY_COLS, validate="one_to_one"
    )
    values = cells[features].dropna(axis="columns")
    distance = np.linalg.norm(values - values.mean(), axis=1)
    return (
        cells.drop(columns=features)
        .assign(patient=patient, distance_to_mean=distance)
        .sort_values("distance_to_mean", kind="stable")
        .reset_index(drop=True)
    )


candidates = {}
for patient in TUMOR_TYPE_LOOKUP:
    if not (images_base_dir / "data" / patient / IMAGE_STAGE).exists():
        print(f"{patient}: no deconvolved images, not in the montage")
        continue
    candidates[patient] = load_candidates(patient)
tumor_type_of = {patient: TUMOR_TYPE_LOOKUP[patient] for patient in candidates}
assert set(tumor_type_of.values()) == set(TUMOR_TYPES)
pd.Series({patient: len(df) for patient, df in candidates.items()})

# ## Crop and quality filters

# In[ ]:


def load_slices(path: pathlib.Path, slices) -> np.ndarray:
    # some slices of a z-stack (one TIFF page per slice)
    with tifffile.TiffFile(path) as tiff:
        return np.stack([tiff.pages[i].asarray() for i in slices])


@functools.lru_cache(maxsize=None)
def stack_shape(path: pathlib.Path) -> tuple:
    # (z, y, x) size of a z-stack, from the TIFF headers only
    with tifffile.TiffFile(path) as tiff:
        return (len(tiff.pages), *tiff.pages[0].shape)


def crop_windows(cell, n_slices: int):
    # The z, y, and x slices of the crop, or None when the cell does not fit in
    # it. y and x can leave the image (crop_planes pads them).
    windows = []
    for axis in "YX":
        low = int(getattr(cell, f"Metadata_Location_Cell_Min{axis}"))
        high = int(getattr(cell, f"Metadata_Location_Cell_Max{axis}"))
        if high - low > CROP_PX:
            return None
        start = (low + high) // 2 - CROP_PX // 2
        windows.append(slice(start, start + CROP_PX))
    # the bounding box excludes its upper end
    z_window = slice(
        max(int(cell.Metadata_Location_Cell_MinZ) - CONTEXT_SLICES, 0),
        min(int(cell.Metadata_Location_Cell_MaxZ) + CONTEXT_SLICES, n_slices),
    )
    if z_window.stop - z_window.start > MAX_CROP_SLICES:
        return None
    return z_window, *windows


def crop_planes(planes: np.ndarray, y: slice, x: slice) -> np.ndarray:
    # the crop of full-field slices, zero-padded where it leaves the image
    padding, inside = [], []
    for window, size in zip([y, x], planes.shape[1:]):
        padding.append((max(-window.start, 0), max(window.stop - size, 0)))
        inside.append(slice(max(window.start, 0), min(window.stop, size)))
    return np.pad(planes[:, *inside], [(0, 0), *padding])


def level_background(planes: np.ndarray, outside_cells: np.ndarray) -> np.ndarray:
    # shift every slice so that its median outside all cells equals the median
    # over the slices (the lowest slices can hold signal of the well bottom)
    background = np.array(
        [
            np.median(plane[outside if outside.any() else slice(None)])
            for plane, outside in zip(planes, outside_cells)
        ],
        dtype=np.float32,
    )
    return planes - (background - np.median(background))[:, None, None]


def nucleus_slice(cell) -> int:
    return int(round(cell.Metadata_Location_Nuclei_CenterZ))


def image_paths(patient: str, well_fov: str):
    # the four channels, and the segmentation masks by name
    folder = well_fov.replace("_", "-")
    patient_dir = images_base_dir / "data" / patient
    channel_paths = [
        patient_dir / IMAGE_STAGE / folder / f"{folder}_{wavelength}.tif"
        for wavelength in WAVELENGTHS
    ]
    mask_dir = patient_dir / "segmentation_masks" / folder
    mask_paths = {
        name: mask_dir / f"{name}_mask.tiff" for name in ["cell", "nuclei", "organoid"]
    }
    return channel_paths, mask_paths


@functools.lru_cache(maxsize=None)
def image_stamp(patient: str, well_fov: str) -> str:
    # identifies the current image files of a FOV; empty if any is missing
    channel_paths, mask_paths = image_paths(patient, well_fov)
    parts = [patient, well_fov, IMAGE_STAGE]
    for path in [*channel_paths, *mask_paths.values()]:
        if not path.exists():
            return ""
        stat = path.stat()
        parts.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def measure_slice(cells: list) -> list:
    # What the filters need to know about each cell. The cells share a FOV and the
    # z-slice through the centre of their nuclei, so every image is read once.
    patient, well_fov = cells[0].patient, cells[0].Metadata_Experiment_WellFOV
    channel_paths, mask_paths = image_paths(patient, well_fov)
    shape = stack_shape(mask_paths["cell"])
    complete = all(stack_shape(path) == shape for path in channel_paths)
    z = nucleus_slice(cells[0])
    labels, nuclei, organoids = [
        load_slices(mask_paths[name], [z])[0] for name in ["cell", "nuclei", "organoid"]
    ]
    dna = load_slices(channel_paths[0], [z])[0] if complete else None
    background_dna = np.median(dna[labels == 0]) if complete else np.nan

    rows = []
    for cell in cells:
        # cells and their nuclei share the object ID
        object_id = int(cell.Metadata_Object_ObjectID)
        mask, nucleus = labels == object_id, nuclei == object_id
        row = {
            "stamp": image_stamp(patient, well_fov),
            "z": z,
            "object_id": object_id,
            "n_slices": shape[0],
            # a cell without these values fails every filter
            "largest_piece_fraction": np.nan,
            "solidity": np.nan,
            "nucleus_fraction": np.nan,
            "in_organoid_fraction": np.nan,
            "dna_signal_ratio": np.nan,
        }
        if complete and mask.any() and nucleus.any():
            area = mask.sum()
            pieces = np.bincount(skimage.measure.label(mask).ravel())[1:]
            region = skimage.measure.regionprops(mask.astype(np.uint8))[0]
            row["largest_piece_fraction"] = pieces.max() / area
            row["solidity"] = region.solidity
            row["nucleus_fraction"] = (nucleus & mask).sum() / area
            row["in_organoid_fraction"] = (organoids[nucleus] > 0).mean()
            row["dna_signal_ratio"] = np.median(dna[nucleus]) / background_dna
        rows.append(row)
    return rows


def passes_filters(cell, measured: dict) -> bool:
    return (
        crop_windows(cell, measured["n_slices"]) is not None
        and measured["largest_piece_fraction"] >= MIN_LARGEST_PIECE_FRACTION
        and measured["solidity"] >= MIN_SOLIDITY
        and measured["nucleus_fraction"] >= MIN_NUCLEUS_FRACTION
        and measured["dna_signal_ratio"] >= MIN_DNA_SIGNAL_RATIO
        and measured["in_organoid_fraction"] >= MIN_IN_ORGANOID_FRACTION
    )


def stretch(channel: np.ndarray, inside: np.ndarray) -> np.ndarray:
    low = np.percentile(channel[channel != 0], BLACK_PERCENTILE)
    high = np.percentile(channel[inside], WHITE_PERCENTILE)
    return np.clip((channel - low) / max(high - low, 1e-6), 0.0, 1.0)


def debris_area_um2(cell) -> float:
    channel_paths, mask_paths = image_paths(
        cell.patient, cell.Metadata_Experiment_WellFOV
    )
    slices = range(0, stack_shape(mask_paths["cell"])[0], DEBRIS_SLICE_STEP)
    labels = load_slices(mask_paths["cell"], slices)
    in_cells = (labels > 0).any(axis=0)
    in_organoids = (load_slices(mask_paths["organoid"], slices) > 0).any(axis=0)
    bright = np.zeros(in_cells.shape, dtype=bool)
    for path in channel_paths:
        planes = load_slices(path, slices).astype(np.float32)
        projection = level_background(planes, labels == 0).max(axis=0)
        signal = stretch(projection, in_cells)
        bright |= ndimage.gaussian_filter(signal, DEBRIS_SMOOTHING_PX) > DEBRIS_SIGNAL
    distance = ndimage.distance_transform_edt(~(in_cells | in_organoids))
    return float((bright & (distance > DEBRIS_MARGIN_PX)).sum() * PIXEL_SIZE_UM**2)


def bin_planes(volume: np.ndarray) -> np.ndarray:
    # mean of FOV_BINNING x FOV_BINNING pixels in x-y
    n, height, width = (
        volume.shape[0],
        *(size // FOV_BINNING for size in volume.shape[1:]),
    )
    volume = volume[:, : height * FOV_BINNING, : width * FOV_BINNING]
    blocks = volume.reshape(n, height, FOV_BINNING, width, FOV_BINNING)
    return blocks.mean(axis=(2, 4), dtype=np.float32)


def load_volumes(cell):
    # the crop and the binned FOV of a cell, from the cache if they are there, and the
    # path of the cache file
    patient, well_fov = cell.patient, cell.Metadata_Experiment_WellFOV
    object_id = int(cell.Metadata_Object_ObjectID)
    channel_paths, mask_paths = image_paths(patient, well_fov)
    windows = crop_windows(cell, measurements[measurement_key(cell)]["n_slices"])
    z_window, *yx_windows = windows
    position = "_".join(f"{w.start}-{w.stop}" for w in windows)
    cache_path = cache_dir / (
        f"{patient}__{well_fov}__cell{object_id}__{position}__bin{FOV_BINNING}"
        f"__{image_stamp(patient, well_fov)}.npz"
    )
    if not cache_path.exists():
        labels = tifffile.imread(mask_paths["cell"])
        crop_channels, fov_channels = [], []
        with ThreadPoolExecutor(len(channel_paths)) as pool:
            for stack in pool.map(tifffile.imread, channel_paths):
                channel = level_background(stack.astype(np.float32), labels == 0)
                crop_channels.append(crop_planes(channel[z_window], *yx_windows))
                fov_channels.append(bin_planes(channel))
        # written under another name first, so that a stopped run leaves no broken file
        partial_path = cache_path.with_suffix(".partial.npz")
        np.savez(
            partial_path,
            crop_channels=np.stack(crop_channels),
            crop_mask=crop_planes(labels[z_window], *yx_windows) == object_id,
            fov_channels=np.stack(fov_channels),
            fov_in_cells=bin_planes(labels > 0) > 0.5,
            fov_shape=labels.shape,
        )
        partial_path.replace(cache_path)
    with np.load(cache_path) as cached:
        return dict(cached), windows, cache_path


# ## 3D view

# In[ ]:


# maps the (z, y, x) axes of a volume to the (depth, row, column) axes of the view
VIEW = Rotation.from_euler("zx", [AZIMUTH_DEG, TILT_DEG], degrees=True).as_matrix()[
    ::-1, ::-1
]


def project(
    volume: np.ndarray,
    view_side: int,
    planes_per_slice: int,
    binning: int = 1,
    view_center=(0.0, 0.0),
) -> np.ndarray:
    # Maximum projection of a (z, y, x) volume in the tilted view. Every
    # (interpolated) z-plane is projected on its own. binning: how many pixels of
    # PIXEL_SIZE_UM one pixel of the volume covers. view_center: (row, column) of the
    # view shown in the middle, in PIXEL_SIZE_UM from the centre of the volume.
    scale = view_side / VIEW_PX / binning
    z_step = Z_STEP_UM / PIXEL_SIZE_UM / binning
    matrix = np.linalg.inv(VIEW[1:, 1:]) * scale
    center_in = (np.array(volume.shape[1:]) - 1) / 2
    last = volume.shape[0] - 1
    middle_out = (VIEW_PX - 1) / 2 - np.asarray(view_center) * VIEW_PX / view_side
    image = np.full((VIEW_PX, VIEW_PX), volume.min(), dtype=np.float32)
    for z in np.linspace(0, last, last * planes_per_slice + 1):
        near = min(int(z), last - 1)
        weight = np.float32(z - near)
        plane = (1 - weight) * volume[near] + weight * volume[near + 1]
        center_out = middle_out + VIEW[1:, 0] * (z - last / 2) * z_step / scale
        projected = ndimage.affine_transform(
            plane,
            matrix,
            offset=center_in - matrix @ center_out,
            output_shape=image.shape,
            order=1,
            cval=image.min(),
        )
        np.maximum(image, projected, out=image)
    return image


def view_position(points, shape) -> np.ndarray:
    # (row, column) in the view of (z, y, x) voxel indices of a volume, in pixels of
    # PIXEL_SIZE_UM from the centre of the volume
    centered = np.asarray(points) - (np.array(shape) - 1) / 2
    return (centered * [Z_STEP_UM / PIXEL_SIZE_UM, 1, 1]) @ VIEW[1:].T


def blend(projections: list, inside: np.ndarray) -> np.ndarray:
    # additive blend, scaled down as a whole where the stains add up to over 1
    image = sum(p[..., None] ** GAMMA * rgb for p, rgb in zip(projections, CHANNEL_RGB))
    brightest = np.percentile(image.max(axis=-1)[inside], WHITE_PERCENTILE)
    return np.clip(image / max(brightest, 1.0), 0.0, 1.0)


def signed_distance(mask: np.ndarray, limit: float = 25.0) -> np.ndarray:
    # in-plane distance to the mask border (positive inside), smoothed so that the
    # outline does not show the z-steps
    distance = [
        ndimage.distance_transform_edt(plane) - ndimage.distance_transform_edt(~plane)
        if plane.any()
        else np.full(plane.shape, -limit)
        for plane in mask
    ]
    distance = np.clip(np.stack(distance), -limit, limit)
    return ndimage.gaussian_filter(distance, (1, 3, 3)).astype(np.float32)


def render_crop(channels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    distance = signed_distance(mask)
    in_cell = 1 / (1 + np.exp(-distance / 3))
    offsets = np.linspace(-1, 1, CROP_PX, dtype=np.float32)
    fade = np.clip((1 - np.hypot(offsets[:, None], offsets)) / 0.3, 0, 1)
    brightness = in_cell + (1 - in_cell) * OUTSIDE_DIM * fade
    view = {"view_side": CROP_VIEW_SIDE, "planes_per_slice": CROP_PLANES_PER_SLICE}
    silhouette = project(distance, **view) > 0
    image = blend(
        [project(stretch(c, mask) * brightness, **view) for c in channels], silhouette
    )
    border = np.concatenate([silhouette[[0, -1]], silhouette[:, [0, -1]].T])
    if border.any():
        print("a cell reaches the edge of its crop image: increase CROP_VIEW_SIDE")
    outline = skimage.segmentation.find_boundaries(silhouette, mode="thick")
    image[outline] = 1.0
    return image


def render_organoid(channels, in_cells: np.ndarray, view_center) -> np.ndarray:
    # channels and in_cells are the binned FOV; the view is zoomed in on the organoid
    view = {
        "view_side": ORGANOID_VIEW_SIDE,
        "planes_per_slice": FOV_PLANES_PER_SLICE,
        "binning": FOV_BINNING,
        "view_center": view_center,
    }
    return blend(
        [project(stretch(c, in_cells), **view) for c in channels],
        project(in_cells.astype(np.float32), **view) > 0.5,
    )


def inset_square(windows, shape, view_center) -> dict:
    # the region of the crop image within the organoid image: left and top edge and
    # side, as fractions of the organoid image
    middle = [(w.start + w.stop - 1) / 2 for w in windows]
    top, left = (
        view_position(middle, shape) - view_center - CROP_VIEW_SIDE / 2
    ) / ORGANOID_VIEW_SIDE + 0.5
    side = CROP_VIEW_SIDE / ORGANOID_VIEW_SIDE
    if min(top, left) < 0 or max(top, left) + side > 1:
        print("an inset leaves its organoid image: increase ORGANOID_VIEW_SIDE")
    return {"inset_left": left, "inset_top": top, "inset_side": side}


def save_with_scale_bar(
    image: np.ndarray,
    path: pathlib.Path,
    scale_bar_um: int,
    view_side: int,
    location: str = "lower right",
) -> None:
    fig = plt.figure(figsize=(IMAGE_INCHES, IMAGE_INCHES), dpi=IMAGE_DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image)
    ax.set_axis_off()
    Microimage(image, ax=ax).add_scalebar(
        unit="um",
        scalebar_size_in_units=scale_bar_um,
        scalebar_unit_per_pix=PIXEL_SIZE_UM * view_side / VIEW_PX,
        scalebar_font_size=SCALE_BAR_FONT_SIZE,
        scalebar_location=location,
    )
    fig.savefig(path, dpi=IMAGE_DPI)
    plt.close(fig)


# ## Select

# In[ ]:


def read_cache(path: pathlib.Path, keys: list) -> dict:
    # rows of a cache table by their key columns
    if not path.exists():
        return {}
    rows = pd.read_parquet(path).to_dict("records")
    return {tuple(row[key] for key in keys): row for row in rows}


def write_cache(cache: dict, path: pathlib.Path) -> None:
    partial_path = path.with_suffix(".partial.parquet")
    pd.DataFrame(list(cache.values())).to_parquet(partial_path, index=False)
    partial_path.replace(path)


MEASUREMENT_KEYS = ["stamp", "z", "object_id"]
DEBRIS_KEYS = ["stamp", "settings"]
ORGANOID_KEYS = ["stamp", "object_id", "view"]
VIEW_SETTINGS = f"{AZIMUTH_DEG}_{TILT_DEG}"
DEBRIS_SETTINGS = (
    f"{DEBRIS_SLICE_STEP}_{DEBRIS_SIGNAL}_{DEBRIS_SMOOTHING_PX}_{DEBRIS_MARGIN_PX}"
    f"_{BLACK_PERCENTILE}_{WHITE_PERCENTILE}"
)
measurements = read_cache(measurements_path, MEASUREMENT_KEYS)
debris_areas = read_cache(debris_path, DEBRIS_KEYS)
organoid_bounds = read_cache(organoids_path, ORGANOID_KEYS)


def measurement_key(cell) -> tuple:
    stamp = image_stamp(cell.patient, cell.Metadata_Experiment_WellFOV)
    return stamp, nucleus_slice(cell), int(cell.Metadata_Object_ObjectID)


def typical_cells(patient: str) -> list:
    # (rank, cell) of the first IMAGES_PER_SAMPLE usable cells, one per FOV. Cells are
    # measured in parallel in growing batches, but taken strictly in order.
    cells = list(enumerate(candidates[patient].itertuples(), start=1))
    cells = cells[: int(len(cells) * TYPICAL_FRACTION)]
    found, used_fovs = [], set()
    start, batch_size = 0, N_THREADS
    with ThreadPoolExecutor(N_THREADS) as pool:
        while start < len(cells) and len(found) < IMAGES_PER_SAMPLE:
            batch = cells[start : start + batch_size]
            # fills the cache of image_stamp in parallel, as the mount answers slowly
            fovs = {cell.Metadata_Experiment_WellFOV for _, cell in batch}
            list(pool.map(functools.partial(image_stamp, patient), fovs))
            batch = [
                (rank, cell)
                for rank, cell in batch
                if cell.Metadata_Experiment_WellFOV not in used_fovs
                and image_stamp(patient, cell.Metadata_Experiment_WellFOV)
            ]
            unmeasured = {}
            for _, cell in batch:
                if measurement_key(cell) not in measurements:
                    unmeasured.setdefault(measurement_key(cell)[:2], []).append(cell)
            for rows in pool.map(measure_slice, unmeasured.values()):
                for row in rows:
                    measurements[tuple(row[key] for key in MEASUREMENT_KEYS)] = row
            if unmeasured:
                write_cache(measurements, measurements_path)
            for rank, cell in batch:
                fov = cell.Metadata_Experiment_WellFOV
                if (
                    len(found) < IMAGES_PER_SAMPLE
                    and fov not in used_fovs
                    and passes_filters(cell, measurements[measurement_key(cell)])
                ):
                    used_fovs.add(fov)
                    found.append((rank, cell))
            start += batch_size
            batch_size *= 2
    return found


def cells_by_debris(patient: str) -> list:
    # (debris area, rank, cell) of the sample's typical cells, least debris first
    typical = typical_cells(patient)
    keys = [(measurement_key(cell)[0], DEBRIS_SETTINGS) for _, cell in typical]
    unmeasured = [
        (key, cell) for key, (_, cell) in zip(keys, typical) if key not in debris_areas
    ]
    if unmeasured:
        with ThreadPoolExecutor(IMAGES_PER_SAMPLE) as pool:
            areas = pool.map(debris_area_um2, [cell for _, cell in unmeasured])
            for (key, _), area in zip(unmeasured, areas):
                debris_areas[key] = {**dict(zip(DEBRIS_KEYS, key)), "area_um2": area}
        write_cache(debris_areas, debris_path)
    areas = [debris_areas[key]["area_um2"] for key in keys]
    print(f"{patient}: debris (um2) in {len(areas)} FOVs: {np.round(areas)}")
    return sorted(
        [(area, rank, cell) for area, (rank, cell) in zip(areas, typical)],
        key=lambda item: item[:2],
    )


selected = []
for tumor_type in TUMOR_TYPES:
    queues, n_usable = [], 0
    for patient, patient_type in tumor_type_of.items():
        if patient_type == tumor_type and n_usable < CELLS_PER_TUMOR_TYPE:
            queues.append(cells_by_debris(patient))
            n_usable += len(queues[-1]) > 0
    # the best cell of every sample, then the second best, ...
    in_turn = [
        queue[turn]
        for turn in range(IMAGES_PER_SAMPLE)
        for queue in queues
        if turn < len(queue)
    ]
    assert len(in_turn) >= CELLS_PER_TUMOR_TYPE, f"too few usable {tumor_type} cells"
    for position, item in enumerate(in_turn[:CELLS_PER_TUMOR_TYPE], start=1):
        selected.append((tumor_type, position, *item))

# ## Render

# In[ ]:


def measure_organoid(cell) -> dict:
    # bounds in the view of the organoid that holds most of the cell's nucleus
    _, mask_paths = image_paths(cell.patient, cell.Metadata_Experiment_WellFOV)
    organoids = tifffile.imread(mask_paths["organoid"])
    nucleus = tifffile.imread(mask_paths["nuclei"]) == int(
        cell.Metadata_Object_ObjectID
    )
    # the filters ask for a nucleus inside an organoid
    organoid_id = np.bincount(organoids[nucleus & (organoids > 0)]).argmax()
    points = view_position(np.argwhere(organoids == organoid_id), organoids.shape)
    (top, left), (bottom, right) = points.min(axis=0), points.max(axis=0)
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def organoid_center(cell) -> np.ndarray:
    # middle of the cell's organoid in the view
    stamp = image_stamp(cell.patient, cell.Metadata_Experiment_WellFOV)
    key = (stamp, int(cell.Metadata_Object_ObjectID), VIEW_SETTINGS)
    if key not in organoid_bounds:
        organoid_bounds[key] = {
            **dict(zip(ORGANOID_KEYS, key)),
            **measure_organoid(cell),
        }
    bounds = organoid_bounds[key]
    size = max(bounds["bottom"] - bounds["top"], bounds["right"] - bounds["left"])
    if size > ORGANOID_VIEW_SIDE:
        print(f"{cell.patient}: organoid is cut off: increase ORGANOID_VIEW_SIDE")
    return np.array(
        [
            (bounds["top"] + bounds["bottom"]) / 2,
            (bounds["left"] + bounds["right"]) / 2,
        ]
    )


def render_cell(cell):
    # the crop, the organoid, the position of the crop in the organoid image, and the
    # cache file they were made from
    volumes, windows, cache_path = load_volumes(cell)
    view_center = organoid_center(cell)
    crop = render_crop(volumes["crop_channels"], volumes["crop_mask"])
    organoid = render_organoid(
        volumes["fov_channels"], volumes["fov_in_cells"], view_center
    )
    inset = inset_square(windows, volumes["fov_shape"], view_center)
    return crop, organoid, inset, cache_path


# rendering runs in parallel; matplotlib (the scale bars) does not support threads
with ThreadPoolExecutor(N_RENDER_THREADS) as pool:
    rendered = list(pool.map(render_cell, [item[-1] for item in selected]))
write_cache(organoid_bounds, organoids_path)

rows, used_cache_paths = [], set()
for (tumor_type, position, debris, rank, cell), render in zip(selected, rendered):
    crop, organoid, inset, cache_path = render
    used_cache_paths.add(cache_path)
    well_fov = cell.Metadata_Experiment_WellFOV
    object_id = int(cell.Metadata_Object_ObjectID)
    image_name = f"{cell.patient}__{well_fov}"
    render_file = f"{image_name}__cell{object_id}.png"
    organoid_file = f"{image_name}__organoid.png"
    save_with_scale_bar(
        crop, renders_dir / render_file, CROP_SCALE_BAR_UM, CROP_VIEW_SIDE
    )
    save_with_scale_bar(
        organoid,
        renders_dir / organoid_file,
        ORGANOID_SCALE_BAR_UM,
        ORGANOID_VIEW_SIDE,
        # the lines to the inset cross the lower corners
        location="upper right",
    )
    rows.append(
        {
            "tumor_type": tumor_type,
            "position": position,
            "patient": cell.patient,
            "well_fov": well_fov,
            "object_id": object_id,
            "distance_to_mean": cell.distance_to_mean,
            "distance_rank": rank,
            "n_candidates": len(candidates[cell.patient]),
            "debris_area_um2": debris,
            "render_file": render_file,
            "organoid_file": organoid_file,
            **inset,
        }
    )

# the folders hold only the images of the montage
for stale_path in set(cache_dir.glob("*.npz")) - used_cache_paths:
    stale_path.unlink()
for stale in {p.name for p in renders_dir.glob("*.png")} - {
    row[key] for row in rows for key in ["render_file", "organoid_file"]
}:
    (renders_dir / stale).unlink()

selection_df = pd.DataFrame(rows)
selection_df.to_parquet(selection_path, index=False)
selection_df
