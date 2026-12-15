#!/usr/bin/env python
# coding: utf-8

# # UMAP with example images framed around the plot
#
# This notebook:
# 1. Computes a 2-D UMAP embedding of your features.
# 2. Picks a set of points from the embedding (k-means representatives, farthest-point sampling, random, or your own indices).
# 3. Draws the UMAP scatter in the middle and lines the selected points' images up around it in a rectangle, with a leader line from each image to its point.
#
# Points are matched to border slots with a minimum-total-length assignment, which guarantees that leader lines never cross.
#
# It runs as-is on the scikit-learn **digits** dataset. To use your own data, edit only the **Load data** cell.

# In[1]:


# !pip install umap-learn scikit-learn matplotlib pillow

import os
import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import umap
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from microfilm.colorify import multichannel_to_rgb
from montage_utils.montage_utils import (
    create_and_save_single_image_panel,
    make_multi_channel_image_array,
)
from notebook_init_utils.notebook_init_utils import bandicoot_check, init_notebook
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

root_dir, init_notebook = init_notebook()

images_base_dir = bandicoot_check(
    bandicoot_mount_path=pathlib.Path(os.path.expanduser("~/mnt/bandicoot")),
    root_dir=root_dir,
)
RNG_SEED = 0
SAVE_DPI = (
    600  # resolution of the crops and of the (rasterized) scatter points in the PDFs
)

# Output figures and a local, in-repo cache of rendered multi-channel composites.
# The cache lets small plot tweaks re-run fast: each composite is built from the
# raw channel z-stacks only once, then reloaded from this directory thereafter.
figures_dir = root_dir / "figures" / "assembled_figure_3" / "figures"
image_cache_dir = root_dir / "figures" / "assembled_figure_3" / "data" / "image_cache"
# read by assembled_figure_3.ipynb, which deletes it once its pages are in the figure
panels_dir = figures_dir / "panels"
panels_dir.mkdir(parents=True, exist_ok=True)
image_cache_dir.mkdir(parents=True, exist_ok=True)

# All image-frame figures are written as pages of this one multi-page PDF.
umap_image_frame_pdf_path = figures_dir / "umap_image_frame.pdf"
# The Figure 3 panel (single-z-slice crops) is written separately, and the same cells
# drawn as 3D isometric volume renders to their own PDF, for comparison only: the z-step
# (10x the xy pixel size) makes tilted views smeared, so they are not used in the figure.
sc_pca_image_frame_pdf_path = panels_dir / "sc_pca_image_frame.pdf"
sc_umap_image_frame_pdf_path = figures_dir / "sc_umap_image_frame.pdf"
umap_image_frame_3d_pdf_path = figures_dir / "umap_image_frame_3d.pdf"
# Single-cell PCA scores and variance explained, from calculate_pca_and_baseline
results_dir = root_dir / "figures" / "assembled_figure_3" / "results"
sc_pca_scores_path = results_dir / "sc_pca_scores.parquet"
pca_drivers_path = results_dir / "pca_drivers.parquet"


# ## Load data

# In[2]:


umap_data_file_path = pathlib.Path(
    f"{root_dir}/1.EDA/results/umap/3D_scfs_umap.parquet"
).resolve(strict=True)
umap_data = pd.read_parquet(umap_data_file_path)
# TEMPORARY: patients left out of Figure 3 for now; remove to restore them
umap_data = umap_data[
    ~umap_data["Metadata_Biology_PatientTumor"].isin(["SARCO219_T2"])
].reset_index(drop=True)
# Cells flagged as debris are removed before the profiles are pooled. An embedding without
# the flag column is from before that filter: 0.generate_umap skips existing files, so the
# old file must be deleted for the embedding to be recomputed.
if "Metadata_cqc_debris" not in umap_data.columns:
    raise ValueError(
        f"{umap_data_file_path.name} is from before the debris filter. Update data/, delete "
        "this file and run 1.EDA/scripts/0.generate_umap.py again."
    )


# In[3]:


# Stage subdirectory holding the display-ready (illum-corrected) channel z-stacks.
image_stage = "zstack_images"


def _raw_image_filepath_channelx(row):
    well_fov = row["Metadata_Experiment_WellFOV"].replace("_", "-")
    patient_tumor = row["Metadata_Biology_PatientTumor"]
    return f"{images_base_dir}/data/{patient_tumor}/{image_stage}/{well_fov}"


umap_data[f"Metadata_raw_image_filepath"] = umap_data.apply(
    lambda row: _raw_image_filepath_channelx(row), axis=1
)
umap_data.head()


# In[4]:


# Wire the real UMAP data into the names the plotting cells expect.
# embedding: (N, 2) UMAP coordinates; images: aligned well-FOV directory paths
# (each rendered on demand into a multi-channel composite by `_load_image`).
embedding = umap_data[["UMAP1", "UMAP2"]].to_numpy()
images = umap_data["Metadata_raw_image_filepath"].to_numpy()

# Point-coloring schemes requested: tumor type, patient, treatment (drug + dose).
labels_tumor = umap_data["Metadata_Biology_TumorType"].to_numpy()
labels_patient = umap_data["Metadata_Biology_PatientTumor"].to_numpy()
labels_treatment = (
    umap_data["Metadata_Experiment_Treatment"].astype(str)
    + " "
    + umap_data["Metadata_Experiment_Dose"].map(
        lambda d: f"{d:g}uM" if pd.notna(d) else "NA"
    )
).to_numpy()

# Default labels used by any single-labeling helper call.
labels = labels_tumor

# ---------------------------------------------------------------------------
# Canonical palettes (copied from utils/r_plot_themes.r so the Python figures
# match the manuscript R figures). A gray fallback covers any label missing
# from a palette (e.g. a NaN tumor type).
# ---------------------------------------------------------------------------
MISSING_COLOR = "#CCCCCC"

tumor_type_palette = {
    "cNF": "#009E73",
    "Neurofibroma": "#E69F00",
    "pNF": "#56B4E9",
    "MPNST": "#D55E00",
    "Schwannoma": "#0072B2",
    "Sarcoma": "#CC79A7",
    "Myopericytoma": "#4D4D4D",
}

# tab20_palette_for_patients applied in the canonical patient order
# (patient_order in r_plot_themes.r).
_patient_order = [
    "NF0014_T1",
    "NF0014_T2",
    "NF0016_T1",
    "NF0018_T6",
    "NF0021_T1",
    "NF0030_T1",
    "NF0035_T1",
    "NF0037_T1",
    "NF0040_T1",
    "NF0055_T1",
    "SARCO361_T1",
    "SARCO219_T2",
]
_tab20_patients = [
    "#1f77b4",
    "#aec7e8",
    "#ff7f0e",
    "#ffbb78",
    "#2ca02c",
    "#98df8a",
    "#d62728",
    "#ff9896",
    "#9467bd",
    "#c5b0d5",
    "#8c564b",
    "#c49c94",
    "#e377c2",
    "#f7b6d2",
    "#7f7f7f",
    "#c7c7c7",
    "#bcbd22",
    "#dbdb8d",
    "#17becf",
    "#9edae5",
]
patient_palette = {p: _tab20_patients[i] for i, p in enumerate(_patient_order)}

# custom_treatment_palette (r_plot_themes.r), keyed by drug name.
drug_palette = {
    "DMSO": "#A6A6A6",
    "Staurosporine": "#3F468C",
    "Fimepinostat": "#3DCCA8",
    "Copanlisib": "#3DCACC",
    "Everolimus": "#3DA4CC",
    "Rapamycin": "#3D7DCC",
    "Sapanisertib": "#3D57CC",
    "Vistusertib": "#493DCC",
    "Panobinostat": "#CC8029",
    "ARV-825": "#CCAB29",
    "Imatinib": "#6047CC",
    "Nilotinib": "#8347CC",
    "Cabozantinib": "#A647CC",
    "Linsitinib": "#CA47CC",
    "Binimetinib": "#D92B7F",
    "Mirdametinib": "#D92B51",
    "Trametinib": "#D9342B",
    "Selumetinib": "#D9622B",
    "Onalespib": "#6CA642",
    "Digoxin": "#BF3078",
    "Ketotifen": "#238C83",
    "Trabectedin": "#388C5B",
}
# Treatment labels are "<drug> <dose>uM"; color them by the drug (the canonical
# palette is per-drug), so both doses of a drug share its color.
treatment_palette = {
    lab: drug_palette.get(str(lab).rsplit(" ", 1)[0], MISSING_COLOR)
    for lab in pd.unique(labels_treatment)
}


# In[5]:


# plot the loaded data
plt.figure(figsize=(10, 6))
plt.scatter(umap_data["UMAP1"], umap_data["UMAP2"])
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.title("UMAP of 3D SCFS Data")
plt.show()


# ## Choose which points to show
#
# - `"kmeans"`: cluster the embedding into `n` groups and take the real point closest to each centre — good coverage of the dense regions.
# - `"fps"`: farthest-point sampling — good coverage of the whole shape, including outliers.
# - `"per_label"`: `n_per_label` random points from each class.
# - `"random"`
# - or just pass a list of indices you care about.

# In[6]:


def select_points(
    embedding, n=24, method="kmeans", labels=None, n_per_label=2, seed=RNG_SEED
):
    rng = np.random.default_rng(seed)
    N = len(embedding)
    if method == "kmeans":
        km = KMeans(n_clusters=n, n_init=10, random_state=seed).fit(embedding)
        idx = []
        for c in km.cluster_centers_:
            d = np.linalg.norm(embedding - c, axis=1)
            d[idx] = np.inf  # avoid duplicates
            idx.append(int(np.argmin(d)))
        return np.array(idx)
    if method == "fps":
        idx = [int(rng.integers(N))]
        d = np.linalg.norm(embedding - embedding[idx[0]], axis=1)
        for _ in range(n - 1):
            i = int(np.argmax(d))
            idx.append(i)
            d = np.minimum(d, np.linalg.norm(embedding - embedding[i], axis=1))
        return np.array(idx)
    if method == "per_label":
        assert labels is not None, "per_label needs labels"
        idx = []
        for u in np.unique(labels):
            members = np.flatnonzero(labels == u)
            idx.extend(
                rng.choice(members, size=min(n_per_label, len(members)), replace=False)
            )
        return np.array(idx)
    if method == "random":
        return rng.choice(N, size=n, replace=False)
    raise ValueError(method)


# ## Layout helpers
#
# The scatter is scaled into a box (keeping its aspect ratio). Images are spread over the four sides of a larger rectangle around it so neighbours (including at corners) never overlap; they shrink automatically if there are too many. Points are matched to slots with the minimum-total-length assignment (Hungarian algorithm). A minimum-length matching never contains two crossing segments, so leader lines don't cross.

# In[7]:


def label_colors(labels, palette=None):
    """Map categorical labels to colors.

    Returns (colors, lut): `colors` is a per-point RGBA/colorlist aligned to
    `labels` (or None if labels is None), and `lut` is an ordered
    {label: color} dict for building a legend.

    If `palette` (a {label: color} dict, e.g. a canonical palette from
    utils/r_plot_themes.r) is given, it is used directly and any label missing
    from it falls back to MISSING_COLOR. Otherwise colors are generated: up to
    10 categories use tab10, up to 20 use tab20, and more are drawn from the
    combined tab20/tab20b/tab20c (60 distinct colors).
    """
    if labels is None:
        return None, {}
    labels = np.asarray(labels)
    uniq = list(pd.unique(labels))
    if palette is not None:
        fallback = globals().get("MISSING_COLOR", "#CCCCCC")
        lut = {lab: palette.get(lab, fallback) for lab in uniq}
    else:
        n = len(uniq)
        if n <= 10:
            colors_list = [plt.get_cmap("tab10")(i) for i in range(n)]
        elif n <= 20:
            colors_list = [plt.get_cmap("tab20")(i) for i in range(n)]
        else:
            base = (
                list(plt.get_cmap("tab20").colors)
                + list(plt.get_cmap("tab20b").colors)
                + list(plt.get_cmap("tab20c").colors)
            )
            colors_list = [base[i % len(base)] for i in range(n)]
        lut = {lab: colors_list[i] for i, lab in enumerate(uniq)}
    colors = [lut[lab] for lab in labels]
    return colors, lut


# Channel -> color for the multi-channel composite, matching
# montage_utils.create_and_save_single_image_panel (sorted channels 405, 488, 555, 640).
COMPOSITE_CMAPS = ["pure_cyan", "pure_green", "pure_magenta", "pure_red"]
# Per-channel percentile contrast stretch (low, high) applied before colorizing.
# Clipping the low 3% to black and the top 0.5% to full brightens dim signal
# while keeping the background clean (plain min-max leaves composites too dim).
COMPOSITE_CONTRAST = (3.0, 99.5)


def _composite_rgb(channel_array):
    """Contrast-stretch each channel (per COMPOSITE_CONTRAST), colorize with
    COMPOSITE_CMAPS, and blend into one uint8 RGB image."""
    arr = channel_array.astype(np.float64)
    lo_p, hi_p = COMPOSITE_CONTRAST
    stretched = np.empty_like(arr)
    for k in range(arr.shape[0]):
        a = arr[k]
        p_lo, p_hi = np.percentile(a, [lo_p, hi_p])
        stretched[k] = np.clip((a - p_lo) / (p_hi - p_lo + 1e-9), 0.0, 1.0)
    rgb = multichannel_to_rgb(
        stretched, cmaps=COMPOSITE_CMAPS[: arr.shape[0]], rescale_type="min_max"
    )[0]
    return (np.clip(np.asarray(rgb)[..., :3], 0.0, 1.0) * 255).astype(np.uint8)


def _cache_path(img_dir):
    """Local cache filename for a well-FOV directory's composite: keyed by
    patient / stage / well-FOV and the contrast setting, so changing the
    contrast invalidates stale renders automatically."""
    p = pathlib.Path(img_dir)
    lo_p, hi_p = COMPOSITE_CONTRAST
    key = f"{p.parent.parent.name}__{p.parent.name}__{p.name}__c{lo_p:g}-{hi_p:g}"
    return image_cache_dir / f"{key}.png"


def _load_image(img):
    """Load an image for display in the UMAP frame.

    A path to a well-FOV *directory* of channel tiffs is rendered as the
    multi-channel composite (same pipeline/colors as
    montage_utils.create_and_save_single_image_panel: middle z-slice per
    channel via `make_multi_channel_image_array`, colorized via
    `multichannel_to_rgb`). Renders are cached as PNGs under
    `image_cache_dir` and reloaded on later runs. An array or single-image
    path falls back to a contrast-stretched grayscale view.
    """
    is_path = isinstance(img, (str, bytes, pathlib.Path)) or hasattr(img, "__fspath__")
    if is_path and os.path.isdir(img):
        cache_fp = _cache_path(img)
        if cache_fp.exists():
            try:
                return np.asarray(Image.open(cache_fp).convert("RGB"))
            except Exception:
                pass  # corrupt/partial cache entry -> rebuild below
        composite = _composite_rgb(make_multi_channel_image_array(pathlib.Path(img)))
        try:
            Image.fromarray(composite).save(cache_fp)
        except Exception:
            pass  # caching is best-effort; never fail the plot over it
        return composite
    # fallback: single image path or raw array -> grayscale
    if is_path:
        from PIL import ImageSequence

        im = Image.open(img)
        frames = [np.asarray(f) for f in ImageSequence.Iterator(im)]
        arr = np.max(np.stack(frames, axis=0), axis=0) if len(frames) > 1 else frames[0]
    else:
        arr = np.asarray(img)
    if arr.ndim == 2 and arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        lo, hi = np.percentile(arr, [1, 99])
        if hi > lo:
            arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        else:
            arr = arr - arr.min()
            peak = arr.max()
            arr = arr / peak if peak else arr
        arr = (arr * 255).astype(np.uint8)
    return arr


def _side_counts(n, hw, hh):
    """Split n images over top/bottom/left/right to maximise the smallest spacing.
    Top/bottom rows include the corners; left/right columns sit between them."""
    best, best_sp = None, -1
    for t in range(1, n + 1):
        for b in range(max(1, t - 1), min(t + 1, n - t) + 1):
            rest = n - t - b
            if rest < 0:
                continue
            l, r = rest // 2 + rest % 2, rest // 2
            sp = min(
                2 * hw / (t - 1) if t > 1 else 4 * hw,
                2 * hw / (b - 1) if b > 1 else 4 * hw,
                2 * hh / (l + 1),
                2 * hh / (r + 1),
            )
            if sp > best_sp + 1e-12:
                best, best_sp = (t, b, l, r), sp
    return best, best_sp


def _rect_slots(center, hw, hh, counts):
    t, b, l, r = counts
    row = lambda k: np.linspace(-hw, hw, k) if k > 1 else np.array([0.0])
    col = lambda k: np.linspace(-hh, hh, k + 2)[1:-1]
    pts = (
        [(x, hh) for x in row(t)]
        + [(x, -hh) for x in row(b)]
        + [(-hw, y) for y in col(l)]
        + [(hw, y) for y in col(r)]
    )
    return np.array(pts) + center


def _per_side_counts(per_side):
    """`per_side` as (top / bottom, left / right) slot counts: an int gives the same
    count on every side, a pair (n_tb, n_lr) sets the rows and columns separately."""
    if np.isscalar(per_side):
        return int(per_side), int(per_side)
    n_tb, n_lr = per_side
    return int(n_tb), int(n_lr)


def _n_corner_slots(per_side):
    """Number of slots in the fixed corner layout: each side's count plus 4 corners."""
    n_tb, n_lr = _per_side_counts(per_side)
    return 2 * n_tb + 2 * n_lr + 4


def _rect_slots_corners(center, hw, hh, per_side):
    """`per_side` slots evenly along each side of the rectangle (see _per_side_counts),
    plus one at each corner."""
    n_tb, n_lr = _per_side_counts(per_side)
    xs = np.linspace(-hw, hw, n_tb + 2)
    ys = np.linspace(-hh, hh, n_lr + 2)[1:-1]
    pts = (
        [(x, hh) for x in xs]
        + [(x, -hh) for x in xs]
        + [(-hw, y) for y in ys]
        + [(hw, y) for y in ys]
    )
    return np.array(pts) + center


def _assign_slots(points, slots):
    """Minimum total Euclidean length matching. A min-length matching between two
    point sets never has crossing segments, so leader lines don't cross."""
    from scipy.optimize import linear_sum_assignment

    D = np.linalg.norm(points[:, None, :] - slots[None, :, :], axis=2)
    _, cols = linear_sum_assignment(D)
    return cols  # assignment[i] = slot index for point i


def _frame_geometry(
    embedding,
    n,
    img_size,
    gap,
    frame_aspect,
    scatter_fill,
    auto_grow,
    max_img_size,
    per_side=None,
    min_spacing=1.08,
):
    """Scaled scatter coordinates and the ring of image slots around them.
    Returns (E, center, slots, s, hw, hh): E is the embedding rescaled to fill the
    ring interior, s the crop side length, and hw / hh the ring half-extents."""
    # normalise embedding into a box, preserving aspect ratio
    lo, hi = embedding.min(0), embedding.max(0)
    scale = (hi - lo).max()
    E = (embedding - lo) / scale  # in [0, w] x [0, h], max(w, h) = 1
    w, h = E.max(0)
    center = np.array([w / 2, h / 2])

    # Ring half-extents. `frame_aspect` stretches the horizontal extent only.
    def ring_half(s):
        return (w / 2 + gap + s / 2) * frame_aspect, h / 2 + gap + s / 2

    # Fit the crop side length `s` to the number of crops: shrink it when the
    # ring is crowded, and (when `auto_grow`) enlarge it toward `max_img_size`
    # when few crops leave spare room -- so fewer crops are drawn larger.
    # `spacing` is the smallest gap between neighbouring slots; keep it
    # >= s * min_spacing so crops never touch (1 = edge to edge). A one-step look-ahead before growing
    # avoids oscillation at the crossover (spacing/s falls as s grows).
    s = img_size
    for _ in range(400):
        hw, hh = ring_half(s)
        counts, spacing = _ring_spacing(n, hw, hh, per_side)
        if spacing < s * min_spacing:
            s *= 0.95
            continue
        if auto_grow and s < max_img_size:
            s_next = min(s * 1.03, max_img_size)
            hw_n, hh_n = ring_half(s_next)
            _, spacing_n = _ring_spacing(n, hw_n, hh_n, per_side)
            if spacing_n >= s_next * min_spacing:
                s = s_next
                continue
        break
    s = min(s, max_img_size)
    hw, hh = ring_half(s)
    counts, _ = _ring_spacing(n, hw, hh, per_side)

    if per_side:
        slots = _rect_slots_corners(center, hw, hh, per_side)
    else:
        slots = _rect_slots(center, hw, hh, counts)

    # Scale the scatter outward so its edges nearly meet the image ring, removing
    # the white gap between the UMAP and the images (per-axis, so it also widens
    # the embedding to fill the wide frame).
    inner_hw = hw - s / 2 - gap
    inner_hh = hh - s / 2 - gap
    fx = scatter_fill * inner_hw / (w / 2) if w else 1.0
    fy = scatter_fill * inner_hh / (h / 2) if h else 1.0
    E = center + (E - center) * np.array([fx, fy])

    return E, center, slots, s, hw, hh


def _ring_spacing(n, hw, hh, per_side=None):
    """Smallest spacing between neighbouring slots: the fixed corner layout when
    `per_side` is given, otherwise the best split of n images over the four sides."""
    if per_side:
        n_tb, n_lr = _per_side_counts(per_side)
        return None, min(2 * hw / (n_tb + 1), 2 * hh / (n_lr + 1))
    return _side_counts(n, hw, hh)


def select_near_slots(
    embedding,
    images,
    per_side,
    density_quantile=0.75,
    k=20,
    lateral_weight=3.0,
    **geometry,
):
    """One real point per frame slot, close to its slot (so leader lines are short),
    with every pick from a different well-FOV. Each side slot "looks" straight
    inward: sideways offset along its side costs `lateral_weight` times more than
    depth, so picks spread along each edge instead of all crowding the nearest tip
    of the embedding; corner slots use plain distance. Isolated points (k-th
    neighbour farther than `density_quantile` of all points) and points without an
    image directory are not eligible."""
    n = _n_corner_slots(per_side)
    E, center, slots, s, hw, hh = _frame_geometry(
        embedding, n, per_side=per_side, **geometry
    )
    rel = slots - center
    on_tb = np.isclose(np.abs(rel[:, 1]), hh)  # top / bottom rows
    on_lr = np.isclose(np.abs(rel[:, 0]), hw)  # left / right columns
    kth = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)[0][:, -1]
    has_image = {p: os.path.isdir(p) for p in pd.unique(images)}
    eligible = (kth <= np.quantile(kth, density_quantile)) & np.array(
        [has_image[p] for p in images]
    )
    while True:
        cand = np.flatnonzero(eligible)
        dx = np.abs(slots[:, None, 0] - E[cand][None, :, 0])
        dy = np.abs(slots[:, None, 1] - E[cand][None, :, 1])
        wx = np.where(on_tb & ~on_lr, lateral_weight, 1.0)[:, None]
        wy = np.where(on_lr & ~on_tb, lateral_weight, 1.0)[:, None]
        D = np.hypot(wx * dx, wy * dy)
        _, cols = linear_sum_assignment(D)
        picks = cand[cols]  # picks[j] = point for slot j
        seen, dup = {}, False
        for j in np.argsort(D[np.arange(n), cols]):  # nearest keeps its FOV
            if images[picks[j]] in seen:
                eligible[picks[j]] = False
                dup = True
            seen[images[picks[j]]] = j
        if not dup:
            return picks


def umap_with_image_frame(
    embedding,
    images,
    idx,
    labels=None,
    palette=None,
    img_size=0.11,  # image side length, relative to the larger side of the scatter box
    gap=0.015,  # space between the (scaled) scatter and the image ring
    frame_aspect=2.6,  # >1 widens the image ring horizontally -> wide/rectangular figure
    scatter_fill=0.95,  # scale the scatter out to fill this fraction of the ring interior
    auto_grow=True,  # enlarge crops toward `max_img_size` when few are shown
    max_img_size=0.30,  # cap on crop side length (relative) when auto-growing
    label_bar_loc="top",  # solid label-color bar inside each crop: "top"/"bottom"/None
    label_bar_frac=0.14,  # bar height as a fraction of the crop height
    point_size=6,
    figsize=(32, 13),
    cmap_images="gray",  # used for 2-D (grayscale) images
    legend_title="label",
    title_fontsize=30,
    legend_fontsize=17,
    show_index=False,
    title=None,
    ax=None,
    per_side=None,  # fixed layout: crops per side (int, or (top/bottom, left/right)) + corners
    loader=None,  # image loader (defaults to `_load_image`, the 2D composite)
    crop_labels=None,  # {point index: text} written beside each crop, on its outer side
    legend_x=1.005,  # legend's left edge, in axes fraction (move right to clear labels)
    legend_loc="right",  # "right": a column beside the frame; "bottom": rows under it
    legend_ncol=None,  # legend columns (default: 1, or 2 for > 14 labels; 6 at the bottom)
    crop_label_fontsize=15,
    inset_labels=None,  # {point index: text} written in white inside each crop, top left
    inset_scale_bar=None,  # (text, length as a fraction of the crop's width), bottom right
    inset_fontsize=11,
    axis_titles=None,  # (x, y) titles: draws the axes through the embedding's origin
    min_spacing=1.08,  # slot spacing / crop size: lower packs the crops closer together
):
    loader = _load_image if loader is None else loader
    if idx is None:  # pick the real points that lie closest to the frame slots
        idx = select_near_slots(
            embedding,
            images,
            per_side=per_side,
            img_size=img_size,
            gap=gap,
            frame_aspect=frame_aspect,
            scatter_fill=scatter_fill,
            auto_grow=auto_grow,
            max_img_size=max_img_size,
        )
    idx = np.asarray(idx)
    n = len(idx)
    E, center, slots, s, hw, hh = _frame_geometry(
        embedding,
        n,
        img_size,
        gap,
        frame_aspect,
        scatter_fill,
        auto_grow,
        max_img_size,
        per_side,
        min_spacing,
    )

    pts = E[idx]
    assignment = _assign_slots(pts, slots)

    colors, lut = label_colors(labels, palette=palette)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # background scatter, in random order so that no label covers the others
    order = np.random.default_rng(RNG_SEED).permutation(len(E))
    ax.scatter(
        E[order, 0],
        E[order, 1],
        s=point_size,
        linewidths=0,
        c=[colors[i] for i in order] if colors is not None else "0.6",
        rasterized=True,  # text and lines stay vector
        alpha=0.6,
        zorder=1,
    )
    if axis_titles:
        # E is the embedding rescaled per axis, so the origin is found by interpolation
        origin = [
            np.interp(
                0,
                [embedding[:, k].min(), embedding[:, k].max()],
                [E[:, k].min(), E[:, k].max()],
            )
            for k in range(2)
        ]
        (x_lo, y_lo), (x_hi, y_hi) = E.min(0), E.max(0)
        ax.plot([x_lo, x_hi], [origin[1]] * 2, color="0.6", lw=1, zorder=0)
        ax.plot([origin[0]] * 2, [y_lo, y_hi], color="0.6", lw=1, zorder=0)
        halo = dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85)
        ax.text(
            x_hi,
            origin[1],
            axis_titles[0],
            ha="right",
            va="bottom",
            fontsize=legend_fontsize,
            bbox=halo,
            zorder=4.2,
        )
        ax.text(
            origin[0],
            y_hi,
            axis_titles[1],
            ha="center",
            va="top",
            fontsize=legend_fontsize,
            bbox=halo,
            zorder=4.2,
        )
    # highlighted points
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        s=point_size * 12,
        facecolors="none",
        edgecolors="k",
        linewidths=1.2,
        zorder=4,
    )

    for j, i in enumerate(idx):
        sx, sy = slots[assignment[j]]
        px, py = pts[j]

        # leader line ends at the image edge rather than its centre
        d = np.array([px - sx, py - sy])
        t = min(
            (s / 2) / abs(d[0]) if d[0] else np.inf,
            (s / 2) / abs(d[1]) if d[1] else np.inf,
        )
        ex, ey = sx + d[0] * t, sy + d[1] * t
        ax.plot([px, ex], [py, ey], color="0.35", lw=0.7, zorder=2)

        img = loader(images[i])
        # keep image aspect inside the s x s slot
        ih, iw = img.shape[:2]
        if iw >= ih:
            dw, dh = s / 2, s / 2 * ih / iw
        else:
            dw, dh = s / 2 * iw / ih, s / 2
        ax.imshow(
            img,
            extent=(sx - dw, sx + dw, sy - dh, sy + dh),
            cmap=cmap_images if img.ndim == 2 else None,
            interpolation="nearest" if max(ih, iw) < 64 else "antialiased",
            zorder=3,
        )

        edge = colors[i] if colors is not None else "0.3"
        # solid label-color bar inside the crop (top or bottom), so each crop's
        # category is readable even where the thin border is hard to see.
        if label_bar_loc and colors is not None:
            bar_h = 2 * dh * label_bar_frac
            bar_y = sy + dh - bar_h if label_bar_loc == "top" else sy - dh
            ax.add_patch(
                Rectangle(
                    (sx - dw, bar_y),
                    2 * dw,
                    bar_h,
                    fill=True,
                    facecolor=colors[i],
                    edgecolor="none",
                    alpha=0.95,
                    zorder=4.5,
                )
            )
        ax.add_patch(
            Rectangle(
                (sx - dw, sy - dh),
                2 * dw,
                2 * dh,
                fill=False,
                edgecolor=edge,
                lw=2.0,
                zorder=5,
            )
        )
        if crop_labels and int(i) in crop_labels:
            # outer side of the crop, so labels never run into neighbouring crops:
            # above the top row, below the bottom row, outside the side columns
            rel_x, rel_y = sx - center[0], sy - center[1]
            gap_ = s * 0.04
            if np.isclose(abs(rel_y), hh):  # top / bottom rows (corners included)
                top_row = rel_y > 0
                pos = (sx, sy + dh + gap_) if top_row else (sx, sy - dh - gap_)
                ha, va = "center", ("bottom" if top_row else "top")
            else:  # side columns
                right_col = rel_x > 0
                pos = (sx + dw + gap_, sy) if right_col else (sx - dw - gap_, sy)
                ha, va = ("left" if right_col else "right"), "center"
            ax.text(
                *pos,
                crop_labels[int(i)],
                ha=ha,
                va=va,
                fontsize=crop_label_fontsize,
                linespacing=1.15,
                zorder=6,
            )
        if inset_labels and int(i) in inset_labels:
            ax.text(
                sx - dw * 0.95,
                sy + dh * 0.95,
                inset_labels[int(i)],
                ha="left",
                va="top",
                color="white",
                fontsize=inset_fontsize,
                linespacing=1.1,
                zorder=6,
            )
        if inset_scale_bar:
            bar_text, bar_frac = inset_scale_bar
            bar_w, bar_h = 2 * dw * bar_frac, 2 * dh * 0.025
            bar_x, bar_y = sx + dw * 0.94 - bar_w, sy - dh * 0.94
            ax.add_patch(
                Rectangle((bar_x, bar_y), bar_w, bar_h, fc="white", ec="none", zorder=6)
            )
            ax.text(
                bar_x + bar_w / 2,
                bar_y + bar_h * 1.6,
                bar_text,
                ha="center",
                va="bottom",
                color="white",
                fontsize=inset_fontsize,
                zorder=6,
            )
        if show_index:
            ax.text(
                sx - dw,
                sy + dh,
                f" {i}",
                ha="left",
                va="top",
                fontsize=11,
                zorder=6,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8),
            )

    if lut:
        handles = [
            plt.Line2D([], [], marker="o", ls="", color=c, label=str(l))
            for l, c in lut.items()
        ]
        if legend_loc == "bottom":
            # rows centred under the frame, below the bottom row's crop labels (their
            # most lines of crop_label_fontsize), so the frame can use the full width
            from matplotlib.transforms import offset_copy

            label_lines = [str(t).count("\n") + 1 for t in (crop_labels or {}).values()]
            n_lines = max(label_lines, default=0)
            below = n_lines * 1.15 * crop_label_fontsize + 12
            ncol = legend_ncol or 6
            where = dict(
                loc="upper center",
                bbox_to_anchor=(0.5, 0),
                bbox_transform=offset_copy(
                    ax.transAxes, fig=fig, y=-below, units="points"
                ),
            )
        else:
            ncol = legend_ncol or (1 if len(lut) <= 14 else 2)
            where = dict(loc="upper left", bbox_to_anchor=(legend_x, 1))
        ax.legend(
            handles=handles,
            **where,
            frameon=False,
            title=legend_title,
            fontsize=legend_fontsize,
            title_fontsize=legend_fontsize + 2,
            ncol=ncol,
            handletextpad=0.4,
            labelspacing=0.3,
            borderaxespad=0.0,
        )

    # Tight limits around the ring (small `pad`) to minimise surrounding white space.
    pad = s * 0.12
    ax.set_xlim(center[0] - hw - s / 2 - pad, center[0] + hw + s / 2 + pad)
    ax.set_ylim(center[1] - hh - s / 2 - pad, center[1] + hh + s / 2 + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        label_lines = [str(t).count("\n") + 1 for t in (crop_labels or {}).values()]
        above = max(label_lines, default=0) * 1.15 * crop_label_fontsize + 12
        ax.set_title(title, fontsize=title_fontsize, pad=above)
    return fig, ax


# ## Plots: wide image frame, colored by canonical palettes
#
# Each metadata scheme (tumor type, patient, treatment) is drawn twice, from two
# point-selection strategies shown in **separate plots**:
#
# - **closest** — k-means representatives: the real point closest to each cluster
#   centre (covers the dense, typical regions).
# - **farthest** — farthest-point sampling: spreads across the whole embedding,
#   including the extremes/outliers.
#
# Colors come from `utils/r_plot_themes.r` (`tumor_type_palette`,
# `tab20_palette_for_patients`, `custom_treatment_palette`). The frame is wide,
# the composites use the brighter `COMPOSITE_CONTRAST`, and renders are cached.
#
# ### Colored by tumor type

# In[8]:


# Two point selections, each shown in its own plot for every labeling.
# `N_IMAGES` is the knob for crop size: lower it to show fewer crops, and
# `umap_with_image_frame(auto_grow=True)` enlarges each crop toward
# `max_img_size` to use the freed space.
N_IMAGES = 44
idx_closest = select_points(
    embedding, n=N_IMAGES, method="kmeans"
)  # closest to cluster centres
idx_farthest = select_points(
    embedding, n=N_IMAGES, method="fps"
)  # farthest-point sampling
SELECTIONS = {"closest": idx_closest, "farthest": idx_farthest}


# Single multi-page PDF: every figure below is appended as one page.
# Opened here and closed after the last of them; an unclosed PDF cannot be read.
pdf = PdfPages(umap_image_frame_pdf_path)


def frame_and_save(labels_arr, palette, legend_title, scheme):
    """Draw the wide image frame for `labels_arr` from both the closest and
    farthest point selections, appending each as a page to the shared `pdf`."""
    for sel_name, sel_idx in SELECTIONS.items():
        fig, ax = umap_with_image_frame(
            embedding,
            images,
            sel_idx,
            labels=labels_arr,
            palette=palette,
            legend_title=legend_title,
            title=f"UMAP — {legend_title} ({sel_name} points)",
        )
        pdf.savefig(fig, dpi=SAVE_DPI, bbox_inches="tight")
        plt.show()


frame_and_save(labels_tumor, tumor_type_palette, "Tumor type", "tumor_type")


# ### Colored by patient

# In[9]:


# frame_and_save(labels_patient, patient_palette, "Patient", "patient")


# ### Colored by treatment (drug + dose)

# In[10]:


frame_and_save(
    labels_treatment, treatment_palette, "Treatment (drug + dose)", "treatment"
)
pdf.close()


# ### All three together
#
# One figure stacking the same wide image frame colored by tumor type, patient,
# and treatment. It reuses the shared points and the cached composites, so it adds
# little runtime on top of the individual plots.

# ## Figure 3 panel: single-cell crops beside their cells
#
# The figure panel shows 22 crops: 5 along the top and bottom rows and 4 down each side, plus one at each corner (`PER_SIDE`), so the ring is filled in, with points coloured by patient and each crop labelled with its treatment and patient.
#
# **Scatter.** The first two components of the single-cell PCA (`calculate_pca_and_baseline`), all treatments.
#
# **Which cells.** The crops show what changes along PC1 and PC2, so they are spread evenly over that plane, not over the cells, most of which lie near its origin. The plane is split into `PC_REGIONS` regions of similar size (`crop_areas`), and a small integer program (`select_constrained`) picks cells close to the centre of their region, at most one per region. Every patient appears, with at most `MAX_PER_PATIENT` crops, and there are at least `MIN_PER_GROUP` MEK-inhibitor and cytotoxic crops. Eligible cells are not isolated in the plane, are not among the smallest or largest (`SIZE_QUANTILES`) and touch at most `MAX_TOUCHING_NEIGHBORS` other cells (where cells touch, the segmentation splits them along straight lines that slice through a crop). No two crops share a well-FOV, and crops too dim to show their cell (`MIN_CROP_SIGNAL`) are dropped and the selection solved again. `MANUAL_PICKS` adds hand-picked cells. Crops are then matched to frame slots so leader lines are short and never cross.
#
# **Each crop.** The single-cell crop style of Figure 4: one z-slice through the centre of the cell's nucleus (`load_cell_slice`), in a `SLICE_PX` square centred on the cell's bounding box in that slice, at the images' own pixel size, so all crops share one scale (zero-padded outside the image). The deconvolved images are used; patients without them (`SLICE_STAGES`) fall back to the raw z-stacks. Contrast is set per crop and channel (`BLACK_PCT` percentile of the crop's non-zero pixels to the `WHITE_PCT` percentile inside the cell), so brightness cannot be compared between crops. The four stains are blended additively (`SLICE_RGB`), pixels outside the cell are dimmed to `OUTSIDE_DIM`, and the cell is outlined in white, 1 px, on the inner mask boundary. Treatment, dose and patient are written top left and a `SLICE_BAR_UM` scale bar bottom right. Figure 4's cell quality filters are not applied: the cells are picked by the rule above. Crops are cached like the 2D composites.
#
# **The UMAP panel.** The same slice crops around the UMAP (`sc_umap_image_frame.pdf`, Figure 3 panel V), with the cells picked by the same rule over the UMAP plane instead of the PC1 / PC2 plane.
#
# **3D comparison.** The PCA panel's cells are also drawn as 3D isometric volume renders (`render_volume`) to `umap_image_frame_3d.pdf` (page 1: around the UMAP, page 2: around the PCA), to show why the figure does not use tilted views: the z-step is 10x the xy pixel size, so any tilted view mostly shows interpolated, axially blurred signal and the cells look smeared.
#

# In[11]:


# Voxel size (µm) from the microscopy metadata; every crop is resampled to cubic voxels of
# ISO_UM (twice the xy pixel size: 2 x 2 binning in xy, shape-preserving cubic (PCHIP)
# interpolation along z), so the renders are isotropic.
XY_UM = float(umap_data["Metadata_Microscopy_XResolutionUm"].iloc[0])
Z_UM = float(umap_data["Metadata_Microscopy_ZResolutionUm"].iloc[0])
assert umap_data["Metadata_Microscopy_XResolutionUm"].nunique() == 1
assert umap_data["Metadata_Microscopy_ZResolutionUm"].nunique() == 1
ISO_UM = 2 * XY_UM
CROP_PAD = 0.03  # margin around the cell, as a fraction of its extent along each axis
CROP_MARGIN = (
    0.06  # black spacing around the cell in its tile, as a fraction of its size
)
CHANNEL_GAIN = (
    0.9  # peak brightness per channel (screen blending keeps overlaps off white)
)
SIGNAL_GAMMA = 0.85  # < 1 lifts dim, thin structures
# Contrast: each channel is stretched over the cell's own projected signal, from its
# BLACK_PCT percentile inside the cell (out-of-focus haze, which a maximum projection piles
# up) to its WHITE_PCT percentile; never over less than MIN_RANGE_FRAC of the field of
# view's signal range, so a channel the cell lacks stays dark instead of becoming noise
BLACK_PCT = 25
WHITE_PCT = 99.5
MIN_RANGE_FRAC = 0.25
TONE_KNEE = 0.8  # tone curve: linear up to this output level, then a soft shoulder
RENDER_PX = 720  # render size (px) of the volume, about its printed size at 300 dpi
# Mask edges: the cell mask is smoothed with this Gaussian sigma (µm) before use, so the
# 1 µm z-steps of the segmentation do not show as stair-steps in tilted views
MASK_SMOOTH_UM = 0.5
# A crop is too dim to show when even its brightest channel's 99.9th percentile reaches
# less than this fraction of that channel's field-of-view signal range.
MIN_CROP_SIGNAL = 0.5
SCALE_BAR_UM = 5  # scale bar of the 3D renders
RENDER_VERSION = 20  # bump to re-render cached 3D crops after changing render_volume
SLICE_VERSION = 1  # bump to re-render cached slice crops after changing render_slice
# Slice crops (the crops of the figure panel), in the single-cell crop style of Figure 4
SLICE_STAGES = ["deconvolved_images", "zstack_images"]  # first one with the images
SLICE_PX = 320  # side of every crop in image pixels, so all crops share one scale
SLICE_BAR_UM = 10
OUTSIDE_DIM = 0.4  # brightness of the pixels outside the cell, relative to inside
STAINS = ["DNA", "ER", "AGP", "Mito"]  # in CHANNEL_ORDER
SLICE_RGB = np.array(
    [[0.0, 0.65, 0.84], [0.0, 0.65, 0.32], [0.8, 0.0, 0.8], [0.84, 0.1, 0.11]]
)
# Crops show cells touching at most this many others: where cells touch, the segmentation
# splits them along straight lines, which slice through the crop
MAX_TOUCHING_NEIGHBORS = 1
PER_SIDE = (5, 4)  # crops along the top / bottom rows and left / right columns (plus
# one per corner: 22 in all), so the rows fill their width like the columns do
# Pseudocolour per stain, keyed by the channel's wavelength in the file names
# (config/channel_mapping.toml): DNA 405 cyan, ER 488 green, AGP 555 magenta, Mito 640 red
CHANNEL_ORDER = ["405", "488", "555", "640"]
CHANNEL_RGB = np.array(
    [
        [0, 1, 1],  # 405 DNA: cyan
        [0, 1, 0],  # 488 ER: green
        [1, 0, 1],  # 555 AGP: magenta
        [1, 0, 0],  # 640 Mito: red
    ],
    dtype=np.float32,
)
# View: isometric corner view. The cube is turned VIEW_AZIM degrees about the optical
# axis, then tilted VIEW_TILT degrees off top-down (arctan(sqrt(2)) = 54.74), so one cube
# diagonal points at the viewer and three faces show equally.
VIEW_AZIM = 45
VIEW_TILT = -float(np.degrees(np.arctan(np.sqrt(2))))
# Outline colours: the crop's bounding box and the cell mask
BOX_RGB = (110, 110, 110)
MASK_OUTLINE_RGB = (225, 225, 225)
MASK_OUTLINE_ALPHA = 0.7  # outline blended over the cell, so it does not hide its edge

# Where the crops come from: the PC1 / PC2 plane is split into PC_REGIONS k-means regions,
# with every cell weighted by 1 / the number of cells in its bin of a PC_BINS x PC_BINS
# grid, so the regions cover the plane evenly. A few more regions than crops leave room
# for the other rules.
PC_REGIONS = 26
PC_BINS = 25
MAX_PER_PATIENT = 3
SIZE_QUANTILES = (0.05, 0.95)  # eligible cells, by width and by depth
MIN_DEPTH = 3  # z-slices
# Treatment groups the panel must sample
MEK_INHIBITORS = {"Binimetinib", "Mirdametinib", "Selumetinib", "Trametinib"}
CYTOTOXIC = {"Staurosporine", "Digoxin", "Trabectedin"}
MIN_PER_GROUP = 3  # at least this many crops per group
# Cherry-picking: {slot index: umap_data row index} pins a cell to a slot (slots run
# along the top row left to right, then the bottom row, then the left and right columns).
MANUAL_PICKS = {}


def _channel_paths(img_dir):
    """The four stain tiffs of a well-FOV in CHANNEL_ORDER (DNA, ER, AGP, Mito)."""
    found = {p.stem.split("_")[-1]: p for p in pathlib.Path(img_dir).glob("*.tif*")}
    missing = [ch for ch in CHANNEL_ORDER if ch not in found]
    if missing:
        raise FileNotFoundError(f"{img_dir} is missing channel(s) {missing}")
    return [found[ch] for ch in CHANNEL_ORDER]


def _mask_path(row, name="cell"):
    p = pathlib.Path(row["Metadata_raw_image_filepath"])
    return p.parent.parent / "segmentation_masks" / p.name / f"{name}_mask.tiff"


def load_cell_crop(row):
    """One cell, masked, as (channels, z, y, x): read from a cube centred on its nucleus
    that holds its whole bounding box, then trimmed to a cube around the extent of its mask
    plus CROP_PAD, so the cell fills the crop and every crop has the same shape. Only the
    cell's own voxels (its label in cell_mask.tiff) keep their signal. Background is
    subtracted, hot pixels removed, and the cube resampled to isotropic ISO_UM voxels
    (2 x 2 binning in xy, then PCHIP interpolation along z: cubic but without the
    overshoot of a cubic spline, so no bright halos or dark rings); parts of the cube outside
    the image are zero-padded so every crop stays a full cube. Also returns each
    channel's field-of-view signal range (99.95th percentile above background), which
    keeps a channel the cell lacks from being stretched into noise, and the soft cell
    mask (z, y, x) on the same grid."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter, median_filter

    cx, cy = (
        row["Metadata_Location_Nuclei_CenterX"],
        row["Metadata_Location_Nuclei_CenterY"],
    )
    cz = row["Metadata_Location_Nuclei_CenterZ"]
    # half-size (µm) reaching the farthest edge of the cell's bounding box, in any axis
    reach_um = max(
        XY_UM
        * max(
            cx - row["Metadata_Location_Cell_MinX"],
            row["Metadata_Location_Cell_MaxX"] - cx,
        ),
        XY_UM
        * max(
            cy - row["Metadata_Location_Cell_MinY"],
            row["Metadata_Location_Cell_MaxY"] - cy,
        ),
        Z_UM
        * max(
            cz - row["Metadata_Location_Cell_MinZ"],
            row["Metadata_Location_Cell_MaxZ"] - cz,
        ),
    ) * (1 + CROP_PAD)
    half, half_z = int(np.ceil(reach_um / XY_UM)), int(np.ceil(reach_um / Z_UM))
    cxi, cyi, czi = int(round(cx)), int(round(cy)), int(round(cz))
    win = (2 * half_z + 1, 2 * half + 1, 2 * half + 1)

    def read_window(path):
        """The cube window of a (z, y, x) tiff, zero-padded where it leaves the image,
        plus the full pages it was read from (for field-of-view statistics)."""
        with tifffile.TiffFile(path) as tif:
            n_z = len(tif.pages)
            z0, z1 = max(0, czi - half_z), min(n_z, czi + half_z + 1)
            pages = tif.asarray(key=range(z0, z1))
        if pages.ndim == 2:
            pages = pages[None]
        ny, nx = pages.shape[1:]
        y0, y1 = max(0, cyi - half), min(ny, cyi + half + 1)
        x0, x1 = max(0, cxi - half), min(nx, cxi + half + 1)
        out = np.zeros(win, dtype=np.float32)
        out[
            z0 - (czi - half_z) : z1 - (czi - half_z),
            y0 - (cyi - half) : y1 - (cyi - half),
            x0 - (cxi - half) : x1 - (cxi - half),
        ] = pages[:, y0:y1, x0:x1]
        return out, pages

    b = int(round(ISO_UM / XY_UM))  # xy binning factor

    def resample(a):
        nz_, ny_, nx_ = a.shape[0], a.shape[1] // b * b, a.shape[2] // b * b
        a = a[:, :ny_, :nx_].reshape(nz_, ny_ // b, b, nx_ // b, b).mean(axis=(2, 4))
        z_in = np.arange(nz_) * Z_UM
        z_out = np.arange(int(round(z_in[-1] / ISO_UM)) + 1) * ISO_UM
        return PchipInterpolator(z_in, a, axis=0)(z_out).astype(np.float32)

    mask_win, _ = read_window(_mask_path(row))
    # soft mask: fraction of each resampled voxel inside the cell, smoothed so its surface
    # is rounded rather than stepped, then sharpened back to a narrow edge
    mask = resample((mask_win == row["Metadata_Object_ObjectID"]).astype(np.float32))
    mask = gaussian_filter(mask, MASK_SMOOTH_UM / ISO_UM)
    mask = np.clip((mask - 0.3) / 0.4, 0, 1)
    chans, fov_range = [], []
    for p in _channel_paths(row["Metadata_raw_image_filepath"]):
        crop, pages = read_window(p)
        sample = pages[:, ::4, ::4].astype(np.float32)  # every 16th pixel is plenty
        bg = np.percentile(sample, 50)  # field-of-view background
        fov_range.append(np.percentile(sample, 99.95) - bg)
        crop = np.clip(median_filter(crop, size=(1, 3, 3)) - bg, 0, None)  # hot pixels
        chans.append(np.clip(resample(crop), 0, None) * mask)
    vol = np.stack(chans)
    # zoom in: trim to a cube centred on the cell's own extent (where its mask is), its
    # side the cell's longest axis plus CROP_PAD on each end, so every crop is a cube and
    # draws the same isometric box; zero-padded where the cube leaves the window
    inside = np.nonzero(mask > 0.05)
    if inside[0].size:
        lo_ = np.array([ix.min() for ix in inside])
        hi_ = np.array([ix.max() + 1 for ix in inside])
        side = int(np.ceil((hi_ - lo_).max() * (1 + 2 * CROP_PAD)))
        start = (lo_ + hi_) // 2 - side // 2
        src = tuple(
            slice(max(0, a), min(n, a + side)) for a, n in zip(start, mask.shape)
        )
        dst = tuple(slice(s_.start - a, s_.stop - a) for s_, a in zip(src, start))
        cube = np.zeros((vol.shape[0], side, side, side), dtype=np.float32)
        cube_mask = np.zeros((side, side, side), dtype=np.float32)
        cube[(slice(None), *dst)] = vol[(slice(None), *src)]
        cube_mask[dst] = mask[src]
        vol, mask = cube, cube_mask
    return vol, np.array(fov_range), mask


def tone_map(proj, fov_range, inside, gamma=SIGNAL_GAMMA):
    """Pseudocolour a (channels, y, x) projection to RGB in [0, 1]. Each channel is
    stretched over the cell's own signal (BLACK_PCT to WHITE_PCT inside `inside`, over at
    least MIN_RANGE_FRAC of the field's range); a soft shoulder above TONE_KNEE compresses
    the brightest pixels instead of clipping; channels are screen-blended in CHANNEL_RGB."""
    c, H_, W_ = proj.shape
    chans = np.zeros_like(proj, dtype=np.float32)
    for k in range(c):
        vals = proj[k][inside] if inside.any() else proj[k].ravel()
        lo_k = np.percentile(vals, BLACK_PCT)
        hi_k = max(np.percentile(vals, WHITE_PCT), lo_k + MIN_RANGE_FRAC * fov_range[k])
        x = np.clip((proj[k] - lo_k) / (hi_k - lo_k + 1e-9), 0, None) ** gamma
        x = np.where(
            x < TONE_KNEE,
            x,
            TONE_KNEE
            + (1 - TONE_KNEE) * (1 - np.exp(-(x - TONE_KNEE) / (1 - TONE_KNEE))),
        )
        chans[k] = CHANNEL_GAIN * x
    rgb = 1 - np.prod(
        1 - chans.reshape(c, -1)[:, :, None] * CHANNEL_RGB[:c, None, :], axis=0
    )
    return rgb.reshape(H_, W_, 3)


def _rotation(elev, azim):
    """Rotation for a view turned `azim` degrees about the optical (z) axis, then
    tilted `elev` degrees about the horizontal (x) axis. Acts on (x, y, z) vectors."""
    a, e = np.deg2rad(azim), np.deg2rad(elev)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return rx @ rz


def render_volume(
    vol,
    fov_range,
    mask=None,
    label=None,
    elev=VIEW_TILT,
    azim=VIEW_AZIM,
    out=RENDER_PX,
    hi_pct=99.5,
    cue_min=0.7,
    gamma=SIGNAL_GAMMA,
):
    """Maximum-intensity render of an isotropic crop, seen from an isometric corner view
    (VIEW_AZIM, VIEW_TILT): nearer voxels brighter (depth cue), the crop's bounding box as
    a wireframe (front edges only: in an isometric view the hidden ones meet them at the
    centre; drawn behind the cell), the outline of the cell `mask` (its projected
    silhouette), channels screen-blended so overlaps do not clip to white, and a strip
    underneath holding any `label` lines (centred) and a µm scale bar (right). The view
    is zoomed onto the cell's silhouette, so the cell fills a fixed `out` x `out` tile. Returns RGBA uint8."""
    from scipy.ndimage import affine_transform, binary_erosion

    c, nz, ny, nx = vol.shape
    R = _rotation(elev, azim)
    ctr = np.array([nx / 2, ny / 2, nz / 2])
    corners = (
        np.array([[x, y, z] for x in (0, nx) for y in (0, ny) for z in (0, nz)]) - ctr
    )
    qc = (R @ corners.T).T
    lo3, hi3 = qc.min(0), qc.max(0)
    lo, hi = lo3[:2], hi3[:2]
    # the rotated volume is resampled (trilinear) on a grid aligned with the view, one
    # sample per voxel, so every ray is evenly sampled: no gaps or striping at any angle.
    # Array axes are (z, y, x) and view axes (depth, screen y, screen x), hence the flips.
    flip = np.eye(3)[::-1]
    shape = tuple((np.ceil(hi3 - lo3).astype(int) + 1)[::-1])
    matrix = flip @ R.T @ flip
    offset = flip @ (R.T @ lo3 + ctr)
    depth = np.linspace(0, 1, shape[0])  # 0 = nearest
    cue = (cue_min + (1 - cue_min) * (1 - depth)).astype(np.float32)[:, None, None]
    proj = np.stack(
        [
            (
                affine_transform(vol[k], matrix, offset, output_shape=shape, order=1)
                * cue
            ).max(0)
            for k in range(c)
        ]
    )
    H_, W_ = proj.shape[1:]
    # the mask's silhouette in this view (projection grid), for contrast and outline
    sil_proj = (
        affine_transform(mask, matrix, offset, output_shape=shape, order=1).max(0)
        if mask is not None
        else proj.max(0)
    )
    inside = sil_proj > 0.5
    rgb = Image.fromarray(
        (tone_map(proj, fov_range, inside, gamma) * 255).astype(np.uint8)
    )
    # zoom: the view is framed on the cell's silhouette (plus CROP_MARGIN on each side), not
    # on the whole bounding box, so the cell fills its tile; the tile is a fixed `out` x `out`
    # square, its lower `strip` px holding the label lines and scale bar
    labels = list(label or [])
    line = int(out * 0.13)
    strip = (len(labels) + 1) * line
    view_w, view_h = out, out - strip
    ys, xs = np.nonzero(inside) if inside.any() else np.mgrid[0:H_, 0:W_].reshape(2, -1)
    span_x, span_y = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    sc_out = min(view_w / span_x, view_h / span_y) / (
        1 + 2 * CROP_MARGIN
    )  # px per voxel
    # top-left of the view, in projection-grid (voxel) units
    ox = (xs.min() + xs.max() + 1) / 2 - view_w / sc_out / 2
    oy = (ys.min() + ys.max() + 1) / 2 - view_h / sc_out / 2
    full = (int(round(W_ * sc_out)), int(round(H_ * sc_out)))
    at = (int(round(-ox * sc_out)), int(round(-oy * sc_out)))
    render = Image.new("RGB", (view_w, view_h), (0, 0, 0))
    render.paste(rgb.resize(full, Image.LANCZOS), at)
    # bounding box wireframe, behind the cell; only front edges (the farthest corner's
    # edges are hidden; depth 0 = nearest). Edges leaving the view are clipped.
    box = Image.new("RGB", (view_w, view_h), (0, 0, 0))
    draw = ImageDraw.Draw(box)
    pc = (qc[:, :2] - lo - np.array([ox, oy])) * sc_out
    far = np.argmax(qc[:, 2])
    for i in range(8):
        for j in range(i + 1, 8):
            box_edge = np.sum(np.abs(corners[i] - corners[j]) > 1e-6) == 1
            if box_edge and far not in (i, j):
                draw.line(
                    [tuple(pc[i]), tuple(pc[j])], fill=BOX_RGB, width=max(1, out // 360)
                )
    px = np.asarray(box).copy()
    rp = np.asarray(render)
    np.maximum(px, rp, out=px)
    if mask is not None:
        # the mask's silhouette in this view, on the same zoomed grid: the cell sits in
        # front of the box lines, and its outline is drawn
        sil_img = Image.new("L", (view_w, view_h), 0)
        sil_img.paste(
            Image.fromarray((sil_proj * 255).astype(np.uint8)).resize(
                full, Image.BILINEAR
            ),
            at,
        )
        sil = np.asarray(sil_img) > 127
        px[sil] = rp[sil]
        edge = sil & ~binary_erosion(sil, iterations=max(1, out // 360))
        px[edge] = (
            MASK_OUTLINE_ALPHA * np.array(MASK_OUTLINE_RGB)
            + (1 - MASK_OUTLINE_ALPHA) * px[edge]
        ).astype(np.uint8)
    # black strip underneath: label lines (centred) and scale bar (bottom line, right;
    # orthographic view, so screen-parallel lengths are true at any depth)
    tile = Image.new("RGB", (out, out), (0, 0, 0))
    tile.paste(Image.fromarray(px), (0, 0))
    font = ImageFont.truetype(
        str(
            pathlib.Path(mpl.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        ),
        int(line * 0.62),
    )
    draw = ImageDraw.Draw(tile)
    for k, text_ in enumerate(labels):
        draw.text(
            (out // 2, view_h + line * k + line // 2),
            text_,
            fill=(255, 255, 255),
            font=font,
            anchor="mm",
        )
    bar_um = SCALE_BAR_UM
    bar_px = bar_um / ISO_UM * sc_out
    x1, yb = out - int(out * 0.05), out - line // 2
    bar_h = max(2, out // 120)
    draw.rectangle([x1 - bar_px, yb - bar_h, x1, yb + bar_h], fill=(255, 255, 255))
    draw.text(
        (x1 - bar_px - out // 45, yb),
        f"{bar_um:g} µm",
        fill=(255, 255, 255),
        font=font,
        anchor="rm",
    )
    return np.asarray(tile.convert("RGBA"))


crop_signal_path = image_cache_dir / "cell_crop_signal.parquet"


def _crop_key(i, kind="slice"):
    """Cache key of the `kind` ("slice": one z-slice, "volume": 3D isometric) render of row i."""
    row = umap_data.iloc[int(i)]
    p = pathlib.Path(row["Metadata_raw_image_filepath"])
    tag = (
        f"cellslice__v{SLICE_VERSION}"
        if kind == "slice"
        else f"cellvolume__v{RENDER_VERSION}"
    )
    return f"{p.parent.parent.name}__{p.name}__obj{int(row['Metadata_Object_ObjectID'])}__{tag}"


def _read_slices(path, z0, z1):
    """z-slices z0..z1-1 of a (z, y, x) tiff (one page per slice)."""
    with tifffile.TiffFile(path) as tif:
        pages = tif.asarray(key=range(z0, z1))
    return pages.reshape(-1, *pages.shape[-2:])


def _n_slices(path):
    with tifffile.TiffFile(path) as tif:
        return len(tif.pages)


def slice_channel_paths(row):
    """The stain tiffs of the cell's well-FOV from the first of SLICE_STAGES that has all
    of them, each with as many z-slices as the cell mask, and the name of that stage."""
    raw_dir = pathlib.Path(row["Metadata_raw_image_filepath"])
    n_z = _n_slices(_mask_path(row))
    for stage in SLICE_STAGES:
        try:
            paths = _channel_paths(raw_dir.parent.parent / stage / raw_dir.name)
        except FileNotFoundError:
            continue
        if all(_n_slices(p) == n_z for p in paths):
            return paths, stage
    raise FileNotFoundError(f"No complete image stack for well-FOV {raw_dir.name}")


def crop_window(image, center_y, center_x):
    """SLICE_PX square around the centre, zero-padded where it leaves the image."""
    window = np.zeros((SLICE_PX, SLICE_PX), dtype=image.dtype)
    y0, x0 = center_y - SLICE_PX // 2, center_x - SLICE_PX // 2
    top, left = max(y0, 0), max(x0, 0)
    bottom = min(y0 + SLICE_PX, image.shape[0])
    right = min(x0 + SLICE_PX, image.shape[1])
    window[top - y0 : bottom - y0, left - x0 : right - x0] = image[
        top:bottom, left:right
    ]
    return window


def load_cell_slice(row):
    """The z-slice through the centre of the cell's nucleus (the nucleus label with the
    most voxels inside the cell), in a SLICE_PX window centred on the cell's bounding box
    in that slice. Returns the channels (channels, y, x), each channel's field-of-view
    signal range in the slice (99.95th percentile above the median), its median, and the
    cell's mask in the window; None if the cell has no nucleus in the masks."""
    z0 = max(int(row["Metadata_Location_Cell_MinZ"]), 0)
    z1 = min(
        int(np.ceil(row["Metadata_Location_Cell_MaxZ"])) + 1, _n_slices(_mask_path(row))
    )
    cell = _read_slices(_mask_path(row), z0, z1) == row["Metadata_Object_ObjectID"]
    nuclei = _read_slices(_mask_path(row, "nuclei"), z0, z1)
    ids, counts = np.unique(nuclei[cell & (nuclei != 0)], return_counts=True)
    if ids.size == 0:
        return None
    nucleus = cell & (nuclei == ids[counts.argmax()])
    z = int(round(np.nonzero(nucleus)[0].mean()))
    if not cell[z].any():
        return None
    ys, xs = np.nonzero(cell[z])
    center = (ys.min() + ys.max() + 1) // 2, (xs.min() + xs.max() + 1) // 2
    paths, _ = slice_channel_paths(row)
    planes = [_read_slices(p, z0 + z, z0 + z + 1)[0].astype(np.float32) for p in paths]
    background = np.array([np.median(plane) for plane in planes])
    fov_range = np.array([np.percentile(plane, 99.95) for plane in planes]) - background
    channels = np.stack([crop_window(plane, *center) for plane in planes])
    return channels, fov_range, background, crop_window(cell[z], *center)


def render_slice(channels, cell_mask):
    """Composite of a slice crop: stretch each channel for this crop, blend the stain
    colours additively, dim the pixels outside the cell, then draw the cell's outline.
    Returns RGB uint8, one output pixel per image pixel."""
    from skimage.segmentation import find_boundaries

    rgb = np.zeros((*cell_mask.shape, 3))
    for channel, colour in zip(channels, SLICE_RGB):
        nonzero = channel[channel != 0]
        low = np.percentile(nonzero, BLACK_PCT) if nonzero.size else 0.0
        high = max(np.percentile(channel[cell_mask], WHITE_PCT), low + 1e-6)
        rgb += np.clip((channel - low) / (high - low), 0, 1)[..., None] * colour
    rgb = np.clip(rgb, 0, 1)
    rgb[~cell_mask] *= OUTSIDE_DIM
    rgb[find_boundaries(cell_mask, mode="inner")] = 1.0
    return (rgb * 255).round().astype(np.uint8)


def _crop_signals():
    if crop_signal_path.exists():
        df = pd.read_parquet(crop_signal_path)
        return dict(zip(df["key"], df["signal"]))
    return {}


def render_cell(i, kind="slice"):
    """Render (and cache) the cell in umap_data row i, as one z-slice ("slice") or a 3D
    isometric volume ("volume"); returns its signal: the largest, over channels, of the
    crop's 99.9th percentile as a fraction of that channel's field-of-view signal range.
    A cell without a nucleus in the masks has no slice crop and signal 0. Signals are kept
    in cell_crop_signal.parquet."""
    key = _crop_key(i, kind)
    signals = _crop_signals()
    cache_fp = image_cache_dir / f"{key}.png"
    if key in signals and cache_fp.exists():
        return signals[key]
    row = umap_data.iloc[int(i)]
    if kind == "slice":
        loaded = load_cell_slice(row)
        if loaded is None:
            return 0.0
        img, fov_range, background, cell_mask = loaded
        vals = [channel[cell_mask] - bg for channel, bg in zip(img, background)]
        Image.fromarray(render_slice(img, cell_mask)).save(cache_fp)
    else:
        img, fov_range, mask = load_cell_crop(row)
        vals = list(img)
        Image.fromarray(render_volume(img, fov_range, mask=mask)).save(cache_fp)
    signal = float(
        max(np.percentile(v, 99.9) / (fov_range[k] + 1e-9) for k, v in enumerate(vals))
    )
    signals[key] = signal
    pd.DataFrame({"key": list(signals), "signal": list(signals.values())}).to_parquet(
        crop_signal_path
    )
    return signal


def cell_slice_loader(i):
    """Image loader for umap_with_image_frame (images = row indices): the cached
    slice crop of the cell in umap_data row i."""
    render_cell(i, "slice")
    return np.asarray(
        Image.open(image_cache_dir / f"{_crop_key(i, 'slice')}.png").convert("RGBA")
    )


def cell_volume_loader(i):
    """Image loader for umap_with_image_frame (images = row indices): the cached 3D
    isometric volume render of the cell in umap_data row i (comparison figure only)."""
    render_cell(i, "volume")
    return np.asarray(
        Image.open(image_cache_dir / f"{_crop_key(i, 'volume')}.png").convert("RGBA")
    )


def crop_areas(embedding, isolated):
    """Region of the plane of every cell (see PC_REGIONS), -1 for isolated cells."""
    bins = [
        np.digitize(x, np.linspace(x.min(), x.max(), PC_BINS + 1)[1:-1])
        for x in embedding.T
    ]
    in_bin = pd.Series(1, index=range(len(embedding))).groupby(bins).transform("sum")
    area = np.full(len(embedding), -1)
    area[~isolated] = KMeans(
        n_clusters=PC_REGIONS, n_init=10, random_state=RNG_SEED
    ).fit_predict(embedding[~isolated], sample_weight=1 / in_bin[~isolated])
    return area


def select_constrained(embedding, per_side, k=20, density_quantile=0.98, per_area=60):
    """One cell per frame slot, chosen jointly (integer program): each pick is close to the
    centre of its region of the plane, subject to: at most one per region; every patient
    at least once and at most MAX_PER_PATIENT times; at least MIN_PER_GROUP MEK-inhibitor
    and cytotoxic picks; one cell per well-FOV; MANUAL_PICKS included. All cells passed QC.
    Eligible cells are not isolated in the plane, are within SIZE_QUANTILES, touch at most
    MAX_TOUCHING_NEIGHBORS other cells, and have an image directory and cell mask. Slots
    are assigned afterwards by umap_with_image_frame (shortest, non-crossing lines)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    n = _n_corner_slots(per_side)
    df = umap_data
    patient = df["Metadata_Biology_PatientTumor"].to_numpy()
    treatment = df["Metadata_Experiment_Treatment"].to_numpy()
    kth = (
        NearestNeighbors(n_neighbors=k + 1)
        .fit(embedding)
        .kneighbors(embedding)[0][:, -1]
    )
    isolated = kth > np.quantile(kth, density_quantile)
    area = crop_areas(embedding, isolated)
    size = df["Metadata_Location_Cell_MaxX"] - df["Metadata_Location_Cell_MinX"]
    depth = df["Metadata_Location_Cell_MaxZ"] - df["Metadata_Location_Cell_MinZ"]
    touching = df[
        "Metadata_Neighbors_CellNoChannelNeighborsNeighborsCountAdjacent"
    ].to_numpy(float)
    eligible = (
        (area >= 0)
        & size.between(*size.quantile(SIZE_QUANTILES)).to_numpy()
        & depth.between(*depth.quantile(SIZE_QUANTILES)).to_numpy()
        & (depth >= MIN_DEPTH).to_numpy()
        & (touching <= MAX_TOUCHING_NEIGHBORS)
        & np.array([HAS_FILES[p] for p in images])
    )
    eligible[list(EXCLUDE)] = False
    groups = [
        np.isin(treatment, list(MEK_INHIBITORS)),
        np.isin(treatment, list(CYTOTOXIC)),
    ]
    # cost: distance to the region's centre, relative to the region's spread; candidates:
    # the cells nearest to each centre, overall, per patient and per treatment group
    cost = np.full(len(df), np.inf)
    cand = set(MANUAL_PICKS.values())
    for a in np.unique(area[area >= 0]):
        m = area == a
        d = np.linalg.norm(embedding - embedding[m].mean(0), axis=1)
        d /= np.median(d[m]) + 1e-9
        cost[m] = d[m]
        for subset in [
            m,
            *(m & g for g in groups),
            *(m & (patient == p) for p in np.unique(patient)),
        ]:
            idx = np.flatnonzero(subset & eligible)
            cand.update(idx[np.argsort(cost[idx])][: per_area if subset is m else 5])
    cand = np.array(sorted(cand))
    cost[list(MANUAL_PICKS.values())] = 0.0

    rows, lb, ub = [], [], []

    def add(members, low, high):
        rows.append(np.asarray(members, dtype=float))
        lb.append(low)
        ub.append(high)

    add(np.ones(len(cand)), n, n)  # n picks in all
    add(np.isin(cand, list(MANUAL_PICKS.values())), len(MANUAL_PICKS), np.inf)
    for fov in np.unique(images[cand]):
        add(images[cand] == fov, 0, 1)
    for p in np.unique(patient):
        add(patient[cand] == p, 1, MAX_PER_PATIENT)
    for a in np.unique(area[cand]):
        add(area[cand] == a, 0, 1)
    for g in groups:
        add(g[cand], MIN_PER_GROUP, np.inf)
    res = milp(
        cost[cand],
        constraints=LinearConstraint(lil_matrix(np.array(rows)).tocsr(), lb, ub),
        integrality=np.ones(len(cand)),
        bounds=Bounds(0, 1),
    )
    if not res.success:
        raise RuntimeError(f"crop selection failed: {res.message}")
    return cand[res.x > 0.5]


# Patients named with their tumour type, e.g. "SARCO219_T2 (MPNST)", in the panel's
# legend and crop labels
_tumor_type = dict(
    zip(
        umap_data["Metadata_Biology_PatientTumor"],
        umap_data["Metadata_Biology_TumorType"],
    )
)


def patient_with_tumor(patient, sep=" "):
    """`patient` followed by its tumour type in brackets, e.g. "SARCO219_T2 (MPNST)";
    `sep` goes between the two (a newline stacks them, for narrow crop labels)."""
    tumor = _tumor_type.get(patient)
    return patient if tumor is None or pd.isna(tumor) else f"{patient}{sep}({tumor})"


labels_patient_tumor = np.array([patient_with_tumor(p) for p in labels_patient])
patient_tumor_palette = {patient_with_tumor(p): c for p, c in patient_palette.items()}


def crop_label(i):
    """Patient, its tumour type and treatment (with dose) of the cell in umap_data row i,
    one per line, e.g. "NF0014_T1\n(pNF)\nTrametinib 10 µM"; written beside its crop.
    Three short lines, so neighbouring labels along the top and bottom rows never meet."""
    row = umap_data.iloc[int(i)]
    dose, unit = row["Metadata_Experiment_Dose"], row["Metadata_Experiment_Unit"]
    treatment = row["Metadata_Experiment_Treatment"]
    if not (pd.isna(dose) or pd.isna(unit)):
        treatment = f"{treatment} {dose:g} {str(unit).replace('uM', 'µM')}"
    patient = patient_with_tumor(row["Metadata_Biology_PatientTumor"], sep="\n")
    return f"{patient}\n{treatment}"


def inset_label(i):
    """Treatment with dose, then patient, e.g. "Trametinib 10 µM\nNF0014_T1"; written
    inside the slice crop of the cell in umap_data row i."""
    row = umap_data.iloc[int(i)]
    dose, unit = row["Metadata_Experiment_Dose"], row["Metadata_Experiment_Unit"]
    treatment = row["Metadata_Experiment_Treatment"]
    if not (pd.isna(dose) or pd.isna(unit)):
        treatment += f" {dose:g}" + {"uM": " µM", "%": "%"}.get(unit, f" {unit}")
    return f"{treatment}\n{row['Metadata_Biology_PatientTumor']}"


def add_stain_legend(fig, ax, fontsize):
    """One row naming the stain colours of the slice crops, under the patient legend."""
    patients = ax.get_legend()
    fig.canvas.draw()
    box = patients.get_window_extent().transformed(ax.transAxes.inverted())
    ax.add_artist(patients)
    patients.set_clip_on(False)  # else the saved page is cropped to the axes
    ax.legend(
        handles=[
            Rectangle((0, 0), 1, 1, fc=colour, ec="none", label=stain)
            for stain, colour in zip(STAINS, SLICE_RGB)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, box.y0 - 0.01),
        frameon=False,
        title="Stain",
        fontsize=fontsize,
        title_fontsize=fontsize + 2,
        ncol=len(STAINS),
        borderaxespad=0.0,
    )


# crops packed nearly edge to edge (min_spacing) and as large as that allows
FRAME_3D = dict(
    per_side=PER_SIDE, frame_aspect=1.0, max_img_size=0.8, gap=0.0, min_spacing=1.02
)
# The single-cell PCA, in the row order of umap_data
cell_keys = [
    "Metadata_Biology_PatientTumor",
    "Metadata_Experiment_WellFOV",
    "Metadata_Object_ObjectID",
]
sc_pca = umap_data[cell_keys].merge(
    pd.read_parquet(sc_pca_scores_path),
    on=cell_keys,
    how="left",
    validate="one_to_one",
)
if sc_pca["PC1"].isna().any():
    raise ValueError(
        f"{sc_pca_scores_path.name} and {umap_data_file_path.name} hold different cells. "
        "Run calculate_pca_and_baseline and 0.generate_umap on the same data."
    )
pc_plane = sc_pca[["PC1", "PC2"]].to_numpy()
explained = (
    pd.read_parquet(pca_drivers_path)
    .query("profile == 'single_cells'")
    .set_index("component")["explained_variance_ratio"]
)
axis_titles = [f"{pc} ({explained[pc]:.1%})" for pc in ["PC1", "PC2"]]

HAS_FILES = {
    p: os.path.isdir(p) and _mask_path({"Metadata_raw_image_filepath": p}).exists()
    for p in pd.unique(images)
}
# The orientation of a UMAP is arbitrary. One that is taller than wide is turned by 90
# degrees, because a narrow frame makes the labels along the top and bottom rows overlap.
width, height = np.ptp(embedding, axis=0)
umap_plane = embedding @ np.array([[0, -1], [1, 0]]) if height > width else embedding

EXCLUDE = set()  # cells too dim to show, never picked again


def select_shown(plane):
    """Crops spread over `plane` (select_constrained): render each pick, drop picks too
    dim to show (MIN_CROP_SIGNAL) and select again, until every crop shows its cell."""
    while True:
        idx = select_constrained(plane, per_side=PER_SIDE)
        dim = {
            int(i)
            for i in idx
            if i not in MANUAL_PICKS.values()
            and render_cell(i, "slice") < MIN_CROP_SIGNAL
        }
        if not dim:
            return idx
        EXCLUDE.update(dim)


# The crops of the PCA are spread over the PC1 / PC2 plane, those of the UMAP over the UMAP
idx_panel = select_shown(pc_plane)
idx_umap = select_shown(umap_plane)

print(
    umap_data.iloc[idx_panel][
        [
            "Metadata_Biology_PatientTumor",
            "Metadata_Experiment_Treatment",
            "Metadata_Experiment_Dose",
        ]
    ]
    .assign(row=idx_panel)
    .to_string()
)


def slice_text(idx):
    """Labels and scale bar drawn inside the slice crops of the cells `idx`."""
    return dict(
        inset_labels={int(i): inset_label(i) for i in idx},
        inset_scale_bar=(f"{SLICE_BAR_UM} µm", SLICE_BAR_UM / XY_UM / SLICE_PX),
        inset_fontsize=12,
    )


# The slice crops around the PCA and around the UMAP (the figure panel), then the PCA's
# cells as 3D isometric renders around the UMAP and around the PCA, as two pages of one PDF
volume_text = dict(
    crop_labels={int(i): crop_label(i) for i in idx_panel}, crop_label_fontsize=12
)
pca_view = dict(embedding=pc_plane, axis_titles=axis_titles, idx=idx_panel)
umap_view = dict(embedding=umap_plane, title="UMAP", idx=idx_panel)


def save_frame_pages(pdf_path, loader, views):
    """One page per view (scatter framed by the crops of `loader`) in one PDF."""
    with PdfPages(pdf_path) as pdf:
        for view in views:
            fig, ax = umap_with_image_frame(
                images=np.arange(
                    len(umap_data)
                ),  # row indices; the loader crops each cell
                labels=labels_patient_tumor,
                palette=patient_tumor_palette,
                legend_title="Patient",
                loader=loader,
                figsize=(26, 19),
                point_size=8,
                legend_fontsize=20,
                label_bar_loc=None,
                legend_loc="bottom",
                legend_ncol=4,
                **view,
                **FRAME_3D,
            )
            if loader is cell_slice_loader:
                add_stain_legend(fig, ax, fontsize=20)
            pdf.savefig(fig, dpi=SAVE_DPI, bbox_inches="tight")
            plt.show()


# The figure panels: a missing image stops the run
save_frame_pages(
    sc_pca_image_frame_pdf_path,
    cell_slice_loader,
    [{**pca_view, **slice_text(idx_panel)}],
)
save_frame_pages(
    sc_umap_image_frame_pdf_path,
    cell_slice_loader,
    [{**umap_view, "idx": idx_umap, **slice_text(idx_umap)}],
)
# The 3D comparison reads the raw z-stacks only (no fallback to another stage, unlike the
# slice crops). It is not in the figure, so without them it is skipped with a warning, and
# assembled_figure_3 leaves its pages out.
try:
    save_frame_pages(
        umap_image_frame_3d_pdf_path,
        cell_volume_loader,
        [
            {**umap_view, **volume_text},
            {**pca_view, "title": "PCA", **volume_text},
        ],
    )
except FileNotFoundError as error:
    umap_image_frame_3d_pdf_path.unlink(missing_ok=True)  # no partial or stale pages
    print(f"Skipped the 3D comparison ({umap_image_frame_3d_pdf_path.name}): {error}")
