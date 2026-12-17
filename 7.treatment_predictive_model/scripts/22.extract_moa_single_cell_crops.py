#!/usr/bin/env python
# coding: utf-8

# This notebook extracts single-cell image crops of correct and incorrect predictions of the target vs. DMSO models, for a subset of the targets in Figure 5. The crops are plotted in `23.assembled_figure.ipynb` (R). It reads the predictions from `10.evaluate_one_vs_dmso_models.ipynb`, and it needs the image data mount.
#
# All cells are held-out **test** cells without a QC flag, pooled over patients, and treated with a drug of the shown target. Each is scored by that target's all-patient model:
# - **correct** examples are called treated (probability of at least 0.5);
# - **incorrect** examples are called DMSO.
#
# Within each group, cells are tried in order of distance to the group's mean feature profile, and the first ones that pass the image quality checks (below) are kept. The crops illustrate the predictions; they do not measure how often a model is correct. The percentage above each column is the share of the target's test cells that **its own model** calls treated. That is not the diagonal of the confusion matrix in panel C of Figure 5: there every target model scores the cell and the most probable one calls it, so a cell counted here can be called another target there. It also does not count DMSO cells that are wrongly called treated.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
import tifffile
import tomli
from notebook_init_utils import bandicoot_check, init_notebook
from skimage.measure import label, regionprops
from skimage.segmentation import find_boundaries
from treatment_model_utils import ALL_PATIENTS, load_profiles, profile_set_paths

root_dir, in_notebook = init_notebook()


# In[ ]:


# crops need the cell coordinates and masks of the ZEDProfiler single cells
PROFILE_SET = "zedprofiler_sc_3D"

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET)
split_idx_file_path = paths["split_idx"].resolve(strict=True)
predictions_path = (paths["model_results"] / "one_vs_dmso_predictions.parquet").resolve(
    strict=True
)
crops_path = paths["model_results"] / "one_vs_dmso_target_crops.parquet"
channel_mapping_path = (
    pathlib.Path(root_dir) / "config" / "channel_mapping.toml"
).resolve(strict=True)
image_data_dir = (
    bandicoot_check(
        pathlib.Path("~/mnt/bandicoot/NF1_organoid_data").expanduser(),
        pathlib.Path(root_dir),
    )
    / "data"
)


# In[ ]:


# targets to show (one model each)
MOA_CLASSES = [
    "MEK1/2 inhibitor",
    "Apoptosis induction",
    "Na+/K+ pump inhibitor",
    "HDAC inhibitor",
    "BRD4 inhibitor",
    "DNA binding",
    "HSP90 inhibitor",
    "PI3K and HDAC inhibitor",
]
N_EXAMPLES = 2  # correct and incorrect examples per target
CONTROL_LABEL = "DMSO"
# display colour (RGB, 0-1) of each stain in the composite
CHANNEL_COLOURS = {
    "DNA": (0.0, 0.65, 0.84),
    "ER": (0.0, 0.65, 0.32),
    "AGP": (0.8, 0.0, 0.8),
    "Mito": (0.84, 0.1, 0.11),
}
CROP_SIZE = 320  # pixels, the same for every crop so that all share one scale
# image quality checks, applied to the displayed z slice
MIN_CELL_EXTENT = 100  # pixels, longest side of the cell bounding box
MIN_MAIN_PIECE = 0.97  # fraction of the cell mask in its largest piece
MIN_SOLIDITY = 0.8  # cell area / convex hull area
MIN_NUCLEUS_FRACTION = 0.15  # fraction of the cell mask covered by a nucleus
MIN_CONTRAST = 3.0  # median DNA intensity in the nucleus / around the cells
# per-channel display range of each crop: percentile of the whole crop for the
# black point, percentile of the scored cell for the white point
BLACK_PERCENTILE = 25
WHITE_PERCENTILE = 99.5
OUTSIDE_BRIGHTNESS = 0.4  # dim everything outside the scored cell


# ## Find the candidate cells
# Unlike the other steps, this one has no cache: reading the images is the most expensive work in the module, but the crops are the only output and they are picked from the predictions by a fixed rule, so a rerun rewrites the same file. `run_training_locally.sh` runs it for the Figure 5 set and the MLPs alone.

# In[ ]:


df = load_profiles(pathlib.Path(root_dir), PROFILE_SET)
feature_cols = [col for col in df.columns if not col.startswith("Metadata_")]
test_idx = pd.read_parquet(split_idx_file_path)["test_idx"].dropna().astype(int)
test_df = df.iloc[test_idx.tolist()].reset_index(drop=True)
predictions_df = pd.read_parquet(predictions_path)
predictions_df = predictions_df[
    (predictions_df["Metadata_task"] == "target")
    & (predictions_df["Metadata_model_scope"] == ALL_PATIENTS)
    & (predictions_df["Metadata_model"] == predictions_df["Metadata_Experiment_Target"])
]
# each treated test cell's probability from its own target's model; test_idx
# holds the same profile-file positions as cell_idx
probability = predictions_df.set_index("cell_idx")["probability"].reindex(test_idx)
probability = probability.reset_index(drop=True)
target = test_df["Metadata_Experiment_Target"]
if probability[target.isin(MOA_CLASSES)].isna().any():
    raise ValueError("Some test cells of the shown targets have no prediction")
predicted = target.where(probability >= 0.5, CONTROL_LABEL)

# shown above each column: the share each target's own model calls treated, with no other model
# competing for the cell (unlike the ensemble calls of step 10)
class_called_treated = predicted.eq(target).groupby(target).mean()

qc_cols = [col for col in test_df.columns if col.startswith("Metadata_cqc_")]
extent = np.maximum(
    test_df["Metadata_Location_Cell_MaxX"] - test_df["Metadata_Location_Cell_MinX"],
    test_df["Metadata_Location_Cell_MaxY"] - test_df["Metadata_Location_Cell_MinY"],
)
usable = ~test_df[qc_cols].eq(True).any(axis=1) & extent.between(
    MIN_CELL_EXTENT, CROP_SIZE
)


# ## Crop and check images\nEach crop is the z slice through the centre of the nucleus, centred on the cell that the classifier scored.

# In[ ]:


with channel_mapping_path.open("rb") as handle:
    channel_mapping = tomli.load(handle)["channel_mapping"]


def crop_square(image: np.ndarray, center_y: int, center_x: int) -> np.ndarray:
    """Crop a CROP_SIZE window, zero-padded where it leaves the image."""
    padded = np.pad(image, CROP_SIZE)
    top = center_y - CROP_SIZE // 2 + CROP_SIZE
    left = center_x - CROP_SIZE // 2 + CROP_SIZE
    return padded[top : top + CROP_SIZE, left : left + CROP_SIZE]


def load_crop(cell: pd.Series) -> dict | None:
    """The cell's mask and channel crops, or None if it fails a quality check."""
    # the same identifier as Metadata_Experiment_WellFOV, in the layout the
    # image and mask directories are named with
    image_set = f"{cell['Metadata_Experiment_Well']}-{cell['Metadata_Imaging_FieldID']}"
    patient_dir = image_data_dir / cell["Metadata_Biology_PatientTumor"]
    mask_dir = patient_dir / "segmentation_masks" / image_set
    image_dir = patient_dir / "zstack_images" / image_set
    if not (mask_dir / "cell_mask.tiff").exists():
        return None
    z_slice = round(cell["Metadata_Location_Nuclei_CenterZ"])
    center_y, center_x = (
        int(
            (
                cell[f"Metadata_Location_Cell_Min{axis}"]
                + cell[f"Metadata_Location_Cell_Max{axis}"]
            )
            // 2
        )
        for axis in ("Y", "X")
    )

    def read_slice(path: pathlib.Path) -> np.ndarray:
        # one TIFF page per z slice: read only that page, not the whole stack
        return crop_square(tifffile.imread(path, key=z_slice), center_y, center_x)

    cell_labels = read_slice(mask_dir / "cell_mask.tiff")
    mask = cell_labels == cell["Metadata_Object_ObjectID"]
    if not mask.any():
        return None
    main_piece = max(regionprops(label(mask)), key=lambda region: region.area)
    if main_piece.area / mask.sum() < MIN_MAIN_PIECE:
        return None
    if main_piece.solidity < MIN_SOLIDITY:
        return None
    nucleus = mask & (read_slice(mask_dir / "nuclei_mask.tiff") > 0)
    if nucleus.sum() / mask.sum() < MIN_NUCLEUS_FRACTION:
        return None
    channels = {}
    channels["DNA"] = read_slice(
        image_dir / f"{image_set}_{channel_mapping['DNA']}.tif"
    )
    # hazy, out-of-focus fields have a bright surround relative to the nucleus;
    # zeros are padding from outside the field of view, not real background
    surround = channels["DNA"][(cell_labels == 0) & (channels["DNA"] > 0)]
    if surround.size and np.median(channels["DNA"][nucleus]) < MIN_CONTRAST * max(
        np.median(surround), 1
    ):
        return None
    for channel in CHANNEL_COLOURS:
        if channel not in channels:
            channels[channel] = read_slice(
                image_dir / f"{image_set}_{channel_mapping[channel]}.tif"
            )
    return {"mask": mask, "channels": channels}


def pick_examples(group: pd.DataFrame, n_examples: int, used_images: set) -> list:
    """Up to n_examples passing cells, closest to the group mean first.

    No two examples come from the same image (well and field): the caller
    shares ``used_images`` between the correct and incorrect cells of every
    class, so the rule holds across classes too.
    """
    if group.empty:
        return []
    features = group[feature_cols].to_numpy(dtype=float)
    if np.isnan(features).any():
        raise ValueError("Features with missing values: the split should drop them")
    distance = ((features - features.mean(axis=0)) ** 2).sum(axis=1)
    picked = []
    for position in np.argsort(distance, kind="stable"):
        cell = group.iloc[position]
        image = (
            cell["Metadata_Biology_PatientTumor"],
            cell["Metadata_Experiment_WellFOV"],
        )
        if image in used_images:
            continue
        crop = load_crop(cell)
        if crop is None:
            continue
        used_images.add(image)
        picked.append((cell, crop))
        if len(picked) == n_examples:
            break
    return picked


# In[ ]:


examples = []
for moa in MOA_CLASSES:
    is_class = test_df["Metadata_Experiment_Target"] == moa
    used_images = set()

    correct = pick_examples(
        test_df[usable & is_class & (predicted == moa)], N_EXAMPLES, used_images
    )
    incorrect = pick_examples(
        test_df[usable & is_class & (predicted == CONTROL_LABEL)],
        N_EXAMPLES,
        used_images,
    )

    for outcome, picked in [("correct", correct), ("incorrect", incorrect)]:
        if len(picked) < N_EXAMPLES:
            print(f"{moa}: only {len(picked)} {outcome} example(s) passed the checks")
        for number, (cell, crop) in enumerate(picked, start=1):
            examples.append(
                {
                    "outcome": outcome,
                    "number": number,
                    "predicted": predicted[cell.name],
                    "cell": cell,
                    **crop,
                }
            )
pd.DataFrame(
    [
        {
            "true": example["cell"]["Metadata_Experiment_Target"],
            "predicted": example["predicted"],
            "patient": example["cell"]["Metadata_Biology_PatientTumor"],
            "treatment": example["cell"]["Metadata_Experiment_Treatment"],
        }
        for example in examples
    ]
)


# ## Build the composites and save them\nContrast is set per crop and per channel, so brightness cannot be compared between crops. Pixels outside the scored cell are dimmed.

# In[ ]:


pixel_y, pixel_x = np.indices((CROP_SIZE, CROP_SIZE))
crop_tables = []
for example in examples:
    cell, mask = example["cell"], example["mask"]
    composite = np.zeros((CROP_SIZE, CROP_SIZE, 3))
    for channel, colour in CHANNEL_COLOURS.items():
        image = example["channels"][channel]
        # zeros are padding outside the field of view - leave them out
        black = np.percentile(image[image > 0], BLACK_PERCENTILE)
        white = np.percentile(image[mask], WHITE_PERCENTILE)
        scaled = np.clip((image - black) / max(white - black, 1), 0, 1)
        composite += scaled[..., None] * np.array(colour)
    composite = np.clip(composite, 0, 1)
    composite[~mask] *= OUTSIDE_BRIGHTNESS
    rgb = (composite * 255).round().astype(np.uint8)
    rgb[find_boundaries(mask, mode="inner")] = 255
    crop_tables.append(
        pd.DataFrame(
            {
                "Metadata_true_label": cell["Metadata_Experiment_Target"],
                "Metadata_predicted_label": example["predicted"],
                "Metadata_outcome": example["outcome"],
                "Metadata_example_number": example["number"],
                "Metadata_class_called_treated": class_called_treated[
                    cell["Metadata_Experiment_Target"]
                ],
                "Metadata_Experiment_Treatment": cell["Metadata_Experiment_Treatment"],
                "Metadata_Experiment_Dose": cell["Metadata_Experiment_Dose"],
                "Metadata_Biology_PatientTumor": cell["Metadata_Biology_PatientTumor"],
                "Metadata_Experiment_WellFOV": cell["Metadata_Experiment_WellFOV"],
                "Metadata_Object_ObjectID": cell["Metadata_Object_ObjectID"],
                "Metadata_Microscopy_XResolutionUm": cell[
                    "Metadata_Microscopy_XResolutionUm"
                ],
                "x": pixel_x.ravel(),
                "y": pixel_y.ravel(),
                "colour": [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in rgb.reshape(-1, 3)],
            }
        )
    )

crops_df = pd.concat(crop_tables, ignore_index=True)
# every crop is CROP_SIZE pixels, so one scale bar fits all of them only while
# the pixel size is the same in every image
resolutions = crops_df["Metadata_Microscopy_XResolutionUm"].unique()
if len(resolutions) > 1:
    raise ValueError(
        f"Crops of {len(resolutions)} pixel sizes: {resolutions}; size the crop "
        "in microns instead of pixels"
    )
crops_df.to_parquet(crops_path, index=False)
print(
    f"Saved {len(examples)} crops of {CROP_SIZE} x {CROP_SIZE} pixels "
    f"({CROP_SIZE * resolutions[0]:.0f} um)"
)
