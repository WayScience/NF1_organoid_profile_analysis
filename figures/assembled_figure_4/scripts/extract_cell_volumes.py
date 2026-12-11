#!/usr/bin/env python
# coding: utf-8

# # Reference cell volumes of human cell types (PBMCs to Schwann cells)
#
# Extract literature cell sizes for the cell-volume reference figure
# (`plot_cell_volumes.r`).
#
# **Source.** Dataset S1 ("Master_Cell_Data" sheet) of
# Hatton IA, Galbraith ED, Merleau NSC, Miettinen TP, Smith BM, Shander JA (2023).
# The human cell count and size distribution. *PNAS* 120(39):e2303077120.
# https://doi.org/10.1073/pnas.2303077120
# The dataset compiles cell sizes for ~400 cell types (1,264 cell groups, i.e. cell
# types per tissue) from more than 1,500 published sources. Each cell group has a
# typical cell mass and a low-high range. The mass of the reference male is used;
# cell groups only in female tissues (breast, uterus, ovaries, fallopian tubes) have
# none, so the mass of the reference female is used there.
#
# **Mass to volume.** The dataset gives cell mass (g). Most masses were derived from
# measured dimensions with a cell density of about 1.06 g/mL (Hatton et al., Methods),
# so the same density converts them back to volume:
# volume (µm³) = mass (g) / 1.06 (g/mL) × 1e12 (µm³/mL).
#
# **Outputs** (in `results/`):
# - `cell_volumes_hatton_2023.parquet`: every cell group of Dataset S1, with its volume
#   and range in µm³ and the figure cell type it is assigned to (null if not shown).
# - `cell_volume_reference.parquet`: one row per figure cell type: median volume over
#   its cell groups, and the lowest and highest bound of their ranges.
#
# Reading the xlsx needs `openpyxl`, which is not a project dependency. Run with
# `uv run --with openpyxl python scripts/extract_cell_volumes.py`.

# In[ ]:


import pandas as pd
from notebook_init_utils.notebook_init_utils import init_notebook

root_dir, in_notebook = init_notebook()

# In[ ]:


# --- paths (all relative to the git root) --------------------------------
figure_dir = root_dir / "figures" / "assembled_figure_4"
dataset_s1_path = figure_dir / "data" / "cell_size_data" / "pnas.2303077120.sd01.xlsx"
results_dir = figure_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)
all_groups_path = results_dir / "cell_volumes_hatton_2023.parquet"
reference_path = results_dir / "cell_volume_reference.parquet"

# cell density used by Hatton et al. to convert dimensions to mass
CELL_DENSITY_G_PER_ML = 1.06
UM3_PER_ML = 1e12
SOURCE = "Hatton et al. 2023, PNAS 120(39):e2303077120, Dataset S1"

# Figure cell types: the Dataset S1 "Cell_type" values pooled into each, and the
# class used for colour. PBMCs are the lymphocytes and monocytes.
FIGURE_CELL_TYPES = {
    "Platelets": ("Blood, other", ["Platelets"]),
    "Red blood cells": ("Blood, other", ["Red Blood Cells (RBCs)"]),
    "T cells": (
        "PBMC",
        [
            "Lymphocyte T-Cells; Helper (CD4)",
            "Lymphocyte T-Cells; Cytotoxic (CD8)",
            "Lymphocyte T-Cells; (mixed)",
        ],
    ),
    "B cells": ("PBMC", ["Lymphocyte B-Cells"]),
    "NK cells": ("PBMC", ["NK Lymphocytes; Natural Killer Cells"]),
    "Monocytes": ("PBMC", ["Monocytes", "Monocytes; marginating pool"]),
    "Neutrophils": ("Blood, other", ["Neutrophils; circulating"]),
    "Mast cells": ("Tissue immune", ["Mast Cells"]),
    "Macrophages": ("Tissue immune", ["Macrophages"]),
    "Fibroblasts": ("Stromal", ["Fibroblasts"]),
    "Non-myelinating (Remak)\nSchwann cells": (
        "Schwann cell",
        ["Remak Schwann Cells"],
    ),
    "Myelinating Schwann cells\n(incl. myelin)": ("Schwann cell", ["Schwann Cells"]),
}


# In[ ]:


raw_df = pd.read_excel(dataset_s1_path, sheet_name="Master_Cell_Data")
raw_df = raw_df.dropna(subset=["UniqueID"])
print(f"Dataset S1: {len(raw_df)} cell groups")


def mass_to_volume(mass_g: pd.Series) -> pd.Series:
    """Convert cell mass (g) to cell volume (µm³) at CELL_DENSITY_G_PER_ML."""
    return mass_g / CELL_DENSITY_G_PER_ML * UM3_PER_ML


source_to_figure = {
    source_type: figure_type
    for figure_type, (_, source_types) in FIGURE_CELL_TYPES.items()
    for source_type in source_types
}
figure_to_class = {
    figure_type: cell_class
    for figure_type, (cell_class, _) in FIGURE_CELL_TYPES.items()
}

missing = set(source_to_figure) - set(raw_df["Cell_type"])
assert not missing, f"cell types not in Dataset S1: {missing}"

# reference male, or reference female for cell groups only in female tissues
cell_mass_g = raw_df["Male_cell_mass_g"].fillna(raw_df["Female_cell_mass_g"])
cell_mass_model = (
    raw_df["Male_cell_mass_g"].notna().map({True: "male", False: "female"})
)

all_groups_df = pd.DataFrame(
    {
        "unique_id": raw_df["UniqueID"].astype(int),
        "cell_name": raw_df["Unique_cell_name"],
        "cell_type": raw_df["Cell_type"],
        "cell_group": raw_df["Cell_group"],
        "cell_sub_group": raw_df["Cell_sub_group"],
        "organ_tissue": raw_df["Organ_tissue"],
        "cell_mass_g": cell_mass_g,
        "cell_mass_model": cell_mass_model,
        "volume_um3": mass_to_volume(cell_mass_g),
        "volume_low_um3": mass_to_volume(raw_df["Lo_cell_mass_g"]),
        "volume_high_um3": mass_to_volume(raw_df["Hi_cell_mass_g"]),
        "size_references": raw_df["Refs_cell_mass_shape"],
        "figure_cell_type": raw_df["Cell_type"].map(source_to_figure),
    }
)
all_groups_df["figure_cell_class"] = all_groups_df["figure_cell_type"].map(
    figure_to_class
)
all_groups_df["density_g_per_ml"] = CELL_DENSITY_G_PER_ML
all_groups_df["source"] = SOURCE
all_groups_df.to_parquet(all_groups_path, index=False)


# In[ ]:


shown_df = all_groups_df.dropna(subset=["figure_cell_type"])
assert shown_df["volume_um3"].notna().all(), "figure cell groups without a mass"
reference_df = (
    shown_df.groupby(["figure_cell_type", "figure_cell_class"], as_index=False)
    .agg(
        volume_um3=("volume_um3", "median"),
        volume_low_um3=("volume_low_um3", "min"),
        volume_high_um3=("volume_high_um3", "max"),
        n_cell_groups=("unique_id", "size"),
        source_cell_types=(
            "cell_type",
            lambda x: "; ".join(sorted(x.unique())),
        ),
        size_references=(
            "size_references",
            lambda x: " | ".join(sorted(x.dropna().str.strip().unique())),
        ),
    )
    .rename(
        columns={"figure_cell_type": "cell_type", "figure_cell_class": "cell_class"}
    )
    .sort_values("volume_um3")
    .reset_index(drop=True)
)
reference_df["density_g_per_ml"] = CELL_DENSITY_G_PER_ML
reference_df["source"] = SOURCE
reference_df.to_parquet(reference_path, index=False)

print(
    reference_df[
        [
            "cell_type",
            "cell_class",
            "volume_um3",
            "volume_low_um3",
            "volume_high_um3",
            "n_cell_groups",
        ]
    ]
    .round(0)
    .to_string()
)
