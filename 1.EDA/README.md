# 1. Exploratory Data Analysis (EDA)

This module contains exploratory analyses of image-based morphological profiles from NF1 organoids imaged in 2D (max projection, middle slice, and middle-N slice) and 3D.
Analyses are run across organoid-level and single-cell-level profiles, each with normal, feature-selected (fs), aggregated (agg), and consensus data, and across multiple 3D normalization variants (organoid, nucleocentric, SAM-med, and combinations thereof).

Notebooks are numbered in the order they should be run; `run_all_eda_local.sh` converts each notebook to a script under `scripts/` and executes them in sequence.
There is no step 6.

## Notebooks

| Notebook | Purpose |
|---|---|
| `0.generate_umap.ipynb` | Generates individual UMAP embeddings for organoid and single-cell profiles. |
| `1.plot_umap.ipynb` | Plots UMAPs for organoid and single-cell datasets across 2D (max projection, middle slice, middle-N slice) profiles, faceted/colored by patient and treatment. |
| `2.generate_pca.ipynb` | Generates PCA embeddings and explained-variance tables for every profile type. |
| `3.plot_pca.ipynb` | Plots PCA embeddings for every profile type in `results/pca`, for both 2D and 3D pipelines. |
| `4.calculate_correlation_matrix.ipynb` | Computes correlation matrices across patients/treatments for each 2D and 3D profile type (aggregated and consensus), plus per-patient single-cell correlation matrices for 3D feature-selected (sc_fs) profiles. |
| `5.plot_correlation_heatmaps.ipynb` | Plots each correlation matrix as a heatmap, grouped into per-dimension PDFs. |
| `5a.find_correlation_pairs_for_montages.ipynb` | Joins the 3D single-cell correlation pairs with metadata and viability, sorts each pair into a quadrant (high/low correlation × similar/dissimilar viability) and picks example pairs for montages. |
| `5b.plot_correlation_and_montages.ipynb` | Plots pair correlation against viability difference, with image montages of the example pairs from 5a. |
| `5c.plot_correlation_vs_viability_subsets.ipynb` | Plots the same pair-level data for subsets of pairs, colored by pair descriptors, into one multi-page PDF. |
| `7.generate_cell_counts.ipynb` | Computes cell counts per organoid and identifies single cells without a parent organoid. |
| `8.plot_single_cell_counts.ipynb` | Plots cell count distributions (by patient, by treatment, and 2D vs. 3D comparisons). |
| `9.plot_volume_area_distributions.ipynb` | Plots organoid and single-cell size distributions (2D area for all 3 projections, 3D volume) per patient and pooled by treatment. |
| `10.calculate_count_viability_join.ipynb` | Joins per-organoid cell counts with viability. |
| `11.plot_count_viability_scatter.ipynb` | Plots viability against cell and organoid counts. |
| `12.plot_volume_area_vs_count.ipynb` | Plots organoid volume / area against cell count, in raw (unnormalized) units. |
| `13.calculate_neighbor_features.ipynb` | Extracts nuclei neighbor features (distances, number of neighbors, percent touching) from the single-cell profiles. |
| `14.plot_neighbor_features.ipynb` | Plots neighbor features, organoid cell density and organoid volume per patient and treatment. |
| `15.calculate_intensity_values.ipynb` | Collects mean / median intensity per channel and compartment, z-scored per patient. |
| `16.plot_intensity_facets.ipynb` | Plots the intensity values from 15, faceted by channel and patient. |
| `17.calculate_mAP_vs_positive_controls.ipynb` | Computes mAP of each treatment-dose against DMSO and the positive controls. Not run by `run_all_eda_local.sh` (commented out). |
| `18.plot_mAP_vs_positive_controls.ipynb` | Plots DMSO mAP against each positive-control mAP. Not run by `run_all_eda_local.sh` (commented out). |
| `19.plot_profile_heatmaps.ipynb` | Plots sample-by-feature heatmaps of the agg/consensus profiles with `ComplexHeatmap`. Not run by `run_all_eda_local.sh`. |

## Outputs

- `results/umap/` — UMAP embeddings per profile type.
- `results/pca/` — PCA embeddings and explained variance per profile type.
- `results/correlation/` — Correlation matrices per profile type, and the correlation pairs with metadata and viability.
- `results/cell_counts/` — Cell count and organoid count tables, and the count–viability join.
- `results/neighbors/` — Nuclei neighbor features.
- `results/intensity/` — Per-patient z-scored intensity values.
- `results/mAP_vs_positive_controls/` — mAP vs. positive controls (steps 17–18 only).
- `figures/umaps/`, `figures/pca/` — UMAP and PCA plots.
- `figures/correlation_heatmaps/` — Correlation heatmaps: 4 combined PDFs (2D/3D × aggregated/consensus), plus 3 per-patient sc_fs PDFs (one per normalization variant), 7 total.
- `figures/correlation_vs_viability/`, `figures/montages/` — Correlation vs. viability plots and the example-pair montages.
- `figures/cell_counts/` — Cell/organoid count plots (bar, box, and density plots).
- `figures/volume_area/`, `figures/volume_area_vs_count/`, `figures/count_viability/` — Volume, area and count plots.
- `figures/neighbors/`, `figures/intensity/` — Neighbor feature and intensity plots.
- `figures/profile_heatmaps/`, `figures/mAP_vs_positive_controls/` — Outputs of steps 19 and 18, which `run_all_eda_local.sh` does not run.

## Running

```bash
just eda   # or: bash 1.EDA/run_all_eda_local.sh
```

This converts all notebooks to scripts and runs them in order.
Python steps run in the `uv` environment (`uv run python`) and R steps run in the `uvr` environment (`uvr run`); see the [root README](../README.md#computational-environment).
