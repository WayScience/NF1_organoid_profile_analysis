#!/bin/bash

set -eo pipefail

git_root=$(git rev-parse --show-toplevel)
if [ -z "$git_root" ]; then
    echo "Error: Could not find the git root directory."
    exit 1
fi

uv run jupyter nbconvert --to=script --FilesWriter.build_directory="$git_root"/figures/assembled_figure_3/scripts/ "$git_root"/figures/assembled_figure_3/notebooks/*.ipynb

# "try" block: deactivate any active environments, ignore failures
{
    # deactivate any existing conda environment
    conda deactivate 2>/dev/null
    # deactivate any existing venv environment
    deactivate 2>/dev/null
} || true

# stop at the first failed step, so the figure is never assembled from missing or old panels
# set -e

uv run python "$git_root"/figures/assembled_figure_3/scripts/calculate_pca_and_baseline.py
uv run python "$git_root"/figures/assembled_figure_3/scripts/umap_image_frame.py
uvr run "$git_root"/figures/assembled_figure_3/scripts/heatmap_panel.r
uvr run "$git_root"/figures/assembled_figure_3/scripts/pca_panel.r
uvr run "$git_root"/figures/assembled_figure_3/scripts/baseline_panel.r
uvr run "$git_root"/figures/assembled_figure_3/scripts/sc_pca_panel.r
uvr run "$git_root"/figures/assembled_figure_3/scripts/umap_panel.r
uvr run "$git_root"/figures/assembled_figure_3/scripts/assembled_figure_3.r

