#!/bin/bash

set -eo pipefail

git_root=$(git rev-parse --show-toplevel)
if [ -z "$git_root" ]; then
    echo "Error: Could not find the git root directory."
    exit 1
fi

uv run jupyter nbconvert --to=script --FilesWriter.build_directory="$git_root"/figures/assembled_figure_4/scripts/ "$git_root"/figures/assembled_figure_4/notebooks/*.ipynb

# "try" block: deactivate any active environments, ignore failures
{
    # deactivate any existing conda environment
    conda deactivate 2>/dev/null
    # deactivate any existing venv environment
    deactivate 2>/dev/null
} || true

# 3D renders of DMSO cells for panel F (reads images from the Bandicoot mount)
uv run python "$git_root"/figures/assembled_figure_4/scripts/render_baseline_cells.py
uvr run "$git_root"/figures/assembled_figure_4/scripts/assembled_figure.r

# Reference cell volumes (Hatton et al. 2023, PNAS, Dataset S1); openpyxl reads the xlsx
uv run --with openpyxl python "$git_root"/figures/assembled_figure_4/scripts/extract_cell_volumes.py
uvr run "$git_root"/figures/assembled_figure_4/scripts/plot_cell_volumes.r
