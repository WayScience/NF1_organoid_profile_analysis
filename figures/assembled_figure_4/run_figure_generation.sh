#!/bin/bash

git_root=$(git rev-parse --show-toplevel)
if [ -z "$git_root" ]; then
    echo "Error: Could not find the git root directory."
    exit 1
fi

jupyter nbconvert --to=script --FilesWriter.build_directory="$git_root"/figures/assembled_figure_4.5/scripts/ "$git_root"/figures/assembled_figure_4.5/notebooks/*.ipynb

# deactivate any existing conda environment
conda deactivate
# deactivate any existing venv environment
deactivate 2>/dev/null

# single-cell feature divergence for panels K-M
uv run python "$git_root"/figures/assembled_figure_4.5/scripts/calculate_feature_divergence.py
# example cell crops for panel M (reads images from the Bandicoot mount)
uv run python "$git_root"/figures/assembled_figure_4.5/scripts/select_example_cells.py
uvr run "$git_root"/figures/assembled_figure_4.5/scripts/assembled_figure.r

