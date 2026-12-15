#!/bin/bash

set -eo pipefail

git_root=$(git rev-parse --show-toplevel)
if [ -z "$git_root" ]; then
    echo "Error: Could not find the git root directory."
    exit 1
fi

uv run jupyter nbconvert --to=script --FilesWriter.build_directory="$git_root"/figures/drugs_figure/scripts/ "$git_root"/figures/drugs_figure/notebooks/*.ipynb

# "try" block: deactivate any active environments, ignore failures
{
    # deactivate any existing conda environment
    conda deactivate 2>/dev/null
    # deactivate any existing venv environment
    deactivate 2>/dev/null
} || true
uv run python "$git_root"/figures/drugs_figure/scripts/drugs_figure.py
uv run python "$git_root"/figures/drugs_figure/scripts/chembl_target_cell.py
uvr run "$git_root"/figures/drugs_figure/scripts/platemap_figure.r
