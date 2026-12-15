#!/bin/bash

set -eo pipefail

git_root=$(git rev-parse --show-toplevel)
if [ -z "$git_root" ]; then
    echo "Error: Could not find the git root directory."
    exit 1
fi

uv run jupyter nbconvert --to=script --FilesWriter.build_directory="$git_root"/figures/assembled_figure_1/scripts/ "$git_root"/figures/assembled_figure_1/notebooks/*.ipynb

# "try" block: deactivate any active environments, ignore failures
{
    # deactivate any existing conda environment
    conda deactivate 2>/dev/null
    # deactivate any existing venv environment
    deactivate 2>/dev/null
} || true

uv run python "$git_root"/figures/assembled_figure_1/scripts/full_figure1.py

