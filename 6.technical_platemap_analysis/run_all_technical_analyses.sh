#!/bin/bash

# Technical platemap analysis: plate-level technical effects and well effects.
# 0-2: PCs and objects per FOV across the platemap, and PCs against z-dimension.
# 3-6: position effects vs. random well-to-well variation on each plate.
#      Replicate residuals (well minus its patient x treatment x dose mean) are
#      tested for position effects, then the random variation is quantified.

# set -eo pipefail

git_root=$(git rev-parse --show-toplevel)
if [ -z "$git_root" ]; then
    echo "Error: Could not find the git root directory."
    exit 1
fi

module_dir="$git_root/6.technical_platemap_analysis/"
venv_python="$git_root/.venv/bin/python"

if [[ ! -x "$venv_python" ]]; then
    echo "Error: uv-managed virtual environment not found at $git_root/.venv (run uv_setup.sh first)."
    exit 1
fi

if ! command -v uvr >/dev/null 2>&1; then
    echo "Error: uvr not found (needed to run the R plotting notebooks)."
    exit 1
fi

# regenerate scripts/ from notebooks/ so the mirrored .py/.r files never drift
uv run jupyter nbconvert --to=script \
    --FilesWriter.build_directory="$module_dir"/scripts/ \
    "$module_dir"/notebooks/*.ipynb

# deactivate any existing conda environment
conda deactivate >/dev/null 2>&1 || true
# deactivate any existing venv environment
deactivate >/dev/null 2>&1 || true

uvr run  "$module_dir/scripts/0.plot_PCs_per_well.r"
uvr run  "$module_dir/scripts/1.plot_PCs_against_z_dim.r"
uvr run  "$module_dir/scripts/2.plot_counts_per_well_platemap.r"

# profile set: TREATMENT_MODEL_PROFILE_SET, default 3D ZEDProfiler
export TREATMENT_MODEL_PROFILE_SET="${TREATMENT_MODEL_PROFILE_SET:-zedprofiler_sc_3D}"

run_python() {
    echo "[$TREATMENT_MODEL_PROFILE_SET] $1"
    uv run python "$module_dir/scripts/$1.py"
}
run_r() {
    echo "[$TREATMENT_MODEL_PROFILE_SET] $1"
    uvr run "$module_dir/scripts/$1.r"
}

# well position effects
run_python 3.compute_well_profiles
run_python 4.test_position_effect
run_python 5.quantify_well_variation
run_r 6.plot_well_position_effects

echo "6.technical_platemap_analysis pipeline complete."
