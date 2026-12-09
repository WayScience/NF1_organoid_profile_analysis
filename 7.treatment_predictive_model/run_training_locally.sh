#!/bin/bash
# Train, evaluate and plot every model of 7.treatment_predictive_model.
#
# Full retraining takes many hours on the GPU. Run it detached so it survives
# closing the terminal, with a log (from the git root):
#   nohup bash 7.treatment_predictive_model/run_training_locally.sh \
#       > 7.treatment_predictive_model/logs/run_training.log 2>&1 &
# Run a subset of profile sets with e.g.
#   TREATMENT_MODEL_PROFILE_SETS=zedprofiler_sc_3D bash run_training_locally.sh

# set -euo pipefail

git_root=$(git rev-parse --show-toplevel)
if [ -z "$git_root" ]; then
    echo "Error: Could not find the git root directory."
    exit 1
fi

module_dir="$git_root/7.treatment_predictive_model"
mkdir -p "$module_dir/logs"

if ! command -v uvr >/dev/null 2>&1; then
    echo "Error: uvr not found (needed to run the R plotting notebooks)."
    exit 1
fi

# regenerate scripts/ from notebooks/ so the mirrored .py/.r files never drift
uv run jupyter nbconvert --to=script \
    --FilesWriter.build_directory="$module_dir/scripts/" \
    "$module_dir"/notebooks/*.ipynb

# Every classifier is a scikit-learn Pipeline with one TorchMLPClassifier
# step - a multilayer perceptron trained in PyTorch on the GPU, with no feature
# scaling (profiles are already normalized). Its architecture and training
# hyperparameters are tuned with Optuna (TPE + median pruning, early stopping)
# on random-cell CV of the train cells (utils/src/treatment_model_utils/mlp.py).
#
# Split: every model uses single-cell profiles (none are aggregated) and one
# random 70/30 train/test split per profile set, stratified by patient +
# treatment + dose (0.generate_data_splits). No wells or organoids are held
# out, so test scores do not measure generalization to new wells.
#
# Caching: train steps reuse a saved model that is newer than its data split,
# and evaluate/infer steps reuse saved predictions that are newer than their
# models (see utils/src/treatment_model_utils/caching.py). Run with
# TREATMENT_MODEL_FORCE_RERUN=1 to retrain and rescore everything.
#
# Profile (featurization) sets: every per-set step runs once per set (see
# utils/src/treatment_model_utils/profile_sets.py). Figure 5 and its
# supplement use the 3D ZEDProfiler set. The two zedprofiler_sc_3D_z_* sets
# split ZEDProfiler cells by z depth; zedprofiler_sc_3D_norm is the same cells
# before feature selection and reuses the zedprofiler_sc_3D split;
# sammed_nucleocentric_3D reuses the morphem_nucleocentric_3D split, so each
# must run after the set it reuses. The three cellprofiler_sc_2D* sets are the
# max-projection, middle-slice and middle-n-slice 2D projections.
default_profile_sets="zedprofiler_sc_3D zedprofiler_sc_3D_z_lt25 zedprofiler_sc_3D_z_ge25
    zedprofiler_sc_3D_norm sammed_sc_3D morphem_nucleocentric_3D
    sammed_nucleocentric_3D cellprofiler_sc_2D cellprofiler_sc_2D_middle_slice
    cellprofiler_sc_2D_middle_n_slice"
# (an unquoted command substitution word-splits in both bash and zsh)
profile_sets=($(echo "${TREATMENT_MODEL_PROFILE_SETS:-$default_profile_sets}"))

# per-profile-set steps, in pipeline order
per_set_steps=(
    0.generate_data_splits.py
    # per-patient binary models: cytotoxic and MEKi vs. DMSO
    1.train_binary_mlp_control.py
    2.evaluate_binary_mlp_control.py
    3.plot_binary_mlp_control_performance.r
    4.infer_binary_mlp_control.py
    5.plot_binary_mlp_control_inference.r
    # one model per treatment + dose and per target vs. DMSO, per patient and
    # across patients, each tested on every other treatment
    6.train_one_vs_dmso_models.py
    7.evaluate_one_vs_dmso_models.py
    8.plot_one_vs_dmso_models.r
    # per-patient vs. all-patient models: 9 trains the all-patient cytotoxic and
    # MEKi models, 10 scores both scopes on the same test cells
    9.train_scope_comparison_models.py
    10.compile_scope_comparison.py
    11.plot_scope_comparison.r
    # every model above refit on shuffled features (baselines drawn by 15, 17, 20)
    12.train_shuffled_models.py
)

run_step() {
    echo "[$(date '+%F %T')][${TREATMENT_MODEL_PROFILE_SET:-all sets}] $1"
    case "$1" in
        *.py) uv run python "$module_dir/scripts/$1" ;;
        *.r) uvr run "$module_dir/scripts/$1" ;;
    esac
}

for profile_set in "${profile_sets[@]}"; do
    export TREATMENT_MODEL_PROFILE_SET="$profile_set"
    for step in "${per_set_steps[@]}"; do
        run_step "$step"
    done
    # single-cell crops for the Figure 5 panel (needs the image data mount)
    if [ "$profile_set" = zedprofiler_sc_3D ]; then
        run_step 13.extract_moa_single_cell_crops.py
    fi
    # Figure 5 layout for this profile set (3D ZEDProfiler = Figure 5 itself)
    run_step 14.assembled_figure.r
done
unset TREATMENT_MODEL_PROFILE_SET

# figures that read several profile sets
run_step 15.supplemental_performance_figure.r
run_step 16.compile_featurization_comparison.py
run_step 17.plot_featurization_comparison.r
run_step 18.compile_profile_set_model_comparison.py
run_step 19.plot_profile_set_model_comparison.r
run_step 20.plot_shuffled_models.r

echo "7.treatment_predictive_model pipeline complete."
