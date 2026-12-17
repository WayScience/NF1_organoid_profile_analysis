#!/bin/bash
# Train, evaluate and plot every model of 7.treatment_predictive_model.
#
# All models of every profile set are trained first (steps 0-5). Testing and
# plotting (all other steps) start only if every training step succeeded.
#
# Full retraining takes many hours on the GPU. Run it detached so it survives
# closing the terminal, with a log (from the git root):
#   mkdir -p 7.treatment_predictive_model/logs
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

# regenerate scripts/ from notebooks/ so the mirrored .py/.r files never drift;
# a failed conversion would leave stale scripts, so stop
if ! uv run jupyter nbconvert --to=script \
    --FilesWriter.build_directory="$module_dir/scripts/" \
    "$module_dir"/notebooks/*.ipynb; then
    echo "Error: could not convert the notebooks to scripts."
    exit 1
fi
# nbconvert leaves trailing whitespace and a final blank line; strip them so
# the scripts match the committed (linted) ones
for script in "$module_dir"/scripts/*.py "$module_dir"/scripts/*.r; do
    sed -i -e 's/[[:space:]]*$//' -e ':a' -e '/^\n*$/{$d;N;ba' -e '}' "$script"
done

# Model families: every classifier exists as an MLP (PyTorch, tuned with Optuna;
# utils/src/treatment_model_utils/mlp.py) and as an elastic net (logistic
# regression with an L1 + L2 penalty, fit with scikit-learn on the CPU;
# elastic_net.py), trained on the same cells with the same random-cell CV
# folds. The elastic nets give the feature importances (17-21).
#
# Split: every model uses single-cell profiles (none are aggregated) and one
# random 70/30 train/test split per profile set, stratified by patient +
# treatment + dose (0.generate_data_splits). No wells or organoids are held
# out, so test scores do not measure generalization to new wells.
#
# Caching: train steps reuse a saved model that is newer than its data split,
# and evaluate/infer steps reuse saved predictions that are newer than their
# models (see utils/src/treatment_model_utils/caching.py). Run with
# TREATMENT_MODEL_FORCE_RERUN=1 to retrain and rescore everything, e.g. after
# the profile files change or the model code changes: a saved model is kept
# by its file date alone, and a file of an older model format
# (model_io.FORMAT_VERSION) is refused when it is loaded.
#
# Profile (featurization) sets: every per-set step runs once per set (see
# utils/src/treatment_model_utils/profile_sets.py). Figure 5 and its
# supplement use the 3D ZEDProfiler set. The two zedprofiler_sc_3D_z_* sets
# split ZEDProfiler cells by z depth; zedprofiler_sc_3D_norm is the same cells
# before feature selection and reuses the zedprofiler_sc_3D split;
# sammed_nucleocentric_3D reuses the morphem_nucleocentric_3D split, so each
# must run after the set it reuses. The three cellprofiler_sc_2D* sets are the
# max-projection, middle-slice and middle-n-slice 2D projections.
default_profile_sets="zedprofiler_sc_3D"
    # zedprofiler_sc_3D_z_lt25 zedprofiler_sc_3D_z_ge25
    # zedprofiler_sc_3D_norm sammed_sc_3D morphem_nucleocentric_3D
    # sammed_nucleocentric_3D cellprofiler_sc_2D cellprofiler_sc_2D_middle_slice
    # cellprofiler_sc_2D_middle_n_slice"
# the loop splits the list on whitespace in both bash and zsh
profile_sets=()
for profile_set in $(printf "%s" "${TREATMENT_MODEL_PROFILE_SETS:-$default_profile_sets}"); do
    profile_sets+=("$profile_set")
done
model_families=(mlp elastic_net)

########################################################################
# Training
########################################################################
train_steps=(
    0.generate_data_splits.py
    # cytotoxic and MEKi vs. DMSO, per patient and across patients
    1.train_binary_mlp_models.py
    # one model per treatment + dose and per target vs. DMSO, both scopes
    2.train_one_vs_dmso_mlp_models.py
    # the elastic net counterpart of every model above
    3.train_elastic_net_models.py
    # every model above refit on shuffled features
    4.train_shuffled_models.py
    # every all-patient model without one patient, for each patient
    5.train_leave_one_patient_out_models.py
)
########################################################################
# testing and plotting, for each model family
########################################################################
test_steps=(
    6.evaluate_binary_models.py
    7.plot_binary_model_performance.r
    8.infer_binary_models.py
    9.plot_binary_model_inference.r
    # each one-vs-DMSO model is tested on every treatment
    10.evaluate_one_vs_dmso_models.py
    11.plot_one_vs_dmso_models.r
    # per-patient vs. all-patient models
    12.compile_scope_comparison.py
    13.plot_scope_comparison.r
    # shuffled-feature baselines (drawn by 24, 26, 29, 30-31)
    14.evaluate_shuffled_models.py
    # all-patient models on patients they never saw
    15.evaluate_leave_one_patient_out.py
    16.plot_leave_one_patient_out.r
)

failed_steps=()

run_step() {
    local label="[${TREATMENT_MODEL_PROFILE_SET:-all sets}${TREATMENT_MODEL_FAMILY:+, $TREATMENT_MODEL_FAMILY}] $1"
    echo "[$(date '+%F %T')]$label"
    case "$1" in
        *.py) uv run python "$module_dir/scripts/$1" ;;
        *.r) uvr run "$module_dir/scripts/$1" ;;
    esac || {
        echo "FAILED: $label"
        failed_steps+=("$label")
    }
}

report_failures() {
    if [ "${#failed_steps[@]}" -gt 0 ]; then
        echo "${#failed_steps[@]} step(s) failed:"
        printf '  %s\n' "${failed_steps[@]}"
        exit 1
    fi
}
########################################################################
# ---- Run training ----
########################################################################
for profile_set in "${profile_sets[@]}"; do
    export TREATMENT_MODEL_PROFILE_SET="$profile_set"
    for step in "${train_steps[@]}"; do
        run_step "$step"
    done
done
if [ "${#failed_steps[@]}" -gt 0 ]; then
    echo "Testing not started: training is incomplete."
fi
report_failures

#########################################################################
# ---- run testing and plotting, per profile set ----
#########################################################################
for profile_set in "${profile_sets[@]}"; do
    export TREATMENT_MODEL_PROFILE_SET="$profile_set"
    for family in "${model_families[@]}"; do
        export TREATMENT_MODEL_FAMILY="$family"
        for step in "${test_steps[@]}"; do
            run_step "$step"
        done
        if [ "$family" = elastic_net ]; then
            run_step 17.calculate_feature_importances.py
            run_step 18.plot_feature_importances.r
            # features shared by patients / treatments, or unique to one model
            run_step 19.calculate_feature_importance_sharing.py
            run_step 20.plot_feature_importance_sharing.r
            # clustered heatmap of every feature x patient x treatment
            run_step 21.plot_feature_importance_heatmap.r
        fi
        # single-cell crops for the Figure 5 panel (needs the image data mount)
        if [ "$profile_set" = zedprofiler_sc_3D ] && [ "$family" = mlp ]; then
            run_step 22.extract_moa_single_cell_crops.py
        fi
        # Figure 5 layout for these models (3D ZEDProfiler MLPs = Figure 5 itself)
        run_step 23.assembled_figure.r
    done
    unset TREATMENT_MODEL_FAMILY
done
unset TREATMENT_MODEL_PROFILE_SET

#########################################################################
# ---- figures that read several profile sets (MLPs unless noted) ----
#########################################################################
run_step 24.supplemental_performance_figure.r
run_step 25.compile_featurization_comparison.py
run_step 26.plot_featurization_comparison.r
run_step 27.compile_profile_set_model_comparison.py
run_step 28.plot_profile_set_model_comparison.r
# both families
run_step 29.plot_shuffled_models.r
run_step 30.compile_model_family_comparison.py
run_step 31.plot_model_family_comparison.r

report_failures
echo "7.treatment_predictive_model pipeline complete."
