# 7. Treatment predictive models

This module trains classifiers that tell treated cells from DMSO cells using single-cell morphology profiles.
It asks four questions:

1. Can a treatment, or its target, be recognized from morphology?
2. Which other treatments look like it?
3. Which morphology features separate treated from DMSO cells?
4. Does the answer depend on how the cells were profiled (2D or 3D, hand-engineered or deep-learning features)?

Every model is **binary** (treated vs. DMSO) and is trained on single cells, never on aggregated profiles.
Each one exists in two families: a neural network (**MLP**), which can use any pattern in the features, and an **elastic net**, a linear model whose coefficients give the feature importances.
The main results are Figure 5 (`figures/assembled_ml_summary_figure.pdf`) and its supplement (`figures/supplemental_performance_figure.pdf`), both from the MLPs.

> **Read the scores with this in mind.** Train and test cells are a random 70/30 split of single cells, so cells from the same well are in both. The scores measure how well a model recognizes held-out *cells*, not how well it generalizes to new wells, and they can include well effects. How well the all-patient models generalize to a new *patient* is tested separately (steps 5, 15 and 16).

## The models

| Models | Positive class (vs. DMSO) | MLP | Elastic net |
|--------|---------------------------|-----|-------------|
| `cytotoxic` | Staurosporine and Digoxin | step 1 | step 3 |
| `meki` | Binimetinib, Mirdametinib, Selumetinib and Trametinib, both doses | step 1 | step 3 |
| `treatment` | One drug at one dose | step 2 | step 3 |
| `target` | Every drug and dose that shares a target / mechanism of action | step 2 | step 3 |

Every model is trained in two *scopes*: once per patient, and once across all patients.
The `cytotoxic` and `meki` models are called the *binary control models*; the `treatment` and `target` models are the *one-vs-DMSO models*.

## Walkthrough

**All training comes before any testing.** Steps 0-5 run for every profile set, and only then are test cells scored.
The training steps never load the features of a test cell. They read only the test labels, to leave out models that could not be tested.

```text
TRAIN   0 split ─┬─> 1 MLPs: cytotoxic, MEKi ──────┬─> 4 shuffled-feature versions
                 ├─> 2 MLPs: treatment, target ────┤     of every model
                 └─> 3 elastic nets: every model ──┘

        5 all-patient models without one patient

TEST    6 score ─────────────> 7 plot        cytotoxic / MEKi models
(per    8 every treatment ───> 9 plot        ... applied to every treatment
family) 10 cross-test ───────> 11 plot       treatment / target models
        12 compare scopes ───> 13 plot       per-patient vs. all-patient models
        14 score shuffled-feature models
        15 score unseen patients ─> 16 plot  all-patient models

        17 importances ──────> 18 plot       elastic nets only
        19 shared / unique ──> 20 plot       elastic nets only
                               21 heatmap    elastic nets only
        22 cell crops ───────> 23 Figure 5

COMPARE 24 supplement    25 ─> 26, 27 ─> 28 profile sets
        29 real vs. shuffled                 30 ─> 31 MLP vs. elastic net
```

### 1. Split the cells (step 0)

Within every patient + treatment + dose group, 30% of the cells go to test and the rest to train.
The replicate `NF0037_T1_CQ1` and cells with missing feature values are left out.
All models of a profile set, in both families, share this one split.
It is saved as row positions in the unfiltered profile file, so a split is only valid for the exact file it was made from.

### 2. Train every model (steps 1-5)

Steps 1 and 2 train the MLPs.
Per-patient models are trained because patients can differ in both baseline and response.
For the one-vs-DMSO models, only patients that have both the treatment and DMSO are used, so a model cannot score well by telling patients apart.
These models need at least 10 train and 5 test cells in each class.
A target with only one drug and dose shares the file of that treatment's model.

Step 3 trains an elastic net on the same cells as each MLP.

Step 4 refits every model 5 times after each feature is permuted across its training cells, with the hyperparameters of the real model.
Labels are not shuffled. A real model is informative only as far as it beats these versions.

Step 5 trains every all-patient model again without one patient, for each patient, with new hyperparameters that are also chosen without that patient.
NF0014_T1 and NF0014_T2 are two tumors of one patient and are left out together.

### 3. Score the binary control models (steps 6-9)

Step 6 scores the train and test cells of each `cytotoxic` and `meki` model.
Step 8 applies each patient's two models to all of that patient's cells, for every treatment.
This gives a cytotoxic-like and a MEKi-like probability per cell, plus the cell's distance from the patient's DMSO centroid.
Cells far from DMSO that are not cytotoxic-like are candidates for a non-toxic, treatment-specific response.

Step 8 scores train **and** test cells. For the treatments a model was trained on, use the test scores of step 6 to judge performance, not these values.

### 4. Cross-test the one-vs-DMSO models (steps 10-11)

Every model is tested on the test cells of **every** treatment, including the drug's other dose, which a `treatment` model never saw.
A high score on a different treatment means that the two share a phenotype.

### 5. Compare scopes, check against shuffled features and test on new patients (steps 12-16)

Step 12 scores the per-patient and all-patient models on the same test cells and compares them with a paired Wilcoxon signed-rank test across patients.
Step 14 scores the shuffled-feature versions on the real models' test cells.

Steps 15-16 score each all-patient model on a patient it never saw, and compare it with the all-patient and per-patient models on the same test cells.
A large drop means that the model relies on having seen the patient.
Only the models leave the patient out: the profiles were normalized and their features selected before this module, with every patient.

### 6. Read the feature importances (steps 17-21)

Step 17 collects the coefficients of every elastic net in one table, and step 18 plots them. See [Feature importances](#feature-importances).

Steps 19-20, which run right after step 18, compare the top 25 features of the per-patient elastic nets.
They sort each feature into one of four groups: shared by patients and treatments, treatment-specific, patient-specific, or unique to one patient x treatment.
A feature counts as shared only if it recurs in more models than expected by chance, and strongly correlated features count as the same feature.
All models of a patient share the same DMSO cells, so patient-specific features can reflect the patient's controls as much as its response.

### 7. Assemble the figures (steps 22-24)

Step 22 picks example cells that the target models called correctly and incorrectly, and crops them from the images.
Each cell is scored by its own target's model alone, so the percentage in a column header of panel E is the share of that target's test cells its own model calls treated.
That is not the diagonal of panel C, where every target model competes for the cell and the most probable one calls it.
Steps 23 and 24 build Figure 5 and its supplement from saved results; they do not recompute any score.

### 8. Compare profile sets and model families (steps 25-31)

Steps 25-26 compare the profile sets on matched models (2D vs. 3D, and shallow vs. deep cells).
Steps 27-28 rank the sets per patient and test the ranking with a Friedman test.
Sets differ in which cells, and so which models, they contain, so prefer the matched comparison of step 26 when a difference is small.

Steps 30-31 compare the MLP and the elastic net of each model on the same test cells.
Where the elastic net does as well, its importances summarize what can be predicted. Where it does worse, they cover only the linear part of the signal.

## How a model is trained

Both families use a class-balanced loss. The MLPs are trained in PyTorch, on the GPU if there is one; the elastic nets are fit with scikit-learn's `LogisticRegression` (`saga` solver) on the CPU.
Both are tuned by ROC AUC in the same 3-fold cross-validation on random train cells, and refit on all train cells.
Location, object ID and neighbor features are dropped.

| | MLP (`mlp.py`) | Elastic net (`elastic_net.py`) |
|---|---|---|
| Model | 1-3 hidden layers | Logistic regression with an L1 + L2 penalty (scikit-learn) |
| Feature scaling | None: the profiles are already normalized | Z-scored on the model's own train cells, so that coefficients can be compared |
| Tuned | Depth, width, dropout, batch norm, activation, optimizer, learning rate, momentum, weight decay, batch size | Penalty strength `alpha` (20 values), `l1_ratio` (0.1, 0.5, 0.9, 1) |
| Search | 50 Optuna trials | All 80 combinations |
| Training length | Up to 1000 epochs with early stopping; the final model uses the median best epoch of its folds | Until the solver converges; penalties that do not converge in every fold are not chosen |

Both files are in `utils/src/treatment_model_utils/`. Seeds are fixed, and PyTorch runs with deterministic algorithms for the MLPs; the elastic net's solver is seeded too.

Models are saved as `.pt` files that hold only tensors and plain values, and are read with `load_model` (`weights_only=True`). Do not save models with joblib or pickle.

## Reading the scores

| Score | Used for | Meaning | No-skill level |
|-------|----------|---------|----------------|
| PR AUC (`average_precision`) | `cytotoxic`, `meki` | Treated vs. DMSO, over all thresholds | Fraction of treated cells |
| F1 (`f1`) | `cytotoxic`, `meki` | F1 of the treated class at a probability of 0.5 | Score when every cell is called treated |
| P(predicted as class) (`p_predicted`) | `treatment`, `target` | Share of a group of cells that the task's models together call this class | Share of all scored cells called this class |
| Mean P(class) (`mean_probability`) | `treatment`, `target` | The model's own mean probability of its class | Its mean probability on DMSO cells of the same patients |

For `p_predicted`, a cell is called the class of the most probable model, or DMSO if no model exceeds 0.5.
On a model's own class, this is the recall of that class.

No score has a fixed chance level, so always compare a score with its no-skill level (the `*_no_skill` columns) and with the shuffled models.

**Too few cells.** A score of a group with fewer than 5 cells in either class is saved as NaN, everywhere in the module, and the group is left out of the figure. A share of calls (`p_predicted`) depends on how many models compete for the cell, so compare it only within one table: steps 15-16 let fewer models compete than step 10, because a model is only compared where all three kinds of training exist.

An elastic net can end up without any feature, mostly on shuffled data. It then gives every cell a probability of exactly 0.5. A `cytotoxic` or `meki` model like this scores exactly the no-skill PR AUC and F1; a `treatment` or `target` model never calls a cell its class.

## Feature importances

`model_results/<set>/elastic_net/feature_importances.parquet` has one row per model and feature:

| Column | Meaning |
|--------|---------|
| `coefficient` | Change in the log-odds of "treated" per SD of the feature. Positive: higher in treated cells than in DMSO cells |
| `importance`, `rank` | Absolute coefficient, and its position within the model (1 = most important) |
| `fold_agreement` | Share of the cross-validation folds in which the coefficient has the same sign |
| `shuffled_importance`, `shuffled_max_importance` | Mean absolute coefficient of this feature, and the largest of any feature, when the features are shuffled |
| `Metadata_compartment`, `Metadata_channel`, `Metadata_feature_type` | Parts of the feature name |
| `n_selected`, test scores, `*_no_skill`, `*_shuffled` | The model's size and performance |

How to read them:

* **Check the model first.** If it does not beat its shuffled versions, its importances mean nothing.
* **Importance is association, not cause.** A feature helps to separate treated from DMSO cells; the treatment need not act on it directly, and well effects can contribute.
* **Correlated features share their weight or stand in for each other.** A feature with a zero coefficient can still differ between treated and DMSO cells. A low `fold_agreement` is a sign of this.
* **SAM-Med3D and MorphEm features are embedding dimensions.** Only their compartment and channel can be interpreted.

## Profile sets and model families

Steps 0-23 run on one profile set at a time, chosen with the `TREATMENT_MODEL_PROFILE_SET` environment variable.
The default is `zedprofiler_sc_3D`, the set behind Figure 5.
Sets are defined in `utils/src/treatment_model_utils/profile_sets.py`.
Steps 6-16 and 23 also run on one model family at a time, chosen with `TREATMENT_MODEL_FAMILY` (`mlp`, the default, or `elastic_net`).

| Profile set | Profiles | Notes |
|-------------|----------|-------|
| `zedprofiler_sc_3D` | 3D ZEDProfiler, single-cell | Default; Figure 5 |
| `zedprofiler_sc_3D_z_lt25` | Same, first 25 z slices | Subset by cell depth |
| `zedprofiler_sc_3D_z_ge25` | Same, z slice 25 and deeper | Subset by cell depth; fewest cells and models |
| `zedprofiler_sc_3D_norm` | Same cells, before feature selection | Reuses the `zedprofiler_sc_3D` split |
| `sammed_sc_3D` | 3D SAM-Med3D, single-cell | |
| `morphem_nucleocentric_3D` | 3D MorphEm, nucleocentric | |
| `sammed_nucleocentric_3D` | 3D SAM-Med3D, nucleocentric | Reuses the `morphem_nucleocentric_3D` split |
| `cellprofiler_sc_2D` | 2D CellProfiler, max projection | |
| `cellprofiler_sc_2D_middle_slice` | 2D CellProfiler, middle slice | |
| `cellprofiler_sc_2D_middle_n_slice` | 2D CellProfiler, middle n slices | |

Run a set that reuses a split after the set it reuses.

## Pipeline

Every step is a notebook in `notebooks/` with a mirrored script in `scripts/` (same base name).
Python steps run in the `uv` environment and R (ggplot2) steps run in the `uvr` environment (see the [root README](../README.md#computational-environment)).

| Step | Language | What it does | Main outputs |
|------|----------|--------------|--------------|
| **Training** | | | |
| `0.generate_data_splits` | Python | Random 70/30 split, stratified by patient + treatment + dose | `data_splits/<set>/{split_idx,split_counts}.parquet` |
| `1.train_binary_mlp_models` | Python | `cytotoxic` and `meki` MLPs, both scopes | `mlp/binary/*.pt`, `binary_hparam_search.parquet` |
| `2.train_one_vs_dmso_mlp_models` | Python | `treatment` and `target` MLPs, both scopes | `mlp/one_vs_dmso/*.pt`, `one_vs_dmso_hparam_search.parquet` |
| `3.train_elastic_net_models` | Python | The elastic net of every model | `elastic_net/{binary,one_vs_dmso}/*.pt`, `{binary,one_vs_dmso}_hparam_search.parquet` |
| `4.train_shuffled_models` | Python | Refits every model of both families on shuffled features | `<family>/shuffled/{binary,one_vs_dmso}/*.pt` |
| `5.train_leave_one_patient_out_models` | Python | Every all-patient model without one patient, for each patient (both families) | `<family>/leave_one_patient_out/{binary,one_vs_dmso}/*.pt`, `leave_one_patient_out_hparam_search.parquet` |
| **Testing** | | | |
| `6.evaluate_binary_models` | Python | Scores the train and test cells of the binary control models | `binary_{predictions,pr_curve_points,evaluation_summary}.parquet` |
| `7.plot_binary_model_performance` | R | Hyperparameter search, precision-recall curves, scores, confusion matrices | `binary_performance.pdf` |
| `8.infer_binary_models` | Python | Scores every cell of every treatment | `binary_all_treatments_inference.parquet`, per-treatment summaries |
| `9.plot_binary_model_inference` | R | Plots for step 8 | `binary_inference.pdf` |
| `10.evaluate_one_vs_dmso_models` | Python | Tests every model on every treatment | `one_vs_dmso_{predictions,cross_test,performance,target_confusion}.parquet` |
| `11.plot_one_vs_dmso_models` | R | Plots for step 10 | `one_vs_dmso_models.pdf` |
| `12.compile_scope_comparison` | Python | Scores and tests per-patient vs. all-patient models | `scope_comparison_{metrics,tests,tuning_vs_test}.parquet` |
| `13.plot_scope_comparison` | R | Plots for step 12 | `scope_comparison.pdf` |
| `14.evaluate_shuffled_models` | Python | Scores the shuffled-feature models next to the real ones | `shuffled_model_metrics.parquet` |
| `15.evaluate_leave_one_patient_out` | Python | Scores those models on the patient they never saw, next to the all-patient and per-patient models | `leave_one_patient_out_{predictions,metrics,tests}.parquet` |
| `16.plot_leave_one_patient_out` | R | Plots for step 15 | `leave_one_patient_out.pdf` |
| `17.calculate_feature_importances` | Python | Coefficients of every elastic net; a second table has the per-patient treatment models only, with drug, dose, patient and target columns | `feature_importances.parquet`, `patient_treatment_feature_importances.parquet` |
| `18.plot_feature_importances` | R | Plots for step 17 | `feature_importances.pdf` |
| `19.calculate_feature_importance_sharing` | Python | Which top features are shared by patients or treatments, and which are unique; runs after step 18 | `feature_sharing.parquet`, `feature_sharing_summary.parquet` |
| `20.plot_feature_importance_sharing` | R | Plots for step 19 | `feature_importance_sharing.pdf` |
| `21.plot_feature_importance_heatmap` | R | Clustered heatmap of every feature in every patient x treatment model | `feature_importance_heatmap.pdf` |
| `22.extract_moa_single_cell_crops` | Python | Example cells for Figure 5 (its MLPs only; needs the image data) | `one_vs_dmso_target_crops.parquet` |
| `23.assembled_figure` | R | Figure 5, and the same layout without crops for every other set and family | `figures/assembled_ml_summary_figure.pdf`, `assembled_ml_summary_figure.pdf` |
| **Across profile sets** | | | |
| `24.supplemental_performance_figure` | R | Supplement to Figure 5 | `figures/supplemental_performance_figure.pdf` |
| `25.compile_featurization_comparison` | Python | Gathers the MLP scores of every set | `model_results/featurization_comparison/` |
| `26.plot_featurization_comparison` | R | 2D vs. 3D and depth comparisons | `figures/featurization_comparison.pdf`, `figures/featurization_comparison_summary_figure.pdf` |
| `27.compile_profile_set_model_comparison` | Python | Ranks the sets per patient, with Friedman tests (MLPs) | `model_results/profile_set_comparison/` |
| `28.plot_profile_set_model_comparison` | R | Plots for step 27 | `figures/profile_set_model_comparison.pdf` |
| `29.plot_shuffled_models` | R | Real vs. shuffled models, every set and both families | `figures/shuffled_model_comparison.pdf` |
| `30.compile_model_family_comparison` | Python | MLP vs. elastic net scores, with paired tests | `model_results/model_family_comparison/` |
| `31.plot_model_family_comparison` | R | Plots for step 30: all sets, and which family is better on each set | `figures/model_family_comparison.pdf`, `figures/<set>/model_family_comparison.pdf` |

Outputs listed without a top folder are in:

* `trained_models/<set>/` for `.pt` files
* `model_results/<set>/<family>/` for `.parquet` files
* `figures/<set>/<family>/` for `.pdf` files

`data_splits/`, `trained_models/`, `model_results/` and `figures/` are not tracked by git.

## Running

You need the profiles in `data/` (module 0). Use a GPU: retraining every profile set takes many hours.
Step 22 also needs the raw images and segmentation masks.

```bash
source uv_setup.sh                                   # once: uv + uvr environments and Jupyter kernels
just treatment-prediction                            # every profile set, then the comparison figures
```

To keep a long run going after the terminal closes, run it detached from the git root:

```bash
mkdir -p 7.treatment_predictive_model/logs
nohup bash 7.treatment_predictive_model/run_training_locally.sh \
    > 7.treatment_predictive_model/logs/run_training.log 2>&1 &
```

`run_training_locally.sh` regenerates `scripts/` from `notebooks/` with `uv run jupyter nbconvert`, so edit the notebooks, not the scripts.
If a training step fails, testing does not start. If a testing step fails, the other steps still run. Failed steps are listed at the end of the log, and the script exits with an error.

| Environment variable | Effect |
|----------------------|--------|
| `TREATMENT_MODEL_PROFILE_SETS="<set> <set>"` | `run_training_locally.sh` runs only these sets |
| `TREATMENT_MODEL_PROFILE_SET=<set>` | A single notebook or script uses this set |
| `TREATMENT_MODEL_FAMILY=<family>` | A single testing notebook or script uses this family |
| `TREATMENT_MODEL_FORCE_RERUN=1` | Ignores the cache and recomputes everything |

**Caching.** Saved models are reused while they are newer than their data split *and* the profile parquet of their set, and saved predictions while they are newer than their models.
The split file keeps its modification time when the stratification is unchanged, so the profile file is checked as well: re-normalizing or re-featurizing a set invalidates everything downstream.
The cache does not check the code or the tuning settings (`N_TRIALS`, `N_CV_FOLDS`, `N_SHUFFLES`): after you change those, set `TREATMENT_MODEL_FORCE_RERUN=1`.
`22.extract_moa_single_cell_crops` has no cache and crops again on every run.

## Shared code

* `utils/src/treatment_model_utils/` (git root): profile sets, MLP and elastic net training and tuning, feature-name parsing, saving and loading models, scoring, the list of models, shuffling and caching.
* `7.treatment_predictive_model/utils/model_plot_funcs.r`: the plotting functions that the R steps share, so a panel looks the same in every figure.
