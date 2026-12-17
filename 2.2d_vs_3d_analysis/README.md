# 2. 2D versus 3D profile analysis

This module compares image-based morphological profiles of NF1 organoids and single cells derived from 2D projections and 3D images.
The projections, representations, and profile stages included depend on the analysis step.

Notebooks are numbered in the order they should be run.

## Notebooks

| Notebook | Purpose |
|---|---|
| `1.generate_patient_correlation.ipynb` | Computes 2D–3D Pearson correlations across matched patient/tumor–well aggregates, per sample and pooled, for every profile-type pair. |
| `2.plot_patient_correlation_heatmaps.ipynb` | Plots each correlation matrix as a clustered heatmap, combined into a single PDF. |
| `3.calculate_inter_intra_patient_distances.ipynb` | Computes inter- and intra-patient distances for each profile type to measure within- vs. across-patient similarity. |
| `4.calculate_mAP.ipynb` | Computes mean average precision (mAP) for intra- and inter-patient retrieval, for every profile type. |
| `5.plot_metrics_and_mAP.ipynb` | Plots mAP and distance metrics for every profile type and 2D-vs-3D pair, combined into PDFs. |
| `6.calculate_shannon_entropy.ipynb` | Computes per-feature Shannon entropy for 2D and 3D profiles. See [Shannon entropy](#shannon-entropy) below. |
| `6b.calculate_mutual_information.ipynb` | Computes mutual information between paired 2D and 3D profiles at the group, well, FOV and organoid level, for the whole profile and for every 2D × 3D feature pair. See [Mutual information](#mutual-information) below. |
| `7.plot_shannon_entropy.ipynb` | Plots Shannon entropy distributions comparing 2D vs. 3D profiles. See [Shannon entropy](#shannon-entropy) below. |
| `7b.plot_mutual_information.ipynb` | Plots the 2D–3D mutual information from notebook 6b as heatmaps, violins and redundancy fractions. See [Mutual information](#mutual-information) below. |
| `8.kbet_analysis.ipynb` | Runs kBET to test whether patient identity or treatment drives local structure in feature space. |
| `9.sparse_cca_analysis.ipynb` | Runs sparse canonical correlation analysis (CCA) between matched 2D and 3D profiles, for every profile-type pair. |
| `10.plot_sparse_cca_results.ipynb` | Plots canonical score scatterplots for each 2D-vs-3D profile-type pair computed in notebook 9. |
| `11.plot_entropy_vs_mutual_information.ipynb` | Plots each 3D feature's Shannon entropy (notebook 6) against its best-match 2D information coefficient `r_I` beyond patient identity (notebook 6b). |

## Outputs

- `results/correlation/` — Correlation matrices per profile-type pair, per patient and pooled.
- `results/distance_metrics/` — Inter- and intra-patient distance tables.
- `results/mAP/` — mAP tables per profile type.
- `results/entropy/` — Per-feature Shannon entropy tables.
- `results/mutual_information/` — 2D–3D mutual information per comparison (whole-profile, per-feature matrix, per-feature summary), plus the combined `all_profile_mi.parquet` and `all_feature_mi_summary.parquet`.
- `results/mutual_information_stats/` — BH-adjusted whole-profile p-values and pairwise Mann-Whitney U results comparing 3D profile types.
- `results/kbet/` — kBET results.
- `results/sparse_cca/` — Sparse CCA canonical scores and feature loadings.
- `figures/correlation/` — Correlation heatmaps, combined into a single PDF (gitignored, regenerate locally).
- `figures/mAP_and_distance_metrics/` — mAP and distance metric plots, combined into PDFs.
- `figures/entropy/` — Shannon entropy violin + boxplots.
- `figures/mutual_information/` — 2D–3D mutual information plots, one multi-page PDF per resolution.
- `figures/kbet/` — kBET result plots.
- `figures/sparse_cca/` — Sparse CCA canonical score scatterplots.
- `figures/entropy_vs_mutual_information/` — Shannon entropy vs. mutual information plots.

## Running

```bash
just twod-vs-threed   # or: bash 2.2d_vs_3d_analysis/run_all_2d_vs_3d_local.sh
```

The runner regenerates `scripts/` from `notebooks/` with `uv run jupyter nbconvert`, then runs every step in numeric order (6b after 6, 7b after 7).
Python steps run in the `uv` environment and R steps in the `uvr` environment, which includes `PMA` (sparse CCA) and `kBET`; see the [root README](../README.md#computational-environment).

## Caching

Every step skips work it has already done. An output is reused only if it exists and was produced from the same code and inputs. The fingerprint covers:

- the step's script, so any edit to the code or its constants triggers a recompute,
- each input file's path, size, and modification time (contents are not hashed, because the 3D profiles are tens of gigabytes).

Each step records the fingerprint of each output it writes in `results/_cache_manifests/<step>.parquet`. Python steps use `utils/src/notebook_init_utils/result_cache.py`. R steps use `utils/r_result_cache.r`.

- Set `RESULTS_CACHE_FORCE=1` to ignore all caches and recompute everything.
- Delete a step's manifest to force that step to recompute.
- Mirrored scripts are regenerated from the notebooks by `run_all_2d_vs_3d_local.sh`, so a notebook edit that is followed by a run also invalidates the cache.
- The first run after adding caching has no manifests, so it recomputes everything once. Old mAP checkpoints in `results/mAP/cache/` are no longer read; they can be deleted.
- Figures that are cached are not redrawn or displayed. Notebooks therefore show no plot for a cached figure.

## Shannon entropy

### Why compute it?
Not all morphological features carry meaningful variation as some are effectively constant across the dataset, even after feature selection.
Computing per-feature entropy helps identify which features are informative and supports downstream feature selection.
It also lets us compare the overall information content of 2D vs. 3D profiles.

### What is Shannon entropy?
Shannon entropy quantifies the uncertainty or unpredictability in a distribution.
It captures both how spread out values are and how evenly they occur across different outcomes.
A distribution where all outcomes are equally likely has maximum entropy, while one concentrated on a single outcome has zero entropy.
Entropy is computed in bits (base-2 log).

For morphological features, this means: a feature with high entropy varies widely across organoids and is likely more informative, while a feature with low entropy is nearly constant across samples and unlikely to help distinguish conditions.

### How is it computed?
Each feature's values are binned into a histogram with 50 bins.
The count in each bin is divided by the total number of samples to create a probability distribution.
Shannon entropy is then computed from this distribution using `scipy.stats.entropy`, which sums `-p * log2(p)` for each bin with nonzero probability.
If values are spread evenly across all bins, entropy is high (maximum ~5.6 bits for 50 bins).
If values are concentrated in just a few bins, entropy is low (near 0 bits).

### Why 50 bins?
There is no single correct method for choosing the number of bins for entropy estimation — it depends on the data.
Common heuristics like the square root rule (`sqrt(n)`) provide a rough starting point but were designed for histogram visualization, not entropy computation.
For ~3000 single-cell profiles, the square root rule gives ~55 bins, which is close to our choice of 50.
50 bins is a practical, round number that provides enough resolution to capture distribution shape in both 2D and 3D profiles, which have different numbers of features.
With 3000 samples and 50 bins, each bin averages ~60 samples, which is sufficient for stable probability estimates.
The number of bins can be adjusted if needed, but the relative entropy rankings across features are expected to remain stable across reasonable bin counts.

### Graphs
Each plot is a violin + boxplot comparing the entropy distributions of 2D and 3D features.
The violin shows the full shape of the distribution, while the boxplot inside shows the median, quartiles, and whiskers.
Individual dots are outlier features with unusually high or low entropy.
Each dot represents a single feature, not a treatment or patient.

## Mutual information

### Why compute it?
Mutual information (MI) measures how much information two variables share.
Here it answers whether 2D and 3D profiles measure the same thing or different things.
High MI means 2D already captures what 3D measures. Low MI means 3D adds information that 2D does not have.

### Pairing 2D and 3D
MI needs paired samples: the same unit measured in 2D and 3D. Every comparison is run at up to four pairing levels:

| Level | Unit | Available for |
|---|---|---|
| `group` | median per patient/tumor × treatment × dose (all replicates pooled) | all stages |
| `well` | median per replicate well | all stages |
| `fov` | median per field of view | organoid normal and fs |
| `object` | single organoids matched by position | organoid normal and fs |

- The `group` level averages away all heterogeneity within a condition. The finer levels keep it.
- For the `object` level, 2D and 3D organoids in the same FOV are paired when each is the other's nearest neighbour and their centres are at most 50 px apart.
  The 2D projections share the pixel grid of the 3D stacks. 2D centres come from the per-patient `4.annotated` files, because the `all_patients` profiles hold normalized centres.
- Single cells are paired at the `group` and `well` levels only. The 2D single-cell profiles have no FOV column, and one projected 2D cell has no unique 3D partner.
- Only matching resolutions and stages are compared. The 2D `agg` stage is compared with both 3D aggregation modes (`from_fs`, `from_norm`).
- `JOIN_KEY_CANDIDATES` lists the column names tried for each key. Numeric keys are formatted before the join (2D dose `1`, 3D dose `1.0`), FOV names are normalized (`C2-1` → `C2_1`), and rows with a missing key are dropped.
- A level is skipped when it has fewer than 10 paired units or no usable features on one side.

### How is it computed?
MI is estimated with the Kraskov–Stögbauer–Grassberger (KSG) k-nearest-neighbour estimator (`k = 3`), not with histogram bins.
The notebook checks the estimator against the exact MI of simulated Gaussian data.

1. **Whole-profile MI.** Each side is reduced to its top `c` principal components (`c` = 2, 5 and 10), and MI is estimated between the two sets of PCs (multivariate KSG, implemented in the notebook).
   For the population MI, the top PCs cannot share more than the full profiles (data processing inequality). The reported estimates have finite-sample bias and variance, so they can lie above or below the population MI.
   At about 290 paired groups, KSG underestimates MI strongly at `c` = 10, so `c` = 2 and 5 are the most reliable.
2. **Nulls.** The 3D rows are shuffled and MI is estimated again, which gives a p-value and a corrected MI (`mi_corrected_bits`). Each null shuffles within different strata:
   - `global`: across all units. Measures any shared information.
   - `patient`: only within the same patient/tumor. Measures shared information beyond patient identity. **This is the main result**, because both modalities separate patients.
   - `condition`: only within the same patient × treatment × dose (`well`, `fov` and `object` levels). Measures shared heterogeneity between replicates.
   - `well`: only within the same well (`fov` and `object` levels).
3. **Missing data.** The whole-profile MI is computed twice: with median imputation, and with complete cases only (no imputation). A result worth reporting should hold under both.
4. **Per-feature MI.** At the `group` level, MI is estimated for every 2D feature × 3D feature pair with scikit-learn's `mutual_info_regression`.
   Each feature's best match in the other modality is tested against the null of the same maximum (the best match of the shuffled feature), with the `patient` null (3D rows shuffled within each patient).
   The p-values are BH-adjusted across features. A feature is **redundant** if its adjusted p-value is below 0.05.

All MI values are in bits. They are also reported as the information coefficient of correlation, `r_I = sqrt(1 - 2^(-2 * MI))`, which runs from 0 (independent) to 1 (same information).

### Outputs
- `all_profile_mi.parquet`: one row per comparison × `level` × `missing_data` × `c` × `null_type`, with `mi_corrected_bits`, `info_correlation`, `p_value` and the explained variance of each side.
- `all_feature_mi_summary.parquet`: one row per feature (`null_type` = `patient`), with its best match in the other modality, `max_mi_bits`, `max_info_correlation`, `p_value`, `q_value` and `redundant`.
- `*_feature_mi_v3.parquet`: the full 2D × 3D MI matrix per comparison, in long format.

The notebook shows progress bars for the comparisons, the permutation nulls and the per-feature matrix.
Each comparison and the combined tables are cached (see [Caching](#caching)), so a rerun only computes comparisons whose inputs or code changed.
To resume an interrupted run without checking fingerprints, set `MI_SKIP_EXISTING=1`. It reuses every output file that exists, so it can return stale results.

### Statistical tests
Notebook 7b runs the tests:
- Whole-profile permutation p-values are Benjamini-Hochberg adjusted within each resolution, level and null.
- 3D profile types are compared on the best-match `r_I` of their features (within-patient null), using pairwise two-sided Mann-Whitney U tests with BH-adjusted p-values.
- Cliff's delta is the effect size, from -1 to 1. A positive value means the column 3D type shares more information with 2D than the row 3D type.

Results are saved in `results/mutual_information_stats/`.

### Caveats
- The `group` and `well` levels describe agreement on aggregated phenotypes. The `object` level covers only the organoids that could be matched.
- KSG is biased downward when MI or dimension is large compared with the number of samples. Compare estimates made with the same `c` and a similar number of paired units.
- Per-feature MI is pairwise. A 3D feature that a combination of 2D features predicts, but no single 2D feature does, is not marked redundant.
- Features within a set are not independent, so per-feature p-values are optimistic. Use Cliff's delta to judge how large a difference is.
- The 2D projections are made from the same 3D image stacks, so some shared information is guaranteed. The more useful signal is how much of 3D is **not** shared.

### Graphs
One PDF per resolution (organoid, single-cell):
- One page per stage: whole-profile `r_I` (5 PCs) against pairing level for each 3D type, beyond patient (solid) and any shared (dashed), with the controls in grey.
- One page per stage: every method against every other, as two matrices (whole-profile `r_I`, and the share of one method's features that another method explains well).
- One page: `r_I` with median imputation against complete cases only.
- Three pages per stage for per-feature MI (within-patient null):
  - Violin + boxplot of how well the closest single 2D feature matches each 3D feature (`r_I`), for every 3D type × 2D projection.
  - Share of features whose closest match in the other profile is stronger than chance (BH-adjusted), in both directions.
    This means *detectably related*, not duplicated: with ~290 paired groups, weak matches can count.
  - Share of features whose closest match has `r_I` ≥ 0.5 (well explained), in both directions. This does not depend on sample size.
  - Each point on the two share pages is one comparison: the share is taken across features, and each feature's MI uses all paired groups.
- One page: the control comparisons, feature by feature.
- Every page has a caption that explains its axes. The pairwise Mann-Whitney tests between 3D types are saved to parquet, not plotted.
