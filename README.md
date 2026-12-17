# NF1_organoid_profile_analysis
This repo contains analysis code of profiles generated in multiple image-based profiling repos.

- 3D image-based profiles of NF1 organoids were generated from: [NF1 3D Organoid profiling pipeline](https://github.com/WayScience/NF1_3D_organoid_profiling_pipeline)
- 2D image-based profiles of NF1 organoids were generated from: [NF1 2D organoid profiling pipeline](https://github.com/WayScience/NF1_2D_organoid_profiling_pipeline)
- Cell types will be predicted using: [Cell type prediction in NF1 organoids](https://github.com/WayScience/NF1_organoid_cell_segmentation)

## Repo modules
- `0.download_data`: Extract the profile archive into `data/`, and reset the repo for a fresh run (see [`0.download_data/README.md`](0.download_data/README.md))
- `1.EDA`: Exploratory data analysis of image-based profiles (see [`1.EDA/README.md`](1.EDA/README.md))
- `2.2d_vs_3d_analysis`: Comparison of 2D and 3D profiles (patient correlation, mAP, Shannon entropy, mutual information, kBET, sparse CCA) (see [`2.2d_vs_3d_analysis/README.md`](2.2d_vs_3d_analysis/README.md))
- `3.viability_prediction_models`: Viability prediction models trained on the profiles
- `4.linear_modeling`: Per-patient linear models of every feature on treatment plus count and technical covariates, and the variance, variate-importance and hit analyses built on them (see [`4.linear_modeling/README.md`](4.linear_modeling/README.md))
- `5.differential_analysis`: Treatment vs. DMSO contrasts for morphology and viability, plate-position checks and MEK inhibitor signatures (see [`5.differential_analysis/README.md`](5.differential_analysis/README.md))
- `6.technical_platemap_analysis`: Plate layout QC (PCs and counts per well, PCs vs. Z) and tests for well-position effects
- `7.treatment_predictive_model`: MLP classifiers: per-patient DMSO vs. staurosporine, and global treatment + dose and target classifiers
- `figures`: Assembled manuscript figures, the drugs figure and the clinical-trial context plots (see [`figures/clinical_trial_data_plots/README.md`](figures/clinical_trial_data_plots/README.md))
- `interactive_dashboard`: Interactive Streamlit app to explore the results of the modules above (see [`interactive_dashboard/README.md`](interactive_dashboard/README.md))

## Computational environment
Notebooks in this repo are split between Python and R, each managed by a separate environment.

### System prerequisite: Poppler
Figure generation requires [Poppler](https://poppler.freedesktop.org/), which `uv_setup.sh` does not install.
Install it before generating any figures. The R plotting code calls two of its command-line utilities, which must be on your `PATH`:

- `pdftoppm`: renders PDF pages as images for the assembled figures (e.g. `figures/assembled_figure_2`)
- `pdfunite`: combines single-page PDFs into multi-page figures (`save_plots_pdf()` in `utils/r_plot_funcs.r`)

```bash
sudo apt install poppler-utils  # Debian/Ubuntu
brew install poppler            # macOS
```

Check that both are available:

```bash
command -v pdftoppm pdfunite
```

### Python (uv) and R (uvr) setup
Python notebooks use a `uv`-managed virtual environment defined in `pyproject.toml`/`uv.lock`.

```bash
source uv_setup.sh
```

This creates `.venv` and registers a `python3` Jupyter kernel.
Select this kernel when running the Python notebooks.

This also creates a `.uvr` directory for the R environment.

For more about uv and uvr, see:
- [uv documentation](https://github.com/astral-sh/uv)
- [uvr documentation](https://github.com/nbafrank/uvr)
### R (uvr)
R notebooks use a `uvr`-managed R library defined in `uvr.toml`/`uvr.lock` (R `>=4.4.3`, set by `r_version`).
`uv_setup.sh` also sets this up: it runs `uvr sync` to install the packages into `.uvr/library`, checks the uvr-managed R against `r_version`, and registers an IRkernel Jupyter kernel named after the `uvr.toml` project (`NF1_organoid_profile_analysis`) that runs that R with the project library.
Select this kernel when running the R notebooks.

R scripts run in the same environment with `uvr run`:

```bash
uvr run 4.linear_modeling/scripts/6.plot_variate_importance.r
```

Add a package with `uvr add <package>` so it is recorded in `uvr.toml` and `uvr.lock`.

### R (mamba, older modules)
The run scripts of every module, `1.EDA` and `2.2d_vs_3d_analysis` included, now run all R steps with `uvr run`.
The R notebooks in `1.EDA` and `2.2d_vs_3d_analysis` were first run with the mamba environment in `environments/r_env.yml` (`mamba env create -f environments/r_env.yml`) and a generic `ir` kernel.

## Running the analysis repo
Ensure that the data are acquired prior.
Ensure that Poppler is installed (see [System prerequisite: Poppler](#system-prerequisite-poppler)); figure generation fails without it.
The data zip once downloaded will be extracted and placed in the `data/` directory.
data file: `data/shippable_dir.zip` should be present.

Then run:
```shell
just all
```

`just all` runs every module in pipeline order and writes the full output to `logs/all_<timestamp>.log`.
`just all-clean` first deletes generated output (see [Resetting the repo](#resetting-the-repo)) and then does the same, logging to `logs/all_clean_<timestamp>.log`.
Each module also has its own recipe (run `just --list`):

| Recipe | Module |
|---|---|
| `just setup` | `uv_setup.sh` (Python and R environments) |
| `just download-data` | `0.download_data` |
| `just eda` | `1.EDA` |
| `just twod-vs-threed` | `2.2d_vs_3d_analysis` |
| `just viability` | `3.viability_prediction_models` |
| `just linear-modeling` | `4.linear_modeling` |
| `just differential-analysis` | `5.differential_analysis` |
| `just platemap-analysis` | `6.technical_platemap_analysis` |
| `just treatment-prediction` | `7.treatment_predictive_model` |
| `just assembled_figures` | `figures/run_all_figure_assembly.sh` |
| `just update-app` | stage the results for `interactive_dashboard` and upload them to its HF bucket (needs `HF_TOKEN`) |

## Resetting the repo
To force a fresh run with no cached output, remove the generated files with `0.download_data/zero_out_repo.sh` (or `just clean`).
The script removes:
- every `results/` and `figures/` directory below the top level (the top-level `figures/` holds source files and is kept)
- every `logs/` directory, including the top-level `logs/`, and every stray `*.log` file

It skips `.git`, `.venv`, `.uvr` and `data/`.

By default the script only lists what it would delete. Pass `true` to delete:

```shell
just clean        # dry run: list only
just clean true   # delete
```

`just all-clean` deletes these files first and then runs the full pipeline.
