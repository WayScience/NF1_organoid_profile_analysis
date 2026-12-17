# 0. Download data and reset the repo

This module sets up the `data/` directory and can reset the repo for a fresh run.

## Data setup
The image-based profiles are not yet available for public download.
If you would like profiles prior to their public release, please contact us directly.

You receive the profiles as one archive, `data/shippable_dir.zip` (~58 GB).
`scripts/setup_files.py` (paired with `notebooks/setup_files.ipynb`) extracts it into `data/`, so that all users have the same data directory structure.
If the bandicoot share is mounted at `~/mnt/bandicoot`, the archive is read from there.

```bash
just download-data        # extract only if data/profiles_2D or the 3D feature-selected profiles are missing
just download-data true   # always extract, overwriting files in data/
```

The step fails if the archive is not found, or if the profile directories are still missing after extraction.

Without `just`, run `bash 0.download_data/run_setup_files_local.sh [true]`.

## Reset the repo
`zero_out_repo.sh` removes generated output, so that no cached result is reused:

- every `results/` and `figures/` directory below the top level (the top-level `figures/` holds source files and is kept)
- every `logs/` directory, including the top-level `logs/`, and every stray `*.log` file

It skips `.git`, `.venv`, `.uvr` and `data/`.
By default it only lists what it would delete. Pass `true` to delete:

```bash
just clean        # dry run: list only
just clean true   # delete
```

Some `figures/` directories below the top level hold files that are tracked in git (for example `1.EDA/figures/`, `7.treatment_predictive_model/figures/` and `figures/clinical_trial_data_plots/figures/`).
After a delete, restore them with `git checkout -- <path>` or regenerate them.
