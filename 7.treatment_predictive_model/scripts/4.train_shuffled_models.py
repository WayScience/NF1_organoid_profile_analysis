#!/usr/bin/env python
# coding: utf-8

# # Train shuffled-feature baselines for every model
# Each classifier of this module, MLP and elastic net, is refit on shuffled features, to show how well it scores when the features carry no information about the label. A real model is only informative as far as it beats its shuffled version.
#
# - **Shuffle.** Every feature is permuted separately across cells with NumPy (`Generator.permutation`; `treatment_model_utils.permute_features`). Labels stay in place. Each feature keeps its distribution, but loses its link to the label and to the other features.
# - **Only the model's own training cells are shuffled among themselves.** A per-patient model is shuffled within its patient, an all-patient model across its patients, and always only among the treatments it compares (e.g. one drug at one dose and DMSO).
# - **Hyperparameters** (and the number of epochs of an MLP) are those tuned for the matching real model; they are not tuned again.
# - **`N_SHUFFLES` shuffles per model**, each with its own seed. Both model families see the same permutations.
#
# Models covered: the cytotoxic and MEKi models and the one-vs-DMSO models of every treatment and target, in both scopes and both families (`1`, `2`, `3`).
#
# **This notebook only trains.** It never loads the features of a test cell; the saved models are scored on the real models' test cells in `14.evaluate_shuffled_models.ipynb`.

# In[ ]:


import pathlib

import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    MODEL_FAMILIES,
    fit_shuffled_models,
    get_profile_set,
    is_cached,
    list_models,
    load_model,
    load_split_cells,
    profile_set_paths,
    save_shuffled_models,
    shuffled_path,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

family_paths = {
    family: profile_set_paths(pathlib.Path(root_dir), PROFILE_SET, family)
    for family in MODEL_FAMILIES
}
split_idx_path = family_paths["mlp"]["split_idx"].resolve(strict=True)
# a model is stale when its split or its profiles changed: the split file
# keeps its modification time when the stratification is unchanged
cache_inputs = [split_idx_path, family_paths["mlp"]["profiles"].resolve(strict=True)]

N_SHUFFLES = 5
SEED = 0


# ## Load the train cells

# In[ ]:


features, cells, _ = load_split_cells(
    pathlib.Path(root_dir), PROFILE_SET, feature_splits=("train",)
)


# ## Refit every model on shuffled features
# Saved shuffled models are reused while they are newer than the split and their real model.

# In[ ]:


counts = []
for family, paths in family_paths.items():
    models = list_models(cells["train"], cells["test"], paths["trained_models"])
    # a target with one treatment shares that treatment's model file; sharing a
    # file means the same training cells, so either model gives the same shuffles
    models_by_path = {model.path: model for model in models}
    n_reused = 0
    for path, model in progress_bar(models_by_path.items(), desc=f"Shuffled {family}"):
        output_path = shuffled_path(model, paths["shuffled_models"])
        if is_cached([output_path], inputs=[*cache_inputs, path]):
            n_reused += 1
            continue
        fit_df, y_fit = model.cells(cells["train"])
        shuffled = fit_shuffled_models(
            load_model(path.resolve(strict=True))["model"][-1],
            features["train"][fit_df.index],
            y_fit,
            n_shuffles=N_SHUFFLES,
            seed=SEED,
        )
        save_shuffled_models(shuffled, output_path)
    counts.append(
        {"family": family, "model files": len(models_by_path), "reused": n_reused}
    )
pd.DataFrame(counts)
