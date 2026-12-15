#!/usr/bin/env python
# coding: utf-8

# # Train the cytotoxic and MEKi MLPs
# Binary classifiers that score how much a cell's morphological profile resembles a reference phenotype, relative to DMSO (negative control). Two tasks:
#
# - **`cytotoxic`**: DMSO (0) vs. the cytotoxic controls Staurosporine and Digoxin (1).
# - **`meki`**: DMSO (0) vs. the MEK1/2 inhibitors Binimetinib, Mirdametinib, Selumetinib, and Trametinib (1), both doses.
#
# Each task has one model **per patient**, since patients are expected to differ in their baseline (DMSO) and treatment-response morphology, and one model **across all patients**. `12.compile_scope_comparison.ipynb` compares the two scopes.
#
# Each model is a scikit-learn `Pipeline` with one `TorchMLPClassifier` step (`treatment_model_utils.mlp`): a multilayer perceptron (fully connected neural network) trained in PyTorch on the GPU. Features are not re-scaled - every profile set is already normalized. Its hyperparameters (number of hidden layers, first-layer width, dropout, batch norm, activation, optimizer, learning rate, SGD momentum, weight decay, batch size) are tuned with Optuna (seeded TPE sampler with a median pruner). Every model trains for up to 1000 epochs on a cosine learning-rate schedule and stops early on held-out inner validation cells. Each trial is scored by cross-validation on random train cells, and the best trial is refit on all of them.
#
# **This notebook only trains.** It never loads the features of a test cell; models are scored in `6.evaluate_binary_models.ipynb` and applied to every treatment in `8.infer_binary_models.ipynb`. The split (`0.generate_data_splits.ipynb`) is a random 70/30 single-cell split: cells of one well are in several folds and in both train and test, so scores do not measure generalization to new wells.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    get_profile_set,
    is_cached,
    list_binary_models,
    load_model,
    load_split_cells,
    profile_set_paths,
    save_model,
    tune_mlp,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET, "mlp")
split_idx_path = paths["split_idx"].resolve(strict=True)
# a model is stale when its split or its profiles changed: the split file
# keeps its modification time when the stratification is unchanged
cache_inputs = [split_idx_path, paths["profiles"].resolve(strict=True)]
model_dir = paths["trained_models"] / "binary"
model_results_dir = paths["model_results"]
model_results_dir.mkdir(parents=True, exist_ok=True)
hparam_search_path = model_results_dir / "binary_hparam_search.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
# random-cell CV folds per Optuna trial
N_CV_FOLDS = 3
N_TRIALS = 50


# ## Load the train cells and list the models
# A model needs 2 train cells and a test cell of both classes. Only the labels of the test cells are read.

# In[ ]:


features, cells, feature_cols = load_split_cells(
    pathlib.Path(root_dir), PROFILE_SET, feature_splits=("train",)
)
models = list_binary_models(cells["train"], cells["test"], model_dir)
print(
    f"{len(models)} models, {len(cells['train'])} train cells, {len(feature_cols)} features"
)


# ## Train
# A saved model is reused while it is newer than the split.

# In[ ]:


search_dfs = []
n_reused = 0
for model in progress_bar(models, desc="Binary MLPs"):
    if is_cached([model.path], inputs=cache_inputs):
        saved = load_model(model.path)
        n_reused += 1
    else:
        fit_df, y_fit = model.cells(cells["train"])
        pipeline, trials_df = tune_mlp(
            features["train"][fit_df.index],
            y_fit,
            # random-cell CV: every cell is its own group
            groups=np.arange(len(fit_df)),
            scoring="roc_auc",
            n_splits=N_CV_FOLDS,
            n_trials=N_TRIALS,
        )
        saved = {"model": pipeline, "hparam_search": trials_df}
        save_model(saved, model.path)
    search_dfs.append(
        saved["hparam_search"].assign(
            Metadata_task=model.task,
            Metadata_model_scope=model.scope,
            **{PATIENT_COL: model.patient or "all"},
        )
    )
print(
    f"Reused {n_reused} of {len(models)} models "
    "(set TREATMENT_MODEL_FORCE_RERUN=1 to retrain)"
)


# ## Save the hyperparameter search results
# One row per model x Optuna trial: hyperparameters and mean train and random-cell CV ROC AUC.

# In[ ]:


if not search_dfs:
    raise ValueError(
        "No binary models: check the profile set and the cell counts above"
    )
hparam_search_df = pd.concat(search_dfs, ignore_index=True)
hparam_search_df.to_parquet(hparam_search_path, index=False)
hparam_search_df[hparam_search_df["is_best"]].groupby(
    ["Metadata_task", "Metadata_model_scope"]
)[["mean_train_score", "mean_cv_score"]].median()
