#!/usr/bin/env python
# coding: utf-8

# # Train the one-vs-DMSO MLPs
# One binary classifier per positive class, each separating treated cells (label 1) from DMSO cells (label 0):
#
# - **Treatment models**: one per drug **at one dose**. The drug's other doses are left out of training completely (neither treated nor DMSO), so they are unseen when the model is tested.
# - **Target models**: one per target / MOA, with every drug and dose of that target as the positive class.
#
# Both are trained **across all patients** and **once per patient**. Their elastic-net counterparts are trained in `3.train_elastic_net_models.ipynb`.
#
# **Only patients with cells of both classes are used.** Some drugs were given to only a few patients, and the z-depth subsets have no DMSO cells for some patients. With unmatched cells, an all-patient model could score well by telling patients apart.
#
# **Skipped and shared models.** A model needs 10 train and 5 test cells in both classes. A target with a single drug and dose has the same training cells as that treatment's model, so it uses that model's file and is not trained twice.
#
# **Split and tuning.** The module's shared random 70/30 single-cell split (`0.generate_data_splits.ipynb`). Hyperparameters are tuned with Optuna on random-cell CV folds of the model's train cells (ROC AUC), with the same settings as the other binary models (`1.train_binary_mlp_models.ipynb`). Cells of one well are in both train and test, so test scores do not measure generalization to new wells.
#
# **This notebook only trains.** It never loads the features of a test cell; every model is tested on every treatment in `10.evaluate_one_vs_dmso_models.ipynb`.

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
    list_one_vs_dmso_models,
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
model_output_dir = paths["trained_models"] / "one_vs_dmso"
model_results_dir = paths["model_results"]
model_results_dir.mkdir(parents=True, exist_ok=True)
hparam_search_path = model_results_dir / "one_vs_dmso_hparam_search.parquet"

PATIENT_COL = "Metadata_Biology_PatientTumor"
# same settings as the other binary models (1.train_binary_mlp_models)
N_CV_FOLDS = 3
N_TRIALS = 50


# ## Load the train cells and list the models
# Only the labels of the test cells are read, to leave out models that could not be tested.

# In[ ]:


features, cells, _ = load_split_cells(
    pathlib.Path(root_dir), PROFILE_SET, feature_splits=("train",)
)
models = list_one_vs_dmso_models(cells["train"], cells["test"], model_output_dir)
pd.DataFrame(
    {
        "task": [model.task for model in models],
        "scope": [model.scope for model in models],
    }
).value_counts()


# ## Train
# A saved model is reused while it is newer than the split.

# In[ ]:


search_dfs = []
trained_paths = set()  # files written by this run (a target can share one)
searched_paths = set()  # files already recorded below, for the same reason
n_reused = 0
for model in progress_bar(models, desc="One-vs-DMSO models"):
    if model.path in trained_paths or is_cached([model.path], inputs=cache_inputs):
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
        trained_paths.add(model.path)
    if model.path in searched_paths:
        # a target whose class is one treatment and dose shares that model's
        # file; its search is already recorded under the treatment's label
        continue
    searched_paths.add(model.path)
    search_dfs.append(
        saved["hparam_search"].assign(
            Metadata_task=model.task,
            Metadata_model=model.label,
            Metadata_model_scope=model.scope,
            **{PATIENT_COL: model.patient or "all"},
        )
    )
print(f"{len(models)} models, {n_reused} loaded from a saved file")


# ## Save the hyperparameter searches
# One row per model and Optuna trial; `mean_cv_score` is the random-cell CV ROC AUC.

# In[ ]:


if not search_dfs:
    raise ValueError(
        "No one-vs-DMSO models: check the profile set and the cell counts above"
    )
hparam_search_df = pd.concat(search_dfs, ignore_index=True)
hparam_search_df.to_parquet(hparam_search_path, index=False)
hparam_search_df[hparam_search_df["is_best"]].groupby(
    ["Metadata_model_scope", "Metadata_task"]
)[["mean_train_score", "mean_cv_score"]].describe().round(3)
