#!/usr/bin/env python
# coding: utf-8

# # Train the elastic nets
# Every MLP of this module (`1.train_binary_mlp_models.ipynb`, `2.train_one_vs_dmso_mlp_models.ipynb`) has an elastic-net counterpart, trained on the same cells: the cytotoxic and MEKi models and the one-vs-DMSO models of every treatment + dose and target, per patient and across all patients.
#
# An elastic net is a linear model. It cannot use interactions between features, but its coefficients show **which features** separate treated from DMSO cells, and its L1 penalty sets most of them to zero. The coefficients are collected in `17.calculate_feature_importances.ipynb`. How much of the signal a linear model captures is measured in `30.compile_model_family_comparison.ipynb`.
#
# - **Model** (`treatment_model_utils.elastic_net`): logistic regression with a class-balanced loss, like the MLPs, and an L1 + L2 penalty, fit with scikit-learn's `LogisticRegression` (`saga` solver) on the CPU, one parallel job per CV fold and penalty.
# - **Scaling.** Features are z-scored on the model's own train cells (again in every fold), so that every feature is penalized alike and coefficients can be compared: log-odds of "treated" per SD of the feature.
# - **Tuning.** `alpha` (20 strengths, from just below the one that removes every feature down to 0.001 of it) and `l1_ratio` (0.1, 0.5, 0.9, 1) are chosen by the ROC AUC of the same random-cell CV folds as the MLPs. The best penalty is refit on all of the model's train cells. A penalty whose solver did not converge in every fold is not chosen.
# - **Stability.** The coefficients of the CV folds at the chosen penalty are saved with the model.
#
# **This notebook only trains.** It never loads the features of a test cell; the elastic nets are scored by the same notebooks as the MLPs, with `TREATMENT_MODEL_FAMILY=elastic_net`.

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
    list_models,
    load_model,
    load_split_cells,
    profile_set_paths,
    save_model,
    tune_elastic_net,
)

root_dir, in_notebook = init_notebook()
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

paths = profile_set_paths(pathlib.Path(root_dir), PROFILE_SET, "elastic_net")
split_idx_path = paths["split_idx"].resolve(strict=True)
# a model is stale when its split or its profiles changed: the split file
# keeps its modification time when the stratification is unchanged
cache_inputs = [split_idx_path, paths["profiles"].resolve(strict=True)]
model_results_dir = paths["model_results"]
model_results_dir.mkdir(parents=True, exist_ok=True)
# one table per kind of model, named like the MLPs' tables
hparam_search_paths = {
    model_type: model_results_dir / f"{model_type}_hparam_search.parquet"
    for model_type in ("binary", "one_vs_dmso")
}

PATIENT_COL = "Metadata_Biology_PatientTumor"
# same folds as the MLPs
N_CV_FOLDS = 3


# ## Load the train cells and list the models
# The same models as the MLPs. Only the labels of the test cells are read.

# In[ ]:


features, cells, feature_cols = load_split_cells(
    pathlib.Path(root_dir), PROFILE_SET, feature_splits=("train",)
)
models = list_models(cells["train"], cells["test"], paths["trained_models"])
pd.DataFrame(
    {
        "type": [model.model_type for model in models],
        "task": [model.task for model in models],
        "scope": [model.scope for model in models],
    }
).value_counts()


# ## Train
# A saved model is reused while it is newer than the split.

# In[ ]:


search_dfs = {model_type: [] for model_type in hparam_search_paths}
trained_paths = set()  # files written by this run (a target can share one)
searched_paths = set()  # files already recorded below, for the same reason
n_reused = 0
for model in progress_bar(models, desc="Elastic nets"):
    if model.path in trained_paths or is_cached([model.path], inputs=cache_inputs):
        saved = load_model(model.path)
        n_reused += 1
    else:
        fit_df, y_fit = model.cells(cells["train"])
        pipeline, trials_df = tune_elastic_net(
            features["train"][fit_df.index],
            y_fit,
            # random-cell CV: every cell is its own group
            groups=np.arange(len(fit_df)),
            scoring="roc_auc",
            n_splits=N_CV_FOLDS,
        )
        saved = {"model": pipeline, "hparam_search": trials_df}
        save_model(saved, model.path)
        trained_paths.add(model.path)
    elastic_net = saved["model"][-1]
    if model.path in searched_paths:
        # a target whose class is one treatment and dose shares that model's
        # file; its search is already recorded under the treatment's label
        continue
    searched_paths.add(model.path)
    search_dfs[model.model_type].append(
        saved["hparam_search"].assign(
            refit_converged=elastic_net.converged_,
            refit_n_selected=int((elastic_net.coef_ != 0).sum()),
            Metadata_task=model.task,
            Metadata_model=model.label,
            Metadata_model_scope=model.scope,
            **{PATIENT_COL: model.patient or "all"},
        )
    )
print(
    f"Reused {n_reused} of {len(models)} models "
    "(set TREATMENT_MODEL_FORCE_RERUN=1 to retrain)"
)


# ## Save the tuning results
# One row per model x penalty: mean train and random-cell CV ROC AUC, and the mean number of features with a nonzero coefficient.

# In[ ]:


if not any(search_dfs.values()):
    raise ValueError("No elastic nets: check the profile set and the cell counts")
for model_type, path in hparam_search_paths.items():
    pd.concat(search_dfs[model_type], ignore_index=True).to_parquet(path, index=False)

hparam_search_df = pd.concat(
    [df for dfs in search_dfs.values() for df in dfs], ignore_index=True
)
best_df = hparam_search_df[hparam_search_df["is_best"]]
print(
    f"{(~hparam_search_df['converged']).mean():.1%} of the penalties did not converge"
)
print(f"{(~best_df['refit_converged']).sum()} final models did not converge")
best_df.groupby(["Metadata_task", "Metadata_model_scope"])[
    ["mean_train_score", "mean_cv_score", "l1_ratio", "refit_n_selected"]
].median()
