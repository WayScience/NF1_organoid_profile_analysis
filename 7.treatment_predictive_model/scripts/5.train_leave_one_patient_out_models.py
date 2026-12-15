#!/usr/bin/env python
# coding: utf-8

# # Train the all-patient models without one patient
# Trains every all-patient model (`cytotoxic`, `meki`, and the treatment + dose and target models) again without one patient, for every patient and both model families. `15.evaluate_leave_one_patient_out.ipynb` scores each model on the patient it never saw.
#
# **Why.** The module's random split has cells of every patient in both train and test, so its test scores say how well a model recognizes new *cells* of *known* patients. Leaving a patient out says how well it works on a *new patient*.
#
# **What is left out.** Every train cell of the patient, also during tuning: the hyperparameters are chosen again without the patient, in the same random-cell cross-validation as the other models. NF0014_T1 and NF0014_T2 are two tumors of one patient and are left out together. The profiles themselves were normalized, and their features selected, before this module and with every patient.
#
# **Which models.** The other patients need at least 10 train cells of both classes, and a tumor of the patient that is left out at least 5 test cells of both. A few drugs were given to two patients only, so their models train on a single patient.
#
# **This notebook only trains.** Only the labels of the test cells are read, to leave out models that could not be tested.

# In[ ]:


import pathlib

import numpy as np
import pandas as pd
from notebook_init_utils import init_notebook
from tqdm import tqdm
from tqdm.notebook import tqdm as tqdm_notebook
from treatment_model_utils import (
    HELD_OUT_COL,
    LEAVE_ONE_PATIENT_OUT,
    MODEL_FAMILIES,
    get_profile_set,
    is_cached,
    list_leave_one_patient_out_models,
    load_model,
    load_split_cells,
    profile_set_paths,
    save_model,
    tune_elastic_net,
    tune_mlp,
)

root_dir, in_notebook = init_notebook()
root_dir = pathlib.Path(root_dir)
progress_bar = tqdm_notebook if in_notebook else tqdm


# In[ ]:


# profile (featurization) set to run - set TREATMENT_MODEL_PROFILE_SET to
# override; defaults to the 3D ZEDProfiler single-cell profiles (Figure 5)
PROFILE_SET = get_profile_set()
print(f"Profile set: {PROFILE_SET}")

family_paths = {
    family: profile_set_paths(root_dir, PROFILE_SET, family)
    for family in MODEL_FAMILIES
}
split_idx_path = family_paths["mlp"]["split_idx"].resolve(strict=True)
# a model is stale when its split or its profiles changed: the split file
# keeps its modification time when the stratification is unchanged
cache_inputs = [split_idx_path, family_paths["mlp"]["profiles"].resolve(strict=True)]
hparam_search_paths = {
    family: paths["model_results"] / f"{LEAVE_ONE_PATIENT_OUT}_hparam_search.parquet"
    for family, paths in family_paths.items()
}

PATIENT_COL = "Metadata_Biology_PatientTumor"
# same settings as the other models (1-3)
N_CV_FOLDS = 3
TUNERS = {
    "mlp": (tune_mlp, {"n_trials": 50}),
    "elastic_net": (tune_elastic_net, {}),
}


# ## Train
# A saved model is reused while it is newer than the split.

# In[ ]:


features, cells, _ = load_split_cells(root_dir, PROFILE_SET, feature_splits=("train",))

for family, (tune, settings) in TUNERS.items():
    models = list_leave_one_patient_out_models(
        cells["train"], cells["test"], family_paths[family]["trained_models"]
    )
    search_dfs = []
    trained_paths = set()  # files written by this run (a target can share one)
    searched_paths = set()  # files already recorded below, for the same reason
    n_reused = 0
    for model in progress_bar(models, desc=f"Leave one patient out, {family}"):
        fit_df, y_fit = model.fit_cells(cells["train"])
        if model.path in trained_paths or is_cached([model.path], inputs=cache_inputs):
            saved = load_model(model.path)
            n_reused += 1
        else:
            pipeline, trials_df = tune(
                features["train"][fit_df.index],
                y_fit,
                # random-cell CV: every cell is its own group
                groups=np.arange(len(fit_df)),
                scoring="roc_auc",
                n_splits=N_CV_FOLDS,
                **settings,
            )
            saved = {"model": pipeline, "hparam_search": trials_df}
            save_model(saved, model.path)
            trained_paths.add(model.path)
        if model.path in searched_paths:
            # a target whose class is one treatment and dose shares that
            # model's file; its search is recorded under the treatment's label
            continue
        searched_paths.add(model.path)
        search_dfs.append(
            saved["hparam_search"].assign(
                Metadata_task=model.model.task,
                Metadata_model=model.model.label,
                Metadata_model_scope=LEAVE_ONE_PATIENT_OUT,
                n_train_cells=len(fit_df),
                n_train_tumors=fit_df[PATIENT_COL].nunique(),
                **{HELD_OUT_COL: model.held_out},
            )
        )
    if not search_dfs:
        raise ValueError(
            f"No {family} models to leave a patient out of: a sparse profile set "
            "can have too few cells in the other patients"
        )
    pd.concat(search_dfs, ignore_index=True).to_parquet(
        hparam_search_paths[family], index=False
    )
    print(f"{family}: {len(models)} models, {n_reused} loaded from a saved file")
