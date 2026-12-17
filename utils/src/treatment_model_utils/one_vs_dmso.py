"""The one-vs-DMSO models of 7.treatment_predictive_model and their cells.

Every model is a binary classifier of one positive class against DMSO:

- ``treatment`` models: one drug at one dose. The drug's other doses are in
  neither class, so they are unseen treatments when the model is tested.
- ``target`` models: every drug and dose with one target / MOA.

Each is trained across all patients (``all_patients``) and once per patient
(``per_patient``). Only patients with cells of both the positive class and DMSO
are used: some drugs were given to a few patients, and the z-depth subsets have
no DMSO cells for some patients. Unmatched cells would let a model separate
patients instead of treatments.

A target with a single drug and dose has the same training cells as that
treatment's model, so the two share one model file.

Scores. Each model is binary, but the models of one task and scope are scored
together, as one multiclass classifier, and by its own probability:

- ``p_predicted``: the share of a group of cells that the task's models call
  the model's class. A cell is called the class whose model gives it the
  highest probability, or DMSO if no model exceeds ``THRESHOLD``. Each cell is
  called by the models that scored it: the all-patient models, or its own
  patient's models. The models are calibrated separately, and a drug's two
  doses compete with each other. No-skill level: the share of every cell the
  model scored (all treatments and DMSO, same patients) that is called the
  model's class, i.e. a random call at the same rate.
- ``mean_probability``: the model's own mean probability of its class on the
  group of cells. No-skill level: its mean probability on DMSO cells of the
  same patients.
"""

import pathlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .profile_sets import PATIENT_COL
from .scoring import THRESHOLD

TREATMENT_COL = "Metadata_Experiment_Treatment"
DOSE_COL = "Metadata_Experiment_Dose"
TARGET_COL = "Metadata_Experiment_Target"
CONTROL = "DMSO"
ONE_VS_DMSO_TASKS = ("treatment", "target")
ALL_PATIENTS = "all_patients"
PER_PATIENT = "per_patient"
# cells each class needs for a model to be trained / for a score to be reported
MIN_TRAIN_CELLS = 10
MIN_TEST_CELLS = 5
MODEL_COLS = ["Metadata_task", "Metadata_model", "Metadata_model_scope"]
# the reported scores of one-vs-DMSO models, and their no-skill levels
MODEL_SCORES = ("mean_probability", "p_predicted")
MODEL_SCORE_COLS = (*MODEL_SCORES, *(f"{score}_no_skill" for score in MODEL_SCORES))
# the class each cell is called by its task's models (or DMSO)
CALLED_COL = "Metadata_called"


def treatment_dose(df: pd.DataFrame) -> pd.Series:
    """Treatment and dose of each cell, e.g. "Trametinib_10.0"."""
    return df[TREATMENT_COL].astype(str) + "_" + df[DOSE_COL].astype(str)


def positive_class(df: pd.DataFrame, task: str) -> pd.Series:
    """The class of each cell in a task: its treatment + dose, or its target."""
    if task == "treatment":
        return treatment_dose(df)
    if task == "target":
        return df[TARGET_COL].astype(str)
    raise ValueError(f"task must be one of {ONE_VS_DMSO_TASKS}, got {task!r}")


@dataclass(frozen=True)
class OneVsDmsoModel:
    """One positive class vs. DMSO, for all patients or for one patient."""

    task: str
    label: str
    scope: str
    patient: str | None
    path: pathlib.Path
    model_type: str = "one_vs_dmso"

    def in_scope(self, df: pd.DataFrame) -> pd.DataFrame:
        """Every cell the model may be tested on (its patient, or all)."""
        return df if self.patient is None else df[df[PATIENT_COL] == self.patient]

    def cells(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """The model's own cells in df and their labels (1 = treated)."""
        return one_vs_dmso_cells(self.in_scope(df), self.task, self.label)


def one_vs_dmso_cells(
    df: pd.DataFrame, task: str, label: str
) -> tuple[pd.DataFrame, np.ndarray]:
    """Cells of one class and DMSO cells, from patients that have both."""
    is_control = df[TREATMENT_COL] == CONTROL
    is_positive = (positive_class(df, task) == label) & ~is_control
    patients = df[PATIENT_COL]
    has_both = patients.isin(patients[is_positive]) & patients.isin(
        patients[is_control]
    )
    keep = (is_positive | is_control) & has_both
    return df[keep], is_positive[keep].to_numpy(dtype=np.float32)


def _file_name(task: str, label: str, scope_name: str) -> str:
    return f"{task}_{re.sub(r'[^A-Za-z0-9.]+', '-', label)}_{scope_name}.pt"


def has_enough_cells(y_fit: np.ndarray, y_test: np.ndarray) -> bool:
    """Whether both classes have enough train and test cells.

    Each class needs ``MIN_TRAIN_CELLS`` train and ``MIN_TEST_CELLS`` test cells.
    """
    return (
        min(y_fit.sum(), (y_fit == 0).sum()) >= MIN_TRAIN_CELLS
        and min(y_test.sum(), (y_test == 0).sum()) >= MIN_TEST_CELLS
    )


def list_one_vs_dmso_models(
    train_df: pd.DataFrame, test_df: pd.DataFrame, model_dir: pathlib.Path
) -> list[OneVsDmsoModel]:
    """Every model with enough cells, all-patient models first.

    A model needs ``MIN_TRAIN_CELLS`` train and ``MIN_TEST_CELLS`` test cells
    in both of its classes.
    """
    # the profiles are wide: only the columns that define the classes are needed
    class_cols = [PATIENT_COL, TREATMENT_COL, DOSE_COL, TARGET_COL]
    train_df, test_df = train_df[class_cols], test_df[class_cols]
    treated_df = train_df[train_df[TREATMENT_COL] != CONTROL]
    models = []
    for patient in (None, *sorted(train_df[PATIENT_COL].unique())):
        scope = ALL_PATIENTS if patient is None else PER_PATIENT
        for task in ONE_VS_DMSO_TASKS:
            for label in sorted(positive_class(treated_df, task).unique()):
                model = OneVsDmsoModel(
                    task=task,
                    label=label,
                    scope=scope,
                    patient=patient,
                    path=model_dir / _file_name(task, label, patient or scope),
                )
                fit_df, y_fit = model.cells(train_df)
                _, y_test = model.cells(test_df)
                if not has_enough_cells(y_fit, y_test):
                    continue
                members = treatment_dose(fit_df[y_fit == 1]).unique()
                if task == "target" and len(members) == 1:
                    shared_name = _file_name("treatment", members[0], patient or scope)
                    model = OneVsDmsoModel(
                        task, label, scope, patient, model_dir / shared_name
                    )
                models.append(model)
    return models


# why a per-patient model exists or not (column Metadata_coverage)
TRAINED = "trained"
NO_CELLS = "no_cells"
TOO_FEW_CELLS = "too_few_cells"


def per_patient_model_coverage(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> pd.DataFrame:
    """Whether each per-patient model was trained: one row per model and patient.

    ``Metadata_coverage`` is ``TRAINED``; ``NO_CELLS`` when the patient has no
    cells of the model's class (it was not given those drugs, or none of its
    cells are left after QC, e.g. after a cytotoxic drug); or
    ``TOO_FEW_CELLS`` when it has some, but too few of either class to train
    or test (see ``has_enough_cells``; also when the patient has no DMSO cells).
    The models are the same as in ``list_one_vs_dmso_models``.
    """
    class_cols = [PATIENT_COL, TREATMENT_COL, DOSE_COL, TARGET_COL]
    train_df, test_df = train_df[class_cols], test_df[class_cols]
    treated_df = train_df[train_df[TREATMENT_COL] != CONTROL]
    rows = []
    for patient in sorted(train_df[PATIENT_COL].unique()):
        patient_train = train_df[train_df[PATIENT_COL] == patient]
        patient_test = test_df[test_df[PATIENT_COL] == patient]
        for task in ONE_VS_DMSO_TASKS:
            for label in sorted(positive_class(treated_df, task).unique()):
                _, y_fit = one_vs_dmso_cells(patient_train, task, label)
                _, y_test = one_vs_dmso_cells(patient_test, task, label)
                n_treated = sum(
                    int(
                        (
                            (positive_class(df, task) == label)
                            & (df[TREATMENT_COL] != CONTROL)
                        ).sum()
                    )
                    for df in (patient_train, patient_test)
                )
                if n_treated == 0:
                    coverage = NO_CELLS
                elif has_enough_cells(y_fit, y_test):
                    coverage = TRAINED
                else:
                    coverage = TOO_FEW_CELLS
                rows.append(
                    {
                        "Metadata_task": task,
                        "Metadata_model": label,
                        "Metadata_model_scope": PER_PATIENT,
                        PATIENT_COL: patient,
                        "n_treated_cells": n_treated,
                        "Metadata_coverage": coverage,
                    }
                )
    return pd.DataFrame(rows)


def ensemble_calls(
    predictions: pd.DataFrame, group_cols: tuple[str, ...] = ()
) -> pd.Series:
    """The class each cell is called by the models of its task and scope.

    ``predictions`` has one row per model and cell (columns ``MODEL_COLS``,
    ``cell_idx`` and ``probability``). A cell is called the label of the model
    with the highest probability, or ``CONTROL`` if no model gives more than
    ``THRESHOLD``. An elastic net without any feature gives every cell exactly
    ``THRESHOLD`` and so calls none. ``group_cols`` are extra columns that separate sets of
    models, e.g. a shuffle number. Returns the call of each row, aligned with
    ``predictions``.
    """
    keys = [*group_cols, "Metadata_task", "Metadata_model_scope", "cell_idx"]
    probability = predictions["probability"].to_numpy()
    # sort so that each cell's most probable model comes first; ties (e.g.
    # several models at 1.0) go to the first label, whatever the row order
    order = np.lexsort(
        [
            predictions["Metadata_model"].to_numpy(),
            -probability,
            *(predictions[col].to_numpy() for col in reversed(keys)),
        ]
    )
    best = predictions.iloc[order].drop_duplicates(keys)
    calls = best[keys].assign(
        **{
            CALLED_COL: best["Metadata_model"]
            .where(best["probability"] > THRESHOLD, CONTROL)
            .to_numpy()
        }
    )
    merged = predictions[keys].merge(calls, on=keys, how="left", validate="many_to_one")
    return pd.Series(merged[CALLED_COL].to_numpy(), index=predictions.index)


def model_scores(
    positive: pd.DataFrame,
    control: pd.DataFrame,
    scored: pd.DataFrame,
    label: str,
    min_cells: int = 1,
) -> dict[str, float]:
    """Scores of one model on one group of cells, keys ``MODEL_SCORE_COLS``.

    Parameters
    ----------
    positive : pandas.DataFrame
        The scored group's cells (columns ``probability`` and ``CALLED_COL``).
    control : pandas.DataFrame
        DMSO cells of the same patients, for the no-skill mean probability.
    scored : pandas.DataFrame
        Every cell the model scored in the same patients, for the no-skill
        share of calls.
    label : str
        The model's class.
    min_cells : int
        Every score is NaN if ``positive`` or ``control`` has fewer cells.
    """
    if min(len(positive), len(control)) < max(min_cells, 1):
        return dict.fromkeys(MODEL_SCORE_COLS, np.nan)
    return {
        "mean_probability": positive["probability"].mean(),
        "p_predicted": (positive[CALLED_COL] == label).mean(),
        "mean_probability_no_skill": control["probability"].mean(),
        "p_predicted_no_skill": (scored[CALLED_COL] == label).mean(),
    }


def model_performance(
    predictions: pd.DataFrame, min_cells: int = 1, group_cols: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Each model's scores on its own class, per patient and patients pooled.

    ``predictions`` has one row per model and cell, with ``CALLED_COL`` from
    ``ensemble_calls``. Only patients with cells of both the model's class
    and DMSO are scored. ``group_cols`` are extra key columns (e.g. a shuffle
    number), kept in the result.
    """
    rows = []
    for keys, preds in predictions.groupby([*group_cols, *MODEL_COLS]):
        key_values = dict(zip([*group_cols, *MODEL_COLS], keys))
        task, label = key_values["Metadata_task"], key_values["Metadata_model"]
        for patient, group in [("pooled", preds), *preds.groupby(PATIENT_COL)]:
            cells, y_true = one_vs_dmso_cells(group, task, label)
            scored = group[group[PATIENT_COL].isin(cells[PATIENT_COL])]
            rows.append(
                {
                    **key_values,
                    PATIENT_COL: patient,
                    "n_test_treated": int(y_true.sum()),
                    "n_test_dmso": int((y_true == 0).sum()),
                    **model_scores(
                        cells[y_true == 1], cells[y_true == 0], scored, label, min_cells
                    ),
                }
            )
    return pd.DataFrame(rows)
