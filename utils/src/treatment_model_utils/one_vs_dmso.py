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
"""

import pathlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .profile_sets import PATIENT_COL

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
                if (
                    min(y_fit.sum(), (y_fit == 0).sum()) < MIN_TRAIN_CELLS
                    or min(y_test.sum(), (y_test == 0).sum()) < MIN_TEST_CELLS
                ):
                    continue
                members = treatment_dose(fit_df[y_fit == 1]).unique()
                if task == "target" and len(members) == 1:
                    shared_name = _file_name("treatment", members[0], patient or scope)
                    model = OneVsDmsoModel(
                        task, label, scope, patient, model_dir / shared_name
                    )
                models.append(model)
    return models
