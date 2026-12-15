"""Leave-one-patient-out versions of the all-patient models.

Every all-patient model is trained again without one patient, and scored on
that patient. This measures how well it works on a patient it has never seen,
which the module's random single-cell split does not: there, every patient has
cells in both train and test.

``Metadata_Biology_PatientTumor`` names a tumor. Two tumors of one patient
(NF0014_T1 and NF0014_T2) are held out together; otherwise the model would
still train on the patient it is tested on.
"""

import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .binary_models import BinaryModel, list_models
from .one_vs_dmso import ALL_PATIENTS, MIN_TEST_CELLS, MIN_TRAIN_CELLS, OneVsDmsoModel
from .profile_sets import PATIENT_COL

LEAVE_ONE_PATIENT_OUT = "leave_one_patient_out"
HELD_OUT_COL = "Metadata_held_out_patient"


def patient_of(tumors: pd.Series) -> pd.Series:
    """Patient of each patient-tumor ID, e.g. "NF0014_T1" -> "NF0014"."""
    return tumors.astype(str).str.replace(r"_T\d+.*$", "", regex=True)


@dataclass(frozen=True)
class LeaveOnePatientOutModel:
    """An all-patient model trained without the cells of ``held_out``."""

    model: BinaryModel | OneVsDmsoModel
    held_out: str
    path: pathlib.Path

    def fit_cells(self, train_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Train cells of every other patient, and their labels."""
        others = train_df[patient_of(train_df[PATIENT_COL]) != self.held_out]
        return self.model.cells(others)

    def held_out_cells(self, df: pd.DataFrame) -> pd.DataFrame:
        """Every cell of the held-out patient, whatever its treatment."""
        return df[patient_of(df[PATIENT_COL]) == self.held_out]


def list_leave_one_patient_out_models(
    train_df: pd.DataFrame, test_df: pd.DataFrame, trained_models_dir: pathlib.Path
) -> list[LeaveOnePatientOutModel]:
    """Every all-patient model x held-out patient with enough cells.

    The other patients need ``MIN_TRAIN_CELLS`` train cells of both classes,
    and a tumor of the held-out patient ``MIN_TEST_CELLS`` test cells of both.
    Only the labels of the test cells are used.
    """
    out_dir = trained_models_dir / LEAVE_ONE_PATIENT_OUT
    models = []
    for model in list_models(train_df, test_df, trained_models_dir):
        if model.scope != ALL_PATIENTS:
            continue
        test_cells, y_test = model.cells(test_df)
        counts = (
            pd.crosstab(test_cells[PATIENT_COL], y_test)
            .reindex(columns=[0, 1], fill_value=0)
            .min(axis=1)
        )
        tumors = counts.index[counts >= MIN_TEST_CELLS].to_series()
        for held_out in sorted(patient_of(tumors).unique()):
            file_name = f"{model.path.stem}_without_{held_out}.pt"
            candidate = LeaveOnePatientOutModel(
                model, held_out, out_dir / model.path.parent.name / file_name
            )
            _, y_fit = candidate.fit_cells(train_df)
            if min(y_fit.sum(), (y_fit == 0).sum()) >= MIN_TRAIN_CELLS:
                models.append(candidate)
    return models
