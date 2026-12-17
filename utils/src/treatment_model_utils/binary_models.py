"""The cytotoxic / MEKi vs. DMSO models, and the list of every model.

Two tasks compare reference treatments with DMSO:

- ``cytotoxic``: Staurosporine and Digoxin.
- ``meki``: the four MEK1/2 inhibitors, both doses.

Each has one model across all patients (``all_patients``) and one per patient
(``per_patient``). The one-vs-DMSO models are in ``one_vs_dmso``.
"""

import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .one_vs_dmso import (
    ALL_PATIENTS,
    PER_PATIENT,
    TREATMENT_COL,
    OneVsDmsoModel,
    list_one_vs_dmso_models,
)
from .profile_sets import PATIENT_COL

# each task maps the treatments it trains on to 0 (DMSO) or 1 (treated); every
# other treatment is left out of training and only scored at inference
BINARY_TASKS = {
    "cytotoxic": {"DMSO": 0, "Staurosporine": 1, "Digoxin": 1},
    "meki": {
        "DMSO": 0,
        "Binimetinib": 1,
        "Mirdametinib": 1,
        "Selumetinib": 1,
        "Trametinib": 1,
    },
}
# train cells each class needs, so that cross-validation can hold one out
MIN_BINARY_TRAIN_CELLS = 2


@dataclass(frozen=True)
class BinaryModel:
    """A cytotoxic or MEKi vs. DMSO model, for all patients or for one."""

    task: str
    scope: str
    patient: str | None
    path: pathlib.Path
    model_type: str = "binary"

    @property
    def label(self) -> str:
        return self.task

    def in_scope(self, df: pd.DataFrame) -> pd.DataFrame:
        """Every cell the model may be tested on (its patient, or all)."""
        return df if self.patient is None else df[df[PATIENT_COL] == self.patient]

    def cells(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """The model's own cells in df and their labels (1 = treated)."""
        labels = BINARY_TASKS[self.task]
        cells = self.in_scope(df)
        cells = cells[cells[TREATMENT_COL].isin(labels)]
        return cells, cells[TREATMENT_COL].map(labels).to_numpy(dtype=np.float32)


def list_binary_models(
    train_df: pd.DataFrame, test_df: pd.DataFrame, model_dir: pathlib.Path
) -> list[BinaryModel]:
    """Every cytotoxic / MEKi model with enough cells, all-patient models first.

    A model needs ``MIN_BINARY_TRAIN_CELLS`` train cells and a test cell of
    both classes.
    """
    models = []
    for patient in (None, *sorted(train_df[PATIENT_COL].unique())):
        scope = ALL_PATIENTS if patient is None else PER_PATIENT
        for task in BINARY_TASKS:
            model = BinaryModel(
                task, scope, patient, model_dir / f"binary_{task}_{patient or scope}.pt"
            )
            counts = [
                np.bincount(model.cells(df)[1].astype(int), minlength=2).min()
                for df in (train_df, test_df)
            ]
            if counts[0] >= MIN_BINARY_TRAIN_CELLS and counts[1] >= 1:
                models.append(model)
    return models


def list_models(
    train_df: pd.DataFrame, test_df: pd.DataFrame, trained_models_dir: pathlib.Path
) -> list[BinaryModel | OneVsDmsoModel]:
    """Every model of a profile set and model family.

    Only the labels of the test cells are used, to leave out models that could
    not be tested.
    """
    return [
        *list_binary_models(train_df, test_df, trained_models_dir / "binary"),
        *list_one_vs_dmso_models(train_df, test_df, trained_models_dir / "one_vs_dmso"),
    ]


def shuffled_path(
    model: BinaryModel | OneVsDmsoModel, shuffled_models_dir: pathlib.Path
) -> pathlib.Path:
    """File of a model's shuffled-feature versions (same name as the model's)."""
    return shuffled_models_dir / model.path.parent.name / model.path.name
