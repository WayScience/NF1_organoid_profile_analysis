"""Scores of the treated-vs-DMSO classifiers of 7.treatment_predictive_model.

Reported scores are PR AUC (computed as average precision) and the F1 of the
positive (treated) class at a probability threshold of 0.5.

Neither has a fixed chance level: both rise with the fraction of positive cells.
Each is therefore saved with its no-skill level, the score of a classifier that
gives every cell the same probability and calls every cell positive. For a
positive fraction p that is p (PR AUC) and 2p / (1 + p) (F1).
"""

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

THRESHOLD = 0.5

# the reported scores; statistics and rankings are computed for each
SCORES = ("average_precision", "f1")
SCORE_COLS = (*SCORES, *(f"{score}_no_skill" for score in SCORES), "balanced_accuracy")


def binary_scores(y_true, probability, min_cells: int = 1) -> dict[str, float]:
    """Scores of one group of cells, as a dict with the keys ``SCORE_COLS``.

    Parameters
    ----------
    y_true : array-like
        1 for positive (treated) cells, 0 for negative cells.
    probability : array-like
        Predicted probability of the positive class.
    min_cells : int
        Every score is NaN if either class has fewer cells than this.
    """
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(probability)
    n_positive = int(y_true.sum())
    if min(n_positive, len(y_true) - n_positive) < max(min_cells, 1):
        return dict.fromkeys(SCORE_COLS, np.nan)
    predicted = (probability >= THRESHOLD).astype(int)
    positive_fraction = n_positive / len(y_true)
    return {
        "average_precision": average_precision_score(y_true, probability),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "average_precision_no_skill": positive_fraction,
        "f1_no_skill": 2 * positive_fraction / (1 + positive_fraction),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
    }
