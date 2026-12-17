"""Skip re-training models / re-scoring cells whose saved outputs are current.

A step's outputs count as cached when every output file exists and is at least
as new as every input it was built from (e.g. a trained model is current if it
is newer than the split it was trained on; saved predictions are current if
they are newer than the models that made them). Set the
``TREATMENT_MODEL_FORCE_RERUN`` environment variable to ``1`` to ignore the
cache and recompute everything.
"""

import os
import pathlib
from collections.abc import Iterable

import pandas as pd

FORCE_RERUN_ENV_VAR = "TREATMENT_MODEL_FORCE_RERUN"


def force_rerun() -> bool:
    """Whether the cache is disabled via ``TREATMENT_MODEL_FORCE_RERUN``."""
    return os.environ.get(FORCE_RERUN_ENV_VAR, "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def is_cached(
    outputs: Iterable[pathlib.Path], inputs: Iterable[pathlib.Path] = ()
) -> bool:
    """True if every output exists and is no older than every existing input.

    Parameters
    ----------
    outputs : iterable of pathlib.Path
        Files the step writes. All must exist for the step to be cached.
    inputs : iterable of pathlib.Path
        Files the outputs were derived from. If any is newer than the oldest
        output, the outputs are stale and the step must be rerun.
    """
    if force_rerun():
        return False
    outputs = [pathlib.Path(path) for path in outputs]
    if not outputs or not all(path.exists() for path in outputs):
        return False
    input_mtimes = [
        pathlib.Path(path).stat().st_mtime
        for path in inputs
        if pathlib.Path(path).exists()
    ]
    if not input_mtimes:
        return True
    return min(path.stat().st_mtime for path in outputs) >= max(input_mtimes)


def write_parquet_if_changed(df: pd.DataFrame, path: pathlib.Path) -> bool:
    """Write ``df`` to ``path`` unless an identical table is already saved.

    Leaving an unchanged file untouched keeps its modification time, so steps
    downstream of it (whose cache checks compare modification times) are not
    needlessly invalidated. Returns True if the file was (re)written.
    """
    path = pathlib.Path(path)
    if path.exists() and not force_rerun():
        existing_df = pd.read_parquet(path)
        if existing_df.equals(df.reset_index(drop=True)):
            return False
    df.to_parquet(path, index=False)
    return True
