"""Compartment, channel and feature type of every feature name.

3D names are ``<Compartment>_<Channel>_<Type>_<Measurement>`` for ZEDProfiler,
SAM-Med3D and MorphEm (named CHAMMI75). 2D CellProfiler names are
``<Compartment>_<Type>_<Measurement>``, with the channel (or two, for
correlations) anywhere in the measurement.

``eda_helper_utils.parse_feature_3d`` reads the older 3D names only: it does not
know VolumeSizeShape, Colocalization or the embeddings.
"""

import pandas as pd

from .profile_sets import PROFILE_SETS

CHANNELS_2D = ("DNA", "Hoechst", "ER", "AGP", "Mito", "Brightfield")
NO_CHANNEL = "NoChannel"
# 2D names -> the names used for the 3D features (and their plot colours)
COMPARTMENT_2D_RENAME = {"Cells": "Cell"}
CHANNEL_2D_RENAME = {"Hoechst": "DNA"}
FEATURE_TYPE_2D_RENAME = {"AreaShape": "AreaSizeShape", "Correlation": "Colocalization"}
# feature types that are dimensions of a deep-learning embedding: a single one
# has no morphological meaning
EMBEDDING_TYPES = ("SAMMed3D", "CHAMMI75")


def describe_features(features: list[str], profile_set: str) -> pd.DataFrame:
    """One row per feature: its compartment, channel, type and measurement."""
    is_2d = "profiles_2D" in PROFILE_SETS[profile_set]["path"]
    rows = []
    for feature in features:
        compartment, *parts = feature.split("_")
        if is_2d:
            feature_type, *measurement = parts
            channels = [part for part in measurement if part in CHANNELS_2D]
            measurement = [part for part in measurement if part not in CHANNELS_2D]
            channels = sorted(CHANNEL_2D_RENAME.get(part, part) for part in channels)
            channel = "-".join(channels) or NO_CHANNEL
            compartment = COMPARTMENT_2D_RENAME.get(compartment, compartment)
            feature_type = FEATURE_TYPE_2D_RENAME.get(feature_type, feature_type)
        else:
            channel, feature_type, *measurement = parts
        rows.append(
            {
                "Metadata_feature": feature,
                "Metadata_compartment": compartment,
                "Metadata_channel": channel,
                "Metadata_feature_type": feature_type,
                "Metadata_measurement": "_".join(measurement),
                "Metadata_is_embedding": feature_type in EMBEDDING_TYPES,
            }
        )
    return pd.DataFrame(rows)
