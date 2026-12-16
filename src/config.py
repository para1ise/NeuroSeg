"""Configuration shared by the baseline and SegResNet smoke run."""

from __future__ import annotations

from copy import deepcopy

REGIONS = ("WT", "TC", "ET")
REGION_LABELS = {
    "WT": (1, 2, 4),
    "TC": (1, 4),
    "ET": (4,),
}

MODEL_CONFIG = {
    "spatial_dims": 3,
    "in_channels": 2,
    "out_channels": 3,
    "init_filters": 16,
    "blocks_down": (1, 2, 2, 4),
    "blocks_up": (1, 1, 1),
    "dropout_prob": 0.2,
}

DEFAULT_CONFIG = {
    "seed": 42,
    "fold": 0,
    "orientation": "RAS",
    "spacing": (1.0, 1.0, 1.0),
    "patch_size": (128, 128, 128),
    "smoke_patch_size": (64, 64, 64),
    "overlap": 0.25,
    "threshold_grid": (-0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
    "calibration_stride": 4,
    "crop_margin": 8,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "epochs": 1,
    "model": MODEL_CONFIG,
}


def get_config(**overrides):
    """Return a deep-copied configuration with explicit overrides."""
    config = deepcopy(DEFAULT_CONFIG)
    config.update(overrides)
    return config
