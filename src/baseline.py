"""Train-only intensity threshold baseline with nested predictions."""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from .config import REGIONS
from .data import CaseData, normalize_channels
from .metrics import dice_score


def threshold_predict(image: np.ndarray, thresholds: dict[str, float]):
    normalized = normalize_channels(image)
    return _threshold_predict_normalized(normalized, thresholds)


def _threshold_predict_normalized(normalized: np.ndarray, thresholds: dict[str, float]):
    wt = normalized[0] > thresholds["t_wt"]
    tc = wt & (normalized[1] > thresholds["t_tc"])
    et = tc & (normalized[1] > thresholds["t_et"])
    return {"WT": wt, "TC": tc, "ET": et}


def _sample_case(case: CaseData, stride: int):
    image = normalize_channels(case.image)[:, ::stride, ::stride, ::stride]
    return image, {name: mask[::stride, ::stride, ::stride] for name, mask in case.regions.items()}


def fit_thresholds(cases: list[CaseData], grid, stride: int = 4):
    """Select thresholds using only train cases and a deterministic voxel stride."""
    sampled = [_sample_case(case, stride) for case in cases]
    best = None
    for t_wt in grid:
        for t_tc, t_et in combinations_with_replacement(grid, 2):
            candidate = {"t_wt": float(t_wt), "t_tc": float(t_tc), "t_et": float(t_et)}
            scores = []
            for image, truth in sampled:
                prediction = _threshold_predict_normalized(image, candidate)
                scores.extend(dice_score(prediction[name], truth[name]) for name in REGIONS)
            score = float(np.mean(scores))
            if best is None or score > best["calibration_dsc"]:
                best = {"thresholds": candidate, "calibration_dsc": score}
    return best
