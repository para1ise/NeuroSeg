"""DSC and case-level recall for nested BraTS regions."""

from __future__ import annotations

import math

import numpy as np

from .config import REGIONS


def dice_score(prediction: np.ndarray, truth: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if prediction.shape != truth.shape:
        raise ValueError("Размеры prediction и truth не совпадают")
    total = int(prediction.sum() + truth.sum())
    if total == 0:
        return 1.0
    return float(2 * np.logical_and(prediction, truth).sum() / total)


def evaluate_case(prediction: dict[str, np.ndarray], truth: dict[str, np.ndarray]):
    result = {}
    for region in REGIONS:
        pred = np.asarray(prediction[region], dtype=bool)
        target = np.asarray(truth[region], dtype=bool)
        if pred.shape != target.shape:
            raise ValueError(f"{region}: размеры prediction и truth не совпадают")
        target_nonempty = bool(target.any())
        result[region] = {
            "dsc": dice_score(pred, target),
            "truth_voxels": int(target.sum()),
            "pred_voxels": int(pred.sum()),
            "detected": bool(np.logical_and(pred, target).any()) if target_nonempty else None,
        }
    return result


def summarize(per_case: list[dict[str, dict]]) -> dict[str, dict]:
    summary = {}
    for region in REGIONS:
        dsc = [case[region]["dsc"] for case in per_case]
        detected = [
            case[region]["detected"] for case in per_case if case[region]["detected"] is not None
        ]
        summary[region] = {
            "dsc_mean": float(np.mean(dsc)) if dsc else None,
            "dsc_n": len(dsc),
            "case_recall": float(np.mean(detected)) if detected else None,
            "case_recall_detected": int(sum(detected)) if detected else 0,
            "case_recall_total": len(detected),
            "case_recall_misses": int(len(detected) - sum(detected)) if detected else 0,
        }
    macro = [
        summary[region]["dsc_mean"] for region in REGIONS if summary[region]["dsc_mean"] is not None
    ]
    summary["macro"] = {"dsc_mean": float(np.mean(macro)) if macro else None}
    return summary


def summarize_subgroup(per_case_by_id, case_table, predicate):
    selected = [
        scores for case_id, scores in per_case_by_id.items() if predicate(case_table[case_id])
    ]
    return summarize(selected)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
