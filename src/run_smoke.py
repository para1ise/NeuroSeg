"""Run the approved fold-0 baseline and SegResNet smoke experiment."""

from __future__ import annotations

import csv
import gzip
import json
import logging
import re
import tarfile
from pathlib import Path

import torch

from .baseline import fit_thresholds, threshold_predict
from .config import get_config
from .data import load_case
from .metrics import evaluate_case, json_safe, summarize, summarize_subgroup
from .model import build_model, predict_case, seed_everything, train_one_epoch

CASE_PATTERN = re.compile(r"(BraTS2021_\d{5})")
MODALITIES = ("flair", "t1ce", "seg")


def read_table(path: Path) -> dict[str, dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return {row["case_id"]: row for row in csv.DictReader(stream)}


def select_cases(folds_path: Path, case_table_path: Path, fold: int = 0):
    folds = read_table(folds_path)
    case_table = read_table(case_table_path)
    fold_rows = [case_table[case_id] for case_id, row in folds.items() if int(row["fold"]) == fold]
    fold_rows.sort(key=lambda row: row["case_id"])

    validation = []
    for row in fold_rows:
        if 0 < int(row["vox_et"]) < 100:
            validation.append(row["case_id"])
    for row in fold_rows:
        if len(validation) >= 8:
            break
        if row["case_id"] in validation:
            continue
        validation.append(row["case_id"])

    train_rows = [row for row in case_table.values() if int(folds[row["case_id"]]["fold"]) != fold]
    train_rows.sort(key=lambda row: row["case_id"])
    train = []
    strata = [(has_et, tercile) for has_et in ("0", "1") for tercile in ("0", "1", "2")]
    for has_et, tercile in strata:
        matching = [
            row
            for row in train_rows
            if folds[row["case_id"]]["has_et"] == has_et
            and folds[row["case_id"]]["wt_tercile"] == tercile
        ]
        if matching:
            train.append(matching[0]["case_id"])
    for row in train_rows:
        if len(train) >= 40:
            break
        if row["case_id"] not in train:
            train.append(row["case_id"])
    if len(validation) != 8 or len(train) != 40:
        raise RuntimeError(f"Не удалось выбрать 40 train и 8 val: {len(train)}, {len(validation)}")
    return {
        "fold": fold,
        "baseline_train": train,
        "model_train": train[:8],
        "validation": validation,
        "case_table": case_table,
    }


def extract_cases(archive_path: Path, case_ids: list[str], output_root: Path) -> None:
    """Extract only FLAIR, T1ce and seg files needed by the smoke run."""
    output_root.mkdir(parents=True, exist_ok=True)
    wanted = set(case_ids)
    with tarfile.open(archive_path, "r") as archive:
        for member in archive:
            match = CASE_PATTERN.search(member.name)
            if not match or match.group(1) not in wanted or not member.isfile():
                continue
            filename = Path(member.name).name
            if not any(filename.endswith(f"_{modality}.nii.gz") for modality in MODALITIES):
                continue
            case_id = match.group(1)
            target_dir = output_root / case_id
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / filename
            if not target.exists():
                with archive.extractfile(member) as source, target.open("wb") as destination:
                    destination.write(source.read())
    missing = []
    for case_id in case_ids:
        case_dir = output_root / case_id
        if not all(
            (case_dir / f"{case_id}_{modality}.nii.gz").is_file() for modality in MODALITIES
        ):
            missing.append(case_id)
    if missing:
        raise FileNotFoundError(f"В архиве отсутствуют файлы для {missing}")


def _configure_logging(log_path: Path):
    logger = logging.getLogger("neuroseg_smoke")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def _load_cases(root: Path, case_ids: list[str]):
    return [load_case(root / case_id) for case_id in case_ids]


def _score_cases(model, cases, patch_size, overlap):
    per_case = {}
    for index, case in enumerate(cases, 1):
        prediction = predict_case(model, case, patch_size, overlap)
        per_case[case.case_id] = evaluate_case(prediction, case.regions)
        logging.getLogger("neuroseg_smoke").info(
            "model validation %s/%s case=%s", index, len(cases), case.case_id
        )
    return per_case


def run_smoke(
    archive_path: Path,
    output_dir: Path,
    data_dir: Path,
    weight_dir: Path,
    folds_path: Path,
    case_table_path: Path,
):
    """Execute baseline and one-epoch SegResNet on the approved subsets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    weight_dir.mkdir(parents=True, exist_ok=True)
    logger = _configure_logging(output_dir / "run.log")
    config = get_config()
    seed_everything(config["seed"])
    torch.set_num_threads(2)
    selection = select_cases(folds_path, case_table_path, config["fold"])
    all_ids = selection["baseline_train"] + selection["validation"]
    extract_cases(archive_path, all_ids, data_dir)
    baseline_train = _load_cases(data_dir, selection["baseline_train"])
    model_train = _load_cases(data_dir, selection["model_train"])
    validation = _load_cases(data_dir, selection["validation"])
    logger.info(
        "fold=%s baseline_train=%s model_train=%s validation=%s",
        config["fold"],
        len(baseline_train),
        len(model_train),
        len(validation),
    )
    logger.info("validation_ids=%s", selection["validation"])

    calibration = fit_thresholds(
        baseline_train, config["threshold_grid"], config["calibration_stride"]
    )
    baseline_cases = {}
    for case in validation:
        prediction = threshold_predict(case.image, calibration["thresholds"])
        baseline_cases[case.case_id] = evaluate_case(prediction, case.regions)
    baseline_metrics = {
        "run": {
            "fold": 0,
            "baseline_train_cases": 40,
            "validation_cases": 8,
            "calibration_stride": config["calibration_stride"],
        },
        "calibration": calibration,
        "validation": summarize(list(baseline_cases.values())),
        "per_case": baseline_cases,
    }
    baseline_metrics["subgroups"] = {
        "ET_lt_1ml": summarize_subgroup(
            baseline_cases,
            selection["case_table"],
            lambda row: 0 < int(row["vox_et"]) < 1000,
        ),
        "ET_lt_100_voxels": summarize_subgroup(
            baseline_cases,
            selection["case_table"],
            lambda row: 0 < int(row["vox_et"]) < 100,
        ),
    }
    (output_dir / "baseline_metrics.json").write_text(
        json.dumps(json_safe(baseline_metrics), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "baseline thresholds=%s calibration_dsc=%.4f",
        calibration["thresholds"],
        calibration["calibration_dsc"],
    )
    logger.info("baseline validation=%s", baseline_metrics["validation"])

    model = build_model()
    history = train_one_epoch(
        model,
        model_train,
        config["smoke_patch_size"],
        config["learning_rate"],
        config["weight_decay"],
        config["seed"],
    )
    checkpoint_path = weight_dir / "segresnet_epoch_001.pt"
    torch.save({"model": model.state_dict(), "config": config, "history": history}, checkpoint_path)
    model_cases = _score_cases(model, validation, config["smoke_patch_size"], config["overlap"])
    model_metrics = {
        "run": {
            "fold": 0,
            "train_cases": 8,
            "validation_cases": 8,
            "epochs": 1,
            "patch_size": list(config["smoke_patch_size"]),
            "checkpoint": str(checkpoint_path),
        },
        "history": history,
        "validation": summarize(list(model_cases.values())),
        "per_case": model_cases,
    }
    model_metrics["subgroups"] = {
        "ET_lt_1ml": summarize_subgroup(
            model_cases,
            selection["case_table"],
            lambda row: 0 < int(row["vox_et"]) < 1000,
        ),
        "ET_lt_100_voxels": summarize_subgroup(
            model_cases,
            selection["case_table"],
            lambda row: 0 < int(row["vox_et"]) < 100,
        ),
    }
    (output_dir / "segresnet_metrics.json").write_text(
        json.dumps(json_safe(model_metrics), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            json_safe(
                {
                    "profile": "fold0_smoke",
                    "selection": {
                        key: value for key, value in selection.items() if key != "case_table"
                    },
                    "config": config,
                }
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info("segresnet history=%s", history)
    logger.info("segresnet validation=%s", model_metrics["validation"])
    logger.info("completed smoke run")
    return {"baseline": baseline_metrics, "segresnet": model_metrics}
