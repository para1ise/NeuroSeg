"""Inference on paired NIfTI volumes using the validation pipeline."""

from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path
from typing import BinaryIO

import nibabel as nib
import numpy as np
import torch
from nibabel.wrapstruct import WrapStructError

from .baseline import threshold_predict
from .data import CaseData, check_geometry, read_canonical
from .model import build_model, predict_case

MAX_NIFTI_BYTES = 64 * 1024**2
MAX_VOXELS = 256**3


class InvalidInput(ValueError):
    """The input cannot be used for prediction."""


class InputTooLarge(InvalidInput):
    """The decoded NIfTI or its declared volume exceeds the contract."""


def read_volume(stream: BinaryIO, modality: str):
    compressed = stream.read(2) == b"\x1f\x8b"
    stream.seek(0)
    try:
        if compressed:
            with gzip.GzipFile(fileobj=stream, mode="rb") as source:
                data = source.read(MAX_NIFTI_BYTES + 1)
        else:
            data = stream.read(MAX_NIFTI_BYTES + 1)
        if len(data) > MAX_NIFTI_BYTES:
            raise InputTooLarge(f"{modality}: decoded NIfTI exceeds 64 MiB")
        image = nib.Nifti1Image.from_bytes(data)
        if image.header["magic"] != b"n+1":
            raise InvalidInput(f"{modality}: expected a single-file NIfTI-1")
        if len(image.shape) != 3 or any(size <= 0 for size in image.shape):
            raise InvalidInput(f"{modality}: expected a nonempty 3D volume")
        if np.prod(image.shape, dtype=np.int64) > MAX_VOXELS:
            raise InputTooLarge(f"{modality}: too many voxels")
        if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
            raise InvalidInput(f"{modality}: expected spatial units in mm")
        if image.get_data_dtype().kind not in "iuf":
            raise InvalidInput(f"{modality}: expected real-valued intensities")
        array, affine = read_canonical(image, modality)
    except InvalidInput:
        raise
    except (
        ValueError,
        KeyError,
        EOFError,
        OSError,
        zlib.error,
        nib.filebasedimages.ImageFileError,
        nib.orientations.OrientationError,
        nib.spatialimages.HeaderDataError,
        WrapStructError,
    ) as error:
        raise InvalidInput(f"{modality}: invalid NIfTI, affine, spacing or voxel values") from error
    return array, affine, image.affine


class Predictor:
    def __init__(self, backend: str, artifact: Path, device: str):
        self.backend = backend
        self.device = torch.device(device)
        if backend == "threshold":
            if self.device.type != "cpu":
                raise ValueError("The threshold baseline runs on CPU")
            report = json.loads(artifact.read_text(encoding="utf-8"))
            self.thresholds = {
                key: float(report["calibration"]["thresholds"][key])
                for key in ("t_wt", "t_tc", "t_et")
            }
            if not np.isfinite(list(self.thresholds.values())).all():
                raise ValueError("Expected finite thresholds")
            return
        if backend != "segresnet":
            raise ValueError("Expected segresnet or threshold")

        checkpoint = torch.load(artifact, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if config["orientation"] != "RAS" or tuple(config["spacing"]) != (1.0, 1.0, 1.0):
            raise ValueError("Checkpoint preprocessing is incompatible")
        if config["model"]["in_channels"] != 2 or config["model"]["out_channels"] != 3:
            raise ValueError("Checkpoint channel counts are incompatible")
        self.patch_size = tuple(config["smoke_patch_size"])
        downsample = 2 ** (len(config["model"]["blocks_down"]) - 1)
        self.overlap = float(config["overlap"])
        self.crop_margin = int(config["crop_margin"])
        if (
            len(self.patch_size) != 3
            or any(size <= 0 or size % downsample for size in self.patch_size)
            or not 0 <= self.overlap < 1
            or self.crop_margin < 0
        ):
            raise ValueError("Invalid sliding-window configuration")
        self.model = build_model(config["model"])
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device).eval()

    def predict(self, flair: BinaryIO, t1ce: BinaryIO) -> bytes:
        first, affine, original_affine = read_volume(flair, "FLAIR")
        second, second_affine, _ = read_volume(t1ce, "T1ce")
        try:
            check_geometry("T1ce", second.shape, second_affine, first.shape, affine)
        except ValueError as error:
            raise InvalidInput(str(error)) from error
        image = np.stack((first, second))
        if self.backend == "threshold":
            regions = threshold_predict(image, self.thresholds)
        else:
            regions = predict_case(
                self.model,
                CaseData("", image, {}, affine),
                self.patch_size,
                self.overlap,
                crop_margin=self.crop_margin,
            )

        mask = np.zeros(first.shape, dtype=np.uint8)
        for region, label in (("WT", 2), ("TC", 1), ("ET", 4)):
            mask[regions[region]] = label
        order = nib.orientations.ornt_transform(
            nib.orientations.io_orientation(affine),
            nib.orientations.io_orientation(original_affine),
        )
        output = nib.Nifti1Image(nib.orientations.apply_orientation(mask, order), original_affine)
        output.header.set_xyzt_units("mm")
        return gzip.compress(output.to_bytes(), compresslevel=1, mtime=0)
