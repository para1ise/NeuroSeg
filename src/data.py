"""BraTS loading, geometry checks, normalization and deterministic patches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from .config import REGION_LABELS


@dataclass
class CaseData:
    """One canonicalized BraTS case."""

    case_id: str
    image: np.ndarray
    regions: dict[str, np.ndarray]
    affine: np.ndarray


def _read_canonical(path: Path, *, is_mask: bool) -> tuple[np.ndarray, np.ndarray]:
    return read_canonical(nib.load(path), path.name, is_mask=is_mask)


def read_canonical(image, name: str, *, is_mask: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Validate a loaded NIfTI and read its data in RAS order."""
    if len(image.shape) != 3 or not all(image.shape):
        raise ValueError(f"Ожидался непустой 3D NIfTI: {name}")
    affine = np.asarray(image.affine, dtype=np.float64)
    if not np.isfinite(affine).all() or np.linalg.matrix_rank(affine[:3, :3]) != 3:
        raise ValueError(f"Неверный affine: {name}")
    image = nib.as_closest_canonical(image)
    affine = np.asarray(image.affine, dtype=np.float64)
    orientation = "".join(nib.aff2axcodes(affine))
    if orientation != "RAS":
        raise ValueError(f"{name}: после канонизации получена ориентация {orientation}")
    spacing = nib.affines.voxel_sizes(affine)
    if not np.allclose(spacing, (1.0, 1.0, 1.0), atol=1e-3, rtol=0):
        raise ValueError(f"{name}: spacing={spacing}, ожидается 1x1x1 мм")
    data = image.get_fdata(dtype=np.float64 if is_mask else np.float32)
    if not np.isfinite(data).all() or (not is_mask and not np.any(data)):
        raise ValueError(f"Пустой массив или NaN/Inf: {name}")
    return data, affine


def check_geometry(
    name: str,
    shape: tuple[int, ...],
    affine: np.ndarray,
    reference_shape: tuple[int, ...],
    reference_affine: np.ndarray,
) -> None:
    if shape != reference_shape:
        raise ValueError(f"{name}: shape {shape} отличается от {reference_shape}")
    if not np.allclose(affine, reference_affine, atol=1e-3, rtol=0):
        raise ValueError(f"{name}: affine отличается от FLAIR")


def load_case(case_dir: Path) -> CaseData:
    """Load FLAIR, T1ce and seg after canonicalizing them to RAS."""
    case_dir = Path(case_dir)
    case_id = case_dir.name
    arrays = {}
    affines = {}
    for modality in ("flair", "t1ce", "seg"):
        path = case_dir / f"{case_id}_{modality}.nii.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        arrays[modality], affines[modality] = _read_canonical(path, is_mask=modality == "seg")

    reference_shape = arrays["flair"].shape
    reference_affine = affines["flair"]
    check_geometry("T1ce", arrays["t1ce"].shape, affines["t1ce"], reference_shape, reference_affine)
    check_geometry("seg", arrays["seg"].shape, affines["seg"], reference_shape, reference_affine)

    labels = np.rint(arrays["seg"]).astype(np.int16)
    allowed = {0, 1, 2, 4}
    unexpected = set(np.unique(labels).tolist()) - allowed
    if unexpected:
        raise ValueError(f"{case_id}: недопустимые метки {sorted(unexpected)}")
    regions = {name: np.isin(labels, label_values) for name, label_values in REGION_LABELS.items()}
    image = np.stack((arrays["flair"], arrays["t1ce"])).astype(np.float32)
    return CaseData(case_id, image, regions, reference_affine)


def normalize_channels(image: np.ndarray) -> np.ndarray:
    """Z-normalize each channel over its nonzero voxels."""
    image = np.asarray(image, dtype=np.float32)
    result = np.zeros_like(image)
    for channel, values in enumerate(image):
        nonzero = values != 0
        if not nonzero.any():
            raise ValueError("Канал не содержит ненулевых вокселей")
        mean = float(values[nonzero].mean())
        std = float(values[nonzero].std())
        result[channel, nonzero] = (values[nonzero] - mean) / max(std, 1e-6)
    return result


def foreground_crop(image: np.ndarray, regions: dict[str, np.ndarray], margin: int = 8):
    """Crop to the union of input foreground and labels while retaining a margin."""
    foreground = np.any(image != 0, axis=0)
    for mask in regions.values():
        foreground |= mask
    coordinates = np.argwhere(foreground)
    if not len(coordinates):
        return image, regions, tuple(slice(0, size) for size in image.shape[1:])
    starts = np.maximum(coordinates.min(axis=0) - margin, 0)
    stops = np.minimum(coordinates.max(axis=0) + margin + 1, image.shape[1:])
    slices = tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))
    return (
        image[(slice(None), *slices)],
        {name: mask[slices] for name, mask in regions.items()},
        slices,
    )


def _pad_to_patch(array: np.ndarray, patch_size: tuple[int, int, int], value=0):
    spatial = array.shape[-3:]
    padding = []
    for size, patch in zip(spatial, patch_size):
        total = max(0, patch - size)
        padding.append((total // 2, total - total // 2))
    pad_width = [(0, 0)] * (array.ndim - 3) + padding
    return np.pad(array, pad_width, mode="constant", constant_values=value), padding


def sample_patch(case: CaseData, patch_size: tuple[int, int, int], rng: np.random.Generator):
    """Sample one positive or background patch and return image plus region labels."""
    image = normalize_channels(case.image)
    labels = np.stack([case.regions[name] for name in ("WT", "TC", "ET")]).astype(np.float32)
    image, image_padding = _pad_to_patch(image, patch_size)
    labels, _ = _pad_to_patch(labels, patch_size)
    positive = np.argwhere(labels[0])
    if len(positive) and rng.random() < 2 / 3:
        center = positive[int(rng.integers(len(positive)))]
    else:
        brain = np.argwhere(np.any(image != 0, axis=0))
        center = (
            brain[int(rng.integers(len(brain)))] if len(brain) else np.array(image.shape[1:]) // 2
        )
    starts = []
    for coordinate, patch, size in zip(center, patch_size, image.shape[1:]):
        start = int(coordinate - patch // 2)
        starts.append(min(max(start, 0), size - patch))
    slices = tuple(slice(start, start + patch) for start, patch in zip(starts, patch_size))
    del image_padding
    return image[(slice(None), *slices)], labels[(slice(None), *slices)]


def case_from_directory(case_dir: Path) -> CaseData:
    """Compatibility alias used by the runner and notebook."""
    return load_case(case_dir)
