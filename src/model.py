"""SegResNet training, sliding-window inference and nested postprocessing."""

from __future__ import annotations

import random

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.networks.nets import SegResNet

from .config import MODEL_CONFIG, REGIONS
from .data import CaseData, foreground_crop, normalize_channels, sample_patch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(config=None):
    return SegResNet(**(MODEL_CONFIG if config is None else config))


class MultiLabelDiceBCE(torch.nn.Module):
    """Equal-weight Dice and BCE losses for three nested sigmoid channels."""

    def __init__(self):
        super().__init__()
        self.dice = DiceLoss(sigmoid=True, reduction="mean")
        self.bce = torch.nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        return self.dice(logits, targets) + self.bce(logits, targets)


def train_one_epoch(model, cases: list[CaseData], patch_size, learning_rate, weight_decay, seed):
    seed_everything(seed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = MultiLabelDiceBCE()
    losses = []
    rng = np.random.default_rng(seed)
    for case in cases:
        image, target = sample_patch(case, patch_size, rng)
        inputs = torch.from_numpy(image[None]).float()
        targets = torch.from_numpy(target[None]).float()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Неконечный loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return {"epoch": 1, "loss": float(np.mean(losses)), "steps": len(losses)}


@torch.inference_mode()
def predict_case(model, case: CaseData, patch_size, overlap=0.25, *, crop_margin=8):
    model.eval()
    normalized = normalize_channels(case.image)
    # На инференсе область кропа определяется только входными каналами.
    cropped, _, slices = foreground_crop(normalized, {}, margin=crop_margin)
    inputs = torch.from_numpy(cropped[None]).float()
    logits = sliding_window_inference(
        inputs,
        roi_size=patch_size,
        sw_batch_size=1,
        predictor=model,
        overlap=overlap,
        mode="gaussian",
        sw_device=next(model.parameters()).device,
        device=inputs.device,
    )[0]
    probabilities = torch.sigmoid(logits).cpu().numpy()
    cropped_prediction = {name: probabilities[index] > 0.5 for index, name in enumerate(REGIONS)}
    prediction = {name: np.zeros(case.image.shape[1:], dtype=bool) for name in REGIONS}
    for name in REGIONS:
        prediction[name][slices] = cropped_prediction[name]
    return enforce_nested(prediction)


def enforce_nested(prediction: dict[str, np.ndarray]):
    result = {name: np.asarray(mask, dtype=bool).copy() for name, mask in prediction.items()}
    result["TC"] &= result["WT"]
    result["ET"] &= result["TC"]
    return result
