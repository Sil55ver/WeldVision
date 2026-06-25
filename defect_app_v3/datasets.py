from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from defect_app.datasets import IMAGENET_MEAN, IMAGENET_STD
from defect_app_v2.datasets import (
    CropSample,
    build_roboflow_multiclass_datasets,
    collect_classifier_samples,
    estimate_classifier_class_weights,
)
from .settings import V3Config


def normalize_image(image: np.ndarray) -> torch.Tensor:
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    return np.array(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def pad_to_square(image: np.ndarray, fill_value: int = 0) -> np.ndarray:
    height, width = image.shape[:2]
    if height == width:
        return image
    side = max(height, width)
    canvas = np.full((side, side, image.shape[2]), fill_value, dtype=np.uint8)
    offset_y = (side - height) // 2
    offset_x = (side - width) // 2
    canvas[offset_y:offset_y + height, offset_x:offset_x + width] = image
    return canvas


def augment_classifier_crop(image: np.ndarray) -> np.ndarray:
    if random.random() < 0.5:
        image = np.flip(image, axis=1).copy()
    if random.random() < 0.25:
        angle = random.randint(0, 3)
        if angle:
            image = np.rot90(image, angle).copy()
    if random.random() < 0.35:
        image = np.clip(image.astype(np.float32) * random.uniform(0.9, 1.12) + random.uniform(-16, 16), 0, 255).astype(np.uint8)
    return image


def build_mask_guided_crop(
    image: np.ndarray,
    mask: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    background_scale: float = 0.12,
) -> np.ndarray:
    mask_crop = (mask[y1:y2, x1:x2] > 0)
    image_crop = image[y1:y2, x1:x2].copy()
    if not mask_crop.any():
        return image_crop
    ys, xs = np.where(mask_crop)
    margin = 8
    tight_x1 = max(int(xs.min()) - margin, 0)
    tight_y1 = max(int(ys.min()) - margin, 0)
    tight_x2 = min(int(xs.max()) + margin + 1, image_crop.shape[1])
    tight_y2 = min(int(ys.max()) + margin + 1, image_crop.shape[0])
    mask_crop = mask_crop[tight_y1:tight_y2, tight_x1:tight_x2]
    roi = image_crop[tight_y1:tight_y2, tight_x1:tight_x2].copy()
    background = np.full_like(roi, 10, dtype=np.uint8)
    dimmed = np.clip(roi.astype(np.float32) * background_scale, 0, 255).astype(np.uint8)
    blended = np.where(mask_crop[..., None], roi, np.maximum(background, dimmed))
    return blended


class MaskGuidedClassificationDataset(Dataset):
    def __init__(self, samples: list[CropSample], config: V3Config, augment: bool = False):
        self.samples = samples
        self.config = config
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        image = np.array(Image.open(sample.image_path).convert("RGB"), dtype=np.uint8)
        mask = np.array(Image.open(sample.mask_path).convert("L"), dtype=np.uint8)
        height, width = image.shape[:2]
        x1 = max(int((sample.x_center - sample.width / 2.0) * width), 0)
        y1 = max(int((sample.y_center - sample.height / 2.0) * height), 0)
        x2 = min(int((sample.x_center + sample.width / 2.0) * width), width)
        y2 = min(int((sample.y_center + sample.height / 2.0) * height), height)
        pad_x = max((x2 - x1) // 4, 8)
        pad_y = max((y2 - y1) // 4, 8)
        x1 = max(x1 - pad_x, 0)
        y1 = max(y1 - pad_y, 0)
        x2 = min(x2 + pad_x, width)
        y2 = min(y2 + pad_y, height)
        crop = build_mask_guided_crop(image, mask, x1, y1, x2, y2)
        if self.augment:
            crop = augment_classifier_crop(crop)
        crop = pad_to_square(crop)
        crop = resize_image(crop, self.config.classifier_image_size)
        return {
            "pixel_values": normalize_image(crop),
            "labels": torch.tensor(sample.class_id, dtype=torch.long),
        }


def build_mask_guided_datasets(
    config: V3Config,
    validation_split: float = 0.15,
    seed: int = 42,
) -> tuple[MaskGuidedClassificationDataset, MaskGuidedClassificationDataset]:
    samples = collect_classifier_samples(config.project_root / "images_bbox_mask")
    random.Random(seed).shuffle(samples)
    split_index = max(1, int(len(samples) * (1.0 - validation_split)))
    return (
        MaskGuidedClassificationDataset(samples[:split_index], config, augment=True),
        MaskGuidedClassificationDataset(samples[split_index:], config, augment=False),
    )


__all__ = [
    "MaskGuidedClassificationDataset",
    "augment_classifier_crop",
    "build_mask_guided_crop",
    "build_mask_guided_datasets",
    "build_roboflow_multiclass_datasets",
    "estimate_classifier_class_weights",
    "normalize_image",
    "pad_to_square",
    "resize_image",
]

