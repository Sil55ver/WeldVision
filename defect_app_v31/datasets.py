from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from defect_app.datasets import IMAGENET_MEAN, IMAGENET_STD
from defect_app_v2.datasets import (
    CropSample,
    build_roboflow_multiclass_datasets,
    collect_classifier_samples,
    estimate_classifier_class_weights,
)
from defect_app_v3.datasets import build_mask_guided_crop
from .settings import V31Config


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    return np.array(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def pad_to_square(image: np.ndarray, fill_value: int = 0) -> np.ndarray:
    height, width = image.shape[:2]
    if height == width:
        return image
    canvas = np.full((max(height, width), max(height, width), image.shape[2]), fill_value, dtype=np.uint8)
    offset_y = (canvas.shape[0] - height) // 2
    offset_x = (canvas.shape[1] - width) // 2
    canvas[offset_y:offset_y + height, offset_x:offset_x + width] = image
    return canvas


def augment_pair(roi: np.ndarray, guided: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        roi = np.flip(roi, axis=1).copy()
        guided = np.flip(guided, axis=1).copy()
    if random.random() < 0.25:
        angle = random.randint(0, 3)
        if angle:
            roi = np.rot90(roi, angle).copy()
            guided = np.rot90(guided, angle).copy()
    if random.random() < 0.35:
        factor = random.uniform(0.9, 1.12)
        bias = random.uniform(-16, 16)
        roi = np.clip(roi.astype(np.float32) * factor + bias, 0, 255).astype(np.uint8)
        guided = np.clip(guided.astype(np.float32) * factor + bias, 0, 255).astype(np.uint8)
    return roi, guided


def normalize_fusion(roi: np.ndarray, guided: np.ndarray) -> torch.Tensor:
    roi = roi.astype(np.float32) / 255.0
    guided = guided.astype(np.float32) / 255.0
    roi = (roi - IMAGENET_MEAN) / IMAGENET_STD
    guided = (guided - IMAGENET_MEAN) / IMAGENET_STD
    fusion = np.concatenate([roi, guided], axis=2)
    fusion = np.transpose(fusion, (2, 0, 1))
    return torch.from_numpy(fusion)


def normalize_rgb(image: np.ndarray) -> torch.Tensor:
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


class FusionClassificationDataset(Dataset):
    def __init__(
        self,
        samples: list[CropSample],
        config: V31Config,
        augment: bool = False,
        base_pad_fraction: float = 0.25,
        min_pad: int = 8,
        class0_pad_multiplier: float = 1.0,
    ):
        self.samples = samples
        self.config = config
        self.augment = augment
        self.base_pad_fraction = base_pad_fraction
        self.min_pad = min_pad
        self.class0_pad_multiplier = class0_pad_multiplier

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
        pad_multiplier = self.class0_pad_multiplier if sample.class_id == 0 else 1.0
        pad_x = max(int((x2 - x1) * self.base_pad_fraction * pad_multiplier), self.min_pad)
        pad_y = max(int((y2 - y1) * self.base_pad_fraction * pad_multiplier), self.min_pad)
        x1 = max(x1 - pad_x, 0)
        y1 = max(y1 - pad_y, 0)
        x2 = min(x2 + pad_x, width)
        y2 = min(y2 + pad_y, height)
        roi = image[y1:y2, x1:x2].copy()
        guided = build_mask_guided_crop(image, mask, x1, y1, x2, y2, background_scale=0.28)
        if self.augment:
            roi, guided = augment_pair(roi, guided)
        roi = resize_image(pad_to_square(roi), self.config.classifier_image_size)
        guided = resize_image(pad_to_square(guided), self.config.classifier_image_size)
        v2_roi = resize_image(pad_to_square(roi), self.config.v2_classifier_image_size)
        return {
            "pixel_values": normalize_fusion(roi, guided),
            "v2_pixel_values": normalize_rgb(v2_roi),
            "labels": torch.tensor(sample.class_id, dtype=torch.long),
        }


class FusionExternalDataset(Dataset):
    def __init__(self, samples, config: V31Config, augment: bool = False):
        self.samples = samples
        self.config = config
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        image = np.array(Image.open(sample.image_path).convert("RGB"), dtype=np.uint8)
        if self.augment:
            image, _ = augment_pair(image, image)
        roi = resize_image(pad_to_square(image), self.config.classifier_image_size)
        guided = roi.copy()
        v2_roi = resize_image(pad_to_square(image), self.config.v2_classifier_image_size)
        return {
            "pixel_values": normalize_fusion(roi, guided),
            "v2_pixel_values": normalize_rgb(v2_roi),
            "labels": torch.tensor(sample.class_id, dtype=torch.long),
        }


def build_fusion_datasets(
    config: V31Config,
    validation_split: float = 0.15,
    seed: int = 42,
    base_pad_fraction: float = 0.25,
    class0_pad_multiplier: float = 1.0,
) -> tuple[FusionClassificationDataset, FusionClassificationDataset]:
    samples = collect_classifier_samples(config.project_root / "images_bbox_mask")
    random.Random(seed).shuffle(samples)
    split_index = max(1, int(len(samples) * (1.0 - validation_split)))
    return (
        FusionClassificationDataset(
            samples[:split_index],
            config,
            augment=True,
            base_pad_fraction=base_pad_fraction,
            class0_pad_multiplier=class0_pad_multiplier,
        ),
        FusionClassificationDataset(
            samples[split_index:],
            config,
            augment=False,
            base_pad_fraction=base_pad_fraction,
            class0_pad_multiplier=class0_pad_multiplier,
        ),
    )


def build_fusion_visual_datasets(
    dataset_root: Path,
    class_mapping: dict[str, int],
    config: V31Config,
    seed: int = 42,
    validation_split: float = 0.15,
) -> tuple[FusionExternalDataset, FusionExternalDataset]:
    base_train, base_val = build_roboflow_multiclass_datasets(dataset_root, class_mapping, config, seed=seed, validation_split=validation_split)
    return (
        FusionExternalDataset(base_train.samples, config, augment=True),
        FusionExternalDataset(base_val.samples, config, augment=False),
    )


def build_class_focus_sampler(
    dataset: FusionClassificationDataset,
    class0_boost: float = 1.0,
    class2_boost: float = 1.0,
) -> WeightedRandomSampler:
    weights: list[float] = []
    for sample in dataset.samples:
        weight = 1.0
        if sample.class_id == 0:
            weight *= class0_boost
        elif sample.class_id == 2:
            weight *= class2_boost
        weights.append(weight)
    return WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)


__all__ = [
    "FusionClassificationDataset",
    "FusionExternalDataset",
    "build_fusion_datasets",
    "build_class_focus_sampler",
    "build_fusion_visual_datasets",
    "estimate_classifier_class_weights",
]
