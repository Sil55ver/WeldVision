from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from .settings import AppConfig

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(slots=True)
class Sample:
    image_path: Path
    mask_path: Path
    source: str
    boxes: list[tuple[int, float, float, float, float]]


def _load_rgb(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    return np.array(image, dtype=np.uint8)


def _resize_image_and_mask(image: np.ndarray, mask: np.ndarray, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    image_pil = Image.fromarray(image)
    mask_pil = Image.fromarray(mask.astype(np.uint8))
    image_resized = image_pil.resize((image_size, image_size), Image.Resampling.BILINEAR)
    mask_resized = mask_pil.resize((image_size, image_size), Image.Resampling.NEAREST)
    return np.array(image_resized, dtype=np.uint8), np.array(mask_resized, dtype=np.int64)


def _normalize_image(image: np.ndarray) -> torch.Tensor:
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


def _clip_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def _apply_augmentations(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        image = np.flip(image, axis=1).copy()
        mask = np.flip(mask, axis=1).copy()

    if random.random() < 0.2:
        image = np.flip(image, axis=0).copy()
        mask = np.flip(mask, axis=0).copy()

    if random.random() < 0.5:
        rotations = random.randint(0, 3)
        if rotations:
            image = np.rot90(image, rotations).copy()
            mask = np.rot90(mask, rotations).copy()

    if random.random() < 0.35:
        scale = random.uniform(0.9, 1.12)
        bias = random.uniform(-14.0, 14.0)
        image = _clip_uint8(image.astype(np.float32) * scale + bias)

    if random.random() < 0.2:
        noise = np.random.normal(0.0, 4.0, size=image.shape)
        image = _clip_uint8(image.astype(np.float32) + noise)

    return image, mask


def _crop_to_window(
    image: np.ndarray,
    mask: np.ndarray,
    center_x: int,
    center_y: int,
    crop_width: int,
    crop_height: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    crop_width = min(max(crop_width, 32), width)
    crop_height = min(max(crop_height, 32), height)
    x1 = max(min(center_x - crop_width // 2, width - crop_width), 0)
    y1 = max(min(center_y - crop_height // 2, height - crop_height), 0)
    x2 = x1 + crop_width
    y2 = y1 + crop_height
    return image[y1:y2, x1:x2].copy(), mask[y1:y2, x1:x2].copy()


def collect_welding_samples(welding_root: Path) -> list[Sample]:
    samples: list[Sample] = []
    for image_path in sorted(welding_root.glob("*.jpg")):
        stem = image_path.stem
        mask_path = welding_root / f"{stem}.png"
        label_path = welding_root / f"{stem}.txt"
        if not mask_path.exists() or not label_path.exists():
            continue

        boxes: list[tuple[int, float, float, float, float]] = []
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            parts = raw_line.split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            x_center, y_center, width, height = map(float, parts[1:])
            boxes.append((class_id, x_center, y_center, width, height))

        if boxes:
            samples.append(Sample(image_path=image_path, mask_path=mask_path, source="welding", boxes=boxes))
    return samples


def collect_gdxray_samples(gdxray_root: Path) -> list[Sample]:
    source_images_dir = gdxray_root / "W0001"
    masks_dir = gdxray_root / "W0002"
    image_paths = sorted(source_images_dir.glob("*.png"))
    mask_paths = sorted(masks_dir.glob("*.png"))
    pairs = zip(image_paths, mask_paths, strict=False)

    return [
        Sample(image_path=image_path, mask_path=mask_path, source="gdxray", boxes=[])
        for image_path, mask_path in pairs
    ]


class DefectSegmentationDataset(Dataset):
    def __init__(self, samples: list[Sample], config: AppConfig, augment: bool = False, focus_crop_prob: float = 0.45):
        self.samples = samples
        self.config = config
        self.augment = augment
        self.focus_crop_prob = focus_crop_prob

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        image = _load_rgb(sample.image_path)
        raw_mask = np.array(Image.open(sample.mask_path).convert("L"), dtype=np.uint8)
        mask = self._build_mask(raw_mask, sample, image.shape[1], image.shape[0])
        if self.augment:
            image, mask = self._apply_focus_crop(image, mask, sample)
            image, mask = _apply_augmentations(image, mask)
        image, mask = _resize_image_and_mask(image, mask, self.config.image_size)
        return {
            "pixel_values": _normalize_image(image),
            "labels": torch.from_numpy(mask.astype(np.int64)),
        }

    def _build_mask(self, raw_mask: np.ndarray, sample: Sample, width: int, height: int) -> np.ndarray:
        binary_mask = (raw_mask > 0).astype(np.uint8)

        if sample.source == "gdxray":
            return binary_mask.astype(np.int64) * self.config.gdxray_class_index

        class_mask = np.zeros_like(binary_mask, dtype=np.int64)
        for class_id, x_center, y_center, box_width, box_height in sample.boxes:
            x1 = max(int((x_center - box_width / 2.0) * width), 0)
            y1 = max(int((y_center - box_height / 2.0) * height), 0)
            x2 = min(int((x_center + box_width / 2.0) * width), width)
            y2 = min(int((y_center + box_height / 2.0) * height), height)
            region = binary_mask[y1:y2, x1:x2]
            class_mask[y1:y2, x1:x2][region > 0] = class_id + 1

        if np.count_nonzero(class_mask) == 0 and sample.boxes:
            class_mask[binary_mask > 0] = sample.boxes[0][0] + 1
        return class_mask

    def _apply_focus_crop(self, image: np.ndarray, mask: np.ndarray, sample: Sample) -> tuple[np.ndarray, np.ndarray]:
        if random.random() >= self.focus_crop_prob:
            return image, mask
        if sample.source != "welding" or not sample.boxes:
            return image, mask

        height, width = image.shape[:2]
        weighted_boxes = []
        for class_id, x_center, y_center, box_width, box_height in sample.boxes:
            class_weight = 2.2 if class_id == 2 else 1.4 if class_id == 0 else 1.0
            weighted_boxes.append(((class_id, x_center, y_center, box_width, box_height), class_weight))
        selected_box = random.choices(
            [item[0] for item in weighted_boxes],
            weights=[item[1] for item in weighted_boxes],
            k=1,
        )[0]

        _, x_center, y_center, box_width, box_height = selected_box
        center_x = int(x_center * width)
        center_y = int(y_center * height)
        crop_width = int(width * random.uniform(0.5, 0.85))
        crop_height = int(height * random.uniform(0.5, 0.85))
        crop_width = max(crop_width, int(box_width * width * 2.2))
        crop_height = max(crop_height, int(box_height * height * 2.2))
        return _crop_to_window(image, mask, center_x, center_y, crop_width, crop_height)


def build_datasets(
    config: AppConfig,
    validation_split: float = 0.15,
    seed: int = 42,
    use_augmentations: bool = True,
    use_gdxray: bool = True,
) -> tuple[Dataset, Dataset]:
    samples = collect_welding_samples(config.welding_root)
    if use_gdxray and config.gdxray_root.exists():
        samples.extend(collect_gdxray_samples(config.gdxray_root))

    random.Random(seed).shuffle(samples)
    split_index = max(1, int(len(samples) * (1.0 - validation_split)))
    train_samples = samples[:split_index]
    val_samples = samples[split_index:]
    return (
        DefectSegmentationDataset(train_samples, config, augment=use_augmentations),
        DefectSegmentationDataset(val_samples, config, augment=False),
    )


def estimate_class_weights(
    dataset: DefectSegmentationDataset,
    num_classes: int,
    background_scale: float = 0.6,
    min_weight: float = 0.5,
    max_weight: float = 2.5,
) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for sample in dataset.samples:
        image = _load_rgb(sample.image_path)
        raw_mask = np.array(Image.open(sample.mask_path).convert("L"), dtype=np.uint8)
        mask = dataset._build_mask(raw_mask, sample, image.shape[1], image.shape[0])
        _, resized_mask = _resize_image_and_mask(image, mask, dataset.config.image_size)
        bincount = np.bincount(resized_mask.reshape(-1), minlength=num_classes)
        counts += bincount

    present_mask = counts > 0
    safe_counts = np.maximum(counts, 1.0)
    weights = safe_counts.sum() / (num_classes * safe_counts)
    weights = np.sqrt(weights)
    if present_mask.any():
        weights[present_mask] = weights[present_mask] / weights[present_mask].mean()
    weights[0] *= background_scale
    weights[present_mask] = np.clip(weights[present_mask], min_weight, max_weight)
    weights[~present_mask] = 0.0
    if present_mask.any():
        weights[present_mask] = weights[present_mask] / weights[present_mask].mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_sample_sampler(dataset: DefectSegmentationDataset, include_gdxray: bool = True) -> WeightedRandomSampler:
    sample_weights: list[float] = []
    for sample in dataset.samples:
        weight = 1.0
        if sample.source == "gdxray":
            weight = 1.15 if include_gdxray else 0.0
        elif sample.boxes:
            classes = {class_id for class_id, *_ in sample.boxes}
            if 2 in classes:
                weight = max(weight, 2.2)
            if 0 in classes:
                weight = max(weight, 1.4)
            if 1 in classes:
                weight = max(weight, 1.1)
        sample_weights.append(weight)

    weights_tensor = torch.tensor(sample_weights, dtype=torch.double)
    return WeightedRandomSampler(weights_tensor, num_samples=len(sample_weights), replacement=True)
