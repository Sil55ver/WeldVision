from __future__ import annotations

import random
import json
from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from defect_app.datasets import IMAGENET_MEAN, IMAGENET_STD, Sample, collect_welding_samples
from .settings import V2Config


def _normalize(image: np.ndarray) -> torch.Tensor:
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image)


def _resize_image_and_mask(image: np.ndarray, mask: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    image_pil = Image.fromarray(image)
    mask_pil = Image.fromarray(mask.astype(np.uint8))
    image = np.array(image_pil.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    mask = np.array(mask_pil.resize((size, size), Image.Resampling.NEAREST), dtype=np.int64)
    return image, mask


def _resize_image(image: np.ndarray, size: int) -> np.ndarray:
    return np.array(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def _pad_to_square(image: np.ndarray, fill_value: int = 0) -> np.ndarray:
    height, width = image.shape[:2]
    if height == width:
        return image
    side = max(height, width)
    if image.ndim == 3:
        canvas = np.full((side, side, image.shape[2]), fill_value, dtype=np.uint8)
    else:
        canvas = np.full((side, side), fill_value, dtype=np.uint8)
    offset_y = (side - height) // 2
    offset_x = (side - width) // 2
    canvas[offset_y:offset_y + height, offset_x:offset_x + width] = image
    return canvas


def _augment(image: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    if random.random() < 0.5:
        image = np.flip(image, axis=1).copy()
        if mask is not None:
            mask = np.flip(mask, axis=1).copy()
    if random.random() < 0.2:
        angle = random.randint(0, 3)
        if angle:
            image = np.rot90(image, angle).copy()
            if mask is not None:
                mask = np.rot90(mask, angle).copy()
    if random.random() < 0.3:
        image = np.clip(image.astype(np.float32) * random.uniform(0.92, 1.12) + random.uniform(-12, 12), 0, 255).astype(np.uint8)
    return image, mask


def _augment_classifier_crop(image: np.ndarray) -> np.ndarray:
    if random.random() < 0.5:
        image = np.flip(image, axis=1).copy()
    if random.random() < 0.25:
        angle = random.randint(0, 3)
        if angle:
            image = np.rot90(image, angle).copy()
    if random.random() < 0.35:
        image = np.clip(image.astype(np.float32) * random.uniform(0.88, 1.15) + random.uniform(-18, 18), 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        noise = np.random.normal(0.0, 4.0, size=image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return image


class BinarySegmentationDataset(Dataset):
    def __init__(self, samples: list[Sample], config: V2Config, augment: bool = False):
        self.samples = samples
        self.config = config
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        image = np.array(Image.open(sample.image_path).convert("RGB"), dtype=np.uint8)
        mask = np.array(Image.open(sample.mask_path).convert("L"), dtype=np.uint8)
        mask = (mask > 0).astype(np.int64)
        if self.augment:
            image, mask = _augment(image, mask)
        image, mask = _resize_image_and_mask(image, mask, self.config.image_size)
        return {
            "pixel_values": _normalize(image),
            "labels": torch.from_numpy(mask),
        }


@dataclass(slots=True)
class CropSample:
    image_path: Path
    mask_path: Path
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


def crop_sample_key(sample: CropSample) -> tuple[str, str, int, float, float, float, float]:
    return (
        str(Path(sample.image_path).resolve()),
        str(Path(sample.mask_path).resolve()),
        int(sample.class_id),
        round(float(sample.x_center), 6),
        round(float(sample.y_center), 6),
        round(float(sample.width), 6),
        round(float(sample.height), 6),
    )


@dataclass(slots=True)
class ClassificationImageSample:
    image_path: Path
    class_id: int


def collect_classifier_samples(welding_root: Path) -> list[CropSample]:
    result: list[CropSample] = []
    for image_path in sorted(welding_root.glob("*.jpg")):
        label_path = welding_root / f"{image_path.stem}.txt"
        mask_path = welding_root / f"{image_path.stem}.png"
        if not label_path.exists() or not mask_path.exists():
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            x_center, y_center, width, height = map(float, parts[1:])
            result.append(CropSample(image_path, mask_path, class_id, x_center, y_center, width, height))
    return result


def filter_crop_samples(samples: list[CropSample], exclude_keys: set[tuple[str, str, int, float, float, float, float]]) -> list[CropSample]:
    if not exclude_keys:
        return samples
    return [sample for sample in samples if crop_sample_key(sample) not in exclude_keys]


def collect_riawelc_samples(riawelc_root: Path, class_mapping: dict[str, int], include_no_defect: bool = False) -> list[ClassificationImageSample]:
    result: list[ClassificationImageSample] = []
    normalized_mapping = {key.upper(): value for key, value in class_mapping.items()}
    candidate_roots = [riawelc_root]
    dataset_partitioned = riawelc_root / "Dataset_partitioned"
    if dataset_partitioned.exists():
        candidate_roots.insert(0, dataset_partitioned)

    seen: set[Path] = set()
    for base_root in candidate_roots:
        if not base_root.exists():
            continue
        for pattern in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
            for image_path in base_root.rglob(pattern):
                parent_name = image_path.parent.name.upper()
                if parent_name in ("ND", "NODIFETTO") and not include_no_defect:
                    continue
                if parent_name not in normalized_mapping:
                    continue
                resolved = image_path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                result.append(ClassificationImageSample(image_path=resolved, class_id=normalized_mapping[parent_name]))
    return sorted(result, key=lambda sample: str(sample.image_path))


def collect_roboflow_multiclass_samples(split_root: Path, class_mapping: dict[str, int]) -> list[ClassificationImageSample]:
    csv_path = split_root / "_classes.csv"
    if not csv_path.exists():
        return []
    normalized_mapping = {key.strip().lower(): value for key, value in class_mapping.items()}
    result: list[ClassificationImageSample] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            filename = row.get("filename")
            if not filename:
                continue
            source_labels = [
                column_name
                for column_name, value in row.items()
                if column_name != "filename" and str(value).strip() == "1"
            ]
            if len(source_labels) != 1:
                continue
            source_label = source_labels[0].strip().lower()
            if source_label not in normalized_mapping:
                continue
            image_path = (split_root / filename).resolve()
            if not image_path.exists():
                continue
            result.append(ClassificationImageSample(image_path=image_path, class_id=normalized_mapping[source_label]))
    return result


def collect_tig_json_samples(split_root: Path, json_path: Path) -> list[ClassificationImageSample]:
    if not json_path.exists():
        return []
    mapping = json.loads(json_path.read_text(encoding="utf-8"))
    result: list[ClassificationImageSample] = []
    for relative_path, class_id in mapping.items():
        image_path = (split_root / relative_path).resolve()
        if not image_path.exists():
            continue
        result.append(ClassificationImageSample(image_path=image_path, class_id=int(class_id)))
    return result


class DefectClassificationDataset(Dataset):
    def __init__(self, samples: list[CropSample], config: V2Config, augment: bool = False):
        self.samples = samples
        self.config = config
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        crop = self.load_crop(index)
        if self.augment:
            crop = _augment_classifier_crop(crop)
        crop = _pad_to_square(crop)
        crop = _resize_image(crop, self.config.classifier_image_size)
        return {
            "pixel_values": _normalize(crop),
            "labels": torch.tensor(sample.class_id, dtype=torch.long),
        }

    def load_crop(self, index: int) -> np.ndarray:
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
        return self._extract_roi(image, mask, x1, y1, x2, y2, sample.class_id)

    def _extract_roi(self, image: np.ndarray, mask: np.ndarray, x1: int, y1: int, x2: int, y2: int, class_id: int) -> np.ndarray:
        mask_crop = mask[y1:y2, x1:x2] > 0
        image_crop = image[y1:y2, x1:x2]
        if mask_crop.any():
            ys, xs = np.where(mask_crop)
            margin = 10 if class_id == 0 else 6
            tight_x1 = max(int(xs.min()) - margin, 0)
            tight_y1 = max(int(ys.min()) - margin, 0)
            tight_x2 = min(int(xs.max()) + margin + 1, image_crop.shape[1])
            tight_y2 = min(int(ys.max()) + margin + 1, image_crop.shape[0])
            roi = image_crop[tight_y1:tight_y2, tight_x1:tight_x2]
            if roi.size > 0:
                if self.augment:
                    roi = self._apply_multi_view_crop(roi, class_id)
                return roi
        return image_crop

    def _apply_multi_view_crop(self, roi: np.ndarray, class_id: int) -> np.ndarray:
        height, width = roi.shape[:2]
        if height < 32 or width < 32:
            return roi
        scale_low = 0.75 if class_id == 0 else 0.82
        scale_high = 1.0
        scale = random.uniform(scale_low, scale_high)
        crop_w = max(int(width * scale), 24)
        crop_h = max(int(height * scale), 24)
        max_x = max(width - crop_w, 0)
        max_y = max(height - crop_h, 0)
        start_x = random.randint(0, max_x) if max_x > 0 else 0
        start_y = random.randint(0, max_y) if max_y > 0 else 0
        return roi[start_y:start_y + crop_h, start_x:start_x + crop_w]


class ExternalClassificationDataset(Dataset):
    def __init__(self, samples: list[ClassificationImageSample], config: V2Config, augment: bool = False):
        self.samples = samples
        self.config = config
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        image = np.array(Image.open(sample.image_path).convert("RGB"), dtype=np.uint8)
        if self.augment:
            image = _augment_classifier_crop(image)
        image = _pad_to_square(image)
        image = _resize_image(image, self.config.classifier_image_size)
        return {
            "pixel_values": _normalize(image),
            "labels": torch.tensor(sample.class_id, dtype=torch.long),
        }


def build_binary_seg_datasets(config: V2Config, validation_split: float = 0.15, seed: int = 42) -> tuple[BinarySegmentationDataset, BinarySegmentationDataset]:
    samples = collect_welding_samples(config.project_root / "images_bbox_mask")
    random.Random(seed).shuffle(samples)
    split_index = max(1, int(len(samples) * (1.0 - validation_split)))
    return (
        BinarySegmentationDataset(samples[:split_index], config, augment=True),
        BinarySegmentationDataset(samples[split_index:], config, augment=False),
    )


def build_classifier_datasets(
    config: V2Config,
    validation_split: float = 0.15,
    seed: int = 42,
    train_exclude_keys: set[tuple[str, str, int, float, float, float, float]] | None = None,
) -> tuple[DefectClassificationDataset, DefectClassificationDataset]:
    samples = collect_classifier_samples(config.project_root / "images_bbox_mask")
    random.Random(seed).shuffle(samples)
    split_index = max(1, int(len(samples) * (1.0 - validation_split)))
    train_samples = samples[:split_index]
    if train_exclude_keys:
        train_samples = filter_crop_samples(train_samples, train_exclude_keys)
    return (
        DefectClassificationDataset(train_samples, config, augment=True),
        DefectClassificationDataset(samples[split_index:], config, augment=False),
    )


def build_external_classifier_datasets(
    samples: list[ClassificationImageSample],
    config: V2Config,
    validation_split: float = 0.15,
    seed: int = 42,
) -> tuple[ExternalClassificationDataset, ExternalClassificationDataset]:
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    split_index = max(1, int(len(shuffled) * (1.0 - validation_split)))
    return (
        ExternalClassificationDataset(shuffled[:split_index], config, augment=True),
        ExternalClassificationDataset(shuffled[split_index:], config, augment=False),
    )


def build_riawelc_datasets(
    riawelc_root: Path,
    class_mapping: dict[str, int],
    config: V2Config,
    seed: int = 42,
    include_no_defect: bool = False,
    validation_split: float = 0.15,
) -> tuple[ExternalClassificationDataset, ExternalClassificationDataset]:
    normalized_mapping = {key.upper(): value for key, value in class_mapping.items()}
    dataset_root = riawelc_root / "Dataset_partitioned" if (riawelc_root / "Dataset_partitioned").exists() else riawelc_root
    training_dir = dataset_root / "training"
    validation_dir = dataset_root / "validation"

    if training_dir.exists() and validation_dir.exists():
        train_samples = collect_riawelc_samples(training_dir, normalized_mapping, include_no_defect=include_no_defect)
        val_samples = collect_riawelc_samples(validation_dir, normalized_mapping, include_no_defect=include_no_defect)
        return (
            ExternalClassificationDataset(train_samples, config, augment=True),
            ExternalClassificationDataset(val_samples, config, augment=False),
        )

    samples = collect_riawelc_samples(dataset_root, normalized_mapping, include_no_defect=include_no_defect)
    return build_external_classifier_datasets(samples, config, validation_split=validation_split, seed=seed)


def build_roboflow_multiclass_datasets(
    dataset_root: Path,
    class_mapping: dict[str, int],
    config: V2Config,
    seed: int = 42,
    validation_split: float = 0.15,
) -> tuple[ExternalClassificationDataset, ExternalClassificationDataset]:
    train_dir = dataset_root / "train"
    valid_dir = dataset_root / "valid"
    if train_dir.exists() and valid_dir.exists():
        train_samples = collect_roboflow_multiclass_samples(train_dir, class_mapping)
        val_samples = collect_roboflow_multiclass_samples(valid_dir, class_mapping)
        return (
            ExternalClassificationDataset(train_samples, config, augment=True),
            ExternalClassificationDataset(val_samples, config, augment=False),
        )

    all_samples = []
    for split_name in ("train", "valid", "test"):
        split_dir = dataset_root / split_name
        if split_dir.exists():
            all_samples.extend(collect_roboflow_multiclass_samples(split_dir, class_mapping))
    return build_external_classifier_datasets(all_samples, config, validation_split=validation_split, seed=seed)


def build_tig_json_datasets(
    dataset_root: Path,
    config: V2Config,
    seed: int = 42,
    validation_split: float = 0.15,
) -> tuple[ExternalClassificationDataset, ExternalClassificationDataset, int]:
    train_dir = dataset_root / "train"
    valid_dir = dataset_root / "valid"
    train_samples = collect_tig_json_samples(train_dir, train_dir / "train.json") if train_dir.exists() else []
    val_samples = collect_tig_json_samples(valid_dir, valid_dir / "valid.json") if valid_dir.exists() else []
    all_samples = train_samples + val_samples
    num_classes = max((sample.class_id for sample in all_samples), default=-1) + 1

    if train_samples and val_samples:
        return (
            ExternalClassificationDataset(train_samples, config, augment=True),
            ExternalClassificationDataset(val_samples, config, augment=False),
            num_classes,
        )

    fallback_root = dataset_root
    if (dataset_root / "ss304").exists():
        fallback_root = dataset_root / "ss304"
    merged_samples: list[ClassificationImageSample] = []
    for split_name in ("train", "valid", "test"):
        split_dir = fallback_root / split_name
        json_path = split_dir / f"{split_name}.json"
        if split_dir.exists() and json_path.exists():
            merged_samples.extend(collect_tig_json_samples(split_dir, json_path))
    train_dataset, val_dataset = build_external_classifier_datasets(merged_samples, config, validation_split=validation_split, seed=seed)
    num_classes = max((sample.class_id for sample in merged_samples), default=-1) + 1
    return train_dataset, val_dataset, num_classes


def estimate_classifier_class_weights(dataset: DefectClassificationDataset, num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for sample in dataset.samples:
        counts[sample.class_id] += 1
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = np.sqrt(weights)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_classifier_sampler(dataset: DefectClassificationDataset) -> WeightedRandomSampler:
    sample_weights: list[float] = []
    for sample in dataset.samples:
        if sample.class_id == 0:
            sample_weights.append(1.9)
        elif sample.class_id == 2:
            sample_weights.append(1.2)
        else:
            sample_weights.append(1.0)
    return WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.double), num_samples=len(sample_weights), replacement=True)
