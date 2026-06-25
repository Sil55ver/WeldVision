from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch


@dataclass(slots=True)
class DefectInstance:
    label_id: int
    label_name: str
    confidence: float
    area: int
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]


def multiclass_dice_loss(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    probabilities = torch.softmax(logits, dim=1)
    one_hot = torch.nn.functional.one_hot(labels, num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = torch.sum(probabilities * one_hot, dims)
    cardinality = torch.sum(probabilities + one_hot, dims)
    dice = (2.0 * intersection + 1e-6) / (cardinality + 1e-6)
    return 1.0 - dice.mean()


def compute_segmentation_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    class_names: list[str] | None = None,
) -> dict[str, float | dict[str, dict[str, float]]]:
    predictions = torch.argmax(logits, dim=1)
    correct = (predictions == labels).float().mean().item()
    ious: list[float] = []
    dice_scores: list[float] = []
    per_class: dict[str, dict[str, float]] = {}

    for class_id in range(1, num_classes):
        pred_mask = predictions == class_id
        true_mask = labels == class_id
        intersection = torch.logical_and(pred_mask, true_mask).sum().item()
        union = torch.logical_or(pred_mask, true_mask).sum().item()
        class_label = class_names[class_id] if class_names and class_id < len(class_names) else f"class_{class_id}"
        if union == 0:
            per_class[class_label] = {
                "iou": 0.0,
                "dice": 0.0,
                "support": 0.0,
            }
            continue
        pred_sum = pred_mask.sum().item()
        true_sum = true_mask.sum().item()
        iou = intersection / max(union, 1)
        dice = (2 * intersection) / max(pred_sum + true_sum, 1)
        ious.append(iou)
        dice_scores.append(dice)
        per_class[class_label] = {
            "iou": float(iou),
            "dice": float(dice),
            "support": float(true_sum),
        }

    return {
        "pixel_accuracy": correct,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
        "per_class": per_class,
    }


def logits_to_mask(logits: torch.Tensor, original_shape: tuple[int, int]) -> np.ndarray:
    probabilities = torch.softmax(logits, dim=1)
    probabilities = torch.nn.functional.interpolate(
        probabilities,
        size=original_shape,
        mode="bilinear",
        align_corners=False,
    )
    return probabilities.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)


def extract_instances(mask: np.ndarray, confidence_map: np.ndarray, class_names: list[str], min_area: int = 40) -> list[DefectInstance]:
    instances: list[DefectInstance] = []
    for class_id in range(1, len(class_names)):
        binary = (mask == class_id).astype(np.uint8)
        if binary.sum() == 0:
            continue
        component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for component_id in range(1, component_count):
            x, y, width, height, area = stats[component_id]
            if area < min_area:
                continue
            component_mask = labels == component_id
            confidence = float(confidence_map[class_id][component_mask].mean()) if component_mask.any() else 0.0
            centroid_x, centroid_y = centroids[component_id]
            instances.append(
                DefectInstance(
                    label_id=class_id,
                    label_name=class_names[class_id],
                    confidence=confidence,
                    area=int(area),
                    bbox=(int(x), int(y), int(x + width), int(y + height)),
                    center=(int(centroid_x), int(centroid_y)),
                )
            )
    instances.sort(key=lambda item: item.confidence, reverse=True)
    return instances


def build_overlay(image: np.ndarray, mask: np.ndarray, class_names: list[str], alpha: float = 0.45) -> np.ndarray:
    colors = [
        (0, 0, 0),
        (239, 83, 80),
        (38, 166, 154),
        (255, 202, 40),
        (66, 165, 245),
        (171, 71, 188),
    ]
    overlay = image.copy()
    for class_id in range(1, len(class_names)):
        color = colors[class_id % len(colors)]
        overlay[mask == class_id] = color
    return cv2.addWeighted(image, 1.0 - alpha, overlay, alpha, 0.0)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
