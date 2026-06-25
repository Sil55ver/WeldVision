from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass(slots=True)
class DetectionV2:
    label_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    area: int


def binary_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    predictions = torch.argmax(logits, dim=1)
    pixel_accuracy = (predictions == labels).float().mean().item()
    pred_mask = predictions == 1
    true_mask = labels == 1
    intersection = torch.logical_and(pred_mask, true_mask).sum().item()
    union = torch.logical_or(pred_mask, true_mask).sum().item()
    pred_sum = pred_mask.sum().item()
    true_sum = true_mask.sum().item()
    iou = intersection / max(union, 1)
    dice = (2 * intersection) / max(pred_sum + true_sum, 1)
    return {"pixel_accuracy": pixel_accuracy, "mean_iou": iou, "dice": dice}


def classification_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    return (predictions == labels).float().mean().item()


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor, class_names: list[str]) -> dict[str, float | dict[str, float]]:
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item()
    per_class: dict[str, float] = {}
    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for true_id, pred_id in zip(labels.cpu().numpy().tolist(), predictions.cpu().numpy().tolist(), strict=False):
        confusion[true_id, pred_id] += 1
    for class_id, class_name in enumerate(class_names):
        mask = labels == class_id
        if mask.sum().item() == 0:
            continue
        per_class[class_name] = (predictions[mask] == labels[mask]).float().mean().item()
    return {"accuracy": accuracy, "per_class": per_class, "confusion": confusion}


def logits_to_binary_mask(logits: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    probabilities = torch.softmax(logits, dim=1)
    probabilities = torch.nn.functional.interpolate(probabilities, size=size, mode="bilinear", align_corners=False)
    return probabilities.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)


def extract_regions(mask: np.ndarray, min_area: int = 40) -> list[tuple[int, int, int, int, int]]:
    binary = (mask > 0).astype(np.uint8)
    components, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = []
    for component_id in range(1, components):
        x, y, width, height, area = stats[component_id]
        if area < min_area:
            continue
        result.append((int(x), int(y), int(x + width), int(y + height), int(area)))
    return result
