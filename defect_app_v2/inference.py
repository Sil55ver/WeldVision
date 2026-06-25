from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from defect_app.utils import build_overlay
from .models import create_binary_segformer, create_defect_classifier
from .settings import V2Config, build_v2_config
from .utils import DetectionV2, extract_regions, logits_to_binary_mask


@dataclass(slots=True)
class PredictionV2:
    image: np.ndarray
    mask: np.ndarray
    overlay: np.ndarray
    detections: list[DetectionV2]


class DefectPipelineV2:
    def __init__(self, config: V2Config | None = None, device: str | None = None):
        self.config = config or build_v2_config()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seg_model = create_binary_segformer(self.config.pretrained_segformer_name).to(self.device)
        self.cls_model = create_defect_classifier(len(self.config.class_names), backbone=self.config.classifier_backbone).to(self.device)
        if self.config.seg_checkpoint_path.exists():
            self.seg_model.load_state_dict(torch.load(self.config.seg_checkpoint_path, map_location=self.device, weights_only=False))
        if self.config.cls_checkpoint_path.exists():
            self._load_classifier_checkpoint(self.config.cls_checkpoint_path)
        self.seg_model.eval()
        self.cls_model.eval()

    def predict(self, image_path: str | Path) -> PredictionV2:
        image = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        seg_tensor = self._preprocess(image, self.config.image_size).to(self.device)
        with torch.inference_mode():
            seg_logits = self.seg_model(pixel_values=seg_tensor).logits
        mask = logits_to_binary_mask(seg_logits, image.shape[:2])
        overlay = build_overlay(image, mask, ["background", "defect"])
        detections = []
        for x1, y1, x2, y2, area in extract_regions(mask):
            crop = image[y1:y2, x1:x2]
            probabilities = self._classify_with_tta(crop)
            label_id = int(probabilities.argmax())
            confidence = float(probabilities[label_id])
            detections.append(
                DetectionV2(
                    label_name=self.config.class_names[label_id],
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    center=((x1 + x2) // 2, (y1 + y2) // 2),
                    area=area,
                )
            )
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return PredictionV2(image=image, mask=mask, overlay=overlay, detections=detections)

    def _preprocess(self, image: np.ndarray, size: int) -> torch.Tensor:
        image = np.array(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        image = np.transpose(image, (2, 0, 1))
        return torch.from_numpy(image).unsqueeze(0)

    def _classify_with_tta(self, crop: np.ndarray) -> np.ndarray:
        views = self._build_tta_views(crop)
        probabilities = []
        with torch.inference_mode():
            for view in views:
                tensor = self._preprocess(view, self.config.classifier_image_size).to(self.device)
                logits = self.cls_model(tensor)
                probabilities.append(torch.softmax(logits, dim=1).squeeze(0).cpu().numpy())
        return np.mean(probabilities, axis=0)

    def _build_tta_views(self, crop: np.ndarray) -> list[np.ndarray]:
        if crop.size == 0:
            return [np.zeros((self.config.classifier_image_size, self.config.classifier_image_size, 3), dtype=np.uint8)]
        views = [crop, np.flip(crop, axis=1).copy()]
        height, width = crop.shape[:2]
        for scale in (0.9, 0.75):
            crop_w = max(int(width * scale), 24)
            crop_h = max(int(height * scale), 24)
            x1 = max((width - crop_w) // 2, 0)
            y1 = max((height - crop_h) // 2, 0)
            views.append(crop[y1:y1 + crop_h, x1:x1 + crop_w].copy())
        return views

    def _load_classifier_checkpoint(self, checkpoint_path: Path) -> None:
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        current_state = self.cls_model.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in current_state and current_state[key].shape == value.shape
        }
        self.cls_model.load_state_dict(compatible, strict=False)
