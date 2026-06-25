from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from defect_app.utils import build_overlay
from defect_app_v2.models import create_defect_classifier
from defect_app_v2.models import create_binary_segformer
from defect_app_v2.utils import DetectionV2, extract_regions, logits_to_binary_mask
from defect_app_v3.datasets import build_mask_guided_crop
from .datasets import normalize_fusion, pad_to_square, resize_image
from .models import create_fusion_classifier
from .settings import V31Config, build_v31_config


@dataclass(slots=True)
class PredictionV31:
    image: np.ndarray
    mask: np.ndarray
    overlay: np.ndarray
    detections: list[DetectionV2]


class DefectPipelineV31:
    def __init__(self, config: V31Config | None = None, device: str | None = None):
        self.config = config or build_v31_config()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seg_model = create_binary_segformer(self.config.pretrained_segformer_name).to(self.device)
        self.cls_model = create_fusion_classifier(len(self.config.class_names), backbone=self.config.classifier_backbone).to(self.device)
        self.v2_cls_model = create_defect_classifier(len(self.config.class_names), backbone=self.config.classifier_backbone).to(self.device)
        if self.config.seg_checkpoint_path.exists():
            self.seg_model.load_state_dict(torch.load(self.config.seg_checkpoint_path, map_location=self.device, weights_only=False))
        if self.config.cls_checkpoint_path.exists():
            self._load_classifier_checkpoint(self.config.cls_checkpoint_path)
        if self.config.use_v2_ensemble and self.config.v2_cls_checkpoint_path.exists():
            self._load_v2_classifier_checkpoint(self.config.v2_cls_checkpoint_path)
        self.seg_model.eval()
        self.cls_model.eval()
        self.v2_cls_model.eval()

    def predict(self, image_path: str | Path) -> PredictionV31:
        image = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        return self.predict_array(image)

    def predict_array(self, image: np.ndarray) -> PredictionV31:
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        seg_tensor = self._preprocess_seg(image).to(self.device)
        with torch.inference_mode():
            seg_logits = self.seg_model(pixel_values=seg_tensor).logits
        mask = logits_to_binary_mask(seg_logits, image.shape[:2])
        overlay = build_overlay(image, mask, ["background", "defect"])
        detections: list[DetectionV2] = []
        for x1, y1, x2, y2, area in extract_regions(mask):
            roi = image[y1:y2, x1:x2].copy()
            guided = build_mask_guided_crop(image, mask, x1, y1, x2, y2, background_scale=0.28)
            probabilities = self._classify_with_tta(roi, guided)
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
        return PredictionV31(image=image, mask=mask, overlay=overlay, detections=detections)

    def _preprocess_seg(self, image: np.ndarray) -> torch.Tensor:
        image = resize_image(image, self.config.image_size).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        image = np.transpose(image, (2, 0, 1))
        return torch.from_numpy(image).unsqueeze(0)

    def _classify_with_tta(self, roi: np.ndarray, guided: np.ndarray) -> np.ndarray:
        roi = resize_image(pad_to_square(roi), self.config.classifier_image_size)
        guided = resize_image(pad_to_square(guided), self.config.classifier_image_size)
        views = [(roi, guided), (np.flip(roi, axis=1).copy(), np.flip(guided, axis=1).copy())]
        probabilities = []
        with torch.inference_mode():
            for roi_view, guided_view in views:
                tensor = normalize_fusion(roi_view, guided_view).unsqueeze(0).to(self.device)
                logits = self.cls_model(tensor)
                probabilities.append(torch.softmax(logits, dim=1).squeeze(0).cpu().numpy())
        fusion_probabilities = np.mean(probabilities, axis=0)
        if not self.config.use_v2_ensemble or not self.config.v2_cls_checkpoint_path.exists():
            return fusion_probabilities
        v2_probabilities = self._classify_v2_with_tta(roi)
        return (fusion_probabilities + v2_probabilities) / 2.0

    def _classify_v2_with_tta(self, roi: np.ndarray) -> np.ndarray:
        if roi.size == 0:
            roi = np.zeros((self.config.v2_classifier_image_size, self.config.v2_classifier_image_size, 3), dtype=np.uint8)
        views = [roi, np.flip(roi, axis=1).copy()]
        height, width = roi.shape[:2]
        for scale in (0.9, 0.75):
            crop_w = max(int(width * scale), 24)
            crop_h = max(int(height * scale), 24)
            x1 = max((width - crop_w) // 2, 0)
            y1 = max((height - crop_h) // 2, 0)
            views.append(roi[y1:y1 + crop_h, x1:x1 + crop_w].copy())

        probabilities = []
        with torch.inference_mode():
            for view in views:
                tensor = self._preprocess_v2_cls(view).to(self.device)
                logits = self.v2_cls_model(tensor)
                probabilities.append(torch.softmax(logits, dim=1).squeeze(0).cpu().numpy())
        return np.mean(probabilities, axis=0)

    def _preprocess_v2_cls(self, image: np.ndarray) -> torch.Tensor:
        image = resize_image(image, self.config.v2_classifier_image_size).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        image = np.transpose(image, (2, 0, 1))
        return torch.from_numpy(image).unsqueeze(0)

    def _load_classifier_checkpoint(self, checkpoint_path: Path) -> None:
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        current_state = self.cls_model.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in current_state and current_state[key].shape == value.shape
        }
        self.cls_model.load_state_dict(compatible, strict=False)

    def _load_v2_classifier_checkpoint(self, checkpoint_path: Path) -> None:
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        current_state = self.v2_cls_model.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in current_state and current_state[key].shape == value.shape
        }
        self.v2_cls_model.load_state_dict(compatible, strict=False)
