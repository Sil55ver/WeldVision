from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import create_model
from .settings import AppConfig
from .utils import DefectInstance, build_overlay, extract_instances, logits_to_mask


@dataclass(slots=True)
class PredictionResult:
    image: np.ndarray
    mask: np.ndarray
    overlay: np.ndarray
    instances: list[DefectInstance]


class DefectPredictor:
    def __init__(self, config: AppConfig, device: str | None = None):
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = create_model(config.pretrained_model_name, config.class_names).to(self.device)
        if config.checkpoint_path.exists():
            checkpoint = torch.load(config.checkpoint_path, map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict(self, image_path: str | Path) -> PredictionResult:
        image_path = Path(image_path)
        image = np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        tensor = self._preprocess(image).to(self.device)

        with torch.inference_mode():
            output = self.model(pixel_values=tensor)
            logits = output.logits
            confidence_map = torch.softmax(
                torch.nn.functional.interpolate(
                    logits,
                    size=image.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                ),
                dim=1,
            ).squeeze(0).cpu().numpy()

        mask = logits_to_mask(logits, image.shape[:2])
        overlay = build_overlay(image, mask, self.config.class_names)
        instances = extract_instances(mask, confidence_map, self.config.class_names)
        return PredictionResult(image=image, mask=mask, overlay=overlay, instances=instances)

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        pil_image = Image.fromarray(image).resize((self.config.image_size, self.config.image_size), Image.Resampling.BILINEAR)
        data = np.array(pil_image, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        data = (data - mean) / std
        data = np.transpose(data, (2, 0, 1))
        return torch.from_numpy(data).unsqueeze(0)
