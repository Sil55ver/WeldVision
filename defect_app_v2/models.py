from __future__ import annotations

import json
from pathlib import Path

import torch.nn as nn
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def create_binary_segformer(pretrained_name: str) -> SegformerForSemanticSegmentation:
    config_path = Path(pretrained_name)
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            config_payload = json.load(handle)
        config = SegformerConfig.from_dict(config_payload)
        config.num_labels = 2
        config.id2label = {0: "background", 1: "defect"}
        config.label2id = {"background": 0, "defect": 1}
        return SegformerForSemanticSegmentation(config)
    return SegformerForSemanticSegmentation.from_pretrained(
        pretrained_name,
        num_labels=2,
        id2label={0: "background", 1: "defect"},
        label2id={"background": 0, "defect": 1},
        ignore_mismatched_sizes=True,
    )


def create_defect_classifier(num_classes: int, backbone: str = "resnet34", dropout: float = 0.25) -> nn.Module:
    if backbone == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    elif backbone == "resnet34":
        model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Unsupported classifier backbone: {backbone}")
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model
