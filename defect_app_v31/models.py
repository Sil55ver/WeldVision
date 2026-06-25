from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34


def create_fusion_classifier(num_classes: int, backbone: str = "resnet18", dropout: float = 0.25) -> nn.Module:
    if backbone == "resnet18":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    elif backbone == "resnet34":
        model = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Unsupported classifier backbone: {backbone}")

    old_conv = model.conv1
    new_conv = nn.Conv2d(
        6,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    with torch.no_grad():
        new_conv.weight[:, :3] = old_conv.weight
        new_conv.weight[:, 3:] = old_conv.weight
        new_conv.weight.mul_(0.5)
    model.conv1 = new_conv
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model

