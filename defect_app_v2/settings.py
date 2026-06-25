from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from defect_app.settings import build_app_config


@dataclass(slots=True)
class V2Config:
    project_root: Path
    checkpoints_dir: Path
    image_size: int
    classifier_image_size: int
    seg_checkpoint_path: Path
    cls_checkpoint_path: Path
    class_names: list[str]
    pretrained_segformer_name: str
    classifier_backbone: str


def build_v2_config(
    project_root: str | Path | None = None,
    image_size: int = 512,
    classifier_image_size: int = 256,
    classifier_backbone: str = "resnet18",
) -> V2Config:
    base = build_app_config(project_root=project_root, image_size=image_size, include_gdxray_class=False)
    root = base.project_root
    return V2Config(
        project_root=root,
        checkpoints_dir=root / "checkpoints",
        image_size=image_size,
        classifier_image_size=classifier_image_size,
        seg_checkpoint_path=root / "checkpoints" / "v2_binary_segformer.pt",
        cls_checkpoint_path=root / "checkpoints" / "v2_defect_classifier.pt",
        class_names=base.class_names[1:],
        pretrained_segformer_name=base.pretrained_model_name,
        classifier_backbone=classifier_backbone,
    )
