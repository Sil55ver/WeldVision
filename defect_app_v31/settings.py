from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from defect_app.settings import build_app_config


@dataclass(slots=True)
class V31Config:
    project_root: Path
    checkpoints_dir: Path
    image_size: int
    classifier_image_size: int
    v2_classifier_image_size: int
    seg_checkpoint_path: Path
    cls_checkpoint_path: Path
    v2_cls_checkpoint_path: Path
    class_names: list[str]
    pretrained_segformer_name: str
    classifier_backbone: str
    use_v2_ensemble: bool


def build_v31_config(
    project_root: str | Path | None = None,
    image_size: int = 512,
    classifier_image_size: int = 224,
    classifier_backbone: str = "resnet18",
    use_v2_ensemble: bool = False,
) -> V31Config:
    base = build_app_config(project_root=project_root, image_size=image_size, include_gdxray_class=False)
    root = base.project_root
    frozen_seg = root / "checkpoints" / "v2_binary_segformer_final_best_dice_0.8423.pt"
    seg_path = frozen_seg if frozen_seg.exists() else root / "checkpoints" / "v2_binary_segformer.pt"
    local_segformer_config = root / "configs" / "segformer_b2_ade_512_512_config.json"
    pretrained_reference = str(local_segformer_config) if local_segformer_config.exists() else base.pretrained_model_name
    return V31Config(
        project_root=root,
        checkpoints_dir=root / "checkpoints",
        image_size=image_size,
        classifier_image_size=classifier_image_size,
        v2_classifier_image_size=256,
        seg_checkpoint_path=seg_path,
        cls_checkpoint_path=root / "checkpoints" / "v31_fusion_classifier.pt",
        v2_cls_checkpoint_path=root / "checkpoints" / "v2_defect_classifier.pt",
        class_names=base.class_names[1:],
        pretrained_segformer_name=pretrained_reference,
        classifier_backbone=classifier_backbone,
        use_v2_ensemble=use_v2_ensemble,
    )
