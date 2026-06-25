from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AppConfig:
    project_root: Path
    welding_root: Path
    gdxray_root: Path
    class_config_path: Path
    checkpoint_path: Path
    checkpoints_dir: Path
    image_size: int = 512
    pretrained_model_name: str = "nvidia/segformer-b2-finetuned-ade-512-512"
    include_gdxray_class: bool = True

    @property
    def class_names(self) -> list[str]:
        with self.class_config_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        welding_classes = payload.get("welding_classes", [])
        gdxray_class = payload.get("gdxray_class")
        names = ["background", *welding_classes]
        if gdxray_class and self.include_gdxray_class:
            names.append(gdxray_class)
        return names

    @property
    def gdxray_class_index(self) -> int:
        if not self.include_gdxray_class:
            raise ValueError("GDXray class is disabled in the current configuration.")
        return len(self.class_names) - 1


def load_app_config(project_root: str | Path | None = None) -> AppConfig:
    return build_app_config(project_root=project_root)


def build_app_config(
    project_root: str | Path | None = None,
    image_size: int = 512,
    include_gdxray_class: bool = True,
) -> AppConfig:
    if project_root is not None:
        root = Path(project_root).resolve()
    elif getattr(sys, "frozen", False):
        root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent)).resolve()
    else:
        root = Path(__file__).resolve().parent.parent
    return AppConfig(
        project_root=root,
        welding_root=root / "images_bbox_mask",
        gdxray_root=root / "GDXray" / "Welds" / "Welds",
        class_config_path=root / "configs" / "class_names.json",
        checkpoint_path=root / "checkpoints" / "segformer_defects.pt",
        checkpoints_dir=root / "checkpoints",
        image_size=image_size,
        include_gdxray_class=include_gdxray_class,
    )
