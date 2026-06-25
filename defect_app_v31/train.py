from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from defect_app.utils import ensure_parent
from defect_app_v2.models import create_defect_classifier
from defect_app_v2.utils import classification_metrics
from .datasets import build_class_focus_sampler, build_fusion_datasets, build_fusion_visual_datasets, estimate_classifier_class_weights
from .models import create_fusion_classifier
from .settings import build_v31_config


def train_v31_classifier(args: argparse.Namespace) -> None:
    config = build_v31_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v31_cls_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v31_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    train_dataset, val_dataset = build_fusion_datasets(
        config,
        validation_split=args.validation_split,
        seed=args.seed,
        base_pad_fraction=args.base_pad_fraction,
        class0_pad_multiplier=args.class0_pad_multiplier,
    )
    sampler = None
    shuffle = True
    if args.class0_boost > 1.0 or args.class2_boost > 1.0:
        sampler = build_class_focus_sampler(train_dataset, class0_boost=args.class0_boost, class2_boost=args.class2_boost)
        shuffle = False
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=shuffle, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_fusion_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    if args.init_from:
        _load_fusion_weights(model, args.init_from)
        print(f"V3.1 Cls initialized from: {args.init_from}")
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = estimate_classifier_class_weights(train_dataset, len(config.class_names)).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    best_acc = 0.0
    ensure_parent(config.cls_checkpoint_path)
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []
    print(f"V3.1 Cls run: {run_name}")
    print(f"V3.1 Cls experiment dir: {experiment_dir}")
    print(f"V3.1 Cls class focus: class0_boost={args.class0_boost}, class2_boost={args.class2_boost}, class0_pad_multiplier={args.class0_pad_multiplier}, base_pad_fraction={args.base_pad_fraction}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V3.1 Cls epoch {epoch}/{args.epochs}", leave=False):
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixels)
            loss = ce_loss(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        metrics = evaluate_classifier(model, val_loader, device, config.class_names)
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            torch.save(model.state_dict(), config.cls_checkpoint_path)
            torch.save(model.state_dict(), best_checkpoint_path)
        history.append({"epoch": epoch, "accuracy": metrics["accuracy"], "best_accuracy": best_acc, "per_class": metrics["per_class"], "confusion": metrics["confusion"]})
        metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        per_class_text = " | ".join(f"{name}={value:.4f}" for name, value in metrics["per_class"].items())
        print(f"V3.1 Cls epoch {epoch}: accuracy={metrics['accuracy']:.4f}, best_accuracy={best_acc:.4f}")
        print(f"V3.1 Cls per-class: {per_class_text}")


def pretrain_v31_visual(args: argparse.Namespace) -> None:
    config = build_v31_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    class_mapping = parse_visual_mapping(args.visual_map)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v31_visual_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v31_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    train_dataset, val_dataset = build_fusion_visual_datasets(
        args.dataset_root,
        class_mapping,
        config,
        seed=args.seed,
        validation_split=args.validation_split,
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise FileNotFoundError(f"No fusion visual samples found under {args.dataset_root}")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_fusion_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = estimate_classifier_class_weights(train_dataset, len(config.class_names)).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    best_acc = 0.0
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []
    print(f"V3.1 Visual run: {run_name}")
    print(f"V3.1 Visual experiment dir: {experiment_dir}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V3.1 Visual epoch {epoch}/{args.epochs}", leave=False):
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixels)
            loss = ce_loss(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        metrics = evaluate_classifier(model, val_loader, device, config.class_names)
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            torch.save(model.state_dict(), best_checkpoint_path)
        history.append({"epoch": epoch, "accuracy": metrics["accuracy"], "best_accuracy": best_acc})
        metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"V3.1 Visual epoch {epoch}: accuracy={metrics['accuracy']:.4f}, best_accuracy={best_acc:.4f}")
    print(f"V3.1 Visual best checkpoint: {best_checkpoint_path}")


def evaluate_v31_ensemble(args: argparse.Namespace) -> None:
    config = build_v31_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_dataset = build_fusion_datasets(config, validation_split=args.validation_split, seed=args.seed)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    fusion_model = create_fusion_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    _load_fusion_weights(fusion_model, args.fusion_checkpoint)
    fusion_model.eval()

    v2_model = create_defect_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    _load_classifier_weights(v2_model, args.v2_checkpoint)
    v2_model.eval()

    metrics = evaluate_ensemble_classifier(fusion_model, v2_model, val_loader, device, config.class_names)
    per_class_text = " | ".join(f"{name}={value:.4f}" for name, value in metrics["per_class"].items())
    print(f"V3.1 Ensemble accuracy={metrics['accuracy']:.4f}")
    print(f"V3.1 Ensemble per-class: {per_class_text}")
    print(f"V3.1 Ensemble confusion: {metrics['confusion']}")


def evaluate_classifier(model: torch.nn.Module, loader: DataLoader, device: torch.device, class_names: list[str]) -> dict[str, float | dict[str, float]]:
    model.eval()
    scores = []
    per_class_total = {name: 0.0 for name in class_names}
    per_class_count = {name: 0 for name in class_names}
    confusion = torch.zeros((len(class_names), len(class_names)), dtype=torch.int64)
    with torch.inference_mode():
        for batch in loader:
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixels)
            metrics = classification_metrics(logits, labels, class_names)
            scores.append(metrics["accuracy"])
            for name, value in metrics["per_class"].items():
                per_class_total[name] += value
                per_class_count[name] += 1
            confusion += torch.from_numpy(metrics["confusion"])
    return {
        "accuracy": sum(scores) / max(len(scores), 1),
        "per_class": {
            name: per_class_total[name] / max(per_class_count[name], 1)
            for name in class_names
            if per_class_count[name] > 0
        },
        "confusion": confusion.tolist(),
    }


def evaluate_ensemble_classifier(
    fusion_model: torch.nn.Module,
    v2_model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict[str, float | dict[str, float]]:
    fusion_model.eval()
    v2_model.eval()
    scores = []
    per_class_total = {name: 0.0 for name in class_names}
    per_class_count = {name: 0 for name in class_names}
    confusion = torch.zeros((len(class_names), len(class_names)), dtype=torch.int64)
    with torch.inference_mode():
        for batch in loader:
            fusion_pixels = batch["pixel_values"].to(device)
            v2_pixels = batch["v2_pixel_values"].to(device)
            labels = batch["labels"].to(device)
            fusion_logits = fusion_model(fusion_pixels)
            v2_logits = v2_model(v2_pixels)
            probs = (torch.softmax(fusion_logits, dim=1) + torch.softmax(v2_logits, dim=1)) / 2.0
            metrics = classification_metrics(torch.log(probs.clamp_min(1e-8)), labels, class_names)
            scores.append(metrics["accuracy"])
            for name, value in metrics["per_class"].items():
                per_class_total[name] += value
                per_class_count[name] += 1
            confusion += torch.from_numpy(metrics["confusion"])
    return {
        "accuracy": sum(scores) / max(len(scores), 1),
        "per_class": {
            name: per_class_total[name] / max(per_class_count[name], 1)
            for name in class_names
            if per_class_count[name] > 0
        },
        "confusion": confusion.tolist(),
    }


def parse_visual_mapping(items: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid visual mapping '{item}'. Expected format NAME:INDEX")
        source, target = item.split(":", 1)
        mapping[source.strip().lower()] = int(target.strip())
    return mapping


def _load_fusion_weights(model: torch.nn.Module, checkpoint_path: Path) -> None:
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
    }
    model_state.update(compatible)
    model.load_state_dict(model_state, strict=False)


def _load_classifier_weights(model: torch.nn.Module, checkpoint_path: Path) -> None:
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
    }
    model_state.update(compatible)
    model.load_state_dict(model_state, strict=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train V3.1 fusion classifier")
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify_sub = subparsers.add_parser("classify")
    classify_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    classify_sub.add_argument("--epochs", type=int, default=30)
    classify_sub.add_argument("--image-size", type=int, default=512)
    classify_sub.add_argument("--classifier-image-size", type=int, default=224)
    classify_sub.add_argument("--classifier-backbone", type=str, default="resnet18")
    classify_sub.add_argument("--batch-size", type=int, default=16)
    classify_sub.add_argument("--learning-rate", type=float, default=1e-4)
    classify_sub.add_argument("--weight-decay", type=float, default=1e-4)
    classify_sub.add_argument("--validation-split", type=float, default=0.15)
    classify_sub.add_argument("--seed", type=int, default=42)
    classify_sub.add_argument("--run-name", type=str)
    classify_sub.add_argument("--init-from", type=Path, default=None)
    classify_sub.add_argument("--class0-boost", type=float, default=1.0)
    classify_sub.add_argument("--class2-boost", type=float, default=1.0)
    classify_sub.add_argument("--class0-pad-multiplier", type=float, default=1.0)
    classify_sub.add_argument("--base-pad-fraction", type=float, default=0.25)

    visual_sub = subparsers.add_parser("pretrain-visual")
    visual_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    visual_sub.add_argument("--dataset-root", type=Path, required=True)
    visual_sub.add_argument("--epochs", type=int, default=20)
    visual_sub.add_argument("--image-size", type=int, default=512)
    visual_sub.add_argument("--classifier-image-size", type=int, default=224)
    visual_sub.add_argument("--classifier-backbone", type=str, default="resnet18")
    visual_sub.add_argument("--batch-size", type=int, default=32)
    visual_sub.add_argument("--learning-rate", type=float, default=1e-4)
    visual_sub.add_argument("--weight-decay", type=float, default=1e-4)
    visual_sub.add_argument("--validation-split", type=float, default=0.15)
    visual_sub.add_argument("--seed", type=int, default=42)
    visual_sub.add_argument("--run-name", type=str)
    visual_sub.add_argument("--visual-map", nargs="+", default=["porosity:0", "Non-fusion defect:1", "crack:2"])

    ensemble_sub = subparsers.add_parser("evaluate-ensemble")
    ensemble_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    ensemble_sub.add_argument("--image-size", type=int, default=512)
    ensemble_sub.add_argument("--classifier-image-size", type=int, default=224)
    ensemble_sub.add_argument("--classifier-backbone", type=str, default="resnet18")
    ensemble_sub.add_argument("--batch-size", type=int, default=16)
    ensemble_sub.add_argument("--validation-split", type=float, default=0.15)
    ensemble_sub.add_argument("--seed", type=int, default=42)
    ensemble_sub.add_argument("--fusion-checkpoint", type=Path, default=Path("checkpoints/v31_fusion_classifier.pt"))
    ensemble_sub.add_argument("--v2-checkpoint", type=Path, default=Path("checkpoints/v2_defect_classifier.pt"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "classify":
        train_v31_classifier(args)
    elif args.command == "pretrain-visual":
        pretrain_v31_visual(args)
    else:
        evaluate_v31_ensemble(args)
