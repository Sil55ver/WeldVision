from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from PIL import Image

from defect_app.utils import ensure_parent
from .datasets import (
    build_binary_seg_datasets,
    build_classifier_datasets,
    build_classifier_sampler,
    build_external_classifier_datasets,
    build_roboflow_multiclass_datasets,
    build_tig_json_datasets,
    build_riawelc_datasets,
    crop_sample_key,
    estimate_classifier_class_weights,
)
from .models import create_binary_segformer, create_defect_classifier
from .settings import build_v2_config
from .utils import binary_metrics, classification_metrics


def train_segmentation(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v2_seg_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v2_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    train_dataset, val_dataset = build_binary_seg_datasets(config, validation_split=args.validation_split, seed=args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_binary_segformer(config.pretrained_segformer_name).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    ce_loss = nn.CrossEntropyLoss()
    best_dice = 0.0
    ensure_parent(config.seg_checkpoint_path)
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []
    print(f"V2 Seg run: {run_name}")
    print(f"V2 Seg experiment dir: {experiment_dir}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V2 Seg epoch {epoch}/{args.epochs}", leave=False):
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixel_values=pixels).logits
            logits = nn.functional.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = ce_loss(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        metrics = evaluate_segmentation(model, val_loader, device)
        if metrics["dice"] > best_dice:
            best_dice = metrics["dice"]
            torch.save(model.state_dict(), config.seg_checkpoint_path)
            torch.save(model.state_dict(), best_checkpoint_path)
        history.append({"epoch": epoch, **metrics, "best_dice": best_dice})
        metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"V2 Seg epoch {epoch}: pixel_accuracy={metrics['pixel_accuracy']:.4f}, mean_iou={metrics['mean_iou']:.4f}, dice={metrics['dice']:.4f}, best_dice={best_dice:.4f}")


def evaluate_segmentation(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    metrics = []
    with torch.inference_mode():
        for batch in loader:
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixel_values=pixels).logits
            logits = nn.functional.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            metrics.append(binary_metrics(logits, labels))
    return {key: sum(item[key] for item in metrics) / max(len(metrics), 1) for key in ("pixel_accuracy", "mean_iou", "dice")}


def train_classifier(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v2_cls_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v2_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    exclude_keys = load_exclude_keys(args.exclude_json) if getattr(args, "exclude_json", None) else set()
    train_dataset, val_dataset = build_classifier_datasets(
        config,
        validation_split=args.validation_split,
        seed=args.seed,
        train_exclude_keys=exclude_keys,
    )
    train_sampler = build_classifier_sampler(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_defect_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    if getattr(args, "init_from", None):
        _load_classifier_weights(model, args.init_from)
        print(f"V2 Cls initialized from: {args.init_from}")
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = estimate_classifier_class_weights(train_dataset, len(config.class_names)).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    best_acc = 0.0
    ensure_parent(config.cls_checkpoint_path)
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []
    print(f"V2 Cls run: {run_name}")
    print(f"V2 Cls experiment dir: {experiment_dir}")
    print(f"V2 Cls backbone: {config.classifier_backbone}, input_size: {config.classifier_image_size}")
    print(f"V2 Cls class weights: {[round(x, 4) for x in class_weights.detach().cpu().tolist()]}")
    print("V2 Cls sampler: boosted class 0 and class 2 samples")
    if exclude_keys:
        print(f"V2 Cls excluded train samples: {len(exclude_keys)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V2 Cls epoch {epoch}/{args.epochs}", leave=False):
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
        metrics_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        per_class_text = " | ".join(f"{name}={value:.4f}" for name, value in metrics["per_class"].items())
        print(f"V2 Cls epoch {epoch}: accuracy={metrics['accuracy']:.4f}, best_accuracy={best_acc:.4f}")
        print(f"V2 Cls per-class: {per_class_text}")
        print(format_confusion(metrics["confusion"], config.class_names))


def hard_finetune_classifier(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    if not args.init_from:
        raise ValueError("hard-finetune requires --init-from with a classifier checkpoint")
    if not args.misclassified_json.exists():
        raise FileNotFoundError(f"Misclassified file not found: {args.misclassified_json}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v2_cls_hard_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v2_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    train_dataset, val_dataset = build_classifier_datasets(config, validation_split=args.validation_split, seed=args.seed)
    hard_indices = load_hard_example_indices(train_dataset, config.class_names, args.misclassified_json)
    train_sampler = build_hard_example_sampler(
        train_dataset,
        hard_indices,
        class0_boost=args.class0_boost,
        class2_boost=args.class2_boost,
        hard_boost=args.hard_boost,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_defect_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    _load_classifier_weights(model, args.init_from)
    print(f"V2 Hard initialized from: {args.init_from}")
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = estimate_classifier_class_weights(train_dataset, len(config.class_names)).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    best_acc = 0.0
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []

    print(f"V2 Hard run: {run_name}")
    print(f"V2 Hard experiment dir: {experiment_dir}")
    print(f"V2 Hard backbone: {config.classifier_backbone}, input_size: {config.classifier_image_size}")
    print(f"V2 Hard class weights: {[round(x, 4) for x in class_weights.detach().cpu().tolist()]}")
    print(f"V2 Hard examples matched in train split: {len(hard_indices)}")
    print(
        f"V2 Hard sampler: class0_boost={args.class0_boost}, class2_boost={args.class2_boost}, hard_boost={args.hard_boost}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V2 Hard epoch {epoch}/{args.epochs}", leave=False):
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
        history.append({"epoch": epoch, "accuracy": metrics["accuracy"], "best_accuracy": best_acc, "per_class": metrics["per_class"], "confusion": metrics["confusion"]})
        metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        per_class_text = " | ".join(f"{name}={value:.4f}" for name, value in metrics["per_class"].items())
        print(f"V2 Hard epoch {epoch}: accuracy={metrics['accuracy']:.4f}, best_accuracy={best_acc:.4f}")
        print(f"V2 Hard per-class: {per_class_text}")
        print(format_confusion(metrics["confusion"], config.class_names))
    print(f"V2 Hard best checkpoint: {best_checkpoint_path}")


def pretrain_classifier_on_riawelc(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    class_mapping = parse_riawelc_mapping(args.riawelc_map)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v2_cls_riawelc_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v2_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    train_dataset, val_dataset = build_riawelc_datasets(
        args.riawelc_root,
        class_mapping,
        config,
        seed=args.seed,
        include_no_defect=args.include_no_defect,
        validation_split=args.validation_split,
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise FileNotFoundError(f"No RIAWELC images found under {args.riawelc_root} for mapping {class_mapping}")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_defect_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = estimate_classifier_class_weights(train_dataset, len(config.class_names)).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    best_acc = 0.0
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []

    print(f"V2 RIAWELC run: {run_name}")
    print(f"V2 RIAWELC experiment dir: {experiment_dir}")
    print(f"V2 RIAWELC backbone: {config.classifier_backbone}, input_size: {config.classifier_image_size}")
    print(f"V2 RIAWELC root: {args.riawelc_root}")
    print(f"V2 RIAWELC classes: {class_mapping}")
    print(f"V2 RIAWELC samples: train={len(train_dataset)}, val={len(val_dataset)}")
    print(f"V2 RIAWELC class weights: {[round(x, 4) for x in class_weights.detach().cpu().tolist()]}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V2 RIAWELC epoch {epoch}/{args.epochs}", leave=False):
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
        history.append({"epoch": epoch, "accuracy": metrics["accuracy"], "best_accuracy": best_acc, "per_class": metrics["per_class"], "confusion": metrics["confusion"]})
        metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        per_class_text = " | ".join(f"{name}={value:.4f}" for name, value in metrics["per_class"].items())
        print(f"V2 RIAWELC epoch {epoch}: accuracy={metrics['accuracy']:.4f}, best_accuracy={best_acc:.4f}")
        print(f"V2 RIAWELC per-class: {per_class_text}")
        print(format_confusion(metrics["confusion"], config.class_names))
    print(f"V2 RIAWELC best checkpoint: {best_checkpoint_path}")


def pretrain_classifier_on_roboflow(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    class_mapping = parse_visual_mapping(args.visual_map)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v2_cls_visual_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v2_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    train_dataset, val_dataset = build_roboflow_multiclass_datasets(
        args.dataset_root,
        class_mapping,
        config,
        seed=args.seed,
        validation_split=args.validation_split,
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise FileNotFoundError(f"No Roboflow classification samples found under {args.dataset_root} for mapping {class_mapping}")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_defect_classifier(len(config.class_names), backbone=config.classifier_backbone).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = estimate_classifier_class_weights(train_dataset, len(config.class_names)).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    best_acc = 0.0
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []

    print(f"V2 Visual run: {run_name}")
    print(f"V2 Visual experiment dir: {experiment_dir}")
    print(f"V2 Visual backbone: {config.classifier_backbone}, input_size: {config.classifier_image_size}")
    print(f"V2 Visual root: {args.dataset_root}")
    print(f"V2 Visual classes: {class_mapping}")
    print(f"V2 Visual samples: train={len(train_dataset)}, val={len(val_dataset)}")
    print(f"V2 Visual class weights: {[round(x, 4) for x in class_weights.detach().cpu().tolist()]}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V2 Visual epoch {epoch}/{args.epochs}", leave=False):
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
        history.append({"epoch": epoch, "accuracy": metrics["accuracy"], "best_accuracy": best_acc, "per_class": metrics["per_class"], "confusion": metrics["confusion"]})
        metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        per_class_text = " | ".join(f"{name}={value:.4f}" for name, value in metrics["per_class"].items())
        print(f"V2 Visual epoch {epoch}: accuracy={metrics['accuracy']:.4f}, best_accuracy={best_acc:.4f}")
        print(f"V2 Visual per-class: {per_class_text}")
        print(format_confusion(metrics["confusion"], config.class_names))
    print(f"V2 Visual best checkpoint: {best_checkpoint_path}")


def pretrain_classifier_on_tig(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("v2_cls_tig_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "v2_experiments" / run_name
    metrics_path = experiment_dir / "metrics.json"
    best_checkpoint_path = experiment_dir / "best.pt"
    train_dataset, val_dataset, num_classes = build_tig_json_datasets(
        args.dataset_root,
        config,
        seed=args.seed,
        validation_split=args.validation_split,
    )
    if len(train_dataset) == 0 or len(val_dataset) == 0 or num_classes <= 0:
        raise FileNotFoundError(f"No TIG samples found under {args.dataset_root}")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    tig_class_names = [f"tig_class_{idx}" for idx in range(num_classes)]
    model = create_defect_classifier(num_classes, backbone=config.classifier_backbone).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    class_weights = estimate_classifier_class_weights(train_dataset, num_classes).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)
    best_acc = 0.0
    ensure_parent(best_checkpoint_path)
    history: list[dict[str, float | int]] = []

    print(f"V2 TIG run: {run_name}")
    print(f"V2 TIG experiment dir: {experiment_dir}")
    print(f"V2 TIG backbone: {config.classifier_backbone}, input_size: {config.classifier_image_size}")
    print(f"V2 TIG root: {args.dataset_root}")
    print(f"V2 TIG classes: {num_classes}")
    print(f"V2 TIG samples: train={len(train_dataset)}, val={len(val_dataset)}")
    print(f"V2 TIG class weights: {[round(x, 4) for x in class_weights.detach().cpu().tolist()]}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tqdm(train_loader, desc=f"V2 TIG epoch {epoch}/{args.epochs}", leave=False):
            pixels = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixels)
            loss = ce_loss(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        metrics = evaluate_classifier(model, val_loader, device, tig_class_names)
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            torch.save(model.state_dict(), best_checkpoint_path)
        history.append({"epoch": epoch, "accuracy": metrics["accuracy"], "best_accuracy": best_acc, "per_class": metrics["per_class"], "confusion": metrics["confusion"]})
        metrics_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        per_class_text = " | ".join(f"{name}={value:.4f}" for name, value in metrics["per_class"].items())
        print(f"V2 TIG epoch {epoch}: accuracy={metrics['accuracy']:.4f}, best_accuracy={best_acc:.4f}")
        print(f"V2 TIG per-class: {per_class_text}")
    print(f"V2 TIG best checkpoint: {best_checkpoint_path}")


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train V2 defect pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ("segment", "classify"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--project-root", type=Path, default=Path.cwd())
        sub.add_argument("--epochs", type=int, default=40)
        sub.add_argument("--image-size", type=int, default=512)
        sub.add_argument("--classifier-image-size", type=int, default=256)
        sub.add_argument("--classifier-backbone", type=str, default="resnet34")
        sub.add_argument("--batch-size", type=int, default=2)
        sub.add_argument("--learning-rate", type=float, default=1e-4 if name == "classify" else 5e-5)
        sub.add_argument("--weight-decay", type=float, default=1e-4)
        sub.add_argument("--validation-split", type=float, default=0.15)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--run-name", type=str)
        if name == "classify":
            sub.add_argument("--init-from", type=Path, default=None)
            sub.add_argument("--exclude-json", type=Path, default=None)

    export_sub = subparsers.add_parser("export-rois")
    export_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    export_sub.add_argument("--classifier-image-size", type=int, default=224)
    export_sub.add_argument("--validation-split", type=float, default=0.15)
    export_sub.add_argument("--seed", type=int, default=42)
    export_sub.add_argument("--split", type=str, choices=("train", "val", "both"), default="both")
    export_sub.add_argument("--output-dir", type=Path, default=Path.cwd() / "artifacts" / "v2_classifier_rois")

    analyze_sub = subparsers.add_parser("analyze-classifier")
    analyze_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    analyze_sub.add_argument("--image-size", type=int, default=512)
    analyze_sub.add_argument("--classifier-image-size", type=int, default=224)
    analyze_sub.add_argument("--classifier-backbone", type=str, default="resnet18")
    analyze_sub.add_argument("--validation-split", type=float, default=0.15)
    analyze_sub.add_argument("--seed", type=int, default=42)
    analyze_sub.add_argument("--split", type=str, choices=("train", "val"), default="val")
    analyze_sub.add_argument("--checkpoint", type=Path, default=None)
    analyze_sub.add_argument("--output-dir", type=Path, default=Path.cwd() / "artifacts" / "v2_classifier_analysis")

    clean_sub = subparsers.add_parser("prepare-clean-list")
    clean_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    clean_sub.add_argument("--validation-split", type=float, default=0.15)
    clean_sub.add_argument("--seed", type=int, default=42)
    clean_sub.add_argument("--suspicious-json", type=Path, default=None)
    clean_sub.add_argument("--misclassified-json", type=Path, default=None)
    clean_sub.add_argument("--mode", type=str, choices=("union", "intersection"), default="union")
    clean_sub.add_argument("--output-json", type=Path, default=Path.cwd() / "artifacts" / "clean_train_list.json")

    audit_sub = subparsers.add_parser("dataset-audit")
    audit_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    audit_sub.add_argument("--classifier-image-size", type=int, default=224)
    audit_sub.add_argument("--validation-split", type=float, default=0.15)
    audit_sub.add_argument("--seed", type=int, default=42)
    audit_sub.add_argument("--split", type=str, choices=("train", "val", "both"), default="both")
    audit_sub.add_argument("--output-dir", type=Path, default=Path.cwd() / "artifacts" / "v2_dataset_audit")
    audit_sub.add_argument("--min-side", type=int, default=28)
    audit_sub.add_argument("--max-aspect-ratio", type=float, default=4.0)
    audit_sub.add_argument("--review-limit", type=int, default=120)

    hard_sub = subparsers.add_parser("hard-finetune")
    hard_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    hard_sub.add_argument("--epochs", type=int, default=12)
    hard_sub.add_argument("--image-size", type=int, default=512)
    hard_sub.add_argument("--classifier-image-size", type=int, default=224)
    hard_sub.add_argument("--classifier-backbone", type=str, default="resnet18")
    hard_sub.add_argument("--batch-size", type=int, default=16)
    hard_sub.add_argument("--learning-rate", type=float, default=5e-5)
    hard_sub.add_argument("--weight-decay", type=float, default=1e-4)
    hard_sub.add_argument("--validation-split", type=float, default=0.15)
    hard_sub.add_argument("--seed", type=int, default=42)
    hard_sub.add_argument("--run-name", type=str)
    hard_sub.add_argument("--init-from", type=Path, required=True)
    hard_sub.add_argument("--misclassified-json", type=Path, required=True)
    hard_sub.add_argument("--hard-boost", type=float, default=2.5)
    hard_sub.add_argument("--class0-boost", type=float, default=1.9)
    hard_sub.add_argument("--class2-boost", type=float, default=1.2)

    riawelc_sub = subparsers.add_parser("pretrain-riawelc")
    riawelc_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    riawelc_sub.add_argument("--riawelc-root", type=Path, required=True)
    riawelc_sub.add_argument("--epochs", type=int, default=20)
    riawelc_sub.add_argument("--image-size", type=int, default=512)
    riawelc_sub.add_argument("--classifier-image-size", type=int, default=224)
    riawelc_sub.add_argument("--classifier-backbone", type=str, default="resnet18")
    riawelc_sub.add_argument("--batch-size", type=int, default=32)
    riawelc_sub.add_argument("--learning-rate", type=float, default=1e-4)
    riawelc_sub.add_argument("--weight-decay", type=float, default=1e-4)
    riawelc_sub.add_argument("--validation-split", type=float, default=0.15)
    riawelc_sub.add_argument("--seed", type=int, default=42)
    riawelc_sub.add_argument("--run-name", type=str)
    riawelc_sub.add_argument("--include-no-defect", action="store_true")
    riawelc_sub.add_argument("--riawelc-map", nargs="+", default=["CR:0", "LP:1", "PO:2"])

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
    visual_sub.add_argument(
        "--visual-map",
        nargs="+",
        default=["crack:2", "porosity:0", "Non-fusion defect:1"],
    )

    tig_sub = subparsers.add_parser("pretrain-tig")
    tig_sub.add_argument("--project-root", type=Path, default=Path.cwd())
    tig_sub.add_argument("--dataset-root", type=Path, required=True)
    tig_sub.add_argument("--epochs", type=int, default=20)
    tig_sub.add_argument("--image-size", type=int, default=512)
    tig_sub.add_argument("--classifier-image-size", type=int, default=224)
    tig_sub.add_argument("--classifier-backbone", type=str, default="resnet18")
    tig_sub.add_argument("--batch-size", type=int, default=32)
    tig_sub.add_argument("--learning-rate", type=float, default=1e-4)
    tig_sub.add_argument("--weight-decay", type=float, default=1e-4)
    tig_sub.add_argument("--validation-split", type=float, default=0.15)
    tig_sub.add_argument("--seed", type=int, default=42)
    tig_sub.add_argument("--run-name", type=str)
    return parser


def format_confusion(confusion: list[list[int]], class_names: list[str]) -> str:
    rows = [f"{class_names[idx]}->{row}" for idx, row in enumerate(confusion)]
    return "V2 Cls confusion: " + " | ".join(rows)


def _sanitize_filename(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value).strip("_") or "item"


def export_rois(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        classifier_image_size=args.classifier_image_size,
    )
    train_dataset, val_dataset = build_classifier_datasets(config, validation_split=args.validation_split, seed=args.seed)
    output_dir = args.output_dir
    splits: list[tuple[str, object]] = []
    if args.split in ("train", "both"):
        splits.append(("train", train_dataset))
    if args.split in ("val", "both"):
        splits.append(("val", val_dataset))

    for split_name, dataset in splits:
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for index, sample in enumerate(dataset.samples):
            class_name = config.class_names[sample.class_id]
            class_dir = split_dir / _sanitize_filename(class_name)
            class_dir.mkdir(parents=True, exist_ok=True)
            crop = dataset.load_crop(index)
            resized = _resize_for_export(crop, config.classifier_image_size)
            filename = f"{index:05d}_{sample.image_path.stem}.png"
            Image.fromarray(resized).save(class_dir / filename)
    print(f"ROI export complete: {output_dir}")


def audit_classifier_dataset(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        classifier_image_size=args.classifier_image_size,
    )
    train_dataset, val_dataset = build_classifier_datasets(config, validation_split=args.validation_split, seed=args.seed)
    selected_splits: list[tuple[str, object]] = []
    if args.split in ("train", "both"):
        selected_splits.append(("train", train_dataset))
    if args.split in ("val", "both"):
        selected_splits.append(("val", val_dataset))

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    overall_report: dict[str, object] = {}

    for split_name, dataset in selected_splits:
        split_dir = output_dir / split_name
        suspicious_dir = split_dir / "suspicious_samples"
        duplicates_dir = split_dir / "duplicates"
        suspicious_dir.mkdir(parents=True, exist_ok=True)
        duplicates_dir.mkdir(parents=True, exist_ok=True)

        class_counts = {name: 0 for name in config.class_names}
        class_area_sum = {name: 0.0 for name in config.class_names}
        class_width_sum = {name: 0.0 for name in config.class_names}
        class_height_sum = {name: 0.0 for name in config.class_names}
        suspicious_rows: list[dict[str, object]] = []
        exact_hashes: dict[str, list[dict[str, object]]] = {}

        for index, sample in enumerate(dataset.samples):
            crop = dataset.load_crop(index)
            height, width = crop.shape[:2]
            class_name = config.class_names[sample.class_id]
            class_counts[class_name] += 1
            class_area_sum[class_name] += float(width * height)
            class_width_sum[class_name] += float(width)
            class_height_sum[class_name] += float(height)

            reasons: list[str] = []
            if min(width, height) < args.min_side:
                reasons.append(f"min_side<{args.min_side}")
            aspect_ratio = max(width / max(height, 1), height / max(width, 1))
            if aspect_ratio > args.max_aspect_ratio:
                reasons.append(f"aspect_ratio>{args.max_aspect_ratio}")
            if crop.std() < 8.0:
                reasons.append("low_texture")

            resized = _resize_for_export(crop, config.classifier_image_size)
            digest = hashlib.md5(resized.tobytes()).hexdigest()
            entry = {
                "index": index,
                "image_path": str(sample.image_path),
                "mask_path": str(sample.mask_path),
                "class_name": class_name,
                "class_id": int(sample.class_id),
                "x_center": float(sample.x_center),
                "y_center": float(sample.y_center),
                "bbox_width": float(sample.width),
                "bbox_height": float(sample.height),
                "width": width,
                "height": height,
                "aspect_ratio": round(float(aspect_ratio), 4),
                "std": round(float(crop.std()), 4),
            }
            exact_hashes.setdefault(digest, []).append(entry)

            if reasons and len(suspicious_rows) < args.review_limit:
                reasons_text = "__".join(_sanitize_filename(reason) for reason in reasons)
                class_dir = suspicious_dir / _sanitize_filename(class_name)
                class_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{index:05d}_{reasons_text}_{Path(sample.image_path).stem}.png"
                Image.fromarray(resized).save(class_dir / filename)
                suspicious_rows.append({**entry, "reasons": reasons})

        duplicate_groups: list[dict[str, object]] = []
        duplicate_preview_count = 0
        for digest, rows in exact_hashes.items():
            if len(rows) < 2:
                continue
            duplicate_groups.append({"hash": digest, "count": len(rows), "items": rows})
            if duplicate_preview_count >= args.review_limit:
                continue
            group_dir = duplicates_dir / f"group_{duplicate_preview_count:03d}"
            group_dir.mkdir(parents=True, exist_ok=True)
            for item in rows[:10]:
                sample = dataset.samples[item["index"]]
                crop = dataset.load_crop(item["index"])
                resized = _resize_for_export(crop, config.classifier_image_size)
                filename = f"{item['index']:05d}_{_sanitize_filename(item['class_name'])}_{Path(sample.image_path).stem}.png"
                Image.fromarray(resized).save(group_dir / filename)
            duplicate_preview_count += 1

        per_class_stats = {
            class_name: {
                "count": class_counts[class_name],
                "mean_width": round(class_width_sum[class_name] / max(class_counts[class_name], 1), 2),
                "mean_height": round(class_height_sum[class_name] / max(class_counts[class_name], 1), 2),
                "mean_area": round(class_area_sum[class_name] / max(class_counts[class_name], 1), 2),
            }
            for class_name in config.class_names
        }
        report = {
            "split": split_name,
            "class_stats": per_class_stats,
            "num_suspicious": len(suspicious_rows),
            "num_duplicate_groups": len(duplicate_groups),
            "suspicious_examples": suspicious_rows,
            "duplicate_groups": duplicate_groups,
        }
        (split_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (split_dir / "suspicious.json").write_text(json.dumps(suspicious_rows, indent=2, ensure_ascii=False), encoding="utf-8")
        (split_dir / "duplicates.json").write_text(json.dumps(duplicate_groups, indent=2, ensure_ascii=False), encoding="utf-8")
        overall_report[split_name] = {
            "num_suspicious": len(suspicious_rows),
            "num_duplicate_groups": len(duplicate_groups),
            "class_stats": per_class_stats,
        }
        print(f"Dataset audit [{split_name}] complete: suspicious={len(suspicious_rows)}, duplicate_groups={len(duplicate_groups)}")

    (output_dir / "summary.json").write_text(json.dumps(overall_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dataset audit complete: {output_dir}")


def analyze_classifier(args: argparse.Namespace) -> None:
    config = build_v2_config(
        args.project_root,
        image_size=args.image_size,
        classifier_image_size=args.classifier_image_size,
        classifier_backbone=args.classifier_backbone,
    )
    checkpoint_path = args.checkpoint or config.cls_checkpoint_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")

    train_dataset, val_dataset = build_classifier_datasets(config, validation_split=args.validation_split, seed=args.seed)
    dataset = train_dataset if args.split == "train" else val_dataset
    model = create_defect_classifier(len(config.class_names), backbone=config.classifier_backbone)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    errors_dir = output_dir / "misclassified"
    errors_dir.mkdir(parents=True, exist_ok=True)

    confusion = np.zeros((len(config.class_names), len(config.class_names)), dtype=np.int64)
    per_class_correct = np.zeros(len(config.class_names), dtype=np.int64)
    per_class_total = np.zeros(len(config.class_names), dtype=np.int64)
    error_rows: list[dict[str, object]] = []

    for index, sample in enumerate(dataset.samples):
        crop = dataset.load_crop(index)
        resized = _resize_for_export(crop, config.classifier_image_size)
        tensor = dataset[index]["pixel_values"].unsqueeze(0)
        with torch.inference_mode():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_id = int(np.argmax(probs))
        true_id = int(sample.class_id)
        confusion[true_id, pred_id] += 1
        per_class_total[true_id] += 1
        if pred_id == true_id:
            per_class_correct[true_id] += 1
            continue

        true_name = config.class_names[true_id]
        pred_name = config.class_names[pred_id]
        target_dir = errors_dir / f"{_sanitize_filename(true_name)}__to__{_sanitize_filename(pred_name)}"
        target_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"{index:05d}_{sample.image_path.stem}.png"
        Image.fromarray(resized).save(target_dir / out_name)
        error_rows.append(
            {
                "index": index,
                "image_path": str(sample.image_path),
                "mask_path": str(sample.mask_path),
                "true_class": true_name,
                "true_class_id": int(sample.class_id),
                "pred_class": pred_name,
                "x_center": float(sample.x_center),
                "y_center": float(sample.y_center),
                "bbox_width": float(sample.width),
                "bbox_height": float(sample.height),
                "probabilities": {config.class_names[i]: float(probs[i]) for i in range(len(config.class_names))},
            }
        )

    accuracy = float(per_class_correct.sum() / max(per_class_total.sum(), 1))
    per_class = {
        config.class_names[i]: float(per_class_correct[i] / max(per_class_total[i], 1))
        for i in range(len(config.class_names))
    }
    report = {
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "accuracy": accuracy,
        "per_class_accuracy": per_class,
        "confusion": confusion.tolist(),
        "num_errors": len(error_rows),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "misclassified.json").write_text(json.dumps(error_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Classifier analysis complete: {output_dir}")
    print(f"Accuracy={accuracy:.4f}")
    print("Per-class: " + " | ".join(f"{name}={value:.4f}" for name, value in per_class.items()))
    print(format_confusion(confusion.tolist(), config.class_names))


def _resize_for_export(image: np.ndarray, size: int) -> np.ndarray:
    return np.array(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def _load_classifier_weights(model: torch.nn.Module, checkpoint_path: Path) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Classifier init checkpoint not found: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
    }
    model_state.update(compatible)
    model.load_state_dict(model_state, strict=False)


def parse_riawelc_mapping(items: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid RIAWELC mapping '{item}'. Expected format CLASS:INDEX, e.g. CR:0")
        source, target = item.split(":", 1)
        mapping[source.strip().upper()] = int(target.strip())
    return mapping


def parse_visual_mapping(items: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid visual mapping '{item}'. Expected format NAME:INDEX, e.g. crack:2")
        source, target = item.split(":", 1)
        mapping[source.strip().lower()] = int(target.strip())
    return mapping


def load_exclude_keys(path: Path) -> set[tuple[str, str, int, float, float, float, float]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    result: set[tuple[str, str, int, float, float, float, float]] = set()
    for row in rows:
        try:
            result.add(
                (
                    str(Path(row["image_path"]).resolve()),
                    str(Path(row["mask_path"]).resolve()),
                    int(row["class_id"]),
                    round(float(row["x_center"]), 6),
                    round(float(row["y_center"]), 6),
                    round(float(row["bbox_width"]), 6),
                    round(float(row["bbox_height"]), 6),
                )
            )
        except KeyError:
            continue
    return result


def prepare_clean_list(args: argparse.Namespace) -> None:
    config = build_v2_config(args.project_root)
    train_dataset, _ = build_classifier_datasets(config, validation_split=args.validation_split, seed=args.seed)
    train_keys = {crop_sample_key(sample): sample for sample in train_dataset.samples}
    suspicious_keys = _load_candidate_keys(args.suspicious_json, train_keys) if args.suspicious_json else set()
    misclassified_keys = _load_candidate_keys(args.misclassified_json, train_keys) if args.misclassified_json else set()

    if args.mode == "intersection":
        if suspicious_keys and misclassified_keys:
            selected_keys = suspicious_keys & misclassified_keys
        else:
            selected_keys = set()
    else:
        selected_keys = suspicious_keys | misclassified_keys

    rows_out = []
    for key in sorted(selected_keys):
        sample = train_keys[key]
        rows_out.append(
            {
                "image_path": str(Path(sample.image_path).resolve()),
                "mask_path": str(Path(sample.mask_path).resolve()),
                "class_id": int(sample.class_id),
                "x_center": float(sample.x_center),
                "y_center": float(sample.y_center),
                "bbox_width": float(sample.width),
                "bbox_height": float(sample.height),
            }
        )
    ensure_parent(args.output_json)
    args.output_json.write_text(json.dumps(rows_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared clean list: {args.output_json}")
    print(f"Mode: {args.mode}")
    print(f"Suspicious train candidates: {len(suspicious_keys)}")
    print(f"Misclassified train candidates: {len(misclassified_keys)}")
    print(f"Excluded train candidates: {len(rows_out)}")


def _load_candidate_keys(
    source_path: Path,
    train_keys: dict[tuple[str, str, int, float, float, float, float], object],
) -> set[tuple[str, str, int, float, float, float, float]]:
    rows = json.loads(source_path.read_text(encoding="utf-8"))
    result: set[tuple[str, str, int, float, float, float, float]] = set()
    for row in rows:
        try:
            key = (
                str(Path(row["image_path"]).resolve()),
                str(Path(row["mask_path"]).resolve()),
                int(row.get("class_id", row.get("true_class_id"))),
                round(float(row["x_center"]), 6),
                round(float(row["y_center"]), 6),
                round(float(row["bbox_width"]), 6),
                round(float(row["bbox_height"]), 6),
            )
        except KeyError:
            continue
        if key in train_keys:
            result.add(key)
    return result


def load_hard_example_indices(dataset, class_names: list[str], misclassified_json: Path) -> set[int]:
    rows = json.loads(misclassified_json.read_text(encoding="utf-8"))
    wanted: set[tuple[str, str, int]] = set()
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    for row in rows:
        image_path = str(Path(row["image_path"]).resolve())
        mask_path = str(Path(row["mask_path"]).resolve())
        true_class = row["true_class"]
        if true_class not in class_to_id:
            continue
        wanted.add((image_path, mask_path, class_to_id[true_class]))

    indices: set[int] = set()
    for index, sample in enumerate(dataset.samples):
        key = (str(Path(sample.image_path).resolve()), str(Path(sample.mask_path).resolve()), int(sample.class_id))
        if key in wanted:
            indices.add(index)
    return indices


def build_hard_example_sampler(dataset, hard_indices: set[int], class0_boost: float, class2_boost: float, hard_boost: float) -> WeightedRandomSampler:
    sample_weights: list[float] = []
    for index, sample in enumerate(dataset.samples):
        weight = 1.0
        if sample.class_id == 0:
            weight *= class0_boost
        elif sample.class_id == 2:
            weight *= class2_boost
        if index in hard_indices:
            weight *= hard_boost
        sample_weights.append(weight)
    return WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.double), num_samples=len(sample_weights), replacement=True)


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "segment":
        train_segmentation(args)
    elif args.command == "classify":
        train_classifier(args)
    elif args.command == "prepare-clean-list":
        prepare_clean_list(args)
    elif args.command == "dataset-audit":
        audit_classifier_dataset(args)
    elif args.command == "hard-finetune":
        hard_finetune_classifier(args)
    elif args.command == "export-rois":
        export_rois(args)
    elif args.command == "analyze-classifier":
        analyze_classifier(args)
    elif args.command == "pretrain-visual":
        pretrain_classifier_on_roboflow(args)
    elif args.command == "pretrain-tig":
        pretrain_classifier_on_tig(args)
    else:
        pretrain_classifier_on_riawelc(args)


if __name__ == "__main__":
    main()
