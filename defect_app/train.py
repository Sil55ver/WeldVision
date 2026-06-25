from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import build_datasets, build_sample_sampler, estimate_class_weights
from .model import create_model
from .settings import build_app_config
from .utils import compute_segmentation_metrics, ensure_parent, multiclass_dice_loss


def train(args: argparse.Namespace) -> None:
    config = build_app_config(
        args.project_root,
        image_size=args.image_size,
        include_gdxray_class=not args.exclude_gdxray_class,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    experiment_dir = config.checkpoints_dir / "experiments" / run_name
    best_checkpoint_path = experiment_dir / "best.pt"
    last_checkpoint_path = experiment_dir / "last.pt"
    metrics_path = experiment_dir / "metrics.json"

    train_dataset, val_dataset = build_datasets(
        config,
        validation_split=args.validation_split,
        seed=args.seed,
        use_augmentations=not args.disable_augmentations,
        use_gdxray=not args.disable_gdxray,
    )
    train_sampler = build_sample_sampler(train_dataset, include_gdxray=not args.disable_gdxray)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = create_model(config.pretrained_model_name, config.class_names).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
        min_lr=args.min_learning_rate,
    )
    class_weights = estimate_class_weights(
        train_dataset,
        num_classes=len(config.class_names),
        background_scale=args.background_weight_scale,
        min_weight=args.min_class_weight,
        max_weight=args.max_class_weight,
    ).to(device)
    ce_loss = nn.CrossEntropyLoss(weight=class_weights)

    start_epoch = 1
    best_score = 0.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float | int]] = []

    ensure_parent(best_checkpoint_path)
    ensure_parent(config.checkpoint_path)

    if args.resume:
        start_epoch, best_score, best_epoch, stale_epochs, history = load_training_state(
            args.resume,
            model,
            optimizer,
            scheduler,
            device,
            history_path=args.resume.parent / "metrics.json",
        )
        print(f"Resuming from {args.resume} at epoch {start_epoch}. Best score so far: {best_score:.4f}")
    elif args.init_from:
        load_model_weights(args.init_from, model, device)
        print(f"Initialized model weights from {args.init_from}. Starting a fresh experiment.")

    print(f"Run name: {run_name}")
    print(f"Experiment dir: {experiment_dir}")
    print(f"Using GDXray: {not args.disable_gdxray}")
    print(f"Including GDXray class in head: {config.include_gdxray_class}")
    print(f"Class weights: {[round(weight, 4) for weight in class_weights.detach().cpu().tolist()]}")
    print("Sampler: weighted by per-sample class rarity with emphasis on class 2 crops")

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = perf_counter()
        model.train()
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", leave=False)
        for batch in train_bar:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            output = model(pixel_values=pixel_values)
            logits = nn.functional.interpolate(
                output.logits,
                size=labels.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            loss = ce_loss(logits, labels) + args.dice_weight * multiclass_dice_loss(logits, labels, len(config.class_names))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_bar.set_postfix(loss=f"{loss.item():.4f}")

        metrics = evaluate(model, val_loader, device, len(config.class_names), config.class_names)
        score = 0.5 * metrics["mean_iou"] + 0.5 * metrics["dice"]
        scheduler.step(score)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                scheduler,
                epoch,
                best_score,
                best_epoch,
                stale_epochs,
                args,
            )
            torch.save(model.state_dict(), config.checkpoint_path)
        else:
            stale_epochs += 1

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_record = {
            "epoch": epoch,
            "pixel_accuracy": metrics["pixel_accuracy"],
            "mean_iou": metrics["mean_iou"],
            "dice": metrics["dice"],
            "best_score": best_score,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "learning_rate": current_lr,
            "per_class": metrics["per_class"],
        }
        history.append(epoch_record)
        write_metrics(metrics_path, history)
        save_checkpoint(
            last_checkpoint_path,
            model,
            optimizer,
            scheduler,
            epoch,
            best_score,
            best_epoch,
            stale_epochs,
            args,
        )

        print(
            f"Epoch {epoch}: "
            f"pixel_accuracy={metrics['pixel_accuracy']:.4f}, "
            f"mean_iou={metrics['mean_iou']:.4f}, "
            f"dice={metrics['dice']:.4f}, "
            f"best_score={best_score:.4f}, "
            f"best_epoch={best_epoch}, "
            f"stale_epochs={stale_epochs}, "
            f"lr={current_lr:.7f}, "
            f"epoch_time={perf_counter() - epoch_start:.1f}s"
        )
        print(format_per_class_metrics(metrics["per_class"]))

        if stale_epochs >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs. Best epoch: {best_epoch}.")
            break

    print(f"Best checkpoint: {best_checkpoint_path}")
    print(f"Last checkpoint: {last_checkpoint_path}")
    print(f"Main app checkpoint updated at: {config.checkpoint_path}")


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: list[str],
) -> dict[str, float | dict[str, dict[str, float]]]:
    model.eval()
    all_metrics: list[dict[str, float]] = []
    per_class_accumulator: dict[str, dict[str, float]] = {}
    with torch.inference_mode():
        for batch in tqdm(loader, desc="Validation", leave=False):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            output = model(pixel_values=pixel_values)
            logits = nn.functional.interpolate(
                output.logits,
                size=labels.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            metrics = compute_segmentation_metrics(logits, labels, num_classes, class_names)
            all_metrics.append(
                {
                    "pixel_accuracy": float(metrics["pixel_accuracy"]),
                    "mean_iou": float(metrics["mean_iou"]),
                    "dice": float(metrics["dice"]),
                }
            )
            for class_name, values in metrics["per_class"].items():
                bucket = per_class_accumulator.setdefault(class_name, {"iou": 0.0, "dice": 0.0, "support": 0.0, "count": 0.0})
                bucket["iou"] += values["iou"]
                bucket["dice"] += values["dice"]
                bucket["support"] += values["support"]
                bucket["count"] += 1.0

    keys = ("pixel_accuracy", "mean_iou", "dice")
    aggregated = {key: sum(metric[key] for metric in all_metrics) / max(len(all_metrics), 1) for key in keys}
    aggregated["per_class"] = {
        class_name: {
            "iou": values["iou"] / max(values["count"], 1.0),
            "dice": values["dice"] / max(values["count"], 1.0),
            "support": values["support"] / max(values["count"], 1.0),
        }
        for class_name, values in per_class_accumulator.items()
    }
    return aggregated


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    epoch: int,
    best_score: float,
    best_epoch: int,
    stale_epochs: int,
    args: argparse.Namespace,
) -> None:
    ensure_parent(path)
    torch.save(
        {
            "epoch": epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "args": vars(args),
        },
        path,
    )


def load_training_state(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    device: torch.device,
    history_path: Path | None = None,
) -> tuple[int, float, int, int, list[dict[str, float | int]]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        load_state_dict_compat(model, checkpoint)
        return 1, 0.0, 0, 0, []

    load_state_dict_compat(model, checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    history: list[dict[str, float | int]] = []
    if history_path and history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    return (
        int(checkpoint.get("epoch", 0)) + 1,
        float(checkpoint.get("best_score", 0.0)),
        int(checkpoint.get("best_epoch", 0)),
        int(checkpoint.get("stale_epochs", 0)),
        history,
    )


def load_model_weights(checkpoint_path: Path, model: torch.nn.Module, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        load_state_dict_compat(model, checkpoint["model_state_dict"])
        return
    load_state_dict_compat(model, checkpoint)


def load_state_dict_compat(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    current_state = model.state_dict()
    filtered_state = {
        key: value
        for key, value in state_dict.items()
        if key in current_state and current_state[key].shape == value.shape
    }
    model.load_state_dict(filtered_state, strict=False)


def write_metrics(path: Path, history: list[dict[str, float | int]]) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def format_per_class_metrics(per_class: dict[str, dict[str, float]]) -> str:
    parts = []
    for class_name, values in per_class.items():
        if values["support"] <= 0:
            continue
        parts.append(f"{class_name}: IoU={values['iou']:.4f}, Dice={values['dice']:.4f}")
    return "Per-class: " + (" | ".join(parts) if parts else "no foreground classes in validation batch aggregate")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train SegFormer for weld defect segmentation")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dice-weight", type=float, default=0.8)
    parser.add_argument("--validation-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--scheduler-patience", type=int, default=4)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--background-weight-scale", type=float, default=0.6)
    parser.add_argument("--min-class-weight", type=float, default=0.5)
    parser.add_argument("--max-class-weight", type=float, default=2.5)
    parser.add_argument("--disable-augmentations", action="store_true")
    parser.add_argument("--disable-gdxray", action="store_true")
    parser.add_argument("--exclude-gdxray-class", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--run-name", type=str)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
