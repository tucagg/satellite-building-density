"""Train LightweightCNN from scratch and save evaluation metrics."""

from __future__ import annotations

import argparse

import csv

import json

import time

from pathlib import Path

import numpy as np

import torch

import torch.nn as nn

from torch.utils.data import DataLoader

from .data import DensityPatchDataset, source_counts

from .model import LightweightCNN

def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Compute regression metrics from actual and predicted percentages."""

    errors = predictions - targets

    denominator = float(np.square(targets - targets.mean()).sum())

    r2 = 1.0 - float(np.square(errors).sum()) / denominator if denominator > 0 else float("nan")
    return {

        "mae_pct_points": float(np.abs(errors).mean()),

        "rmse_pct_points": float(np.sqrt(np.square(errors).mean())),

        "r2": r2,
    }

@torch.inference_mode()
def predict(model, loader, device):
    """Collect predictions for a split without computing training gradients."""

    model.eval()

    targets, predictions = [], []

    for images, labels, _ in loader:

        outputs, _ = model(images.to(device))

        outputs = outputs.clamp(0.0, 1.0).cpu().numpy()

        predictions.extend(outputs * 100.0)
        targets.extend(labels.numpy() * 100.0)

    return np.asarray(targets), np.asarray(predictions)

@torch.inference_mode()
def segmentation_metrics(model, loader, device):
    """Compare the auxiliary mask head with the test masks."""

    model.eval()
    true_positive = false_positive = false_negative = correct = total = 0

    for images, _, masks in loader:

        _, logits = model(images.to(device))

        predicted = logits >= 0

        actual = masks.to(device) >= 0.5

        true_positive += int((predicted & actual).sum().cpu())
        false_positive += int((predicted & ~actual).sum().cpu())

        false_negative += int((~predicted & actual).sum().cpu())
        correct += int((predicted == actual).sum().cpu())
        total += actual.numel()

    union = true_positive + false_positive + false_negative
    return {

        "building_iou": true_positive / union if union else float("nan"),

        "building_precision": true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0,

        "building_recall": true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0,

        "pixel_accuracy": correct / total if total else float("nan"),
    }

def building_mask_loss(logits, masks, bce_criterion):
    """Train the auxiliary building-mask head with combined BCE and Dice losses."""

    bce = bce_criterion(logits, masks)

    probabilities = torch.sigmoid(logits)

    dimensions = (1, 2, 3)

    intersection = (probabilities * masks).sum(dim=dimensions)

    denominator = probabilities.sum(dim=dimensions) + masks.sum(dim=dimensions)

    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))

    return bce + dice_loss.mean()

def main() -> None:
    """Read command-line options, run training, and create result files."""

    parser = argparse.ArgumentParser(description="Train the lightweight building-density regression CNN.")

    parser.add_argument("--manifest", type=Path, required=True)

    parser.add_argument("--output", type=Path, default=Path("outputs"))

    parser.add_argument("--epochs", type=int, default=50)

    parser.add_argument("--batch-size", type=int, default=32)

    parser.add_argument("--patch-size", type=int, default=256, help="Input image side length for this run.")

    parser.add_argument("--width", type=int, default=24)

    parser.add_argument("--mask-loss-weight", type=float, default=0.25,
                        help="Weight of auxiliary building-mask loss relative to density regression loss.")

    parser.add_argument("--patience", type=int, default=8)

    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Skip test evaluation and save validation-only results for tuning.",
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patch_size < 8 or args.mask_loss_weight < 0:
        parser.error("epochs and batch-size must be positive, patch-size must be at least 8, and mask-loss-weight cannot be negative")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Training device: {device}")

    args.output.mkdir(parents=True, exist_ok=True)

    train_set = DensityPatchDataset(args.manifest, "train", args.patch_size, augment=True)
    val_set = DensityPatchDataset(args.manifest, "val", args.patch_size)
    test_set = DensityPatchDataset(args.manifest, "test", args.patch_size)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = LightweightCNN(args.width).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )

    criterion = nn.HuberLoss(delta=0.1)

    mask_criterion = nn.BCEWithLogitsLoss()

    best_val_mae = float("inf")

    best_path = args.output / "own_cnn_best.pt"

    stale_epochs = 0
    history = []

    tracker = None
    try:

        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(project_name="bina_density_own_cnn", output_dir=str(args.output), log_level="error")

        tracker.start()
    except ImportError:

        print("CodeCarbon is not installed; energy/emissions will not be recorded for this run.")

    started = time.perf_counter()
    try:

        for epoch in range(1, args.epochs + 1):

            model.train()

            losses = []

            for images, labels, masks in train_loader:

                images, labels, masks = images.to(device), labels.to(device), masks.to(device)

                optimizer.zero_grad(set_to_none=True)

                density_output, mask_logits = model(images)

                density_loss = criterion(density_output, labels)

                mask_loss = building_mask_loss(mask_logits, masks, mask_criterion)

                loss = density_loss + args.mask_loss_weight * mask_loss

                loss.backward()

                optimizer.step()

                losses.append(float(loss.detach().cpu()))

            val_targets, val_preds = predict(model, val_loader, device)

            val_mae = regression_metrics(val_targets, val_preds)["mae_pct_points"]

            scheduler.step(val_mae)

            current_lr = float(optimizer.param_groups[0]["lr"])

            history.append({
                "epoch": epoch,
                "train_total_loss": float(np.mean(losses)),
                "val_mae_pct_points": val_mae,
                "learning_rate": current_lr,
            })

            print(
                f"epoch={epoch:03d} train_total_loss={np.mean(losses):.5f} "
                f"val_mae={val_mae:.3f} pp lr={current_lr:.6g}"
            )

            if val_mae < best_val_mae:

                best_val_mae, stale_epochs = val_mae, 0

                torch.save({"model_state_dict": model.state_dict(), "width": args.width,
                            "image_size": args.patch_size, "seed": args.seed}, best_path)
            else:

                stale_epochs += 1

                if stale_epochs >= args.patience:
                    break
    finally:

        duration_seconds = time.perf_counter() - started
        emissions_kg = tracker.stop() if tracker is not None else None

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    if args.validation_only:

        val_targets, val_preds = predict(model, val_loader, device)
        validation_result = {
            "model": "LightweightCNN",
            "seed": args.seed,
            "device": str(device),
            "patch_size": args.patch_size,
            "width": args.width,
            "mask_loss_weight": args.mask_loss_weight,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "training_seconds": duration_seconds,
            "codecarbon_emissions_kg_co2eq": emissions_kg,
            "source_scene_counts": source_counts(args.manifest),
            "best_val": regression_metrics(val_targets, val_preds),
            "best_val_mae_pct_points": best_val_mae,
        }

        (args.output / "validation_results.json").write_text(
            json.dumps(validation_result, indent=2), encoding="utf-8"
        )

        with (args.output / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch", "train_total_loss", "val_mae_pct_points", "learning_rate"
                ],
            )
            writer.writeheader()
            writer.writerows(history)
        print(json.dumps(validation_result, indent=2))
        return

    train_targets, _ = predict(model, DataLoader(train_set, batch_size=args.batch_size, shuffle=False), device)

    test_targets, test_preds = predict(model, test_loader, device)

    test_mask_metrics = segmentation_metrics(model, test_loader, device)

    baseline = np.full_like(test_targets, train_targets.mean())

    result = {
        "model": "LightweightCNN",
        "seed": args.seed,
        "device": str(device),
        "patch_size": args.patch_size,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "checkpoint_bytes": best_path.stat().st_size,
        "training_seconds": duration_seconds,
        "codecarbon_emissions_kg_co2eq": emissions_kg,
        "source_scene_counts": source_counts(args.manifest),
        "test": regression_metrics(test_targets, test_preds),
        "test_auxiliary_mask": test_mask_metrics,
        "mean_baseline_test": regression_metrics(test_targets, baseline),
    }

    (args.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    flat_result = {

        "model": result["model"], "seed": result["seed"], "device": result["device"],
        "patch_size": result["patch_size"], "parameter_count": result["parameter_count"],
        "checkpoint_bytes": result["checkpoint_bytes"], "training_seconds": result["training_seconds"],
        "codecarbon_emissions_kg_co2eq": result["codecarbon_emissions_kg_co2eq"],

        "train_source_scenes": result["source_scene_counts"]["train"],
        "val_source_scenes": result["source_scene_counts"]["val"],
        "test_source_scenes": result["source_scene_counts"]["test"],

        "test_mae_pct_points": result["test"]["mae_pct_points"],
        "test_rmse_pct_points": result["test"]["rmse_pct_points"],
        "test_r2": result["test"]["r2"],

        "test_building_iou": test_mask_metrics["building_iou"],
        "test_building_precision": test_mask_metrics["building_precision"],
        "test_building_recall": test_mask_metrics["building_recall"],
        "test_mask_pixel_accuracy": test_mask_metrics["pixel_accuracy"],

        "mean_baseline_mae_pct_points": result["mean_baseline_test"]["mae_pct_points"],
        "mean_baseline_rmse_pct_points": result["mean_baseline_test"]["rmse_pct_points"],
        "mean_baseline_r2": result["mean_baseline_test"]["r2"],
    }

    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=list(flat_result))

        writer.writeheader()
        writer.writerow(flat_result)

    with (args.output / "training_history.csv").open("w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_total_loss", "val_mae_pct_points", "learning_rate"],
        )
        writer.writeheader()

        writer.writerows(history)

    print(json.dumps(result, indent=2))

if __name__ == "__main__":

    main()
