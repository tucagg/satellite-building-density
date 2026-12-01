"""Compare building-density models using ImageNet-pretrained ResNet18 and MobileNetV3.

Both architectures use the same manifest, data splits, patch size, and loss
function. `--architecture both` trains the models sequentially and combines
their results in `model_comparison.csv`.

Example:
    python -m src.bina_density.train_transfer \
        --manifest data/processed/manifest.csv \
        --architecture both --output outputs/transfer
"""

from __future__ import annotations

import argparse

import csv

import json

import random

import time

from pathlib import Path

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

from torch.utils.data import DataLoader

from torchvision import models

from .data import DensityPatchDataset, source_counts

class ImageNetDensityModel(nn.Module):
    """ImageNet backbone, density head, and auxiliary building-mask head."""

    def __init__(self, architecture: str):

        super().__init__()

        if architecture == "resnet18":

            network = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

            feature_count = network.fc.in_features

            self.backbone = nn.Sequential(*list(network.children())[:-2])
            self.pretrained_weights = "ResNet18_Weights.DEFAULT"
        elif architecture == "mobilenet_v3_large":

            network = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.DEFAULT
            )

            feature_count = network.classifier[0].in_features

            self.backbone = network.features
            self.pretrained_weights = "MobileNet_V3_Large_Weights.DEFAULT"
        else:

            raise ValueError(f"Desteklenmeyen mimari: {architecture}")

        self.architecture = architecture

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.density_head = nn.Sequential(

            nn.Linear(feature_count, 256),

            nn.ReLU(inplace=True),

            nn.Dropout(p=0.2),

            nn.Linear(256, 1),
        )

        mask_width = max(64, feature_count // 4)
        self.mask_head = nn.Sequential(

            nn.Conv2d(feature_count, mask_width, kernel_size=3, padding=1, bias=False),

            nn.BatchNorm2d(mask_width),

            nn.ReLU(inplace=True),

            nn.Conv2d(mask_width, 1, kernel_size=1),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict density values and mask logits from an image batch."""

        features = self.backbone(images)

        pooled = self.pool(features).flatten(1)

        density = self.density_head(pooled).squeeze(1)

        mask_logits = self.mask_head(features)

        mask_logits = F.interpolate(
            mask_logits, size=images.shape[-2:], mode="bilinear", align_corners=False
        )

        return density, mask_logits

def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R² for density percentage predictions."""

    errors = predictions - targets

    denominator = float(np.square(targets - targets.mean()).sum())

    r2 = 1.0 - float(np.square(errors).sum()) / denominator if denominator > 0 else float("nan")
    return {

        "mae_pct_points": float(np.abs(errors).mean()),

        "rmse_pct_points": float(np.sqrt(np.square(errors).mean())),

        "r2": r2,
    }

def mask_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Apply the same BCE + Dice auxiliary mask loss as the CNN trained from scratch."""

    bce = nn.functional.binary_cross_entropy_with_logits(logits, masks)

    probabilities = torch.sigmoid(logits)

    dimensions = (1, 2, 3)

    intersection = (probabilities * masks).sum(dim=dimensions)

    denominator = probabilities.sum(dim=dimensions) + masks.sum(dim=dimensions)

    dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)

    return bce + dice.mean()

@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    """Return regression targets and model predictions for a dataset."""

    model.eval()

    targets: list[float] = []
    predictions: list[float] = []

    for images, labels, _ in loader:

        density, _ = model(images.to(device))

        predictions.extend(density.clamp(0.0, 1.0).cpu().numpy() * 100.0)
        targets.extend(labels.numpy() * 100.0)

    return np.asarray(targets), np.asarray(predictions)

@torch.inference_mode()
def mask_metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Compute IoU, precision, recall, and pixel accuracy for test masks."""

    model.eval()

    tp = fp = fn = correct = total = 0

    for images, _, masks in loader:

        _, logits = model(images.to(device))

        predicted = logits >= 0

        actual = masks.to(device) >= 0.5

        tp += int((predicted & actual).sum().cpu())
        fp += int((predicted & ~actual).sum().cpu())
        fn += int((~predicted & actual).sum().cpu())
        correct += int((predicted == actual).sum().cpu())
        total += actual.numel()

    union = tp + fp + fn
    return {

        "building_iou": tp / union if union else float("nan"),

        "building_precision": tp / (tp + fp) if tp + fp else 0.0,

        "building_recall": tp / (tp + fn) if tp + fn else 0.0,

        "pixel_accuracy": correct / total if total else float("nan"),
    }

def choose_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU for training."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")

def seed_everything(seed: int) -> None:
    """Use the same random seed for both architectures."""

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

def train_one(
    architecture: str,
    args: argparse.Namespace,
    train_set: DensityPatchDataset,
    val_set: DensityPatchDataset,
    test_set: DensityPatchDataset,
    device: torch.device,
) -> dict:
    """Train a pretrained architecture, select using validation, and evaluate once on test."""

    seed_everything(args.seed)

    model_dir = args.output / architecture

    model_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ImageNetDensityModel(architecture).to(device)

    head_parameters = list(model.density_head.parameters()) + list(model.mask_head.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr},
            {"params": head_parameters, "lr": args.head_lr},
        ],
        weight_decay=1e-4,
    )

    density_criterion = nn.HuberLoss(delta=0.1)

    best_path = model_dir / "best.pt"

    best_val_mae = float("inf")

    stale_epochs = 0

    history: list[dict[str, float | int]] = []

    tracker = None
    try:
        from codecarbon import EmissionsTracker

        tracker = EmissionsTracker(
            project_name=f"bina_density_{architecture}",
            output_dir=str(model_dir),
            log_level="error",
        )

        tracker.start()
    except ImportError:
        print("CodeCarbon is unavailable; emissions will not be recorded for this run.")

    started = time.perf_counter()
    try:

        for epoch in range(1, args.epochs + 1):

            model.train()

            losses: list[float] = []

            for images, labels, masks in train_loader:

                images, labels, masks = images.to(device), labels.to(device), masks.to(device)

                optimizer.zero_grad(set_to_none=True)

                density, mask_logits = model(images)

                density_error = density_criterion(density, labels)

                segmentation_error = mask_loss(mask_logits, masks)

                loss = density_error + args.mask_loss_weight * segmentation_error

                loss.backward()

                optimizer.step()

                losses.append(float(loss.detach().cpu()))

            val_targets, val_predictions = predict(model, val_loader, device)

            val_mae = regression_metrics(val_targets, val_predictions)["mae_pct_points"]

            history.append({
                "epoch": epoch,
                "train_total_loss": float(np.mean(losses)),
                "val_mae_pct_points": val_mae,
            })

            print(
                f"{architecture} epoch={epoch:03d} "
                f"train_loss={np.mean(losses):.5f} val_mae={val_mae:.3f} pp"
            )

            if val_mae < best_val_mae:

                best_val_mae = val_mae
                stale_epochs = 0

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "architecture": architecture,
                    "image_size": args.patch_size,
                    "seed": args.seed,
                    "pretrained_weights": model.pretrained_weights,
                }, best_path)
            else:

                stale_epochs += 1

                if stale_epochs >= args.patience:
                    break
    finally:

        duration_seconds = time.perf_counter() - started
        emissions_kg = tracker.stop() if tracker is not None else None

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_loader_eval = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    train_targets, _ = predict(model, train_loader_eval, device)

    test_targets, test_predictions = predict(model, test_loader, device)

    baseline_predictions = np.full_like(test_targets, train_targets.mean())

    test_mask_results = mask_metrics(model, test_loader, device)

    result = {

        "model": architecture,

        "pretrained_weights": checkpoint["pretrained_weights"],

        "seed": args.seed,
        "device": str(device),

        "patch_size": args.patch_size,

        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),

        "checkpoint_bytes": best_path.stat().st_size,

        "training_seconds": duration_seconds,
        "codecarbon_emissions_kg_co2eq": emissions_kg,

        "source_scene_counts": source_counts(args.manifest),

        "patch_counts": {"train": len(train_set), "val": len(val_set), "test": len(test_set)},

        "test": regression_metrics(test_targets, test_predictions),

        "test_auxiliary_mask": test_mask_results,

        "mean_baseline_test": regression_metrics(test_targets, baseline_predictions),

        "best_val_mae_pct_points": best_val_mae,
    }

    (model_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    with (model_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as output_file:

        writer = csv.DictWriter(
            output_file, fieldnames=["epoch", "train_total_loss", "val_mae_pct_points"]
        )

        writer.writeheader()
        writer.writerows(history)
    return result

def write_comparison(results: list[dict], output_dir: Path) -> None:
    """Combine key metrics for our CNN and two transfer-learning models in one CSV."""

    rows: list[dict] = []

    own_results = Path("outputs/results.json")

    if own_results.is_file():

        own = json.loads(own_results.read_text(encoding="utf-8"))

        rows.append({
            "model": own["model"],
            "pretrained_weights": "No (trained from scratch)",
            "parameter_count": own["parameter_count"],
            "checkpoint_bytes": own["checkpoint_bytes"],
            "training_seconds": own["training_seconds"],
            "codecarbon_emissions_kg_co2eq": own["codecarbon_emissions_kg_co2eq"],
            "test_mae_pct_points": own["test"]["mae_pct_points"],
            "test_rmse_pct_points": own["test"]["rmse_pct_points"],
            "test_r2": own["test"]["r2"],
            "baseline_mae_pct_points": own["mean_baseline_test"]["mae_pct_points"],

            "mae_to_baseline_ratio": (
                own["test"]["mae_pct_points"] / own["mean_baseline_test"]["mae_pct_points"]
            ),
        })

    for result in results:

        baseline_mae = result["mean_baseline_test"]["mae_pct_points"]
        rows.append({
            "model": result["model"],
            "pretrained_weights": result["pretrained_weights"],
            "parameter_count": result["parameter_count"],
            "checkpoint_bytes": result["checkpoint_bytes"],
            "training_seconds": result["training_seconds"],
            "codecarbon_emissions_kg_co2eq": result["codecarbon_emissions_kg_co2eq"],
            "test_mae_pct_points": result["test"]["mae_pct_points"],
            "test_rmse_pct_points": result["test"]["rmse_pct_points"],
            "test_r2": result["test"]["r2"],
            "baseline_mae_pct_points": baseline_mae,

            "mae_to_baseline_ratio": result["test"]["mae_pct_points"] / baseline_mae,
        })

    if rows:

        columns = list(rows[0])

        with (output_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)

            writer.writeheader()
            writer.writerows(rows)

def main() -> None:
    """Read CLI options, train the selected architectures, and summarize results."""

    parser = argparse.ArgumentParser(
        description="Compare ImageNet transfer learning with ResNet18 and MobileNetV3-Large."
    )

    parser.add_argument("--manifest", type=Path, required=True)

    parser.add_argument("--output", type=Path, default=Path("outputs/transfer"))

    parser.add_argument(
        "--architecture", choices=("resnet18", "mobilenet_v3_large", "both"), default="both"
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)

    parser.add_argument("--patch-size", type=int, default=128)

    parser.add_argument("--patience", type=int, default=8)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--mask-loss-weight", type=float, default=0.25)

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patch_size < 8 or args.patience < 1:
        parser.error("epochs, batch-size, and patience must be positive; patch-size must be at least 8")
    if args.backbone_lr <= 0 or args.head_lr <= 0 or args.mask_loss_weight < 0:
        parser.error("learning rates must be positive and mask-loss-weight must be nonnegative")

    device = choose_device()
    print(f"Training device: {device}")
    print("ImageNet weights may be downloaded on the first run.")

    args.output.mkdir(parents=True, exist_ok=True)

    train_set = DensityPatchDataset(args.manifest, "train", args.patch_size, augment=True)
    val_set = DensityPatchDataset(args.manifest, "val", args.patch_size)
    test_set = DensityPatchDataset(args.manifest, "test", args.patch_size)

    architectures = (
        ["resnet18", "mobilenet_v3_large"]
        if args.architecture == "both"
        else [args.architecture]
    )

    results = []
    for architecture in architectures:

        print(f"\n=== {architecture} / ImageNet fine-tuning ===")

        results.append(
            train_one(architecture, args, train_set, val_set, test_set, device)
        )

    write_comparison(results, args.output)

    print(f"Comparison table: {args.output / 'model_comparison.csv'}")

if __name__ == "__main__":

    main()
