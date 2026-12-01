"""Run the trained building-density model on image patches.

Usage from Python:
    model, image_size, device = load_model("outputs/own_cnn_best.pt")
    density_pct, building_mask = predict_image(
        model, "data/raw/whu/test/image/2_211.tif", image_size, device
    )

Usage from the terminal:
    python -m src.bina_density.inference \
        --image data/raw/whu/test/image/2_211.tif \
        --checkpoint outputs/own_cnn_best.pt

The image is divided into patches matching the training input size (for example,
128 x 128). `density_pct` is the pixel-count-weighted mean of patch predictions.
`building_mask` is a Boolean NumPy array with the same dimensions as the input image.
"""

from __future__ import annotations

import argparse

from pathlib import Path

import numpy as np

import torch

from PIL import Image

from .model import LightweightCNN

def select_device() -> torch.device:
    """Select an available accelerator: CUDA, Apple MPS, then CPU."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")

def load_model(
    checkpoint_path: str | Path = "outputs/own_cnn_best.pt",
    device: torch.device | None = None,
) -> tuple[LightweightCNN, int, torch.device]:
    """Build the model from a checkpoint and load its weights.

    The checkpoint contains both the weights and the `width` and input size
    needed to rebuild the same architecture. The function returns
    (model, image_size, device).
    """

    if device is None:
        device = select_device()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    model = LightweightCNN(width=int(checkpoint["width"]))

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)

    model.eval()

    image_size = int(checkpoint["image_size"])

    return model, image_size, device

@torch.inference_mode()
def predict_image(
    model: LightweightCNN,
    image_path: str | Path,
    image_size: int,
    device: torch.device,
    mask_threshold: float = 0.5,
    batch_size: int = 32,
) -> tuple[float, np.ndarray]:
    """Predict an image by dividing it into model-sized patches.

    Patches are not resized. Partial edge patches are padded by repeating the
    last row or column of pixels, while the predicted mask retains the source
    image dimensions. This avoids shrinking a high-resolution image into one
    small square.
    """

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    with Image.open(image_path) as source:

        source = source.convert("RGB")

        width, height = source.size

        building_mask = np.zeros((height, width), dtype=bool)

        patch_arrays: list[np.ndarray] = []

        patch_positions: list[tuple[int, int, int, int]] = []

        weighted_density_sum = 0.0

        covered_pixel_count = 0

        def run_batch() -> None:
            """Run inference and place results at their corresponding coordinates."""

            nonlocal weighted_density_sum, covered_pixel_count

            if not patch_arrays:
                return

            batch = np.stack(patch_arrays).transpose(0, 3, 1, 2).copy()

            image_tensor = torch.from_numpy(batch).to(device)

            density_outputs, mask_logits = model(image_tensor)

            densities = density_outputs.clamp(0.0, 1.0).cpu().numpy() * 100.0

            mask_probabilities = torch.sigmoid(mask_logits)[:, 0].cpu().numpy()

            for index, (x, y, valid_w, valid_h) in enumerate(patch_positions):

                valid_pixels = valid_w * valid_h

                weighted_density_sum += float(densities[index]) * valid_pixels
                covered_pixel_count += valid_pixels

                building_mask[y:y + valid_h, x:x + valid_w] = (
                    mask_probabilities[index, :valid_h, :valid_w] >= mask_threshold
                )

            patch_arrays.clear()
            patch_positions.clear()

        for y in range(0, height, image_size):
            for x in range(0, width, image_size):

                valid_w = min(image_size, width - x)
                valid_h = min(image_size, height - y)

                tile = source.crop((x, y, x + valid_w, y + valid_h))

                tile_array = np.asarray(tile, dtype=np.float32) / 255.0

                pad_h = image_size - valid_h
                pad_w = image_size - valid_w

                if pad_h or pad_w:
                    tile_array = np.pad(
                        tile_array,
                        ((0, pad_h), (0, pad_w), (0, 0)),
                        mode="edge",
                    )

                tile_array = (tile_array - mean) / std

                patch_arrays.append(tile_array.astype(np.float32, copy=False))

                patch_positions.append((x, y, valid_w, valid_h))

                if len(patch_arrays) >= batch_size:
                    run_batch()

        run_batch()

    density_pct = weighted_density_sum / covered_pixel_count

    return density_pct, building_mask

def main() -> None:
    """Command-line interface that prints a prediction for one image."""

    parser = argparse.ArgumentParser(description="Run the WHU building-density model on one image.")

    parser.add_argument("--image", type=Path, required=True, help="Path to the RGB image to analyze.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/own_cnn_best.pt"),
        help="Path to the trained PyTorch checkpoint.",
    )
    parser.add_argument(
        "--mask-threshold", type=float, default=0.5,
        help="Mask probability threshold for classifying a pixel as building (0–1).",
    )
    parser.add_argument(
        "--save-previews", type=Path, default=None,
        help=(
            "If provided, save the image seen by the model and the predicted mask "
            "as PNG files in this directory for comparison."
        ),
    )

    args = parser.parse_args()

    if not 0.0 <= args.mask_threshold <= 1.0:
        parser.error("--mask-threshold must be between 0 and 1")

    model, image_size, device = load_model(args.checkpoint)

    density_pct, building_mask = predict_image(
        model, args.image, image_size, device, args.mask_threshold
    )

    print(f"Device: {device}")
    print(f"Predicted building density: {density_pct:.2f}%")
    print(f"Predicted mask dimensions: {building_mask.shape[1]} x {building_mask.shape[0]}")
    print(f"Pixels classified as buildings in the mask: {100.0 * building_mask.mean():.2f}%")

    if args.save_previews is not None:

        args.save_previews.mkdir(parents=True, exist_ok=True)

        with Image.open(args.image) as source:
            source.convert("RGB").save(
                args.save_previews / f"{args.image.stem}_original.png"
            )

        mask_image = Image.fromarray(building_mask.astype(np.uint8) * 255, mode="L")
        mask_image.save(
            args.save_previews / f"{args.image.stem}_mask.png"
        )

        print(f"Preview PNGs saved to: {args.save_previews.resolve()}")

if __name__ == "__main__":

    main()
