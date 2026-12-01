"""Match images with masks and create the manifest.csv used by the model.

This file supports two data preparation workflows:

1. WHU workflow (`--whu-root`): preserves WHU's predefined train/val/test split.
   This is the dataset format used by our project.
2. Generic workflow (`--images` and `--masks`): finds matching source scenes in
   another dataset, creates scene-level train/val/test splits, and divides
   scenes into smaller patches.

Both workflows produce a CSV with the same columns. The training code reads
image paths and target building-density percentages from this CSV.
"""

import argparse

import csv

import random

from pathlib import Path

import numpy as np

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def _files_by_stem(root: Path) -> dict[str, Path]:
    """Find images in a directory tree by filename.

    For example, the stem of `train/image/3087.tif` is `3087`.
    The returned dictionary has the form {"3087": Path(".../3087.tif")}.
    The leading underscore (`_`) marks this as an internal helper function;
    it is not run directly from the command line.
    """
    found: dict[str, Path] = {}

    for path in sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ):

        if path.stem in found:
            raise ValueError(f"Duplicate filename stem {path.stem!r}: {found[path.stem]} and {path}")

        found[path.stem] = path.resolve()

    return found

def _starts(length: int, patch: int) -> list[int]:
    """Return start coordinates for extracting patches along one axis.

    This helper is used only for the generic dataset workflow. WHU images are
    already tiles, so that workflow does not create smaller patches.

    Example: for length 1000 and patch size 400, starts are [0, 400, 600].
    The final patch starts at 600 and reaches the image edge, so the remaining
    200-pixel region is not skipped.
    """
    if length <= patch:

        return [0]

    positions = list(range(0, length - patch + 1, patch))

    final = length - patch
    if positions[-1] != final:
        positions.append(final)

    return positions

def build_manifest(images_dir: Path, masks_dir: Path, output: Path, patch_size: int, seed: int) -> None:
    """Create a patch manifest for a generic image-and-mask dataset.

    This workflow is not WHU-specific. It first matches images and masks by
    filename, then assigns source scenes to train/val/test. Splitting before
    patching prevents patches from one scene from appearing in multiple splits.
    """

    images, masks = _files_by_stem(images_dir), _files_by_stem(masks_dir)

    scene_ids = sorted(images.keys() & masks.keys())

    if not scene_ids:
        raise ValueError(f"No image/mask pairs with matching filename stems found in {images_dir} and {masks_dir}")

    if len(scene_ids) < 3:
        raise ValueError("At least three paired source scenes are required for train/validation/test splits")

    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        print(
            f"Ignoring unmatched files: {len(missing_masks)} images without masks, "
            f"{len(missing_images)} masks without images"
        )

    shuffled = scene_ids[:]

    random.Random(seed).shuffle(shuffled)

    n_train = max(1, int(len(shuffled) * 0.70))

    n_val = max(1, int(len(shuffled) * 0.15)) if len(shuffled) >= 3 else 0

    if n_train + n_val >= len(shuffled) and len(shuffled) >= 3:
        n_train = len(shuffled) - n_val - 1

    splits = {scene: "train" for scene in shuffled[:n_train]}
    splits.update({scene: "val" for scene in shuffled[n_train:n_train + n_val]})
    splits.update({scene: "test" for scene in shuffled[n_train + n_val:]})

    output.parent.mkdir(parents=True, exist_ok=True)

    fields = ["scene_id", "split", "image_path", "mask_path", "x", "y", "patch_size", "density_pct"]

    with output.open("w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for scene in scene_ids:
            image_path, mask_path = images[scene], masks[scene]

            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                width, height = image.size

                if mask.size != image.size:
                    raise ValueError(f"Image/mask dimensions differ for {scene}: {image.size} vs {mask.size}")

                mask_array = np.asarray(mask.convert("L"))

            for y in _starts(height, patch_size):
                for x in _starts(width, patch_size):

                    tile = mask_array[y:min(y + patch_size, height), x:min(x + patch_size, width)]

                    density_pct = 100.0 * float(np.count_nonzero(tile)) / float(tile.size)

                    writer.writerow({
                        "scene_id": scene,
                        "split": splits[scene],
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "x": x,
                        "y": y,
                        "patch_size": patch_size,
                        "density_pct": f"{density_pct:.6f}",
                    })

    print(f"Manifest: {output}")
    print(
        f"Source scenes: train={sum(v == 'train' for v in splits.values())}, "
        f"val={sum(v == 'val' for v in splits.values())}, "
        f"test={sum(v == 'test' for v in splits.values())}"
    )

def build_whu_manifest(dataset_root: Path, output: Path) -> None:
    """Create a manifest while preserving WHU's geographic train/val/test splits.

    Expected directory structure:
        dataset_root/train/image/...
        dataset_root/train/label/...
        dataset_root/val/image/...
        dataset_root/val/label/...
        dataset_root/test/image/...
        dataset_root/test/label/...

    WHU files are already 512x512 tiles, so this function does not divide them
    further. It creates one CSV row for each complete image.
    """

    output.parent.mkdir(parents=True, exist_ok=True)

    fields = ["scene_id", "split", "image_path", "mask_path", "x", "y", "patch_size", "density_pct"]

    split_counts: dict[str, int] = {}

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for split in ("train", "val", "test"):

            image_dir = dataset_root / split / "image"
            mask_dir = dataset_root / split / "label"

            if not image_dir.is_dir() or not mask_dir.is_dir():
                raise FileNotFoundError(f"Expected WHU folders: {image_dir} and {mask_dir}")

            images, masks = _files_by_stem(image_dir), _files_by_stem(mask_dir)

            if images.keys() != masks.keys():
                raise ValueError(
                    f"{split}: image/mask stems differ; {len(images.keys() - masks.keys())} images and "
                    f"{len(masks.keys() - images.keys())} masks are unmatched"
                )

            split_counts[split] = len(images)

            for tile in sorted(images):
                image_path, mask_path = images[tile], masks[tile]

                with Image.open(image_path) as image, Image.open(mask_path) as mask:
                    width, height = image.size
                    if mask.size != image.size:
                        raise ValueError(
                            f"Image/mask dimensions differ for {split}/{tile}: {image.size} vs {mask.size}"
                        )

                    mask_array = np.asarray(mask.convert("L"))

                density_pct = 100.0 * float(np.count_nonzero(mask_array)) / float(mask_array.size)

                writer.writerow({
                    "scene_id": f"{split}/{tile}",
                    "split": split,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "x": 0,
                    "y": 0,
                    "patch_size": max(width, height),
                    "density_pct": f"{density_pct:.6f}",
                })

    print(f"Manifest: {output}")
    print(
        f"WHU tiles using supplied split: train={split_counts['train']}, "
        f"val={split_counts['val']}, test={split_counts['test']}"
    )

def main() -> None:
    """Read command-line options and call the appropriate manifest builder."""

    parser = argparse.ArgumentParser(
        description="Create a building-density manifest from images and masks."
    )

    parser.add_argument(
        "--whu-root", type=Path,
        help="Extracted WHU directory containing train/val/test/{image,label} folders."
    )

    parser.add_argument("--images", type=Path, help="Image directory for a custom dataset.")
    parser.add_argument("--masks", type=Path, help="Mask directory for a custom dataset.")

    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--patch-size", type=int, default=128, help="Patch size for a custom dataset.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for custom dataset splitting.")

    args = parser.parse_args()

    if args.patch_size < 8:
        parser.error("--patch-size must be at least 8")

    if args.whu_root:

        if args.images or args.masks:
            parser.error("Use either --whu-root or --images/--masks, not both")
        build_whu_manifest(args.whu_root, args.output)

    elif args.images and args.masks:
        build_manifest(args.images, args.masks, args.output, args.patch_size, args.seed)

    else:
        parser.error("Provide --whu-root or both --images and --masks")

if __name__ == "__main__":
    main()
