"""Build PyTorch-readable image samples from manifest rows."""

import csv

import random

from pathlib import Path

import numpy as np

import torch
from torch.utils.data import Dataset

from PIL import Image

def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read each row in the manifest CSV as a dictionary."""

    with path.open(newline="", encoding="utf-8") as f:

        return list(csv.DictReader(f))

class DensityPatchDataset(Dataset):
    """Provide an image, mask, and target tuple when requested by a PyTorch DataLoader."""

    def __init__(self, manifest: str | Path, split: str, image_size: int = 128, augment: bool = False):

        self.rows = [row for row in _read_csv(Path(manifest)) if row["split"] == split]

        self.image_size = image_size

        self.augment = augment

        if not self.rows:
            raise ValueError(f"No patches found for split={split!r} in {manifest}")

    def __len__(self) -> int:
        """Return the number of manifest samples in this split."""
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare image, density, and mask tensors for the indexed sample."""

        row = self.rows[index]
        x, y, size = int(row["x"]), int(row["y"]), int(row["patch_size"])

        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB").crop((x, y, x + size, y + size))

        with Image.open(row["mask_path"]) as source:
            mask = source.convert("L").crop((x, y, x + size, y + size))

        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        array = np.asarray(image, dtype=np.float32) / 255.0

        array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )

        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())

        mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)

        mask_tensor = torch.from_numpy(mask_array.copy()).unsqueeze(0)

        target = torch.tensor(float(row["density_pct"]) / 100.0, dtype=torch.float32)

        if self.augment:

            if random.random() < 0.5:
                tensor = tensor.flip(-1)
                mask_tensor = mask_tensor.flip(-1)

            if random.random() < 0.5:
                tensor = tensor.flip(-2)
                mask_tensor = mask_tensor.flip(-2)

        return tensor, target, mask_tensor

def source_counts(manifest: str | Path) -> dict[str, int]:
    """Report the number of unique source scenes or tiles in each split."""
    rows = _read_csv(Path(manifest))

    return {
        split: len({row["scene_id"] for row in rows if row["split"] == split})
        for split in ("train", "val", "test")
    }
