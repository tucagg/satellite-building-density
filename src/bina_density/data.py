"""Manifest satırlarından PyTorch'un okuyabildiği görüntü örnekleri üretir."""

# csv, manifest tablosunu satır satır okumak için kullanılır.
import csv

# random, yalnızca eğitim verisine rastgele yatay/dikey çevirmeler seçer.
import random

# Path, dosya adları üzerinde platformdan bağımsız işlem yapar.
from pathlib import Path

# NumPy görüntü piksellerini model girişine uygun sayısal dizilere dönüştürür.
import numpy as np

# PyTorch tensorları ve Dataset temel sınıfını sağlar.
import torch
from torch.utils.data import Dataset

# Pillow görüntü ve maske dosyalarını açıp kırpmak/yeniden boyutlandırmak için kullanılır.
from PIL import Image


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Manifest CSV'sindeki her satırı bir sözlük olarak oku."""
    # newline="" csv modülünün satır sonlarını doğru ele almasını sağlar.
    # encoding="utf-8" dosya yolları ve Türkçe karakterlerde sorun çıkmasını önler.
    with path.open(newline="", encoding="utf-8") as f:
        # DictReader sütun başlıklarını anahtar yapar; değerler CSV'den geldiği
        # için başlangıçta metindir ve gerektiği yerlerde sayıya çevrilir.
        return list(csv.DictReader(f))


class DensityPatchDataset(Dataset):
    """PyTorch DataLoader'ın isteyince bir görüntü-mask-hedef üçlüsü almasını sağlar."""

    def __init__(self, manifest: str | Path, split: str, image_size: int = 128, augment: bool = False):
        # Manifestin yalnızca istenen bölümünü bellekte tut: train, val veya test.
        # Bölme örnekleri burada rastgele değiştirilmez; manifestteki WHU ayrımı korunur.
        self.rows = [row for row in _read_csv(Path(manifest)) if row["split"] == split]

        # Görüntü ve maskeyi modele verilecek kare boyuta getireceğiz.
        self.image_size = image_size

        # Augmentation yalnızca eğitim kümesinde açılır; validation/test sabit kalır.
        self.augment = augment

        # Boş split ile sessizce devam etmek yerine dosya yolu/split hatasını bildir.
        if not self.rows:
            raise ValueError(f"No patches found for split={split!r} in {manifest}")

    def __len__(self) -> int:
        """Bu split'te kaç manifest örneği bulunduğunu DataLoader'a bildir."""
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """index numaralı örnek için (görüntü, yoğunluk, maske) tensorlarını hazırla."""
        # Manifest satırını ve sayısal kırpma koordinatlarını al.
        row = self.rows[index]
        x, y, size = int(row["x"]), int(row["y"]), int(row["patch_size"])

        # RGB görüntüyü aç, tam renkli üç kanala çevir ve (x,y) konumundan kareyi kes.
        # Pillow crop koordinatları (sol, üst, sağ, alt) sırasındadır.
        with Image.open(row["image_path"]) as source:
            image = source.convert("RGB").crop((x, y, x + size, y + size))

        # Eşleşen etiketi gri tonlamaya çevirip aynı koordinatlardan kes.
        # Maske, her piksel için bina/arka plan bilgisini taşır.
        with Image.open(row["mask_path"]) as source:
            mask = source.convert("L").crop((x, y, x + size, y + size))

        # RGB'de ara renk değerleri kullanılabilir; görüntü bilinear ile yeniden boyutlanır.
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        # Maskede sınıf değerleri kesirli olmasın diye nearest-neighbor kullanılır.
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        # PIL görüntüsünü float32 diziye çevir ve 0-255 aralığını 0-1'e ölçekle.
        array = np.asarray(image, dtype=np.float32) / 255.0

        # ImageNet ön-eğitimli modellerin beklediği kanal ortalaması ve standart sapması.
        # Her RGB kanalına ayrı uygulanır: (piksel - mean) / std.
        array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )

        # NumPy düzeni (yükseklik, genişlik, kanal); PyTorch Conv2d düzeni (kanal, yükseklik, genişlik).
        # copy() negatif olmayan/contiguous bellek sağlar ve torch.from_numpy ile uyumludur.
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())

        # Sıfır olmayan her maske pikselini bina kabul edip 0/1 float değerine çevir.
        mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)

        # Maske düzenini (yükseklik, genişlik)'ten (1, yükseklik, genişlik)'e çıkar.
        # Baştaki 1, tek maske kanalını belirtir.
        mask_tensor = torch.from_numpy(mask_array.copy()).unsqueeze(0)

        # density_pct CSV'de 0-100; eğitim regresyonu için 0-1'e böl.
        # float32, model ağırlıklarıyla uyumlu kayan nokta türüdür.
        target = torch.tensor(float(row["density_pct"]) / 100.0, dtype=torch.float32)

        # Augmentation, eğitim örneklerini yatay/dikey çevirerek çeşitlendirir.
        # Görüntü ve etiketi aynı anda çevirmek hizalamayı korur.
        if self.augment:
            # random.random() 0-1 üretir; yarı olasılıkla sağ-sol yansıması yap.
            if random.random() < 0.5:
                tensor = tensor.flip(-1)       # Son eksen genişliktir: yatay çevir.
                mask_tensor = mask_tensor.flip(-1)  # Maske de aynı yönde çevrilmeli.

            # Yarı olasılıkla yukarı-aşağı yansıması yap.
            if random.random() < 0.5:
                tensor = tensor.flip(-2)       # Sondan ikinci eksen yüksekliktir.
                mask_tensor = mask_tensor.flip(-2)

        # DataLoader bu üç değeri batch'ler: resimler, regresyon hedefleri, piksel maskeleri.
        return tensor, target, mask_tensor


def source_counts(manifest: str | Path) -> dict[str, int]:
    """Her bölümdeki tekrar etmeyen kaynak scene/tile sayısını raporla."""
    rows = _read_csv(Path(manifest))

    # Bir kaynak görüntü birden çok patch satırı üretmiş olabilir; set(scene_id)
    # aynı kaynak görüntüyü yalnızca bir kez sayar.
    return {
        split: len({row["scene_id"] for row in rows if row["split"] == split})
        for split in ("train", "val", "test")
    }
