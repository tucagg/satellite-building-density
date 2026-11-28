"""Eğitilmiş bina yoğunluğu modelini yükleyip tek görüntü üzerinde çalıştırma.

Python içinden kullanım:
    model, image_size, device = load_model("outputs/own_cnn_best.pt")
    density_pct, building_mask = predict_image(
        model, "data/raw/whu/test/image/2_211.tif", image_size, device
    )

Terminalden kullanım:
    python -m src.bina_density.inference \
        --image data/raw/whu/test/image/2_211.tif \
        --checkpoint outputs/own_cnn_best.pt

`density_pct` tek bir yüzde değeridir. `building_mask`, modelin bina diye
işaretlediği piksellerden oluşan bool tipinde bir NumPy dizisidir. Maske,
modelin giriş boyutundadır (örneğin 128 x 128); orijinal TIFF'in boyutunda değildir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import LightweightCNN


def select_device() -> torch.device:
    """Kullanılabilir hızlandırıcıyı seç: CUDA, Apple MPS, sonra CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(
    checkpoint_path: str | Path = "outputs/own_cnn_best.pt",
    device: torch.device | None = None,
) -> tuple[LightweightCNN, int, torch.device]:
    """Checkpoint'ten model kurup ağırlıklarını yükler.

    Checkpoint yalnızca ağırlıkları değil, modeli aynı mimariyle tekrar kurmak
    için gereken `width` ve eğitimde kullanılan giriş boyutunu da içerir.
    Fonksiyon (model, image_size, device) döndürür.
    """
    # Cihaz verilmediyse bu bilgisayarda kullanılabilir olanı kendimiz seçeriz.
    if device is None:
        device = select_device()

    # map_location, dosya başka cihazda eğitilmiş olsa bile ağırlıkları seçilen
    # cihaza güvenli biçimde taşımaya çalışır. weights_only=True, bu dosyada
    # gerekli olan tensor/sözlük verisini yükler.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Eğitim sırasında kullanılan kanal genişliğiyle aynı CNN'i yeniden kur.
    model = LightweightCNN(width=int(checkpoint["width"]))

    # Eğitilmiş parametreleri yeni model nesnesine yerleştir.
    model.load_state_dict(checkpoint["model_state_dict"])

    # Eğitim değil, tahmin yapacağımızı belirt ve modeli cihaza taşı.
    model.to(device)
    model.eval()

    # image_size, resmin eğitimdeki gibi yeniden boyutlandırılması için gerekir.
    image_size = int(checkpoint["image_size"])
    return model, image_size, device


@torch.inference_mode()
def predict_image(
    model: LightweightCNN,
    image_path: str | Path,
    image_size: int,
    device: torch.device,
    mask_threshold: float = 0.5,
) -> tuple[float, np.ndarray]:
    """Bir RGB görüntü için yoğunluk yüzdesi ve ikili bina maskesi tahmin eder.

    Önemli: Ön işleme, eğitim veri yükleyicisindekiyle aynı tutulur:
    RGB'ye çevirme, aynı kare boyuta küçültme ve ImageNet ortalama/standart
    sapmasıyla normalizasyon.
    """
    # Görüntüyü aç, RGB'ye çevir ve modelin beklediği kare boyuta getir.
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize(
            (image_size, image_size),
            Image.Resampling.BILINEAR,
        )

    # Piksel renklerini 0-255 aralığından 0-1 aralığına al.
    pixels = np.asarray(image, dtype=np.float32) / 255.0

    # Eğitimde kullanılan ImageNet kanal ortalamaları ve standart sapmaları.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    pixels = (pixels - mean) / std

    # NumPy dizisini (yükseklik, genişlik, kanal) düzeninden PyTorch'un
    # beklediği (batch, kanal, yükseklik, genişlik) düzenine çevir.
    image_tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())
    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Model iki çıktı verir: tek yoğunluk değeri ve her piksel için maske skoru.
    density_output, mask_logits = model(image_tensor)

    # Yoğunluk eğitimde 0-1 ölçeğindeydi; yüzdeye çevirmeden önce aralıkta tut.
    density_pct = float(density_output.clamp(0.0, 1.0).item() * 100.0)

    # Logit'i olasılığa çevir; eşik üstündeki pikselleri bina olarak işaretle.
    mask_probabilities = torch.sigmoid(mask_logits)[0, 0]
    building_mask = (mask_probabilities >= mask_threshold).cpu().numpy()

    return density_pct, building_mask


def main() -> None:
    """Terminal arayüzü: bir görüntü için tahmini yazdırır."""
    parser = argparse.ArgumentParser(description="WHU bina yoğunluğu modelini tek görüntüde çalıştır.")
    parser.add_argument("--image", type=Path, required=True, help="Tahmin yapılacak RGB görüntü yolu.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("outputs/own_cnn_best.pt"),
        help="Eğitilmiş PyTorch checkpoint dosyası.",
    )
    parser.add_argument(
        "--mask-threshold", type=float, default=0.5,
        help="Pikseli bina saymak için maske olasılık eşiği (0-1).",
    )
    parser.add_argument(
        "--save-previews", type=Path, default=None,
        help=(
            "Verilirse, modelin gördüğü görüntüyü ve tahmin maskesini "
            "karşılaştırma için PNG olarak bu klasöre kaydeder."
        ),
    )
    args = parser.parse_args()

    if not 0.0 <= args.mask_threshold <= 1.0:
        parser.error("--mask-threshold 0 ile 1 arasında olmalı")

    model, image_size, device = load_model(args.checkpoint)
    density_pct, building_mask = predict_image(
        model, args.image, image_size, device, args.mask_threshold
    )
    print(f"Cihaz: {device}")
    print(f"Tahmini bina yoğunluğu: %{density_pct:.2f}")
    print(f"Tahmini maske boyutu: {building_mask.shape[1]} x {building_mask.shape[0]}")
    print(f"Maskede bina olarak işaretlenen piksel oranı: %{100.0 * building_mask.mean():.2f}")

    # Kaydedilen görüntü, tam TIFF kopyası değil; modelin tahmin sırasında
    # kullandığı küçültülmüş ve kare hale getirilmiş görüntüdür. Maske aynı
    # ölçüde kaydedilir, böylece iki PNG piksel piksel karşılaştırılabilir.
    if args.save_previews is not None:
        args.save_previews.mkdir(parents=True, exist_ok=True)

        # Tahmin sırasında kullanılan aynı RGB dönüşümü ve kare boyuta küçültme.
        with Image.open(args.image) as source:
            model_view = source.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )

        model_view.save(
            args.save_previews / f"{args.image.stem}_orijinal.png"
        )

        # Maske siyah-beyazdır: beyaz bina, siyah modelin bina saymadığı piksel.
        mask_image = Image.fromarray(building_mask.astype(np.uint8) * 255, mode="L")
        mask_image.save(
            args.save_previews / f"{args.image.stem}_maske.png"
        )
        print(f"Önizleme PNG'leri kaydedildi: {args.save_previews.resolve()}")


if __name__ == "__main__":
    main()
