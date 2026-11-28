"""Eğitilmiş bina yoğunluğu modelini görüntü parçaları üzerinde çalıştırma.

Python içinden kullanım:
    model, image_size, device = load_model("outputs/own_cnn_best.pt")
    density_pct, building_mask = predict_image(
        model, "data/raw/whu/test/image/2_211.tif", image_size, device
    )

Terminalden kullanım:
    python -m src.bina_density.inference \
        --image data/raw/whu/test/image/2_211.tif \
        --checkpoint outputs/own_cnn_best.pt

Görüntü, eğitimde kullanılan giriş boyutundaki (örneğin 128 x 128) parçalara
bölünür. `density_pct` parça yoğunluklarının piksel sayısına göre ortalamasıdır.
`building_mask`, giriş görüntüsünün tam boyutunda bir bool NumPy dizisidir.
"""

from __future__ import annotations

# argparse, terminalden resim/checkpoint gibi seçenekleri okumak için.
import argparse
# Path dosya ve klasör yollarını düzenlemek için.
from pathlib import Path

# NumPy görüntü piksellerini ve bina maskesini dizi olarak tutar.
import numpy as np
# PyTorch checkpoint'i yükler, modeli cihaza taşır ve tahmin yapar.
import torch
# Pillow, TIFF/PNG görüntülerini okur ve çıktı PNG'lerini yazar.
from PIL import Image

# Eğitilmiş checkpoint'in mimari tanımı; aynı sınıfla ağı yeniden kuracağız.
from .model import LightweightCNN


def select_device() -> torch.device:
    """Kullanılabilir hızlandırıcıyı seç: CUDA, Apple MPS, sonra CPU."""
    # Ayrı bir NVIDIA GPU görünüyorsa CUDA'yı tercih et.
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Mac'te PyTorch'un Apple GPU backend'i kullanılabiliyorsa MPS seç.
    if torch.backends.mps.is_available():
        return torch.device("mps")
    # GPU yoksa veya PyTorch desteklemiyorsa CPU üzerinde tahmin yap.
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
    # Kullanıcı fonksiyon çağrısında özel cihaz belirtmediyse otomatik seç.
    if device is None:
        device = select_device()

    # map_location, dosya başka cihazda eğitilmiş olsa bile ağırlıkları seçilen
    # cihaza güvenli biçimde taşımaya çalışır. weights_only=True, bu dosyada
    # gerekli olan tensor/sözlük verisini yükler.
    # map_location checkpoint'i seçilen cihaza yükler; weights_only güvenli tensor
    # ağırlıkları ve basit metadata'yı alır, genel Python nesnelerini çalıştırmaz.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    # Eğitim sırasında kullanılan kanal genişliğiyle aynı CNN'i yeniden kur.
    # Eğitimde kullanılan `width` değerini checkpoint metadata'sından okuyup aynı
    # katman boyutlarına sahip modeli tekrar oluştur.
    model = LightweightCNN(width=int(checkpoint["width"]))

    # Eğitilmiş parametreleri yeni model nesnesine yerleştir.
    # Eğitilmiş ağırlıkları yeni kurulan model katmanlarına kopyala.
    model.load_state_dict(checkpoint["model_state_dict"])

    # Eğitim değil, tahmin yapacağımızı belirt ve modeli cihaza taşı.
    # Tensorlar ve model aynı cihazda olmalı.
    model.to(device)
    # Tahmin moduna geçir; dropout kapanır ve BatchNorm kayıtlı istatistik kullanır.
    model.eval()

    # image_size, resmin eğitimdeki gibi yeniden boyutlandırılması için gerekir.
    # Eğitimdeki kenar uzunluğu, inference parça boyutu olarak kullanılacak.
    image_size = int(checkpoint["image_size"])
    # Çağıran fonksiyon modele ek olarak boyutu ve cihazı da alsın.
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
    """Görüntüyü model boyutundaki parçalara bölerek tahmin eder.

    Parçalar yeniden boyutlandırılmaz. Kenardaki eksik parçalar son satır ve
    sütundaki piksel değerleriyle doldurulur; tahmin maskesi gerçek görüntü
    boyutunda tutulur. Böylece yüksek çözünürlüklü görüntünün tamamı tek bir
    küçük kareye sıkıştırılmaz.
    """
    # ImageNet ile aynı normalizasyon sabitleri; training data.py da aynı değerleri kullanır.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # Büyük dosyanın tam bir kopyasını kurmak yerine kare patch'leri kaynaktan kes.
    with Image.open(image_path) as source:
        # WHU ve inference için her örneği üç kanallı RGB olarak kullan.
        source = source.convert("RGB")
        # PIL size sırası (genişlik, yükseklik); NumPy dizisi sırayı ters kullanır.
        width, height = source.size
        # Sonuç maskesi kaynak görüntüyle aynı yükseklik ve genişlikte olacak.
        building_mask = np.zeros((height, width), dtype=bool)
        # Henüz modele gönderilmemiş, normalize edilmiş görüntü patch'leri.
        patch_arrays: list[np.ndarray] = []
        # Her patch'in kaynakta başladığı x/y ve gerçek kenar boyutu.
        patch_positions: list[tuple[int, int, int, int]] = []
        # Patch'lerin yoğunluk tahminlerini kapsadıkları piksel sayısıyla ağırlıklandır.
        weighted_density_sum = 0.0
        # Tamamlanınca tüm kaynak piksellerini içermesi gereken toplam alan.
        covered_pixel_count = 0

        def run_batch() -> None:
            """Tahmin et ve sonuçları ilgili koordinatlara yerleştir."""
            # İç fonksiyonun dış kapsamda tanımlanan toplamları değiştirmesine izin ver.
            nonlocal weighted_density_sum, covered_pixel_count
            # Son batch'ten sonra liste boş olabilir; boş tensör göndermeyelim.
            if not patch_arrays:
                return

            # np.stack, patch'leri (batch,H,W,C) yapar; transpose PyTorch'un
            # Conv2d beklediği (batch,kanal,yükseklik,genişlik) biçimine çevirir.
            batch = np.stack(patch_arrays).transpose(0, 3, 1, 2).copy()
            # NumPy'den PyTorch tensoruna dönüştür ve modele ait cihaza taşı.
            image_tensor = torch.from_numpy(batch).to(device)
            # İleri geçiş her patch için scalar yoğunluk ve piksel maskesi verir.
            density_outputs, mask_logits = model(image_tensor)
            # Yoğunluk 0-1 aralığı; gösterim/ortalama için yüzdeye çevir.
            densities = density_outputs.clamp(0.0, 1.0).cpu().numpy() * 100.0
            # Maske logit'lerini 0-1 olasılığa çevirip batch'i NumPy'ye al.
            mask_probabilities = torch.sigmoid(mask_logits)[:, 0].cpu().numpy()

            # Batch'teki her tahmini kendi kaynak koordinatına geri yaz.
            for index, (x, y, valid_w, valid_h) in enumerate(patch_positions):
                # Kenardaki kısmi parçada yalnızca kaynakta gerçekten bulunan pikseller.
                valid_pixels = valid_w * valid_h
                # Patch density'sini kapladığı alanla çarpıp toplamı güncelle.
                weighted_density_sum += float(densities[index]) * valid_pixels
                covered_pixel_count += valid_pixels
                # Maskenin padding'e denk gelen bölümünü at; gerçek bölümü sonuç maskesine koy.
                building_mask[y:y + valid_h, x:x + valid_w] = (
                    mask_probabilities[index, :valid_h, :valid_w] >= mask_threshold
                )

            # Batch sonuçları kullanıldı; sonraki patch'ler için listeleri boşalt.
            patch_arrays.clear()
            patch_positions.clear()

        # x ve y başlangıçlarını image_size kadar ilerlet; patch'ler üst üste binmez.
        # Böylece her kaynak piksel tam bir kez bir patch'e atanır.
        for y in range(0, height, image_size):
            for x in range(0, width, image_size):
                # Kaynağın sağ/alt kenarında 128'den küçük patch olabilir.
                valid_w = min(image_size, width - x)
                valid_h = min(image_size, height - y)
                # Pillow crop koordinatı: sol, üst, sağ, alt.
                tile = source.crop((x, y, x + valid_w, y + valid_h))
                # RGB piksel değerlerini 0-255'ten float 0-1 aralığına çevir.
                tile_array = np.asarray(tile, dtype=np.float32) / 255.0

                # Kenardaki kısmi parçaları büyütmeden, kenar piksellerini
                # tekrarlayarak modelin beklediği kare boyuta tamamla.
                pad_h = image_size - valid_h
                pad_w = image_size - valid_w
                # Genişlik/yükseklik kısaysa yalnızca alt ve sağa padding ekle.
                if pad_h or pad_w:
                    tile_array = np.pad(
                        tile_array,
                        ((0, pad_h), (0, pad_w), (0, 0)),
                        mode="edge",
                    )

                # Eğitimdeki ImageNet normalizasyonuyla aynı dönüşüm.
                tile_array = (tile_array - mean) / std
                # float32 türünü koru; (H,W,C) normalize patch listesine ekle.
                patch_arrays.append(tile_array.astype(np.float32, copy=False))
                # Sonradan maskeyi doğru yere yazmak için kaynak koordinatını sakla.
                patch_positions.append((x, y, valid_w, valid_h))

                # GPU belleğini sınırlamak için her 32 patch'te bir batch tahmin et.
                if len(patch_arrays) >= batch_size:
                    run_batch()

        # Tam 32'ye ulaşmayan son patch'leri de mutlaka tahmin et.
        run_batch()

    # Ağırlıklı toplam yoğunluğu kapsanan piksel sayısına bölerek görüntü geneli tahmini al.
    density_pct = weighted_density_sum / covered_pixel_count
    # Yoğunluk yüzdesi ve kaynak çözünürlüğünde boolean bina maskesini döndür.
    return density_pct, building_mask


def main() -> None:
    """Terminal arayüzü: bir görüntü için tahmini yazdırır."""
    # Terminal seçeneklerini tanımla; --help bu açıklamalardan yardım metni oluşturur.
    parser = argparse.ArgumentParser(description="WHU bina yoğunluğu modelini tek görüntüde çalıştır.")
    # Üzerinde tahmin yapılacak kaynak görüntü zorunludur.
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
    # Kullanıcının girdiği komut satırı metnini Path/float alanlarına dönüştür.
    args = parser.parse_args()

    # Geçersiz eşik için eğitim/model yüklemeden hata ver.
    if not 0.0 <= args.mask_threshold <= 1.0:
        parser.error("--mask-threshold 0 ile 1 arasında olmalı")

    # Checkpoint'i aç, model mimarisini kur ve doğru cihazı seç.
    model, image_size, device = load_model(args.checkpoint)
    # Görüntüyü patch'lere bölerek density ve maske tahminlerini hesapla.
    density_pct, building_mask = predict_image(
        model, args.image, image_size, device, args.mask_threshold
    )
    # Kullanıcıya seçilen cihazı ve ana sonuçları terminalde göster.
    print(f"Cihaz: {device}")
    print(f"Tahmini bina yoğunluğu: %{density_pct:.2f}")
    print(f"Tahmini maske boyutu: {building_mask.shape[1]} x {building_mask.shape[0]}")
    print(f"Maskede bina olarak işaretlenen piksel oranı: %{100.0 * building_mask.mean():.2f}")

    # Kaydetme yolu verildiyse kaynak RGB görüntüyü ve tam boyutlu tahmini PNG yap.
    if args.save_previews is not None:
        # Çıktı klasörü yoksa ara klasörlerle beraber oluştur; varsa kullan.
        args.save_previews.mkdir(parents=True, exist_ok=True)

        # Görüntüyü kırpmadan veya küçültmeden PNG olarak sakla.
        with Image.open(args.image) as source:
            source.convert("RGB").save(
                args.save_previews / f"{args.image.stem}_orijinal.png"
            )

        # Maske orijinalle aynı en-boy ve çözünürlüktedir.
        # Boolean False/True -> gri tonlamalı 0/255; siyah arka plan, beyaz bina.
        mask_image = Image.fromarray(building_mask.astype(np.uint8) * 255, mode="L")
        mask_image.save(
            args.save_previews / f"{args.image.stem}_maske.png"
        )
        # Tam klasör yolunu göster; kullanıcı dosyaları kolay bulsun.
        print(f"Önizleme PNG'leri kaydedildi: {args.save_previews.resolve()}")


if __name__ == "__main__":
    # Terminalden modül olarak başlatıldığında CLI çalışsın.
    main()
