"""ImageNet ön-eğitimli ResNet18 ve MobileNetV3 ile yoğunluk kıyaslaması.

Her iki mimari aynı manifesti, veri bölünmesini, yama boyutunu ve kayıp
fonksiyonunu kullanır. `--architecture both` iki modeli sırayla eğitir ve
sonuçları `model_comparison.csv` dosyasında toplar.

Örnek:
    python -m src.bina_density.train_transfer \
        --manifest data/processed/manifest.csv \
        --architecture both --output outputs/transfer
"""

from __future__ import annotations

# argparse terminal seçeneklerini, örneğin --architecture both, okumak için.
import argparse
# csv karşılaştırma tablosu ve epoch geçmişi yazmak için.
import csv
# json eğitim sonuçlarını yapılandırılmış biçimde saklamak için.
import json
# random eğitim yaması çevirilerinin seed'ini ayarlamak için.
import random
# time her modelin eğitim süresini ölçmek için.
import time
# Path çıktı klasörlerini platformdan bağımsız yönetmek için.
from pathlib import Path

# NumPy metrikler ve sonuç listeleri için kullanılır.
import numpy as np
# torch tensorları, model eğitimi ve hızlandırıcı seçimi için.
import torch
# nn katman, kayıp ve model temel sınıflarını içerir.
import torch.nn as nn
# F, maske skorlarını yeniden boyutlandırma gibi fonksiyonel işlemler sağlar.
import torch.nn.functional as F
# DataLoader örnekleri batch halinde modele vermek için.
from torch.utils.data import DataLoader
# TorchVision'ın ImageNet ağırlıklı standart model tanımlarına erişim.
from torchvision import models

# Özgün CNN ile aynı manifest okuyucusunu ve benzersiz tile sayacını paylaş.
from .data import DensityPatchDataset, source_counts


class ImageNetDensityModel(nn.Module):
    """ImageNet gövdesi, yoğunluk başlığı ve yardımcı bina maskesi başlığı."""

    def __init__(self, architecture: str):
        # nn.Module başlangıç işlemi; alt modüllerin parametrelerini takip ettirir.
        super().__init__()

        # TorchVision'ın resmi ImageNet ağırlık enum'ları indirme ve yüklemeyi
        # kendileri yönetir. Ağırlıklar yalnızca ilk çalıştırmada indirilir.
        if architecture == "resnet18":
            # DEFAULT, TorchVision'ın önerdiği ImageNet-1K ResNet18 ağırlıklarını yükler.
            network = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            # Orijinal ImageNet sınıflandırıcısının giriş genişliği, son feature kanal sayısıdır.
            feature_count = network.fc.in_features
            # Sınıflandırma katmanını çıkar; uzamsal özellik haritası kalsın,
            # çünkü bunu hem regresyon hem de yardımcı maske için kullanacağız.
            self.backbone = nn.Sequential(*list(network.children())[:-2])
            self.pretrained_weights = "ResNet18_Weights.DEFAULT"
        elif architecture == "mobilenet_v3_large":
            # ImageNet'te önceden eğitilmiş MobileNetV3-Large'ı kur.
            network = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.DEFAULT
            )
            # MobileNet'in sınıflandırıcıya verdiği özellik vektörünün kanal sayısı.
            feature_count = network.classifier[0].in_features
            # ImageNet sınıflandırıcı katmanları yerine kendi görev başlıklarımızı kur.
            self.backbone = network.features
            self.pretrained_weights = "MobileNet_V3_Large_Weights.DEFAULT"
        else:
            # Yanlış mimari adı verilirse sessizce rastgele model kurma; açık hata ver.
            raise ValueError(f"Desteklenmeyen mimari: {architecture}")

        # Sonuç dosyasında hangi mimarinin kullanıldığını saklamak için.
        self.architecture = architecture
        # Uzamsal feature haritasını sabit 1x1 özet vektörüne indirger.
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Yoğunluk başlığı 0-1 aralığında bina oranı tahmin eder.
        self.density_head = nn.Sequential(
            # Ön-eğitimli feature kanal vektörünü daha küçük ara temsile indir.
            nn.Linear(feature_count, 256),
            # Ara temsilde doğrusal olmayan dönüşüm uygula.
            nn.ReLU(inplace=True),
            # Eğitim sırasında bazı aktivasyonları rastgele kapatıp aşırı öğrenmeyi azalt.
            nn.Dropout(p=0.2),
            # Son katman her görüntü için tek bir yoğunluk skoru üretir.
            nn.Linear(256, 1),
        )

        # Aynı özellik haritasından bina maskesi skorları üret; daha sonra
        # maskeyi giriş yamasının ölçüsüne geri büyüt.
        mask_width = max(64, feature_count // 4)
        self.mask_head = nn.Sequential(
            # Komşu konumları işlerken feature kanal sayısını azalt.
            nn.Conv2d(feature_count, mask_width, kernel_size=3, padding=1, bias=False),
            # Feature aktivasyonlarını batch düzeyinde normalize et.
            nn.BatchNorm2d(mask_width),
            # Negatif aktivasyonları sıfırla.
            nn.ReLU(inplace=True),
            # Her piksel konumunda tek maske logit'i (bina skoru) üret.
            nn.Conv2d(mask_width, 1, kernel_size=1),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Görüntü batch'inden yoğunluk sayıları ve maske logit'leri çıkar."""
        # ImageNet ön-eğitimli convolution gövdesi piksel örüntülerini özelliklere çevirir.
        features = self.backbone(images)
        # Global özet al; flatten batch boyutunu koruyup feature kanalını vektör yapar.
        pooled = self.pool(features).flatten(1)
        # Regresyon başlığı her görüntü için tek tahmin döndürür; squeeze fazladan
        # uzunluğu 1 olan son ekseni kaldırıp biçimi (batch,) yapar.
        density = self.density_head(pooled).squeeze(1)
        # Maske başlığı her düşük çözünürlüklü konum için bina/arka plan logit'i verir.
        mask_logits = self.mask_head(features)
        # Modelin maskesini giriş patch çözünürlüğüne getir; eğitim maskesiyle şekli eşleşsin.
        mask_logits = F.interpolate(
            mask_logits, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        # density 0-1 civarında ham regresyon çıktısı; mask_logits sigmoid öncesi skor.
        return density, mask_logits


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Yoğunluk yüzdesi tahminleri için MAE, RMSE ve R² hesapla."""
    # Tahmin-gerçek farkı; ölçü birimi yüzde puanıdır.
    errors = predictions - targets
    # Gerçek değerlerin ortalamaya göre toplam değişimi, R²'nin referans paydasıdır.
    denominator = float(np.square(targets - targets.mean()).sum())
    # Hedefler sabitse payda sıfır olacağından R² tanımsızdır.
    r2 = 1.0 - float(np.square(errors).sum()) / denominator if denominator > 0 else float("nan")
    return {
        # Ortalama mutlak hata.
        "mae_pct_points": float(np.abs(errors).mean()),
        # Kare hataların ortalamasının karekökü; büyük hatalara daha duyarlıdır.
        "rmse_pct_points": float(np.sqrt(np.square(errors).mean())),
        # 1 iyi uyum, 0 ortalama tahminiyle eşit, negatif daha kötü.
        "r2": r2,
    }


def mask_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Mevcut sıfırdan CNN ile aynı BCE + Dice yardımcı maske kaybını uygula."""
    # BCEWithLogits: sigmoid ve ikili çapraz entropiyi sayısal açıdan güvenli hesaplar.
    bce = nn.functional.binary_cross_entropy_with_logits(logits, masks)
    # Dice hesabında logit'leri bina olasılığına dönüştür.
    probabilities = torch.sigmoid(logits)
    # Her örnekte kanal/yükseklik/genişlik boyutlarında piksel toplamı al.
    dimensions = (1, 2, 3)
    # Tahmin ile gerçek bina piksellerinin çarpımı örtüşmeyi verir.
    intersection = (probabilities * masks).sum(dim=dimensions)
    # Dice katsayısının paydasındaki toplam tahmin ve gerçek bina miktarı.
    denominator = probabilities.sum(dim=dimensions) + masks.sum(dim=dimensions)
    # +1 boş maskelerde bölme sorununu engeller; kayıp, 1-Dice olarak tanımlı.
    dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    # BCE piksel hatasını, Dice genel biçim/örtüşme hatasını tamamlar.
    return bce + dice.mean()


@torch.inference_mode()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    """Bir veri kümesindeki regresyon hedeflerini ve model tahminlerini döndür."""
    # Eval modu BatchNorm/Dropout'un tahmin davranışını seçer.
    model.eval()
    # Batch'lerden gelen değerleri split boyunca biriktireceğiz.
    targets: list[float] = []
    predictions: list[float] = []
    # Maske burada gerekmiyor; üçüncü öğeyi `_` değişkenine alıp kullanmıyoruz.
    for images, labels, _ in loader:
        # Görüntüyü cihaza taşı; modelin ilk çıktısı yoğunluk tahmini.
        density, _ = model(images.to(device))
        # Kayıtlı hedef ve tahminleri 0-1 oranından yüzdeye çevir.
        predictions.extend(density.clamp(0.0, 1.0).cpu().numpy() * 100.0)
        targets.extend(labels.numpy() * 100.0)
    # Metrik fonksiyonları NumPy vektörleriyle çalışır.
    return np.asarray(targets), np.asarray(predictions)


@torch.inference_mode()
def mask_metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Test maskesi için IoU, precision, recall ve piksel doğruluğu hesapla."""
    # Test sırasında gradyan hesaplama kapalı; eval dropout/BatchNorm'u ayarlar.
    model.eval()
    # Tüm batch'lerde birikecek confusion matrix benzeri sayımlar.
    tp = fp = fn = correct = total = 0
    # Density hedefi kullanılmadığından `_`; görüntü ve gerçek piksel maskesi kullanılır.
    for images, _, masks in loader:
        # İkinci çıktı maskenin ham logit değeridir.
        _, logits = model(images.to(device))
        # Logit 0'dan büyükse sigmoid olasılığı 0.5'ten büyüktür: bina sınıfı.
        predicted = logits >= 0
        # Gerçek etiket maskesi de binary biçime çevrilir.
        actual = masks.to(device) >= 0.5
        # İki maskenin kesişimleri ve farklılıklarını pixel sayısı olarak ekle.
        tp += int((predicted & actual).sum().cpu())
        fp += int((predicted & ~actual).sum().cpu())
        fn += int((~predicted & actual).sum().cpu())
        correct += int((predicted == actual).sum().cpu())
        total += actual.numel()
    # IoU birleşim büyüklüğü: gerçek bina veya tahmini bina olan pikseller.
    union = tp + fp + fn
    return {
        # Kesişim / birleşim.
        "building_iou": tp / union if union else float("nan"),
        # Modelin bina dediği piksellerin ne kadarı doğru?
        "building_precision": tp / (tp + fp) if tp + fp else 0.0,
        # Gerçek bina piksellerinin ne kadarı bulundu?
        "building_recall": tp / (tp + fn) if tp + fn else 0.0,
        # Bütün bina ve arka plan piksellerindeki doğru karar oranı.
        "pixel_accuracy": correct / total if total else float("nan"),
    }


def choose_device() -> torch.device:
    """Eğitim için CUDA, Apple MPS veya CPU seç."""
    # NVIDIA GPU varsa onu, ardından Apple GPU backend'ini seç.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    # Donanımsal hızlandırma yoksa genel işlemciyi kullan.
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """İki mimaride de aynı başlangıç seed'ini kullan."""
    # Python rastgeleliği: flip augmentation kararları.
    random.seed(seed)
    # NumPy rastgeleliği: olası dizi işlemleri.
    np.random.seed(seed)
    # PyTorch rastgeleliği: başlangıç başlık ağırlıkları ve batch sıralaması.
    torch.manual_seed(seed)


def train_one(
    architecture: str,
    args: argparse.Namespace,
    train_set: DensityPatchDataset,
    val_set: DensityPatchDataset,
    test_set: DensityPatchDataset,
    device: torch.device,
) -> dict:
    """Bir pretrained mimariyi eğit, validation ile seç ve testte bir kez ölç."""
    # Her modeli aynı seed ile başlat; karşılaştırma için rastgeleliği sabit tut.
    seed_everything(args.seed)
    # Her mimarinin checkpoint, JSON, geçmiş ve CodeCarbon CSV'si kendi klasöründe.
    model_dir = args.output / architecture
    # Gerekirse ara klasörlerle birlikte oluştur.
    model_dir.mkdir(parents=True, exist_ok=True)

    # Train karıştırılır, val/test sırayla okunur; batch-size ikisi için de aynıdır.
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ImageNet gövdesini daha küçük öğrenme oranıyla, yeni başlıkları daha hızlı
    # eğitmek transfer learning için yaygın bir fine-tuning düzenidir.
    # Pretrained gövde ve görev başlıklarını kurup cihaza taşı.
    model = ImageNetDensityModel(architecture).to(device)
    # Yeni yoğunluk/maske başlıklarının parametrelerini ayrı optimizer grubuna koy.
    head_parameters = list(model.density_head.parameters()) + list(model.mask_head.parameters())
    # Gövdeyi daha küçük adımla, rastgele başlatılmış başlıkları daha büyük adımla güncelle.
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": args.backbone_lr},
            {"params": head_parameters, "lr": args.head_lr},
        ],
        weight_decay=1e-4,
    )
    # Yoğunluk regresyonunda aykırı hatalara MAE'den daha dayanıklı kayıp kullan.
    density_criterion = nn.HuberLoss(delta=0.1)
    # En iyi validation checkpoint dosyasının yeri.
    best_path = model_dir / "best.pt"
    # Henüz epoch görülmediğinden en yüksek olası başlangıç MAE'si.
    best_val_mae = float("inf")
    # Erken durdurma için validation iyileşmeyen epoch sayısı.
    stale_epochs = 0
    # Her epoch'un kayıp ve validation metriği burada tutulur.
    history: list[dict[str, float | int]] = []

    # CodeCarbon yüklenmişse modeli eğitirken ölçüm al.
    tracker = None
    try:
        from codecarbon import EmissionsTracker

        # Her mimari ayrı project adı ve klasörle loglanır.
        tracker = EmissionsTracker(
            project_name=f"bina_density_{architecture}",
            output_dir=str(model_dir),
            log_level="error",
        )
        # Eğitim başlamadan enerji/emisyon sayacını başlat.
        tracker.start()
    except ImportError:
        print("CodeCarbon bulunamadı; bu çalışmanın emisyonu kaydedilmeyecek.")

    # Süre ölçümü training epoch'larından önce başlatılır.
    started = time.perf_counter()
    try:
        # `epochs` üst sınırdır; validation patience daha erken durdurabilir.
        for epoch in range(1, args.epochs + 1):
            # Train modu Dropout'u etkinleştirir ve BatchNorm istatistiklerini günceller.
            model.train()
            # Bu epoch içindeki her batch'in toplam kaybı.
            losses: list[float] = []
            # Her batch görüntüyle birlikte yoğunluk etiketi ve bina maskesi alır.
            for images, labels, masks in train_loader:
                # Tüm verileri modelin çalıştığı aygıta taşı.
                images, labels, masks = images.to(device), labels.to(device), masks.to(device)
                # Önceki iterasyondan kalan gradyanları sıfırla.
                optimizer.zero_grad(set_to_none=True)
                # İleri geçiş iki tahmin üretir: scalar density ve pixel mask logits.
                density, mask_logits = model(images)
                # Ana görev: görüntü yoğunluğunu 0-1 hedefiyle kıyasla.
                density_error = density_criterion(density, labels)
                # Yardımcı görev: bina maskesinin piksel etiketlerini kıyasla.
                segmentation_error = mask_loss(mask_logits, masks)
                # Yoğunluk kaybı + CLI'dan gelen katsayıyla ağırlıklandırılmış maske kaybı.
                loss = density_error + args.mask_loss_weight * segmentation_error
                # Geri yayılım parametre gradyanlarını hesaplar.
                loss.backward()
                # Optimizer bu gradyanlarla ImageNet gövdesini ve yeni başlıkları günceller.
                optimizer.step()
                # Tensor grafiğini saklamadan sadece raporlanacak scalar değeri listeye ekle.
                losses.append(float(loss.detach().cpu()))

            # Her epoch sonunda validation tahminleri; ağırlıklar burada güncellenmez.
            val_targets, val_predictions = predict(model, val_loader, device)
            # Checkpoint seçimi için validation MAE kullan.
            val_mae = regression_metrics(val_targets, val_predictions)["mae_pct_points"]
            # Eğitim geçmişine bu epoch için toplam kayıp ve validation MAE ekle.
            history.append({
                "epoch": epoch,
                "train_total_loss": float(np.mean(losses)),
                "val_mae_pct_points": val_mae,
            })
            # Terminalde ilerleme ve yüzde puan cinsinden validation hatasını göster.
            print(
                f"{architecture} epoch={epoch:03d} "
                f"train_loss={np.mean(losses):.5f} val_mae={val_mae:.3f} pp"
            )

            # Test kümesine dokunmadan, validation MAE ile en iyi epoch'u seç.
            # Test verisiyle model seçmiyoruz; yalnızca validation sonucu karşılaştırılır.
            if val_mae < best_val_mae:
                # Daha iyi epoch bulundu; erken durdurma sayacı sıfırlanır.
                best_val_mae = val_mae
                stale_epochs = 0
                # Ağırlıklar ve checkpoint'i yeniden kurmak için metadata kaydet.
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "architecture": architecture,
                    "image_size": args.patch_size,
                    "seed": args.seed,
                    "pretrained_weights": model.pretrained_weights,
                }, best_path)
            else:
                # Validation iyileşmediyse arka arkaya kaç epoch olduğunu say.
                stale_epochs += 1
                # Patience dolunca gereksiz epoch'ları çalıştırma.
                if stale_epochs >= args.patience:
                    break
    finally:
        # Eğitim hatayla bitse de sayaç açık kalmasın ve ölçüm kapatılsın.
        duration_seconds = time.perf_counter() - started
        emissions_kg = tracker.stop() if tracker is not None else None

    # Validation'da seçilen en iyi ağırlıkları bellekteki son epoch'un üzerine yükle.
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Train loader karıştırılmaz; baseline için gerçek train density etiketlerini okuyacağız.
    train_loader_eval = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    # predict'in ilk dönüş değeri gerçek etiketler; model tahminlerini burada kullanmıyoruz.
    train_targets, _ = predict(model, train_loader_eval, device)
    # Seçilen checkpoint'i testte bir kez değerlendir; bu sonuç model seçmek için kullanılmaz.
    test_targets, test_predictions = predict(model, test_loader, device)
    # Ortalama baseline: her test örneğine train etiketlerinin ortalamasını tahmin et.
    baseline_predictions = np.full_like(test_targets, train_targets.mean())

    # Aynı seçilmiş checkpoint'in yardımcı maske tahminlerini test maskeleriyle ölç.
    test_mask_results = mask_metrics(model, test_loader, device)

    # Tek model için karşılaştırılabilir tüm bilgiler: ayarlar, kaynak kullanımı, skorlar.
    result = {
        # Eğitilen mimarinin adı.
        "model": architecture,
        # Kullanılan ImageNet ön-eğitim ağırlık kümesinin adı.
        "pretrained_weights": checkpoint["pretrained_weights"],
        # Deney seed'i ve kullanılan hesaplama cihazı.
        "seed": args.seed,
        "device": str(device),
        # Modele verilen yamanın kenar uzunluğu.
        "patch_size": args.patch_size,
        # numel, her tensor parametresindeki sayı; toplam model büyüklüğünü verir.
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        # Dosya boyutu, checkpoint'in diskte kaç byte kapladığını gösterir.
        "checkpoint_bytes": best_path.stat().st_size,
        # Eğitim döngüsünün süresi ve CodeCarbon'ın kg CO2 eşdeğeri.
        "training_seconds": duration_seconds,
        "codecarbon_emissions_kg_co2eq": emissions_kg,
        # Tekil kaynak tile sayısı; patch sayısından ayrı bir ölçüdür.
        "source_scene_counts": source_counts(args.manifest),
        # Split başına modele verilen manifest örneği/patch sayısı.
        "patch_counts": {"train": len(train_set), "val": len(val_set), "test": len(test_set)},
        # Ana görev olan yoğunluk regresyonunun test skorları.
        "test": regression_metrics(test_targets, test_predictions),
        # Ek bina maskesi görevinin test skorları; yoğunluk metriklerinden ayrıdır.
        "test_auxiliary_mask": test_mask_results,
        # Train ortalamasını sabit tahmin eden baseline'ın test performansı.
        "mean_baseline_test": regression_metrics(test_targets, baseline_predictions),
        # En iyi ağırlıkların seçildiği validation MAE (test verisi kullanılmadı).
        "best_val_mae_pct_points": best_val_mae,
    }
    # JSON deney sonuçlarını makine ve insan tarafından okunabilir şekilde yazar.
    (model_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    # Her epoch'un öğrenme eğrisini ayrı CSV'ye kaydet.
    with (model_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as output_file:
        # Sütun başlıkları history sözlüklerinin anahtarlarıyla eşleşir.
        writer = csv.DictWriter(
            output_file, fieldnames=["epoch", "train_total_loss", "val_mae_pct_points"]
        )
        # CSV'nin ilk satırını başlık, kalanını epoch kayıtları yap.
        writer.writeheader()
        writer.writerows(history)
    return result


def write_comparison(results: list[dict], output_dir: Path) -> None:
    """Kendi CNN'imizle iki transfer modelinin ana ölçütlerini tek CSV'de topla."""
    # Birazdan eklenecek modeller için ortak kolonlarda satırlar biriktir.
    rows: list[dict] = []
    # Bu dosya daha önce eğitilmiş sıfırdan CNN'in sonucudur.
    own_results = Path("outputs/results.json")
    # Dosya varsa özel modelin satırını karşılaştırmaya dahil et.
    if own_results.is_file():
        # JSON metnini Python sözlüklerine çevir.
        own = json.loads(own_results.read_text(encoding="utf-8"))
        # Pretrained olmayan CNN için transfer ağırlığı alanına açıklama yaz.
        rows.append({
            "model": own["model"],  # Sıfırdan eğitilmiş mimarinin adı.
            "pretrained_weights": "No (trained from scratch)",  # ImageNet ağırlığı kullanılmadı.
            "parameter_count": own["parameter_count"],  # Parametre sayısı.
            "checkpoint_bytes": own["checkpoint_bytes"],  # Ağırlık dosyası boyutu.
            "training_seconds": own["training_seconds"],  # Eğitim süresi.
            "codecarbon_emissions_kg_co2eq": own["codecarbon_emissions_kg_co2eq"],  # Karbon ölçümü.
            "test_mae_pct_points": own["test"]["mae_pct_points"],  # Test MAE.
            "test_rmse_pct_points": own["test"]["rmse_pct_points"],  # Test RMSE.
            "test_r2": own["test"]["r2"],  # Test R-kare.
            "baseline_mae_pct_points": own["mean_baseline_test"]["mae_pct_points"],  # Baseline MAE.
            # Oran 0.6 veya daha düşükse bilinen ödev eşiği sağlanmış olur.
            "mae_to_baseline_ratio": (
                own["test"]["mae_pct_points"] / own["mean_baseline_test"]["mae_pct_points"]
            ),
        })

    # Bu çağrıda eğitilmiş ResNet/MobileNet sonuçlarını aynı kolon biçimine getir.
    for result in results:
        # Baseline MAE, modelin oranını hesaplamak için payda olacak.
        baseline_mae = result["mean_baseline_test"]["mae_pct_points"]
        rows.append({
            "model": result["model"],  # ResNet18 veya MobileNetV3-Large.
            "pretrained_weights": result["pretrained_weights"],  # Hangi ImageNet ağırlığı kullanıldı?
            "parameter_count": result["parameter_count"],  # Öğrenilebilir parametre adedi.
            "checkpoint_bytes": result["checkpoint_bytes"],  # Model dosyasının byte cinsinden boyutu.
            "training_seconds": result["training_seconds"],  # Saniye cinsinden eğitim süresi.
            "codecarbon_emissions_kg_co2eq": result["codecarbon_emissions_kg_co2eq"],  # Emisyon tahmini.
            "test_mae_pct_points": result["test"]["mae_pct_points"],  # Test MAE.
            "test_rmse_pct_points": result["test"]["rmse_pct_points"],  # Test RMSE.
            "test_r2": result["test"]["r2"],  # Test R-kare.
            "baseline_mae_pct_points": baseline_mae,  # Ortalama baseline'ın MAE'si.
            # Model MAE'sinin baseline MAE'sine oranı; düşük olması iyidir.
            "mae_to_baseline_ratio": result["test"]["mae_pct_points"] / baseline_mae,
        })

    # En az bir satır varsa model karşılaştırma dosyasını üret.
    if rows:
        # İlk satırın anahtar sırası CSV sütun sırasını belirler.
        columns = list(rows[0])
        # CSV'yi çıktı klasörünün köküne yaz.
        with (output_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            # Önce başlıkları, sonra her modelin sonuç satırını yaz.
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    """CLI ayarlarını al, seçilen mimarileri sırayla eğit ve özetle."""
    # argparse seçeneklerden otomatik yardım metni ve hata mesajı üretir.
    parser = argparse.ArgumentParser(
        description="ResNet18 ve MobileNetV3-Large ImageNet transfer-learning kıyaslaması."
    )
    # Veri split'leri ve yoğunluk etiketleri bu manifestten okunur.
    parser.add_argument("--manifest", type=Path, required=True)
    # Her mimarinin ayrı alt klasörlerinin yazılacağı ana dizin.
    parser.add_argument("--output", type=Path, default=Path("outputs/transfer"))
    # Tek model ya da iki modeli art arda çalıştırma seçeneği.
    parser.add_argument(
        "--architecture", choices=("resnet18", "mobilenet_v3_large", "both"), default="both"
    )
    # Epoch üst sınırı ve batch'te eşzamanlı işlenecek örnek sayısı.
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    # Dataset'in her görüntü yamayı modele vermeden önce kullanacağı kenar uzunluğu.
    parser.add_argument("--patch-size", type=int, default=128)
    # Validation iyileşmesi durunca kaç epoch beklenir.
    parser.add_argument("--patience", type=int, default=8)
    # İki modelde rastgele başlangıç ve shuffle düzenini sabitle.
    parser.add_argument("--seed", type=int, default=42)
    # Ön-eğitimli backbone için düşük LR, yeni başlıklar için daha yüksek LR.
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--mask-loss-weight", type=float, default=0.25)
    # Terminaldeki metin seçeneklerini args.* değişkenlerine dönüştür.
    args = parser.parse_args()

    # Uygunsuz eğitim ayarlarını veri okunmadan önce yakala.
    if args.epochs < 1 or args.batch_size < 1 or args.patch_size < 8 or args.patience < 1:
        parser.error("epochs, batch-size, patience pozitif; patch-size en az 8 olmalı")
    if args.backbone_lr <= 0 or args.head_lr <= 0 or args.mask_loss_weight < 0:
        parser.error("öğrenme oranları pozitif, mask-loss-weight sıfır veya pozitif olmalı")

    # Mevcut bilgisayarda uygun hızlandırıcıyı seç ve kullanıcıya bildir.
    device = choose_device()
    print(f"Eğitim cihazı: {device}")
    print("ImageNet ağırlıkları ilk çalıştırmada indirilebilir.")
    # Ana çıktı klasörünü oluştur; modeller bunun kendi alt klasörlerine yazar.
    args.output.mkdir(parents=True, exist_ok=True)

    # Aynı manifestten üç bölümü oluştur; augmentation sadece train için.
    train_set = DensityPatchDataset(args.manifest, "train", args.patch_size, augment=True)
    val_set = DensityPatchDataset(args.manifest, "val", args.patch_size)
    test_set = DensityPatchDataset(args.manifest, "test", args.patch_size)
    # `both` seçildiyse önce ResNet18 sonra MobileNet; aksi halde tek mimari.
    architectures = (
        ["resnet18", "mobilenet_v3_large"]
        if args.architecture == "both"
        else [args.architecture]
    )

    # Her tamamlanan modelin sonuç sözlüğünü karşılaştırma tablosu için biriktir.
    results = []
    for architecture in architectures:
        # Hangi mimarinin başladığını terminalde ayırt etmeyi kolaylaştır.
        print(f"\n=== {architecture} / ImageNet fine-tuning ===")
        # Tek mimariyi eğit ve sonuçlarını listeye ekle.
        results.append(
            train_one(architecture, args, train_set, val_set, test_set, device)
        )
    # Sonuçları mevcut own CNN JSON'u ile bir CSV'de birleştir.
    write_comparison(results, args.output)
    # CSV'nin konumunu terminalde göster.
    print(f"Karşılaştırma tablosu: {args.output / 'model_comparison.csv'}")


if __name__ == "__main__":
    # Komut satırından çalıştırıldığında programı başlat; import edilince başlatma.
    main()
