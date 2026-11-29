"""Sıfırdan yazılmış LightweightCNN'i eğitir ve test ölçütlerini kaydeder."""

# Gelecekteki Python sürümlerinde tip açıklamalarını daha esnek kullanmaya yarar.
from __future__ import annotations

# argparse, terminalden epoch/batch-size gibi seçenekleri okumak için.
import argparse
# csv, deney metriklerini Excel'de açılabilen tablo olarak kaydetmek için.
import csv
# json, tüm sonuçları hiyerarşik biçimde saklamak için.
import json
# time, eğitim süresini ölçmek için.
import time
# Path, dosya ve klasör yollarını birleştirip oluşturmak için.
from pathlib import Path

# NumPy dizi ve sayısal metrik hesaplarında kullanılır.
import numpy as np
# PyTorch tensorları, model eğitimi ve cihaz seçimi için.
import torch
# nn, Huber/BCE kayıpları gibi sinir ağı bileşenlerini sağlar.
import torch.nn as nn
# DataLoader, örnekleri batch'lere toplar ve eğitim sırasında sıralar.
from torch.utils.data import DataLoader

# Kendi veri kümesi okuyucumuz ve benzersiz kaynak sayacı.
from .data import DensityPatchDataset, source_counts
# Bu dosyada eğitilen sıfırdan CNN mimarisi.
from .model import LightweightCNN


def regression_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Gerçek ve tahmin edilen yüzde değerlerinden regresyon metrikleri üret."""
    # Hata pozitifse model fazla, negatifse eksik bina yoğunluğu tahmin etmiştir.
    errors = predictions - targets
    # R² paydası: hedeflerin ortalamadan toplam kare sapmasıdır.
    # Hedefler hiç değişmiyorsa payda 0 olacağı için R² tanımsız kalır.
    denominator = float(np.square(targets - targets.mean()).sum())
    # R²=1 mükemmel uyum, 0 ortalama baseline ile eşdeğer, negatif daha kötü demektir.
    r2 = 1.0 - float(np.square(errors).sum()) / denominator if denominator > 0 else float("nan")
    return {
        # MAE: her tahminin mutlak hatasının ortalaması; birimi yüzde puanıdır.
        "mae_pct_points": float(np.abs(errors).mean()),
        # RMSE büyük hataları MAE'den daha fazla cezalandırır.
        "rmse_pct_points": float(np.sqrt(np.square(errors).mean())),
        # Hedef değişkenindeki varyansın ne kadarının açıklandığını gösterir.
        "r2": r2,
    }


@torch.inference_mode()
def predict(model, loader, device):
    """Eğitim gradyanlarını hesaplamadan bir split için tahminleri topla."""
    # Tahmin sırasında dropout kapanır, batch normalization değerlendirme moduna geçer.
    model.eval()
    # Her batch'teki gerçek ve tahmin değerlerini sırayla biriktireceğiz.
    targets, predictions = [], []
    # loader, görüntü/etiket/maske batch'leri verir; regresyon için maskeyi kullanmıyoruz.
    for images, labels, _ in loader:
        # Görüntüleri seçilen cihaza (MPS/CUDA/CPU) taşı ve iki model çıkışını hesapla.
        outputs, _ = model(images.to(device))
        # Eğitim başlığı 0-1 ölçeğinde değer üretir; geçersiz uçları kırpıp CPU/NumPy'ye al.
        outputs = outputs.clamp(0.0, 1.0).cpu().numpy()
        # Model çıktısı ile etiketleri insanın yorumlayacağı 0-100 yüzdeye çevir.
        predictions.extend(outputs * 100.0)
        targets.extend(labels.numpy() * 100.0)
    # NumPy dizileri metrik fonksiyonlarının toplu işlem yapmasını sağlar.
    return np.asarray(targets), np.asarray(predictions)


@torch.inference_mode()
def segmentation_metrics(model, loader, device):
    """Yardımcı maske başlığını test maskeleriyle karşılaştır."""
    # Maske karşılaştırması için toplam doğru/yanlış pozitif/negatif piksel sayıları.
    model.eval()
    true_positive = false_positive = false_negative = correct = total = 0
    # Her batch'i değerlendir; `_` bu metrik için kullanılmayan yoğunluk etiketidir.
    for images, _, masks in loader:
        # Maske logit'leri al; sigmoid 0.5 eşiği logit uzayında 0'a denktir.
        _, logits = model(images.to(device))
        # 0'dan büyük skorları bina tahmini say.
        predicted = logits >= 0
        # Veri yükleyicisi gerçek binary maskeyi 0/1 float olarak verir.
        actual = masks.to(device) >= 0.5
        # TP: gerçek bina ve tahmin bina; yanlış pozitif metrikleri için sayaçlar.
        true_positive += int((predicted & actual).sum().cpu())
        false_positive += int((predicted & ~actual).sum().cpu())
        # FN: gerçek bina ama tahmin arka plan; bütün piksel doğruluğunu da say.
        false_negative += int((~predicted & actual).sum().cpu())
        correct += int((predicted == actual).sum().cpu())
        total += actual.numel()
    # IoU paydası, gerçek bina veya tahmin bina olan tüm piksellerin birleşimidir.
    union = true_positive + false_positive + false_negative
    return {
        # Intersection over Union: kesişim / birleşim.
        "building_iou": true_positive / union if union else float("nan"),
        # Precision: bina diye işaretlenenlerin ne kadarı gerçekten bina?
        "building_precision": true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0,
        # Recall: gerçek bina piksellerinin ne kadarı bulundu?
        "building_recall": true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0,
        # Pixel accuracy: bütün piksel kararlarının doğru olma oranı.
        "pixel_accuracy": correct / total if total else float("nan"),
    }


def building_mask_loss(logits, masks, bce_criterion):
    """BCE ve Dice kaybını birleştirerek yardımcı bina maskesini öğret."""
    # BCE piksel başına bina/arka plan sınıflandırma hatasını ölçer.
    bce = bce_criterion(logits, masks)
    # Sigmoid ham logit'leri 0-1 arası bina olasılığına dönüştürür.
    probabilities = torch.sigmoid(logits)
    # Batch eksenini koruyup kanal, yükseklik ve genişlik eksenlerinde topla.
    dimensions = (1, 2, 3)
    # Olası bina pikselleriyle gerçek bina piksellerinin örtüşmesini hesapla.
    intersection = (probabilities * masks).sum(dim=dimensions)
    # Dice katsayısının paydasındaki tahmin ve gerçek piksel kütleleri.
    denominator = probabilities.sum(dim=dimensions) + masks.sum(dim=dimensions)
    # Dice kaybı 1 - Dice; +1 küçük/boş maskelerde sıfıra bölünmeyi önler.
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    # BCE yerel piksel hatasını, Dice ise genel örtüşmeyi dengeler.
    return bce + dice_loss.mean()


def main() -> None:
    """Komut satırını oku, eğitimi yürüt ve sonuç dosyalarını oluştur."""
    # argparse --help üretir ve terminal seçeneklerini args alanlarına dönüştürür.
    parser = argparse.ArgumentParser(description="Train the lightweight building-density regression CNN.")
    # Hazırlanmış görüntü/maske eşleşmeleri ve etiketleri içeren CSV.
    parser.add_argument("--manifest", type=Path, required=True)
    # Model, CSV ve log dosyalarının yazılacağı klasör.
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    # Üst sınır epoch; validation erken durdurma bundan önce bitirebilir.
    parser.add_argument("--epochs", type=int, default=50)
    # Bir optimizer adımında aynı anda işlenecek görüntü sayısı.
    parser.add_argument("--batch-size", type=int, default=32)
    # Modele verilen kare giriş kenarı; yeni çözünürlük denemesi için varsayılan 256.
    # Eski 128x128 koşusunu tekrarlamak isteyenler --patch-size 128 verebilir.
    parser.add_argument("--patch-size", type=int, default=256, help="Input image side length for this run.")
    # CNN'in ilk katmanlarındaki kanal genişliğini ayarlar; büyüdükçe model büyür.
    parser.add_argument("--width", type=int, default=24)
    # Toplam kayıpta maske yardımcı görevinin ağırlığı.
    parser.add_argument("--mask-loss-weight", type=float, default=0.25,
                        help="Weight of auxiliary building-mask loss relative to density regression loss.")
    # Validation MAE bu kadar epoch iyileşmezse eğitimi durdur.
    parser.add_argument("--patience", type=int, default=8)
    # Deneme aşamasında test split'ine hiç dokunmadan yalnızca validation sonucu yaz.
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Skip test evaluation and save validation-only results for tuning.",
    )
    # Rastgele sayı üreteçlerinin başlangıç değeri; tekrarlanabilirliği artırır.
    parser.add_argument("--seed", type=int, default=42)
    # Girilen değerlerin eğitim için anlamlı olmasını kontrol et.
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patch_size < 8 or args.mask_loss_weight < 0:
        parser.error("epochs and batch-size must be positive, patch-size must be at least 8, and mask-loss-weight cannot be negative")

    # PyTorch ağırlık başlangıcı ve NumPy rastgele işlemlerini sabitle.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Önce CUDA'yı, yoksa Apple GPU için MPS'yi, o da yoksa CPU'yu kullan.
    # Öncelik: NVIDIA CUDA, sonra Apple MPS, en son genel CPU hesabı.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    # Logda hızlandırıcının hangisi olduğunu açıkça göster.
    print(f"Training device: {device}")
    # Çıktı klasörü yoksa oluştur; mevcutsa içine dosya yazmaya devam et.
    args.output.mkdir(parents=True, exist_ok=True)
    # Eğitim split'inde augmentation açık; validation ve testte kapalıdır.
    train_set = DensityPatchDataset(args.manifest, "train", args.patch_size, augment=True)
    val_set = DensityPatchDataset(args.manifest, "val", args.patch_size)
    test_set = DensityPatchDataset(args.manifest, "test", args.patch_size)
    # DataLoader örnekleri batch yapar; yalnızca train karıştırılır.
    # num_workers=0, macOS/MPS ortamında alt süreç kaynaklı sorunları azaltır.
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Mimarinin parametrelerini başlat ve seçili cihaza taşı.
    model = LightweightCNN(args.width).to(device)
    # AdamW öğrenme oranını günceller ve ağırlıklara küçük düzenlileştirme uygular.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Validation MAE birkaç epoch iyileşmezse öğrenme oranını yarıya indir.
    # Bu, modelin iyi bir noktaya yaklaştığında daha küçük adımlarla ince ayar
    # yapmasını sağlar; lr hiçbir zaman 1e-5 değerinin altına düşmez.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )
    # Huber kaybı küçük hatalarda karesel, büyük hatalarda daha dayanıklıdır.
    criterion = nn.HuberLoss(delta=0.1)
    # BCEWithLogitsLoss sigmoid'i kendi içinde ve sayısal olarak güvenli hesaplar.
    mask_criterion = nn.BCEWithLogitsLoss()
    # İlk validation MAE ne olursa olsun ilk epoch checkpoint seçilebilsin.
    best_val_mae = float("inf")
    # En iyi ağırlıkların kaydedileceği dosya.
    best_path = args.output / "own_cnn_best.pt"
    # İyileşmeyen ardışık epoch sayacı ve epoch geçmişi.
    stale_epochs = 0
    history = []

    # CodeCarbon yüklenemezse eğitim yine de çalışabilir; yalnızca emisyon alanı boş kalır.
    tracker = None
    try:
        # CodeCarbon eğitim süresi boyunca enerji/emisyon tahmini kaydeder.
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(project_name="bina_density_own_cnn", output_dir=str(args.output), log_level="error")
        # Ölçüm aralığını başlat.
        tracker.start()
    except ImportError:
        # Eksik opsiyonel paket yüzünden temel eğitim iptal edilmesin.
        print("CodeCarbon is not installed; energy/emissions will not be recorded for this run.")

    # Yüksek hassasiyetli süre sayacı; eğitim süresi için başlangıç anı.
    started = time.perf_counter()
    try:
        # Epoch, tüm train örneklerinin bir kez modelden geçirilmesidir.
        for epoch in range(1, args.epochs + 1):
            # Eğitim modunda dropout/BatchNorm öğrenme davranışına geçer.
            model.train()
            # Bu epoch'taki batch kayıplarını ortalayıp loglayacağız.
            losses = []
            # Her turda bir görüntü batch'i, density hedefi ve maske gelir.
            for images, labels, masks in train_loader:
                # Girdi tensorlarını CPU'dan MPS/CUDA/CPU cihazına taşı.
                images, labels, masks = images.to(device), labels.to(device), masks.to(device)
                # Önceki batch gradyanlarını temizle; PyTorch varsayılanı gradyanları toplar.
                optimizer.zero_grad(set_to_none=True)
                # İleri geçiş: her örnek için yoğunluk ve piksel maskesi skorları.
                density_output, mask_logits = model(images)
                # Regresyon kaybı tahmin edilen yoğunluk ile gerçek oranı karşılaştırır.
                density_loss = criterion(density_output, labels)
                # Segmentation kaybı tahmini piksel maskesini gerçek maskeyle karşılaştırır.
                mask_loss = building_mask_loss(mask_logits, masks, mask_criterion)
                # Ana regresyon hedefi + ağırlıklandırılmış yardımcı maske hedefi.
                loss = density_loss + args.mask_loss_weight * mask_loss
                # Geri yayılım tüm öğrenilebilir parametreler için gradyan hesaplar.
                loss.backward()
                # AdamW hesaplanan gradyanlarla ağırlıkları günceller.
                optimizer.step()
                # Kaybı GPU/MPS tensoru olarak tutmak yerine raporlama için CPU sayısına çevir.
                losses.append(float(loss.detach().cpu()))

            # Epoch bitince model validation verisini görür; burada ağırlık güncellenmez.
            val_targets, val_preds = predict(model, val_loader, device)
            # En iyi checkpoint'i seçmek için validation MAE kullanılır.
            val_mae = regression_metrics(val_targets, val_preds)["mae_pct_points"]
            # Validation ilerlemiyorsa scheduler bir sonraki epoch için lr'yi düşürebilir.
            scheduler.step(val_mae)
            # Yeni learning rate'i hem terminalde hem CSV geçmişinde göster.
            current_lr = float(optimizer.param_groups[0]["lr"])
            # Öğrenme eğrisini daha sonra CSV/plot için sakla.
            history.append({
                "epoch": epoch,
                "train_total_loss": float(np.mean(losses)),
                "val_mae_pct_points": val_mae,
                "learning_rate": current_lr,
            })
            # Terminalde eğitim ilerlemesini göster; pp yüzde puanı demektir.
            print(
                f"epoch={epoch:03d} train_total_loss={np.mean(losses):.5f} "
                f"val_mae={val_mae:.3f} pp lr={current_lr:.6g}"
            )
            # Validation MAE daha düşükse bu epoch şimdiye kadarki en iyidir.
            if val_mae < best_val_mae:
                # En iyi değeri güncelle ve erken durdurma sayacını sıfırla.
                best_val_mae, stale_epochs = val_mae, 0
                # Ağırlıklara ek olarak mimariyi tekrar kurmak için gerekli bilgileri sakla.
                torch.save({"model_state_dict": model.state_dict(), "width": args.width,
                            "image_size": args.patch_size, "seed": args.seed}, best_path)
            else:
                # Validation iyileşmediyse patience sayacını ilerlet.
                stale_epochs += 1
                # Birkaç epoch üst üste iyileşme yoksa aşırı öğrenmeyi azaltmak için bitir.
                if stale_epochs >= args.patience:
                    break
    finally:
        # Hata olsa bile süreyi al ve başlatılmış CodeCarbon takibini kapat.
        duration_seconds = time.perf_counter() - started
        emissions_kg = tracker.stop() if tracker is not None else None

    # Eğitim sırasında seçilmiş en iyi validation checkpoint'ini tekrar yükle.
    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Ayar denemeleri sırasında test split'ini değerlendirmeden çık.
    # Böylece model/ayar seçimi test verisine bakılarak yapılmaz.
    if args.validation_only:
        # En iyi checkpoint'i validation kümesinde yeniden ölç; son epoch'u değil,
        # validation MAE'ye göre seçilmiş checkpoint'in sonucunu kaydediyoruz.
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
        # Ayrı dosya adı, tam test sonuçlarıyla karışmasını önler.
        (args.output / "validation_results.json").write_text(
            json.dumps(validation_result, indent=2), encoding="utf-8"
        )
        # Epoch geçmişi de saklanır; sonradan train loss / validation MAE incelenebilir.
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

    # Baseline için gerçek train hedeflerinin ortalamasını bul.
    train_targets, _ = predict(model, DataLoader(train_set, batch_size=args.batch_size, shuffle=False), device)
    # Test verisi yalnızca model seçildikten sonra son rapor için değerlendirilir.
    test_targets, test_preds = predict(model, test_loader, device)
    # Yardımcı maske başlığını test maskeleriyle karşılaştır.
    test_mask_metrics = segmentation_metrics(model, test_loader, device)
    # Baseline her test örneğine train yoğunluk ortalamasını tahmin eder.
    baseline = np.full_like(test_targets, train_targets.mean())
    # JSON'da deney ayarları, kaynak sayıları, metrikler ve kaynak tüketimi birlikte tutulur.
    result = {
        "model": "LightweightCNN",  # Bu deneydeki mimari adı.
        "seed": args.seed,  # Başlangıç rastgelelik tohumu.
        "device": str(device),  # cuda, mps veya cpu.
        "patch_size": args.patch_size,  # Modele verilen kare giriş boyutu.
        "parameter_count": sum(p.numel() for p in model.parameters()),  # Öğrenilebilir sayı adedi.
        "checkpoint_bytes": best_path.stat().st_size,  # Kaydedilen ağırlık dosyasının boyutu.
        "training_seconds": duration_seconds,  # Eğitim süresinin saniye karşılığı.
        "codecarbon_emissions_kg_co2eq": emissions_kg,  # CodeCarbon kg CO2 eşdeğeri.
        "source_scene_counts": source_counts(args.manifest),  # Split başına benzersiz kaynak sayısı.
        "test": regression_metrics(test_targets, test_preds),  # Yoğunluk regresyonu test skorları.
        "test_auxiliary_mask": test_mask_metrics,  # Yardımcı piksel maskesi test skorları.
        "mean_baseline_test": regression_metrics(test_targets, baseline),  # Train-ortalaması baseline.
    }
    # JSON iç içe alanları korur; indent=2 dosyayı elle okunabilir yapar.
    (args.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    # CSV için aynı bilgileri tek satırlı, düz kolon biçimine dönüştür.
    flat_result = {
        # Sonucu JSON'dan CSV'ye al: bu bölüm deneyi tanımlayan ayarları taşır.
        "model": result["model"], "seed": result["seed"], "device": result["device"],
        "patch_size": result["patch_size"], "parameter_count": result["parameter_count"],
        "checkpoint_bytes": result["checkpoint_bytes"], "training_seconds": result["training_seconds"],
        "codecarbon_emissions_kg_co2eq": result["codecarbon_emissions_kg_co2eq"],
        # Split başına benzersiz kaynak tile sayıları; patch sayısıyla aynı kavram değildir.
        "train_source_scenes": result["source_scene_counts"]["train"],
        "val_source_scenes": result["source_scene_counts"]["val"],
        "test_source_scenes": result["source_scene_counts"]["test"],
        # Ana regresyon ölçütleri; birim yoğunluk yüzde puanıdır.
        "test_mae_pct_points": result["test"]["mae_pct_points"],
        "test_rmse_pct_points": result["test"]["rmse_pct_points"],
        "test_r2": result["test"]["r2"],
        # Yardımcı segmentation ölçütleri.
        "test_building_iou": test_mask_metrics["building_iou"],
        "test_building_precision": test_mask_metrics["building_precision"],
        "test_building_recall": test_mask_metrics["building_recall"],
        "test_mask_pixel_accuracy": test_mask_metrics["pixel_accuracy"],
        # Ortalama-train-target baseline'ın aynı test kümesindeki regresyon ölçütleri.
        "mean_baseline_mae_pct_points": result["mean_baseline_test"]["mae_pct_points"],
        "mean_baseline_rmse_pct_points": result["mean_baseline_test"]["rmse_pct_points"],
        "mean_baseline_r2": result["mean_baseline_test"]["r2"],
    }
    # results.csv, Excel veya başka analiz araçlarında kolay filtreleme içindir.
    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as f:
        # Kolon sırası flat_result anahtarlarının sırası olsun.
        writer = csv.DictWriter(f, fieldnames=list(flat_result))
        # İlk satır kolon isimleri, ikinci satır tek deney sonucudur.
        writer.writeheader()
        writer.writerow(flat_result)
    # Her epoch'un train loss ve validation MAE değerlerini ayrı dosyada tut.
    with (args.output / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        # Geçmiş sözlüklerindeki alanlarla aynı başlıkları tanımla.
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_total_loss", "val_mae_pct_points", "learning_rate"],
        )
        writer.writeheader()
        # Birden çok epoch satırını yaz.
        writer.writerows(history)
    # Tam JSON sonucunu terminalde de göster; kullanıcı dosya açmadan görebilir.
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    # Dosya terminalden modül olarak başlatıldıysa eğitimi başlat.
    # Başka modülden import edilirse eğitim kendiliğinden çalışmaz.
    main()
