"""Görüntü-maskeleri eşleştirip modelin kullanacağı manifest.csv dosyasını üretir.

Bu dosyada iki veri hazırlama yolu vardır:

1. WHU yolu (`--whu-root`): WHU'nun hazır train/val/test ayrımını aynen korur.
   Projemizde kullandığımız veri biçimi budur.
2. Genel yol (`--images` ve `--masks`): Başka bir veri setinde özgün sahneleri
   bulur, sahne bazında yeni train/val/test kümeleri oluşturur ve sahneleri
   daha küçük parçalara böler.

Her iki yol da sonuçta aynı sütunlara sahip bir CSV üretir. Eğitim kodu bu
CSV'den görüntünün yolunu ve hedef bina yoğunluğu yüzdesini okur.
"""

# argparse, terminalden --whu-root gibi seçenekleri okuyabilmek için kullanılır.
import argparse

# csv, manifest.csv adlı tabloyu oluşturmak için kullanılır.
import csv

# random, yalnızca genel veri seti yolunda özgün sahneleri karıştırır.
import random

# Path, dosya ve klasör yollarını güvenli biçimde birleştirmek için kullanılır.
from pathlib import Path

# NumPy, maskeyi sayısal diziye çevirip bina pikseli saymak için kullanılır.
import numpy as np

# Pillow'ın Image aracı TIFF görüntüleri ve maskeleri açıp boyutlarını okumak için kullanılır.
from PIL import Image


# Genel veri seti yolunda kabul edilecek görüntü dosyası uzantıları.
# WHU dosyalarının uzantısı .tif olsa da diğer veri setleri için de seçenek bırakıyoruz.
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _files_by_stem(root: Path) -> dict[str, Path]:
    """Bir klasör ağacındaki görüntüleri dosya adlarına göre bulur.

    Örneğin `train/image/3087.tif` dosyasının stem'i `3087` olur.
    Dönen sözlük şu biçimdedir: {"3087": Path(".../3087.tif")}.
    Baştaki alt çizgi (`_`) bu fonksiyonun dosya içinden kullanılan yardımcı
    bir fonksiyon olduğunu belirtir; terminalden doğrudan çalıştırılmaz.
    """
    found: dict[str, Path] = {}  # Bulduğumuz dosyaları stem -> tam yol olarak tutacağız.

    # rglob("*"), root klasörünün içindeki tüm alt klasörleri de dolaşır.
    # sorted(...) sonuçları her çalıştırmada aynı sırada işler; bu tekrarlanabilirliği artırır.
    for path in sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ):
        # Dosyanın uzantısız adı daha önce bulunduysa, eşleştirme belirsiz olur.
        # Örneğin iki farklı alt klasörde de 3087.tif varsa hangisinin maskesi
        # kullanılmalı bilemeyiz; sessizce yanlış eşleştirmek yerine hata veririz.
        if path.stem in found:
            raise ValueError(f"Duplicate filename stem {path.stem!r}: {found[path.stem]} and {path}")

        # resolve(), yolu mutlak hâle getirir. Böylece manifest başka bir klasörden
        # çalıştırıldığında da görüntü dosyasının yeri bulunabilir.
        found[path.stem] = path.resolve()

    return found  # Çağıran fonksiyona stem -> dosya yolu sözlüğünü ver.


def _starts(length: int, patch: int) -> list[int]:
    """Bir eksende yama kesmek için kullanılacak başlangıç koordinatlarını bulur.

    Bu yardımcı yalnızca genel veri seti yolunda kullanılır. WHU görüntüleri zaten
    karo hâlinde olduğundan WHU yolunda daha küçük yamalar üretmiyoruz.

    Örnek: uzunluk 1000, yama boyu 400 ise başlangıçlar [0, 400, 600] olur.
    Son yama 600'de başlar ve görüntünün tam sonuna kadar gider; böylece kenarda
    kalan 200 piksellik bölüm de atlanmaz.
    """
    if length <= patch:
        # Görüntü istenen yamadan küçükse tek parça olarak baştan al.
        # Kesilecek alanın gerçek boyutu daha sonra görüntü sınırına göre belirlenir.
        return [0]

    # Yamaları patch aralıklarıyla sırayla yerleştir.
    positions = list(range(0, length - patch + 1, patch))

    # Düzenli aralıklar son piksele denk gelmeyebilir. Son yamanın görüntünün
    # sonundan başlamasını sağlayarak kenar alanını da kapsıyoruz.
    final = length - patch
    if positions[-1] != final:
        positions.append(final)

    return positions


def build_manifest(images_dir: Path, masks_dir: Path, output: Path, patch_size: int, seed: int) -> None:
    """Genel bir görüntü + maske veri seti için yama manifesti oluşturur.

    Bu WHU'ya özel değildir. Önce aynı adlı görüntü ve maskeleri eşleştirir,
    sonra özgün sahneleri train/val/test olarak ayırır. Bölme yamalardan önce
    yapıldığı için aynı özgün sahnenin yamaları farklı kümelere karışmaz.
    """
    # Görüntüleri ve maskeleri ayrı ayrı stem -> yol sözlüklerine dönüştür.
    images, masks = _files_by_stem(images_dir), _files_by_stem(masks_dir)

    # `&` iki kümenin kesişimidir: hem görüntüsü hem maskesi olan stem'ler.
    # sorted, işlem sırasının sabit olmasını sağlar.
    scene_ids = sorted(images.keys() & masks.keys())

    # Hiç eşleşme yoksa devam etmek mümkün değildir.
    if not scene_ids:
        raise ValueError(f"No image/mask pairs with matching filename stems found in {images_dir} and {masks_dir}")

    # Üçten az özgün sahneyle train, validation ve test kümelerinin her birine
    # en az bir sahne ayırmak mümkün olmayacağı için erken hata ver.
    if len(scene_ids) < 3:
        raise ValueError("At least three paired source scenes are required for train/validation/test splits")

    # Görüntüsü olup maskesi olmayanları ve maskesi olup görüntüsü olmayanları bul.
    # Bu dosyalar aşağıda manifest'e yazılmaz; yalnızca sayılarını kullanıcıya bildiririz.
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        print(
            f"Ignoring unmatched files: {len(missing_masks)} images without masks, "
            f"{len(missing_images)} masks without images"
        )

    # Eşleşmiş özgün sahne listesinin kopyasını alıp karıştır.
    shuffled = scene_ids[:]
    # Sabit seed (rastgelelık tohumu) kullanıldığı için aynı veriyle aynı bölme çıkar.
    # random.Random(seed) ayrı bir rastgele sayı üreteci oluşturur.
    random.Random(seed).shuffle(shuffled)

    # Sahne sayısının yaklaşık %70'ini eğitim için ayır; int küsuratı aşağı yuvarlar.
    # max(1, ...) çok küçük veri kümelerinde bile eğitime en az bir sahne bırakır.
    n_train = max(1, int(len(shuffled) * 0.70))

    # En az 3 sahne varsa yaklaşık %15'ini validation için ayır.
    n_val = max(1, int(len(shuffled) * 0.15)) if len(shuffled) >= 3 else 0

    # Yuvarlama yüzünden train+val tüm sahneleri tüketmişse test için bir sahne bırak.
    if n_train + n_val >= len(shuffled) and len(shuffled) >= 3:
        n_train = len(shuffled) - n_val - 1

    # İlk bölüm train, sonraki bölüm val, kalan sahneler test olur.
    splits = {scene: "train" for scene in shuffled[:n_train]}
    splits.update({scene: "val" for scene in shuffled[n_train:n_train + n_val]})
    splits.update({scene: "test" for scene in shuffled[n_train + n_val:]})

    # CSV'nin yazılacağı klasör yoksa oluştur; parents=True ara klasörleri de kurar.
    output.parent.mkdir(parents=True, exist_ok=True)

    # CSV'deki her satırın taşıyacağı bilgi alanları. x/y ve patch_size,
    # büyük bir görüntüden hangi kare parçanın kesileceğini belirtir.
    fields = ["scene_id", "split", "image_path", "mask_path", "x", "y", "patch_size", "density_pct"]

    # newline="" CSV yazarken boş satır oluşmasını engeller; utf-8 Türkçe yolları destekler.
    with output.open("w", newline="", encoding="utf-8") as f:
        # DictWriter, her satırı alan adı -> değer sözlüğü şeklinde CSV'ye yazar.
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()  # İlk satıra sütun başlıklarını koy.

        # Her eşleşmiş özgün sahneyi sırayla işle.
        for scene in scene_ids:
            image_path, mask_path = images[scene], masks[scene]

            # `with` dosyaları açar ve blok bitince otomatik kapatır.
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                width, height = image.size  # Pillow boyutları (genişlik, yükseklik) olarak verir.

                # Görüntü ve maskenin piksel koordinatları örtüşmeli; boyutlar farklıysa
                # aynı koordinattan kesmek yanlış hedef üretir.
                if mask.size != image.size:
                    raise ValueError(f"Image/mask dimensions differ for {scene}: {image.size} vs {mask.size}")

                # Maskeyi tek kanallı gri tonlamaya çevirip NumPy dizisine al.
                mask_array = np.asarray(mask.convert("L"))

            # y ve x konumlarının her birleşimi bir yama oluşturur.
            for y in _starts(height, patch_size):
                for x in _starts(width, patch_size):
                    # Maskeden bu yamaya denk gelen piksel dikdörtgenini kes.
                    # min(..., height/width), görüntünün dışına taşmayı engeller.
                    tile = mask_array[y:min(y + patch_size, height), x:min(x + patch_size, width)]

                    # Maskede sıfır olmayan her pikseli bina say.
                    # count_nonzero = bina pikselleri; tile.size = toplam pikseller.
                    # 100 ile çarparak oranı 0-1 yerine 0-100 yüzde ölçeğine getir.
                    density_pct = 100.0 * float(np.count_nonzero(tile)) / float(tile.size)

                    # Bu yama için bir CSV satırı yaz. Görüntünün tamamı değil,
                    # modelin daha sonra okuyacağı dosya yolu ve kesme koordinatları saklanır.
                    writer.writerow({
                        "scene_id": scene,             # Yamayı üreten özgün sahne adı.
                        "split": splits[scene],        # train, val veya test.
                        "image_path": image_path,      # RGB görüntünün tam dosya yolu.
                        "mask_path": mask_path,        # Eşleşen bina maskesinin tam yolu.
                        "x": x,                        # Yamayı soldan başlatan piksel koordinatı.
                        "y": y,                        # Yamayı yukarıdan başlatan piksel koordinatı.
                        "patch_size": patch_size,      # İstenen yama kenar uzunluğu.
                        "density_pct": f"{density_pct:.6f}",  # Yüzdeyi 6 ondalıkla yaz.
                    })

    # Manifestin nereye yazıldığını ve özgün sahne başına split sayılarını göster.
    print(f"Manifest: {output}")
    print(
        f"Source scenes: train={sum(v == 'train' for v in splits.values())}, "
        f"val={sum(v == 'val' for v in splits.values())}, "
        f"test={sum(v == 'test' for v in splits.values())}"
    )


def build_whu_manifest(dataset_root: Path, output: Path) -> None:
    """WHU'nun hazır coğrafi train/val/test ayrımını koruyarak manifest üretir.

    Beklenen klasör yapısı:
        dataset_root/train/image/...
        dataset_root/train/label/...
        dataset_root/val/image/...
        dataset_root/val/label/...
        dataset_root/test/image/...
        dataset_root/test/label/...

    WHU dosyaları zaten 512x512 karo olduğu için bu fonksiyon onları yeniden
    bölmez: her görüntünün tamamı için tek CSV satırı oluşturur.
    """
    # Çıktı klasörünü önceden oluştur. Örneğin data/processed/ mevcut değilse kurulur.
    output.parent.mkdir(parents=True, exist_ok=True)

    # Genel yol ile aynı CSV başlıklarını kullanıyoruz ki train.py ortak biçimi okuyabilsin.
    fields = ["scene_id", "split", "image_path", "mask_path", "x", "y", "patch_size", "density_pct"]

    # En son kullanıcıya göstermek için küme başına karo sayısını sakla.
    split_counts: dict[str, int] = {}

    # Çıktı CSV'sini yazma modunda aç; var olan aynı adlı manifest varsa üzerine yazılır.
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()  # Sütun adlarını ilk satıra yaz.

        # WHU'nun hazır bölünmelerini sırayla dolaş. Burada rastgele bölme yok.
        for split in ("train", "val", "test"):
            # WHU arşivinde görüntüler image/, karşılık gelen maskeler label/ altındadır.
            image_dir = dataset_root / split / "image"
            mask_dir = dataset_root / split / "label"

            # Kullanıcı yanlış klasör seçtiyse eksik yolu açıkça bildir.
            if not image_dir.is_dir() or not mask_dir.is_dir():
                raise FileNotFoundError(f"Expected WHU folders: {image_dir} and {mask_dir}")

            # Her klasördeki dosyaları uzantısız adlarına göre sözlüğe al.
            images, masks = _files_by_stem(image_dir), _files_by_stem(mask_dir)

            # Görüntü ve maske adlarının kümeleri birebir aynı olmalı.
            # Fark varsa eksik eşleşme sayısını içeren hata göster ve yanlış veriyle sürdürme.
            if images.keys() != masks.keys():
                raise ValueError(
                    f"{split}: image/mask stems differ; {len(images.keys() - masks.keys())} images and "
                    f"{len(masks.keys() - images.keys())} masks are unmatched"
                )

            # Bu split'teki eşleşmiş görüntü sayısı, aynı zamanda yazılacak satır sayısıdır.
            split_counts[split] = len(images)

            # Her WHU karosunu adına göre sırala ve birer birer işle.
            for tile in sorted(images):
                image_path, mask_path = images[tile], masks[tile]

                # Görüntü ve maskeyi aç; boyutlarının aynı olduğunu doğrula.
                with Image.open(image_path) as image, Image.open(mask_path) as mask:
                    width, height = image.size
                    if mask.size != image.size:
                        raise ValueError(
                            f"Image/mask dimensions differ for {split}/{tile}: {image.size} vs {mask.size}"
                        )

                    # WHU maskesi binary'dir (arka plan 0, bina pikseli sıfırdan farklı).
                    # convert("L") onu 0-255 gri tonlu dizi yapar; bina pikselleri sıfır kalmaz.
                    mask_array = np.asarray(mask.convert("L"))

                # Bina piksellerinin karo içindeki yüzdesi. Bu sayı regresyon hedefidir.
                density_pct = 100.0 * float(np.count_nonzero(mask_array)) / float(mask_array.size)

                # WHU'da her dosya zaten tek bir karodur: koordinat (0,0), karo boyu 512.
                # scene_id'ye split adını da ekliyoruz; farklı split'lerde aynı dosya adı
                # görülürse bunlar manifestte birbirinden ayırt edilebilir.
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

    # Oluşturma tamamlandıktan sonra konumu ve korunan resmî sayıları göster.
    print(f"Manifest: {output}")
    print(
        f"WHU tiles using supplied split: train={split_counts['train']}, "
        f"val={split_counts['val']}, test={split_counts['test']}"
    )


def main() -> None:
    """Terminal seçeneklerini okur ve uygun manifest oluşturucuyu çağırır."""
    # ArgumentParser, --help metnini ve hata mesajlarını da üretir.
    parser = argparse.ArgumentParser(
        description="Görüntü-maskelerinden yoğunluk manifesti oluştur."
    )

    # WHU kullanılıyorsa kök klasör verilir; altında train/val/test bulunmalıdır.
    parser.add_argument(
        "--whu-root", type=Path,
        help="train/val/test/{image,label} klasörlerini içeren çıkarılmış WHU klasörü."
    )

    # Genel veri seti yolunda görüntü ve maskeler için iki ayrı kök klasör gerekir.
    parser.add_argument("--images", type=Path, help="Özel veri setinin görüntü klasörü.")
    parser.add_argument("--masks", type=Path, help="Özel veri setinin maske klasörü.")

    # Hangi CSV dosyasının yazılacağını kullanıcı zorunlu olarak belirtir.
    parser.add_argument("--output", type=Path, required=True)

    # Bu iki seçenek yalnızca genel veri seti yolunda kullanılır.
    parser.add_argument("--patch-size", type=int, default=128, help="Genel veri için kesilecek yama boyutu.")
    parser.add_argument("--seed", type=int, default=42, help="Genel veri split'i için rastgelelık tohumu.")

    # Terminalde verilmiş seçenekleri Python nesnesi olarak al.
    args = parser.parse_args()

    # Genel veri yolunda çok küçük yama seçilmesini önle.
    # WHU yolunda patch-size kullanılmasa da varsayılan 128 bu kontrolden geçer.
    if args.patch_size < 8:
        parser.error("--patch-size en az 8 olmalı")

    # WHU kökü verilmişse özel WHU düzenini kullan.
    if args.whu_root:
        # Yanlışlıkla iki farklı veri girişi biçimi birden verilmişse dur.
        if args.images or args.masks:
            parser.error("--whu-root ile --images/--masks seçeneklerinden yalnızca birini kullan")
        build_whu_manifest(args.whu_root, args.output)

    # WHU kökü yoksa genel yol için görüntü ve maske klasörlerinin ikisi de şart.
    elif args.images and args.masks:
        build_manifest(args.images, args.masks, args.output, args.patch_size, args.seed)

    # Hiçbir geçerli veri girişi verilmediyse kullanıcıya doğru biçimi göster.
    else:
        parser.error("--whu-root ya da birlikte --images ve --masks ver")


# Bu kontrol sayesinde dosya `python -m ...` ile başlatıldığında main() çağrılır.
# Başka bir Python dosyası bunu import ederse komut satırı programı kendiliğinden başlamaz.
if __name__ == "__main__":
    main()
