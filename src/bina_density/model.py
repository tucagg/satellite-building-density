"""Sıfırdan kurduğumuz küçük CNN'in mimarisini tanımlar."""

# PyTorch'un katmanlarını ve ağlar için temel sınıfını içeri al.
import torch.nn as nn

# Katman sınıfları yerine kullanılan bazı fonksiyonel işlemler buradadır.
import torch.nn.functional as F


class LightweightCNN(nn.Module):
    """Görüntüden hem bina yoğunluğu hem de piksel maskesi tahmin eder."""

    def __init__(self, width: int = 24):
        # nn.Module'ın iç başlatmasını yap: parametrelerin kaydedilmesini sağlar.
        super().__init__()

        # Özellik çıkarıcı: ham RGB piksellerinden kenar/doku/şekil örüntüleri öğrenir.
        # Giriş şekli (batch, 3, yükseklik, genişlik); 3 kanal RGB demektir.
        self.features = nn.Sequential(
            # 3 kanallı resmi width sayıda özellik haritasına dönüştür.
            # stride=2, en ve boyu yaklaşık yarıya indirir; padding=1 kenarları korur.
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),
            # Mini batch istatistiklerini kullanıp katman girişlerini dengeler.
            nn.BatchNorm2d(width),
            # Negatif değerleri sıfırlar; ağın doğrusal olmayan örüntüler öğrenmesini sağlar.
            nn.ReLU(inplace=True),

            # İkinci evrişim katmanı daha çok kanal ve daha küçük uzamsal boyut üretir.
            nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),

            # Üçüncü evrişim katmanı: daha soyut özellikler, width*4 kanal.
            nn.Conv2d(width * 2, width * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),

            # Dördüncü evrişim bloğu daha karmaşık ve geniş bağlamlı özellikler öğrenir.
            # Bu katman width*4 kanalı width*8 kanala çıkarır ve harita boyutunu yarıya indirir.
            nn.Conv2d(width * 4, width * 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width * 8),
            nn.ReLU(inplace=True),

            # Her özellik haritasının uzamsal genişlik/yüksekliğini 1'e indirir.
            # Yoğunluk başlığı için her kanalın bütün görüntüden özetini verir.
            nn.AdaptiveAvgPool2d(1),
            # (batch, kanal, 1, 1) biçimini (batch, kanal) vektörüne çevirir.
            nn.Flatten(),
        )

        # Regresyon başlığı: özellik vektörünü tek bir bina yoğunluğu sayısına çevirir.
        # Yeni dördüncü bloktan width*8 özellik gelir; katmanlar bunu kademeli daraltır.
        self.regressor = nn.Sequential(
            nn.Linear(width * 8, width * 4),
            nn.ReLU(inplace=True),
            nn.Linear(width * 4, width * 2),
            nn.ReLU(inplace=True),
            nn.Linear(width * 2, 1),
        )

        # Yardımcı maske başlığı: her piksel konumuna bina skoru üretir.
        # Bu başlık pooled vektör yerine uzamsal feature haritasını kullanır.
        self.mask_head = nn.Sequential(
            # Yeni dördüncü bloktan gelen width*8 kanalı maske özelliklerine indir.
            nn.Conv2d(width * 8, width * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            # Her uzamsal konum için tek bina/arka plan skoru çıkar.
            nn.Conv2d(width * 4, 1, kernel_size=1),
        )

    def forward(self, inputs):
        """Bir batch'i geçirip yoğunluk ve maske ham skorlarını döndür."""
        # İlk katmanlar evrişim özelliklerini çıkarır. Son iki katman olan
        # AdaptiveAvgPool2d ve Flatten'ı henüz çalıştırmıyoruz; maskeye uzamsal
        # (x,y) düzeni lazım. Python diliminde :-2 sondan iki katmanı hariç tutar.
        features = self.features[:-2](inputs)

        # Aynı özellikleri global olarak özetleyip tek vektör halinde yoğunluk başlığına ver.
        # [-2:] son iki katmanı (pool ve flatten) seçer; flatten(1) batch boyutunu korur.
        pooled = self.features[-2:](features).flatten(1)

        # Her görüntü için tek regresyon değeri üret; squeeze(1) (N,1)'i (N,) yapar.
        density = self.regressor(pooled).squeeze(1)

        # Özellik haritasındaki her konum için maske logit'leri üret.
        mask_logits = self.mask_head(features)

        # Maske başlığının daha küçük haritasını giriş görüntüsü çözünürlüğüne çıkar.
        # Bilinear ara değerleri yumuşak biçimde hesaplar; align_corners=False
        # köşe piksellerini yeniden ölçeklerken kullanılan standart seçenektir.
        mask_logits = F.interpolate(
            mask_logits,
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # Yoğunluk henüz yüzde değil (eğitim hedefi 0-1); mask_logits olasılık değil.
        # İkisi ayrı kayıplarla eğitilmek üzere çağırana döner.
        return density, mask_logits
