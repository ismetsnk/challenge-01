"""Yaprak Hekimi modeli: ön eğitimli evrişimli omurga + sınıf haritası üreten baş.

Girdi 1x3xBxB, RGB, 0-255 float. Normalizasyon, ağın ilk katmanı olan sabit 1x1 evrişimdir; böylece o da
hızlandırıcıda çalışır.

Baş, "küresel ortalama havuzlama + tam bağlı katman" yerine "1x1 evrişim + küresel ortalama havuzlama"dır. İkisi
matematiksel olarak eşdeğerdir (doğrusal katman ile ortalama yer değiştirebilir), ama ikincisi sınıf kararının yanında
her hastalık için kaba bir ısı haritasını da üretir: karar, haritanın ortalamasıdır. Yani harita sonradan uydurulan bir
açıklama değil, kararın kendisinin konuma göre dağılımıdır ve ek çıkarım maliyeti yoktur.
"""
import timm
import torch
import torch.nn as nn

ORTALAMA = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Normalizasyon(nn.Module):
    def __init__(self):
        super().__init__()
        self.evrisim = nn.Conv2d(3, 3, kernel_size=1, groups=3, bias=True)
        with torch.no_grad():
            for c in range(3):
                self.evrisim.weight[c, 0, 0, 0] = 1.0 / (255.0 * STD[c])
                self.evrisim.bias[c] = -ORTALAMA[c] / STD[c]
        for p in self.evrisim.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.evrisim(x)


class YaprakHekimi(nn.Module):
    def __init__(self, omurga: str, sinif_sayisi: int = 8, on_egitimli: bool = True, birakma: float = 0.2):
        super().__init__()
        self.omurga_adi = omurga
        self.normalizasyon = Normalizasyon()
        self.ag = timm.create_model(omurga, pretrained=on_egitimli, num_classes=0, global_pool="")
        self.birakma = nn.Dropout(birakma)
        self.bas = nn.Conv2d(self.ag.num_features, sinif_sayisi, kernel_size=1)
        nn.init.normal_(self.bas.weight, std=0.01)
        nn.init.zeros_(self.bas.bias)

    def forward(self, x, harita: bool = False):
        h = self.bas(self.birakma(self.ag.forward_features(self.normalizasyon(x))))
        logit = h.mean((2, 3))
        return (logit, h) if harita else logit


class DisaAktarim(nn.Module):
    """ONNX için: iki çıktı (logit 1xK, harita 1xKxhxw), TIDL'in desteklediği katmanlarla."""

    def __init__(self, model: YaprakHekimi):
        super().__init__()
        self.m = model
        self.havuz = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        h = self.m.bas(self.m.ag.forward_features(self.m.normalizasyon(x)))
        return torch.flatten(self.havuz(h), 1), h


class Ogretmen(nn.Module):
    """Yalnız eğitimde kullanılan büyük model (DINOv2 ViT). Karta gitmez."""

    def __init__(self, ad: str, sinif_sayisi: int = 8, girdi: int = 280):
        super().__init__()
        self.normalizasyon = Normalizasyon()
        self.ag = timm.create_model(ad, pretrained=True, num_classes=sinif_sayisi, img_size=girdi, drop_path_rate=0.2)

    def forward(self, x):
        return self.ag(self.normalizasyon(x))
