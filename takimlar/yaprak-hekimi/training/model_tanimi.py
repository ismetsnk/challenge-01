"""Yaprak Hekimi modeli: ImageNet ön eğitimli MobileNetV2 + 8 sınıflı baş.

Girdi 1x3x224x224, RGB, 0-255 float. İlk katman, ImageNet ortalama/std normalizasyonunu yapan sabit (eğitilmeyen)
derinlemesine 1x1 evrişimdir; böylece normalizasyon da TIDL hızlandırıcısında çalışır ve kartta CPU'da
ön işleme yükü kalmaz. Ağdaki tüm katmanlar (Conv, BatchNorm'un evrişime katlanmış hali, Clip/ReLU6, Add,
GlobalAveragePool, Flatten, Gemm) TIDL'in desteklediği katmanlardır.
"""
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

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
    def __init__(self, sinif_sayisi: int = 8, on_egitimli: bool = True, birakma: float = 0.2):
        super().__init__()
        self.normalizasyon = Normalizasyon()
        agirlik = MobileNet_V2_Weights.IMAGENET1K_V2 if on_egitimli else None
        self.ag = mobilenet_v2(weights=agirlik)
        self.ag.classifier = nn.Sequential(nn.Dropout(birakma), nn.Linear(self.ag.last_channel, sinif_sayisi))

    def forward(self, x):
        return self.ag(self.normalizasyon(x))

    def parametre_gruplari(self, lr_omurga: float, lr_bas: float, agirlik_cokmesi: float):
        bas = list(self.ag.classifier.parameters())
        bas_id = {id(p) for p in bas}
        omurga = [p for p in self.parameters() if p.requires_grad and id(p) not in bas_id]
        return [{"params": omurga, "lr": lr_omurga, "weight_decay": agirlik_cokmesi},
                {"params": bas, "lr": lr_bas, "weight_decay": agirlik_cokmesi}]
