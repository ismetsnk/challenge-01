"""Model girdisini hazırlayan ortak ön işleme. Eğitimdeki doğrulama, TIDL kalibrasyonu, test değerlendirmesi
ve canlı uygulama aynı işlevi kullanır; böylece kartta ve bilgisayarda girdi birebir aynı olur.

Girdi: OpenCV BGR uint8 görüntü (herhangi bir boyut).
Çıktı: 1x3x224x224 float32, RGB, 0-255 aralığında. Normalizasyon (ImageNet ortalama/std) modelin içindeki
sabit 1x1 evrişimle yapılır, bu yüzden burada yapılmaz.
"""
import cv2
import numpy as np

GIRDI = 224
KISA_KENAR = 256
SINIF_ADLARI = {
    "saglikli": "Sağlıklı",
    "bakteriyel_leke": "Bakteriyel leke",
    "erken_yaniklik": "Erken yanıklık",
    "gec_yaniklik": "Geç yanıklık",
    "yaprak_kufu": "Yaprak küfü",
    "septorya_yaprak_lekesi": "Septorya yaprak lekesi",
    "sari_yaprak_kivircikligi": "Sarı yaprak kıvırcıklığı (TYLCV)",
    "mozaik_virusu": "Mozaik virüsü",
}


def kirp_ve_olcekle(bgr: np.ndarray) -> np.ndarray:
    """Kısa kenarı 256'ya ölçekler, ortadan 224x224 kırpar. BGR uint8 döndürür."""
    h, w = bgr.shape[:2]
    s = KISA_KENAR / min(h, w)
    yeni = (max(GIRDI, round(w * s)), max(GIRDI, round(h * s)))
    yontem = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    g = cv2.resize(bgr, yeni, interpolation=yontem)
    y0 = (g.shape[0] - GIRDI) // 2
    x0 = (g.shape[1] - GIRDI) // 2
    return g[y0:y0 + GIRDI, x0:x0 + GIRDI]


def tensore(bgr224: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr224, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32))


def hazirla(bgr: np.ndarray) -> np.ndarray:
    return tensore(kirp_ve_olcekle(bgr))


def oku(yol) -> np.ndarray:
    """Unicode yollarda da çalışan görüntü okuma."""
    veri = np.fromfile(str(yol), dtype=np.uint8)
    g = cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None
    if g is None:
        raise ValueError(f"görüntü okunamadı: {yol}")
    return g
