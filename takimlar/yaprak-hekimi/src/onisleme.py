"""Model girdisini hazırlayan ortak ön işleme. TIDL kalibrasyonu, test değerlendirmesi ve canlı uygulama aynı
işlevi kullanır; eğitimdeki doğrulama da aynı geometriyi uygular.

Girdi: OpenCV BGR uint8 görüntü (herhangi bir boyut).
Çıktı: 1x3xBxB float32, RGB, 0-255. Normalizasyon modelin içindeki sabit 1x1 evrişimle yapılır.
"""
import cv2
import numpy as np

PAY = 0.95  # ortadan alınan karenin kısa kenara oranı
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


def kirp_ve_olcekle(bgr: np.ndarray, boy: int, pay: float = PAY) -> np.ndarray:
    """Ortadan, kısa kenarın 'pay' katı büyüklüğünde kare kırpar ve boy x boy'a ölçekler. BGR uint8 döndürür."""
    h, w = bgr.shape[:2]
    k = max(1, round(min(h, w) * pay))
    y0, x0 = (h - k) // 2, (w - k) // 2
    return cv2.resize(bgr[y0:y0 + k, x0:x0 + k], (boy, boy), interpolation=cv2.INTER_AREA if k > boy else cv2.INTER_LINEAR)


def tensore(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32))


def hazirla(bgr: np.ndarray, boy: int) -> np.ndarray:
    return tensore(kirp_ve_olcekle(bgr, boy))


def oku(yol) -> np.ndarray:
    """Unicode yollarda da çalışan görüntü okuma."""
    veri = np.fromfile(str(yol), dtype=np.uint8)
    g = cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None
    if g is None:
        raise ValueError(f"görüntü okunamadı: {yol}")
    return g
