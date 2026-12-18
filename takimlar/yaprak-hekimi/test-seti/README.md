# test-seti/

Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats), görüntü sınıflandırma.
`siniflar.txt` model sınıf sırasıdır (0'dan başlar); etiket, görüntünün bulunduğu `goruntuler/<sinif>/` klasörüdür.

- 218 görüntü, tamamı PlantDoc (CC BY 4.0) gerçek tarla/sera fotoğrafı: resmî test bölümü (69) ve resmî eğitim
  bölümünden ayrılmış 149 görüntü. Sınıf başına 19-30 örnek.
- Hiçbir test görüntüsü ya da yakın kopyası (dHash Hamming ≤ 8) eğitimde, doğrulamada ya da TIDL kalibrasyonunda
  kullanılmadı; test görüntülerine yakın PlantVillage görüntüleri (Hamming ≤ 6) eğitimden atıldı
  (`training/veri_hazirla.py`, `docs/veri_raporu.json`).
- Uzun kenar 512 piksele küçültüldü. Orijinal PlantDoc yolları `kaynaklar.csv`'dedir.
- Görüntülerde kişisel veri yoktur (yalnızca bitki yaprakları).
