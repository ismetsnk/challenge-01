# test-seti/

Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats), görüntü sınıflandırma.
`siniflar.txt` model sınıf sırasıdır (0'dan başlar); etiket, görüntünün bulunduğu `goruntuler/<sinif>/` klasörüdür.

458 görüntü, iki grup:

- **Tarla (218, ana metrik):** PlantDoc (CC BY 4.0) gerçek tarla/sera fotoğrafları: resmî test bölümü (69) ve resmî
  eğitim bölümünden ayrılmış 149 görüntü. Sınıf başına 19-30 örnek.
- **Laboratuvar (240, dosya adı `lab_` ile başlar, yalnızca ek metrik):** PlantVillage (CC BY-SA 3.0), düz arka plan.
  Sınıf başına 30.

Sızıntı denetimi (`training/veri_hazirla.py`, `training/ek_veri.py`, `docs/ek_veri_raporu.json`):

- Test görüntüsüne 64 bit dHash'te Hamming ≤ 8 **ya da** DINOv2 gömmesinde kosinüs ≥ 0,92 yakınlıkta olan görüntüler
  model eğitiminden ve kalibrasyondan çıkarıldı. İkinci ölçüt, dHash'in kaçırdığı 5 benzer PlantDoc görüntüsü buldu.
- Laboratuvar grubundaki mozaik virüsü görüntüleri (30) yumuşak etiket üreten öğretmen modelin eğitiminde yer aldı;
  karttaki modelin eğitiminde hiçbir `lab_` görüntüsü yoktur.
- PlantDoc'un etiketleri internetten toplanmıştır ve gürültülüdür: 8 yakın kopya kümesindeki görüntülere farklı
  hastalık etiketi verilmiştir. Etiketler düzeltilmedi, olduğu gibi bırakıldı.

Uzun kenar en çok 512 pikseldir. Orijinal yollar ve lisanslar `kaynaklar.csv`'dedir. Görüntülerde kişisel veri yoktur
(yalnızca bitki yaprakları).
