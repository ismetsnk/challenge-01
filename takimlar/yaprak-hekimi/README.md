# Yaprak Hekimi: Domates Yaprağı Hastalık Teşhisi

Kameraya gösterilen domates yaprağında 7 hastalığı ve sağlıklı yaprağı, T3 Gemstone O1'in C7x/MMA yapay zekâ hızlandırıcısında internetsiz ayırt eden, kararını yaprağın neresine bakarak verdiğini ısı haritasıyla gösteren ve tanımadığı görüntüde "emin değilim" diyen uç yapay zekâ uygulaması.

![Canlı arayüz](docs/arayuz.jpg)

*Canlı arayüz. Ekran görüntüsü geliştirme sırasında bilgisayarda alındı (işlemci satırında "yalnız CPU" yazar); girdi test setinden bir fotoğraftır.*

## Problem ve kullanım senaryosu

Türkiye dünyanın en büyük domates üreticilerinden biridir; erken yanıklık, geç yanıklık, septorya, yaprak küfü,
bakteriyel leke ve viral hastalıklar (TYLCV, mozaik) seralarda ve tarlada ciddi verim kaybına yol açar. Hastalığın
erken ve doğru teşhisi, yanlış ya da gereksiz ilaçlamayı önler. Ancak üreticinin her zaman bir ziraat mühendisine
erişimi yoktur.

Yaprak Hekimi, sera ya da tarlada elde tutulan veya sabit bir kameraya gösterilen yaprağı anında sınıflandırır.
Uçta (kartta) çalışmanın gerekçeleri:

- **İnternet yok:** Seralarda ve kırsal tarlalarda mobil bağlantı zayıftır; teşhis buluta bağımlı olmamalıdır.
- **Gecikme ve maliyet:** Her kare için buluta görüntü göndermek hem yavaş hem pahalıdır; kart kareleri
  yerinde işler.
- **Veri gizliliği:** Üreticinin tarla görüntüleri dışarı çıkmaz.
- **Düşük güç:** Tek kartla bir sera robotuna, ilaçlama aracına ya da sabit bir izleme direğine takılabilir.

Uygulamanın üç ayırt edici yanı:

1. **Ana metrik gerçek tarla fotoğraflarından.** Bu alandaki modeller çoğunlukla düz arka planlı laboratuvar
   görüntüleriyle ölçülür ve %98'in üzerinde sonuç bildirir. Aynı model tarlada çok daha düşük başarım gösterir.
   Burada iki sonuç ayrı ayrı verilir: laboratuvar 0,98, tarla 0,66 makro-F1. Ana metrik zor olandır.
2. **Yerini gösterir.** Isı haritası sonradan üretilen bir açıklama değildir; kararın kendisi bu haritanın
   ortalamasıdır. Ek çıkarım maliyeti yoktur.
3. **Bilmediğini söyler.** Model, domates yaprağı olmayan görüntülerde kararsız kalacak biçimde eğitildi. Eğitimde
   görmediği 166 başka bitki fotoğrafının %95'inde ve 300 genel sahnenin tamamında "emin değilim" der.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS).
- **Kamera:** USB UVC kamera (`/dev/video*`, MJPG 1280×720) ya da MIPI CSI Raspberry Pi Kamera V2 (IMX219,
  `--kaynak imx219`). Kamera yaprağa 15-30 cm uzaklıktan bakar; görüntünün ortasındaki kare bölge modele verilir
  ve ekranda çerçeveyle gösterilir.
- **Çıktı:** Kart üzerinde çalışan yerel web sayfası (aynı yerel ağdaki telefon/bilgisayar tarayıcısından
  `http://<kart-ip>:8765`), isteğe bağlı HDMI ekran ve video kaydı.
- Jüri değerlendirmesi `test-seti/` içindeki görüntülerle yapılır; kamera gerekmez.

Düzenek fotoğrafı demo çekimiyle birlikte `docs/` klasörüne eklenecektir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python ya da sistem paketi gerekmez (NumPy, OpenCV ve ONNX Runtime + TIDL referans ortamda hazırdır).
# Model (model/yaprak_hekimi.onnx) ve derlenmiş TIDL alt grafiği (model/artifacts/) repodadır; indirme yoktur.
git clone -b yaprak-hekimi https://github.com/ismetsnk/challenge-01.git && cd challenge-01

# Uygulamayı çalıştırma (kartta, root; hızlandırıcı root ister)
sudo su
source /opt/t3-edgeai-env
cd takimlar/yaprak-hekimi
python3 src/canli.py --kaynak /dev/video2 --web-port 8765      # USB kamera; sonucu http://<kart-ip>:8765 adresinde izleyin
python3 src/canli.py --kaynak imx219 --genislik 640 --yukseklik 480 --web-port 8765   # CSI kamera (önce gem-camera-setup)
python3 src/canli.py --kaynak test-seti/goruntuler --web-port 8765  # kamerasız deneme
python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json --cpu   # yalnız CPU karşılaştırması

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
cd ../.. && python3 olcum/calistir.py --takim yaprak-hekimi
# Resmî ölçüm + hızlandırıcı/CPU karşılaştırması tek komutta (docs/kart_olcumu/ altına yazar)
bash takimlar/yaprak-hekimi/src/kart_olcumu.sh
```

CSI kamera için O1 dokümantasyonundaki adımlar: `uEnv.txt`'ye `k3-am67a-t3-gem-o1-csi0-imx219.dtbo` eklenir,
kart yeniden başlatılır, `sudo /usr/local/bin/gem-camera-setup` çalıştırılır ve sensör biçimi
`media-ctl -V '"imx219 5-0010":0[fmt:SRGGB8_1X8/640x480 field:none]'` ile ayarlanır.

**Uzaktan erişim kartında canlı çalışma** (karta kamera takılamadığında; forumda kabul edilen yöntem): telefon,
MJPEG yayınlayan bir kamera uygulamasıyla dizüstü bilgisayarla aynı yerel ağda yayın yapar. Dizüstünden açılan SSH
oturumu bu yayını karta, kartın web arayüzünü de dizüstüne taşır. Çıkarım yine kartın hızlandırıcısında yapılır.

```bash
# Dizüstünde (telefon yayını http://<telefon-ip>:8080/video adresinde)
ssh -p <port> -R 8080:<telefon-ip>:8080 -L 8765:localhost:8765 <kullanici>@<uzak-kart>
# Kartta (aynı SSH oturumunda)
sudo su
apt update && apt install -y t3-gem-o1-edgeai     # uzak kartlarda her oturumda gerekir; ardından `reboot` ve yeniden bağlanma
source /opt/t3-edgeai-env
python3 src/canli.py --kaynak http://localhost:8080/video --web-port 8765
# Dizüstü tarayıcısında: http://localhost:8765
```

## Model

- **Mimari:** RegNetX-1.6GF omurga (8,3 milyon parametre, ImageNet ön eğitimli) + 1×1 evrişim (8 sınıf) + küresel
  ortalama havuzlama. Girdi 1×3×288×288 RGB, 0-255. Çıktılar: `logit` (1×8) ve `harita` (1×8×9×9, sınıf ısı haritası).
  ImageNet normalizasyonu ağın ilk katmanı olan sabit 1×1 evrişimle yapılır; o da hızlandırıcıda çalışır. Ağ yalnızca
  Conv, Relu, Add, GlobalAveragePool ve Flatten içerir; bu işlemler TIDL'e uygun ve 8 bit nicemlemeye dayanıklı olduğu
  için seçildi (SE bloğu, swish ya da dikkat katmanı yoktur).
- **Model biçimi:** ONNX (opset 13, sabit şekil, onnxsim ile sadeleştirilmiş) + TIDL derleme çıktısı.
- **Model dosyaları:** `model/yaprak_hekimi.onnx`, `model/artifacts/` (16 bit TIDL alt grafiği, varsayılan),
  `model/artifacts_8bit/` (daha hızlı 8 bit yedek, `--artifacts model/artifacts_8bit`), `model/esik.json` (sıcaklık ve
  "emin değilim" eşiği).
- **Görev türü:** Görüntü sınıflandırma, 8 sınıf: `saglikli`, `bakteriyel_leke`, `erken_yaniklik`,
  `gec_yaniklik`, `yaprak_kufu`, `septorya_yaprak_lekesi`, `sari_yaprak_kivircikligi` (TYLCV), `mozaik_virusu`.
- **Başarım metriği ve gerekçesi:** **Tarla görüntülerinde makro-F1 (8 sınıf).** Sınıflar dengesizdir ve her
  hastalığın kaçırılması ya da başka bir hastalıkla karıştırılması üretici için aynı derecede maliyetlidir (yanlış ilaç).
  Makro-F1 her sınıfa eşit ağırlık verir. Yalnızca tarla görüntülerinden hesaplanır, çünkü uygulama tarlada
  kullanılacaktır. Laboratuvar makro-F1'i, doğruluk, top-2 doğruluk, sınıf başına F1 ve eşikte kabul oranı ek metriktir.
- **Eğitim verisi (5.644 domates görüntüsü + 1.900 "domates yaprağı değil" görüntüsü):**
  - *PlantDoc* (CC BY 4.0): 521 gerçek tarla/sera fotoğrafı.
  - *PlantVillage* (CC BY-SA 3.0): 5.123 laboratuvar görüntüsü (sınıf başına en çok 700).
  - *Dış görüntüler:* PlantDoc'un diğer bitkilerinden 900 fotoğraf ve COCO val2017'nin insan içermeyen 1.000 karesi.
    Bunlarda modelin çıktısı eşit dağılıma itilir (outlier exposure).
  - Etiketler veri setlerinin kendi etiketleridir. Veri setleri repoda paylaşılmaz; sayılar `docs/ek_veri_raporu.json`.
  - *Denenip elenen kaynaklar:* Tomatica (Endonezya, 1.849 görüntü) etiketleri PlantDoc ile uyuşmadığı için; iki sera
    seti (ad_sera, imtiaz) skoru yükseltmediği için kullanılmadı (`docs/veri_kaynagi_denemesi.json`).
- **Test verisi:** `test-seti/` 458 görüntü: 218 PlantDoc tarla fotoğrafı (ana metrik) ve 240 PlantVillage laboratuvar
  görüntüsü (`lab_` ile başlar, ek metrik). Orijinal yollar `test-seti/kaynaklar.csv`'dedir.
- **Sızıntı denetimi:** PlantDoc içindeki yakın kopyalar (dHash, Hamming ≤ 8) aynı kümede tutuldu; küme hiçbir zaman
  eğitim ile test arasında bölünmedi. Test görüntülerine dHash'te Hamming ≤ 8 ya da DINOv2 gömmesinde kosinüs ≥ 0,92
  yakınlıktaki eğitim görüntüleri atıldı.
- **Eğitim süreci:** Windows 11, NVIDIA RTX 3060 (12 GB), PyTorch 2.6, karma hassasiyet. 10 epok × 6.400 örnek,
  yığın 64, AdamW (omurga 5e-4, baş 2,5e-3), kosinüs, ağırlık üstel ortalaması. Her yığında sınıflar dengelenir ve PlantDoc'a
  PlantVillage'ın 4 katı ağırlık verilir. Artırma: kırpma, döndürme, ışık, beyaz dengesi, bulanıklık, gürültü,
  mixup/cutmix. Bir eğitim yaklaşık 5 dakika sürer.
  - **Bilgi damıtma:** DINOv2 ViT-B/14 öğretmen aynı veriyle eğitildi. Her tarla fotoğrafının yumuşak etiketi, o
    fotoğrafı görmemiş kat modelinden alındı. Öğretmen karta konmaz.
  - **Seçim yalnızca çapraz doğrulamayla yapıldı:** PlantDoc eğitim görüntülerinde küme bazlı 4 kat.

    | Koşu | Kat dışı tarla makro-F1 |
    |---|---|
    | RegNetX-1.6GF, damıtma yok | 0,653 |
    | **+ damıtma + dış görüntüler (seçilen)** | **0,680** |
    | + sera verisi | 0,675 |
    | + sera verisi, RegNetX-3.2GF @320 | 0,675 |
    | Öğretmen DINOv2 ViT-B/14 (86 milyon parametre) | 0,682 |

    Son üç küçük model arasındaki fark gürültü düzeyindedir; en az veriyle aynı sonucu veren en küçük ağ seçildi. Karttaki
    model, kendisinden yaklaşık 10 kat büyük öğretmenle aynı düzeydedir. Tavan büyük olasılıkla etiket gürültüsüdür:
    PlantDoc'taki yakın kopya kümelerinin 8'inde görüntülere farklı hastalık etiketleri verilmiştir.
  - **"Emin değilim" eşiği** kat dışı tahminlerden seçildi: kabul edilen kararlarda doğruluğu %80'e ulaştıran en düşük
    eşik (0,65; sıcaklık 0,54). Ayrıntı: `docs/esik_raporu.json`.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (`SOC=am67a`, kartın C7x yazılımı 11_00_00_00 ile
  uyumlu; `c7x_firmware_version=11_00_00_00`), ONNX Runtime `TIDLCompilationProvider`, `accuracy_level=1`, 40 PlantDoc
  eğitim görüntüsüyle kalibrasyon. Betik, derlenmiş ağın başlığını karttaki aygıt yazılımına karşı denetler.
  Derleyici x86 Ubuntu gerektirir: `training/tidl_derle_colab.ipynb` (betik: `training/tidl_derle.py`). Nicemleme
  seçeneği, test etiketlerine bakılmadan, float modelle aynı kararı verme oranına göre seçildi (tarla görüntüleri, x86'da
  TIDL öykünmesi; `docs/tidl_derleme_raporu.json`):

    | Derleme | Float ile aynı karar |
    |---|---|
    | **16 bit (seçilen)** | **%98,2** |
    | 8 bit, kanal başına (hızlı yedek) | %95,9 |
    | 8 bit, tensör başına (elendi) | %89,4 |

- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın **136 düğümünün 136'sı** (normalizasyon, omurga, baş, havuzlama) tek
  TIDL alt grafiği olarak C7x/MMA'ya atandı; CPU'da kalan katman yoktur. CPU'da yalnızca JPEG çözme, kırpma ve ölçekleme,
  softmax, ısı haritası çizimi ve web arayüzü çalışır. TIDL etkinleşmezse uygulama sessizce CPU'ya düşmez, hata verir.
- **Hazır model kullanıldıysa:** RegNetX-1.6GF (torchvision/timm `tv2_in1k`) ve öğretmen için DINOv2 ViT-B/14 başlangıç
  ağırlıkları; ikisi de bu veriyle ince ayarlandı.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde kartta alınacak sonuçlar kart ölçümünden sonra bu tabloya yazılacaktır.

| | Değer |
|---|---|
| Tarla makro-F1 (8 sınıf) | Kartta ölçülecek |
| FPS | Kartta ölçülecek |
| Gecikme ortalama / p95 (ms) | Kartta ölçülecek |

Bilgisayarda ölçüm (kart sonucu değildir). *Float:* `src/degerlendir.py --cpu`, ONNX Runtime CPU
(`docs/pc_cpu_sonuc.json`). *16 bit:* karta konan derlemenin x86'da TIDL öykünmesi (`docs/tidl_derleme_raporu.json`).
16 bit sonucu, resmî `olcum/calistir.py` ile de (Ubuntu 22.04, root, internetsiz, x86 öykünmesi) aynen elde edildi; öykünme
kartla aynı tamsayı hesabını taklit eder ama hız ölçümü değildir.

| | Tarla, float | Tarla, 16 bit | Laboratuvar, float | Laboratuvar, 16 bit |
|---|---|---|---|---|
| **Makro-F1** | **0,660** (%95 güven aralığı 0,59-0,72) | **0,656** | 0,983 | 0,979 |
| Doğruluk | %66,5 | %66,1 | %98,3 | |
| Top-2 doğruluk | %84,4 | | | |
| Eşikte kabul oranı | %59,6 | %55,0 | | |
| Kabul edilenlerde doğruluk | %79,2 | %80,8 | | |

Sınıf başına sonuçlar (float; `docs/pc_cpu_karisiklik.json`):

| Sınıf (tarla) | F1 | Sınıf (tarla) | F1 |
|---|---|---|---|
| Sağlıklı | 0,76 | Yaprak küfü | 0,62 |
| Bakteriyel leke | 0,48 | Septorya yaprak lekesi | 0,58 |
| Erken yanıklık | 0,67 | Sarı yaprak kıvırcıklığı | 0,85 |
| Geç yanıklık | 0,79 | Mozaik virüsü | 0,53 |

**Değerlendirme.** Test sonucu (0,660) çapraz doğrulamayla (0,680) uyumludur. En sık hata, bakteriyel leke ile
septoryanın karışmasıdır (30 bakteriyel leke fotoğrafının 13'ü septorya, 30 septorya fotoğrafının 5'i bakteriyel leke
bulundu): ikisi de küçük koyu lekelerle başlar. Arayüz bu yüzden ilk üç
olasılığı birlikte gösterir.

**Test setinin kullanım geçmişi.** Test seti iki kez ölçüldü: ilk sürüm (MobileNetV2 @224, 18 Aralık) 0,576, bu sürüm
0,660. İlk sürümün eğitiminde, dHash'in kaçırdığı ve test görüntülerine çok benzeyen 5 görüntü vardı; bu sürümde
çıkarıldı. Bu sürümün bütün ayarları ölçümden önce sabitlendi (`docs/kosu_karsilastirma.json`).

## Demo videosu

Demo videosu kartta canlı çekimden sonra eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): yarışma ve rakip analizi, veri hazırlama, eğitim, ONNX/TIDL derleme ve kart üstü uygulama
betiklerinin yazılmasında kodlama asistanı olarak kullanıldı. Tüm sonuçlar betikler çalıştırılarak üretildi.

## Takım ve lisans

- **Takım:** yaprak-hekimi
- **Takım Kaptanı:** ismetsnk
- **Üyeler:** ismetsnk
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - PlantDoc (Singh vd., 2020), [github.com/pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset), CC BY 4.0: test seti ve eğitimin bir bölümü.
  - PlantVillage (Hughes ve Salathé, 2015), [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), CC BY-SA 3.0: eğitim ve `test-seti/` içindeki 240 laboratuvar görüntüsü.
  - COCO val2017, [cocodataset.org](https://cocodataset.org): insan içermeyen 1.000 kare yalnızca eğitimde, 300 kare yalnızca red ölçümünde (repoda paylaşılmaz; açıklamalar CC BY 4.0, fotoğraflar Flickr lisanslı).
  - RegNetX-1.6GF ImageNet ağırlıkları, [torchvision](https://github.com/pytorch/vision) (BSD-3-Clause), [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0) üzerinden.
  - DINOv2 ViT-B/14, [github.com/facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), Apache-2.0: yalnızca eğitimde öğretmen ve benzerlik denetimi.
  - PyTorch (BSD-3-Clause), ONNX / ONNX Runtime (Apache-2.0 / MIT), onnxsim (Apache-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause).
  - TI edgeai-tidl-tools 11_00_06_00 (TI lisansı): yalnızca derleme için.
