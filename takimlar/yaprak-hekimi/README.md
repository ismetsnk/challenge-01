# Yaprak Hekimi: Domates Yaprağı Hastalık Teşhisi

Kameradan gelen domates yaprağı görüntüsünde 7 hastalığı ve sağlıklı yaprağı, T3 Gemstone O1'in C7x/MMA yapay zekâ hızlandırıcısında internetsiz ve gerçek zamanlı ayırt eden, emin olmadığında "emin değilim" diyen uç yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

Türkiye dünyanın en büyük domates üreticilerinden biridir; erken yanıklık, geç yanıklık, septorya, yaprak küfü,
bakteriyel leke ve viral hastalıklar (TYLCV, mozaik) seralarda ve tarlada ciddi verim kaybına yol açar. Hastalığın
erken ve doğru teşhisi, yanlış ya da gereksiz ilaçlamayı önler. Ancak üreticinin her zaman bir ziraat mühendisine
erişimi yoktur.

Yaprak Hekimi, sera ya da tarlada elde tutulan veya sabit bir kameraya gösterilen yaprağı anında sınıflandırır.
Uçta (kartta) çalışmanın gerekçeleri:

- **İnternet yok:** Seralarda ve kırsal tarlalarda mobil bağlantı zayıftır; teşhis buluta bağımlı olmamalıdır.
- **Gecikme ve maliyet:** Her kare için buluta görüntü göndermek hem yavaş hem pahalıdır; kart saniyede onlarca
  kareyi yerinde işler.
- **Veri gizliliği:** Üreticinin tarla görüntüleri dışarı çıkmaz.
- **Düşük güç:** Tek kartla bir sera robotuna, ilaçlama aracına ya da sabit bir izleme direğine takılabilir.

Tarla görüntüleri laboratuvar görüntülerinden çok farklıdır (karmaşık arka plan, ışık, birden çok yaprak). Bu
yüzden test seti tamamen **gerçek tarla/sera fotoğraflarından** (PlantDoc) oluşur ve hiçbir test görüntüsü ya da
yakın kopyası eğitimde kullanılmaz.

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
sudo python3 olcum/calistir.py --takim yaprak-hekimi
```

CSI kamera için O1 dokümantasyonundaki adımlar: `uEnv.txt`'ye `k3-am67a-t3-gem-o1-csi0-imx219.dtbo` eklenir,
kart yeniden başlatılır, `sudo /usr/local/bin/gem-camera-setup` çalıştırılır ve sensör biçimi
`media-ctl -V '"imx219 5-0010":0[fmt:SRGGB8_1X8/640x480 field:none]'` ile ayarlanır.

**Uzaktan erişim kartında canlı çalışma** (karta kamera takılamadığında; forumda kabul edilen yöntem): telefon,
MJPEG yayınlayan bir kamera uygulamasıyla dizüstü bilgisayarla aynı yerel ağda yayın yapar. Dizüstünden açılan SSH
oturumu bu yayını karta, kartın web arayüzünü de dizüstüne taşır. Çıkarım yine kartın hızlandırıcısında yapılır.

```bash
# Dizüstünde (telefon yayını http://<telefon-ip>:8080/video adresinde)
ssh -R 8080:<telefon-ip>:8080 -L 8765:localhost:8765 <kullanici>@<uzak-kart>
# Kartta (aynı SSH oturumunda)
sudo su
apt install -y t3-gem-o1-edgeai     # uzak kartlarda her oturumda gerekebilir
source /opt/t3-edgeai-env
python3 src/canli.py --kaynak http://localhost:8080/video --web-port 8765
# Dizüstü tarayıcısında: http://localhost:8765
```

## Model

- **Mimari:** MobileNetV2 (ImageNet ön eğitimli, torchvision `IMAGENET1K_V2`), sınıflandırma başı
  Dropout(0,2) + Linear(1280→8). Girdi 1×3×224×224 RGB, 0-255. ImageNet normalizasyonu modelin ilk katmanı olan
  sabit (eğitilmeyen) derinlemesine 1×1 evrişimle yapılır; böylece normalizasyon da hızlandırıcıda çalışır.
  Ön işleme (`src/onisleme.py`): kısa kenar 256, ortadan 224×224 kırpma.
- **Model biçimi:** ONNX (opset 13, sabit şekil, onnxsim ile sadeleştirilmiş) + TIDL derleme çıktısı.
- **Model dosyaları:** `model/yaprak_hekimi.onnx`, `model/artifacts/` (TIDL alt grafiği), `model/esik.json`
  (sıcaklık ölçekleme ve "emin değilim" eşiği).
- **Görev türü:** Görüntü sınıflandırma, 8 sınıf: `saglikli`, `bakteriyel_leke`, `erken_yaniklik`,
  `gec_yaniklik`, `yaprak_kufu`, `septorya_yaprak_lekesi`, `sari_yaprak_kivircikligi` (TYLCV), `mozaik_virusu`.
- **Başarım metriği ve gerekçesi:** **Makro-F1 (8 sınıf).** Sınıflar dengesizdir ve her hastalığın kaçırılması
  ya da başka bir hastalıkla karıştırılması üretici için aynı derecede maliyetlidir (yanlış ilaç). Makro-F1 her sınıfa
  eşit ağırlık verir; çoğunluk sınıflarını iyi bilip az görülen hastalıkları kaçıran bir modeli doğruluk gibi
  ödüllendirmez. Ek olarak doğruluk, top-2 doğruluk, sınıf başına F1 ve "emin değilim" eşiğinde kabul oranı ile kabul
  edilenlerde doğruluk raporlanır.
- **Eğitim verisi:**
  - *PlantVillage* (domates, 8 sınıf, 15.080 görüntü; laboratuvarda düz arka planla çekilmiş, CC BY-SA 3.0):
    13.571 eğitim, 1.508 doğrulama. Test görüntülerine yakın kopya olan 1 görüntü eğitimden atıldı.
  - *PlantDoc* (domates, 8 sınıf; internetten toplanmış gerçek tarla/sera fotoğrafları, CC BY 4.0): 448 eğitim,
    78 doğrulama.
  - Etiketler veri setlerinin klasör etiketleridir; sınıf adları Türkçeye eşlendi (`training/veri_hazirla.py`).
    Veri setleri repoda paylaşılmaz; bölme ayrıntıları `docs/veri_raporu.json`'dadır.
- **Test verisi:** `test-seti/` 218 görüntü (Test Seti Biçimleri: sınıflandırma; `siniflar.txt` + sınıf klasörleri),
  tamamı PlantDoc tarla fotoğrafı: PlantDoc'un resmî test bölümü (69) ve resmî eğitim bölümünden ayrılmış
  149 görüntü. Ayırma kuralları (`training/veri_hazirla.py`):
  - Her görüntünün 64 bitlik dHash'i hesaplandı; PlantDoc içinde Hamming uzaklığı ≤ 8 olan yakın kopyalar aynı kümeye
    kondu ve bir küme hiçbir zaman eğitim ile test arasında bölünmedi (744 görüntüde 25 çoklu küme bulundu).
  - Test görüntülerine Hamming uzaklığı ≤ 6 olan PlantVillage görüntüleri eğitimden atıldı.
  - Görüntülerin orijinal PlantDoc yolları `test-seti/kaynaklar.csv`'dedir (CC BY 4.0 atfı).
  - Uzun kenar 512 piksele küçültüldü. Sınıf başına 19-30 örnek.
- **Eğitim süreci:** Windows 11, NVIDIA RTX 3060 (12 GB), PyTorch 2.6 + CUDA 12.4, karma hassasiyet (fp16).
  `training/egit.py --epok 24 --pd-payi 0.7`: epok başına 6.400 örnek, yığın 64, AdamW (omurga 4e-4, baş 2e-3,
  ağırlık çökmesi 1e-4), 1 epok ısınma + kosinüs, etiket yumuşatma 0,1. Her yığının yaklaşık %70'i PlantDoc,
  %30'u PlantVillage örneğidir ve her kaynak içinde sınıflar dengelenir; amaç modelin laboratuvarın düz arka
  planını ezberlemesini önlemektir. Artırma: rastgele boyutlu kırpma (ölçek 0,35-1), yatay/dikey çevirme, ±25°
  döndürme, renk oynatma, Gauss bulanıklığı. Bir koşu yaklaşık 13 dakika sürdü.
  - **Model seçimi yalnızca doğrulama bölümüyle yapıldı** (PlantDoc doğrulama makro-F1 + 0,25 × PlantVillage
    doğrulama makro-F1). İki koşu karşılaştırıldı: PlantDoc payı %50 (18 epok) ile doğrulama makro-F1 0,650;
    %70 (24 epok) ile 0,712. İkincisinin 8. epoğu seçildi (`docs/kosu_karsilastirma.json`). Test seti bu seçimden
    sonra yalnızca bir kez ölçüldü.
  - Eğitim sonunda doğrulama logitleriyle sıcaklık ölçekleme yapıldı (T = 0,572) ve PlantDoc doğrulamasında en
    güvensiz %25'lik dilimi ayıran "emin değilim" eşiği seçildi (0,64; `model/esik.json`).
    Kayıtlar: `docs/egitim_raporu.json`.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (`SOC=am67a`, kartın C7x yazılımı 11_00_00_00 ile
  uyumlu), ONNX Runtime `TIDLCompilationProvider`, 8 bit nicemleme, `accuracy_level=1`, 40 kalibrasyon karesi
  (yalnızca PlantDoc eğitim bölümünden, `training/kalibrasyon/`), 5 kalibrasyon iterasyonu. Derleme x86 Ubuntu
  22.04 gerektirdiği için `training/tidl_derle_colab.ipynb` defteriyle Google Colab'da yapılır; betik
  `training/tidl_derle.py`. Rapor: `docs/tidl_derleme_raporu.json`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın tamamı (normalizasyon evrişimi, MobileNetV2 omurgası, küresel
  ortalama havuzlama, tam bağlı katman) tek TIDL alt grafiği olarak C7x/MMA'da çalışacak şekilde tasarlandı; ağda
  TIDL'in desteklemediği bir katman yoktur. CPU'da yalnızca JPEG çözme, yeniden boyutlandırma/kırpma ve logitlerden
  softmax hesaplanır. Atanan düğüm sayısı derleme raporundadır.
- **Hazır model kullanıldıysa:** MobileNetV2 ImageNet ağırlıkları (torchvision, BSD-3-Clause) başlangıç noktası
  olarak kullanıldı; tüm ağ bu veriyle ince ayarlandı.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde kartta alınacak sonuçlar (`sonuc.json`) kart ölçümünden sonra bu
tabloya yazılacaktır.

| | Değer |
|---|---|
| Makro-F1 (8 sınıf) | Kartta ölçülecek |
| FPS | Kartta ölçülecek |
| Gecikme ortalama / p95 (ms) | Kartta ölçülecek |

Bilgisayarda ön ölçüm (kart sonucu değildir): aynı `src/degerlendir.py --cpu`, ONNX Runtime CPU (float32),
aynı 218 test görüntüsü (`docs/pc_cpu_sonuc.json`, `docs/pc_cpu_karisiklik.json`).

| | Değer |
|---|---|
| Makro-F1 (8 sınıf) | 0,576 |
| Doğruluk / top-2 doğruluk | %58,7 / %77,5 |
| "Emin değilim" eşiğinde (0,64) kabul oranı / kabul edilenlerde doğruluk | %82,1 / %62,0 |
| Sınıf F1: sağlıklı · bakteriyel leke · erken yanıklık · geç yanıklık | 0,76 · 0,20 · 0,53 · 0,80 |
| Sınıf F1: yaprak küfü · septorya · sarı yaprak kıvırcıklığı · mozaik virüsü | 0,58 · 0,57 · 0,77 · 0,40 |

**Değerlendirme.** Aynı modelin laboratuvar (PlantVillage) doğrulamasındaki makro-F1'i 0,96'dır; tarla
görüntülerinde 0,58'e düşmesi, bu alanda bilinen laboratuvar-tarla farkını dürüstçe gösterir. Bu yüzden metrik,
laboratuvar görüntüleriyle değil yalnızca tarla görüntüleriyle raporlanır. En sık karışıklık bakteriyel lekenin
septorya olarak tahmin edilmesidir (30 örnekten 15'i): iki hastalık da küçük koyu lekelerle başlar ve tarla
fotoğrafında ayırt etmesi zordur. Mozaik virüsü de yaprak küfü ve sarı yaprak kıvırcıklığıyla karışır. Doğru
hastalık örneklerin %77,5'inde modelin ilk iki tahmini arasındadır. Canlı uygulama ilk üç tahmini olasılıklarıyla
gösterir ve güveni düşük kararlarda "emin değilim" der.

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
  - PlantVillage (Hughes ve Salathé, 2015), [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), CC BY-SA 3.0: yalnızca eğitim ve doğrulama (repoda paylaşılmaz).
  - MobileNetV2 ImageNet ağırlıkları, [torchvision](https://github.com/pytorch/vision), BSD-3-Clause.
  - PyTorch (BSD-3-Clause), ONNX / ONNX Runtime (Apache-2.0 / MIT), onnxsim (Apache-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause).
  - TI edgeai-tidl-tools 11_00_06_00 (TI lisansı): yalnızca derleme için.
