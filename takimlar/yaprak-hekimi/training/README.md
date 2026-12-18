# training/

Eğitim bilgisayarda (Windows 11, RTX 3060, Python 3.11, PyTorch 2.6 + CUDA 12.4), TIDL derlemesi Google Colab'da
(x86 Ubuntu 22.04, Python 3.10, TI edgeai-tidl-tools 11_00_06_00) yapıldı. Sıra:

```bash
# 1) Veri: PlantVillage domates (raw/color/Tomato___*) ve PlantDoc domates (train/ ve test/ altındaki Tomato*)
python training/veri_hazirla.py --plantvillage <PlantVillage>/raw/color --plantdoc <PlantDoc_domates> --calisma <calisma>
# 2) Eğitim (bolme.json'dan; test-seti/ okunmaz)
python training/egit.py --calisma <calisma> --epok 18
# 3) ONNX'e aktarma + PyTorch/ONNX karşılaştırması
python training/disa_aktar.py --agirlik <calisma>/model_en_iyi.pt --cikti model/yaprak_hekimi.onnx
# 4) TIDL derlemesi: tidl_derle_colab.ipynb (içinde training/tidl_derle.py çalışır)
```

| Dosya | İş |
|---|---|
| `veri_hazirla.py` | Sınıf eşlemesi, bozuk görüntü ayıklama, dHash ile yakın kopya kümeleri ve sızıntı denetimi, bölmeler, `test-seti/` ve `kalibrasyon/` yazımı, `docs/veri_raporu.json`. |
| `model_tanimi.py` | MobileNetV2 + modelin içinde normalizasyon (sabit 1×1 evrişim). |
| `egit.py` | Kaynak ve sınıf dengeli örnekleme, artırma, karma hassasiyet eğitimi, model seçimi, sıcaklık ölçekleme ve güven eşiği (`model/esik.json`, `docs/egitim_raporu.json`). |
| `disa_aktar.py` | ONNX (opset 13) dışa aktarım, onnxsim, PyTorch ile çıktı karşılaştırması. |
| `tidl_derle.py` | TIDLCompilationProvider ile 8/16 bit derleme, CPU ile TIDL öykünmesi karşılaştırması (`docs/tidl_derleme_raporu.json`). |
| `tidl_derle_colab.ipynb` | Derleme ortamını Colab'da kuran ve `tidl_derle.py`'yi çalıştıran defter. |
| `kalibrasyon/` | TIDL nicemleme kalibrasyonu için 40 PlantDoc eğitim görüntüsü (sınıf başına 5; test setinde yok). |

Eğitim verisi repoda paylaşılmaz; nitelikleri ana README'nin "Model" başlığında ve `docs/veri_raporu.json`'dadır.
