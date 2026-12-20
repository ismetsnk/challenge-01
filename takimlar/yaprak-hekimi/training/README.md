# training/

Eğitim bilgisayarda (Windows 11, RTX 3060 12 GB, Python 3.11, PyTorch 2.6 + CUDA 12.4), TIDL derlemesi x86 Ubuntu'da
(Python 3.10, TI edgeai-tidl-tools 11_00_06_00) yapılır. Sıra:

```bash
# 1) PlantDoc bölmesi ve 218 görüntülük tarla testi (dHash ile yakın kopya kümeleri)
python training/veri_hazirla.py --plantvillage <PlantVillage>/raw/color --plantdoc <PlantDoc_domates> --calisma <calisma>
# 2) İkinci sızıntı denetimi (DINOv2 benzerliği), laboratuvar testi, dış görüntüler, eğitim önbelleği
python training/ek_veri.py --bolme <calisma>/bolme.json --ek <ek> --dis <dis> --calisma <calisma>/v3
# 3) Öğretmen (DINOv2 ViT-B/14): her görüntünün yumuşak etiketi, onu GÖRMEMİŞ kat modelinden
python training/egit.py ogretmen --calisma <calisma>/v3 --ad ogretmen_b ...
# 4) Ayar seçimi: PlantDoc'ta küme bazlı 4 katlı çapraz doğrulama
python training/egit.py cd --calisma <calisma>/v3 --ad C2_damitma_dis_seraSiz --epok 10 --yumusak <yumusak.npz> \
    --dis-agirlik 0.5 --kaynaklar plantdoc plantvillage
# 5) Seçilen ayarla verinin tamamında son eğitim
python training/egit.py son --calisma <calisma>/v3 --ad son --epok 10 --yumusak <yumusak.npz> \
    --dis-agirlik 0.5 --kaynaklar plantdoc plantvillage
# 6) Sıcaklık, "emin değilim" eşiği (kat dışı tahminlerden) ve kalibrasyon kareleri
python training/esik_sec.py --calisma <calisma>/v3 --cd C2_damitma_dis_seraSiz --son son
# 7) ONNX'e aktarma + PyTorch/ONNX karşılaştırması
python training/disa_aktar.py --agirlik <calisma>/v3/son/model.pt
# 8) TIDL derlemesi: tidl_derle_colab.ipynb ("Tümünü çalıştır")
```

| Dosya | İş |
|---|---|
| `veri_hazirla.py` | Sınıf eşlemesi, bozuk görüntü ayıklama, dHash ile yakın kopya kümeleri, PlantDoc tarla testi (`docs/veri_raporu.json`). |
| `ek_veri.py` | dHash + DINOv2 ile sızıntı denetimi, laboratuvar testi, "domates yaprağı değil" görüntüleri, eğitim önbelleği (`docs/ek_veri_raporu.json`). |
| `model_tanimi.py` | RegNetX-1.6GF omurga, içine gömülü normalizasyon, ısı haritası üreten baş; DINOv2 öğretmen. |
| `egit.py` | Çapraz doğrulama, öğretmen, damıtma ve son eğitim. `test-seti/` hiçbir kipte okunmaz. |
| `esik_sec.py` | Sıcaklık ölçekleme ve güven eşiği (`model/esik.json`, `docs/esik_raporu.json`), `kalibrasyon/` kareleri. |
| `disa_aktar.py` | ONNX (opset 13) dışa aktarım, onnxsim, PyTorch ile çıktı karşılaştırması. |
| `tidl_derle.py` | TIDLCompilationProvider ile 8/16 bit derleme, CPU ile TIDL öykünmesinin uyumu (etiketsiz). |
| `tidl_derle_colab.ipynb` | Derleme ortamını kurup `tidl_derle.py`'yi 8 ve 16 bit için çalıştıran defter. |
| `kalibrasyon/` | TIDL nicemleme kalibrasyonu için 40 PlantDoc eğitim görüntüsü (sınıf başına 5; test setinde yok). |

Eğitim verisi repoda paylaşılmaz; nitelikleri ana README'nin "Model" başlığında ve `docs/` raporlarındadır.
