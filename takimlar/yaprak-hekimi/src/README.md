# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3-GEM-O1'de yapılır; kurulumdan sonra internet gerekmez.

| Dosya | İş |
|---|---|
| `onisleme.py` | Ortak ön işleme: ortadan, kısa kenarın %95'i büyüklüğünde kare kırpma, model boyutuna ölçekleme, RGB 0-255 tensör. TIDL kalibrasyonu, değerlendirme ve canlı uygulama aynı işlevi kullanır; eğitimdeki doğrulama aynı geometriyi uygular. |
| `cikarim.py` | ONNX Runtime oturumu: TIDL hızlandırıcısı (`model/artifacts/`, 16 bit) ya da yalnız CPU; sıcaklık ölçekleme ve güven eşiği. TIDL etkinleşmezse sessizce CPU'ya düşmek yerine hata verir. |
| `degerlendir.py` | `test-seti/` üzerinde tarla makro-F1 (ana metrik), laboratuvar metrikleri, sınıf başına F1 ve gecikme; `sonuc.json`, `karisiklik.json`, `tahminler.csv` yazar. `--cpu` ile hızlandırıcısız karşılaştırma. |
| `canli.py` | Kameradan (USB, CSI IMX219, yerel ağ MJPEG akışı, video ya da klasör) canlı teşhis: ısı haritası, "emin değilim" kararı, teşhis geçmişi, video kaydı (`--kaydet`) ve günlük (`--gunluk`). |
| `arayuz.html`, `bilgi.json` | Kartın sunduğu web arayüzü (dış kaynak yüklemez) ve hastalık bilgileri. |
| `kart_olcumu.sh` | Kartta tek komutla resmî ölçüm + hızlandırıcı/CPU karşılaştırması + ortam bilgisi (`docs/kart_olcumu/`). |
