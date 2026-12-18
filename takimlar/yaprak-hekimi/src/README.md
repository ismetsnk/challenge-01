# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3-GEM-O1'de yapılır; kurulumdan sonra internet gerekmez.

| Dosya | İş |
|---|---|
| `onisleme.py` | Ortak ön işleme: kısa kenar 256, ortadan 224×224 kırpma, RGB 0-255 tensör. Eğitim doğrulaması, TIDL kalibrasyonu, değerlendirme ve canlı uygulama aynı işlevi kullanır. |
| `cikarim.py` | ONNX Runtime oturumu: TIDL hızlandırıcısı (`model/artifacts/`) ya da yalnız CPU; sıcaklık ölçekleme ve güven eşiği. TIDL etkinleşmezse sessizce CPU'ya düşmek yerine hata verir. |
| `degerlendir.py` | `test-seti/` üzerinde makro-F1, doğruluk, sınıf başına F1, gecikme; `sonuc.json`, `karisiklik.json`, `tahminler.csv` yazar. `--cpu` ile hızlandırıcısız karşılaştırma. |
| `canli.py` | Kameradan (USB, CSI IMX219, yerel ağ MJPEG akışı, video ya da klasör) canlı teşhis; yerel web arayüzü, HDMI ekran ve video kaydı. |
