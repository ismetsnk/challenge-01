"""Canlı uygulama: kameradaki domates yaprağının hastalığını kart üzerinde teşhis eder ve yerini gösterir.

- Görüntünün ortasındaki kare bölge (çerçeve) modele verilir. Model tek çıkarımda hem sınıfı hem de hastalığın
  yapraktaki yerini gösteren ısı haritasını üretir.
- Son karelerin olasılıkları üstel ortalamayla yumuşatılır. En yüksek olasılık güven eşiğinin (model/esik.json)
  altındaysa uygulama tahmin yürütmek yerine "Emin değilim" der.
- Aynı karar art arda KARARLI_KARE karede sürerse teşhis geçmişine yazılır (--gunluk ile CSV'ye de).
- Kamera ayrı bir iş parçacığında okunur; çıkarım her zaman en yeni kareyle yapılır, gecikme birikmez.

Çıkarımın tamamı T3 Gemstone O1 üzerindedir; internet gerekmez. Arayüz kartın kendi içindeki web sunucusundan
gelir (dış bağlantı, harici yazı tipi ya da kütüphane yoktur): http://<kart-ip>:8765

Kaynaklar (--kaynak):
  /dev/video2 ya da 2      USB UVC kamera (V4L2, MJPG)
  imx219                   MIPI CSI Raspberry Pi Kamera V2 (önce gem-camera-setup, README'ye bakın)
  http://...               yerel ağdaki/SSH tünelindeki MJPEG akışı (ör. telefon kamera uygulaması)
  video.mp4 / klasör/      dosyadan deneme

Örnek (kartta, root):
  sudo su; source /opt/t3-edgeai-env
  python3 src/canli.py --kaynak /dev/video2 --web-port 8765
"""
import argparse
import collections
import csv
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

KLASOR = Path(__file__).resolve().parent
sys.path.insert(0, str(KLASOR))
from cikarim import ARTIFACTS, Siniflandirici  # noqa: E402
from onisleme import PAY, SINIF_ADLARI, tensore  # noqa: E402

KARARLI_KARE = 12
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
RENK = {"saglikli": (90, 190, 70), "emin_degil": (0, 190, 255), "hastalik": (60, 60, 235)}


class MjpegOkuyucu:
    """Yalnız standart kütüphaneyle HTTP MJPEG akışı okur (OpenCV'nin FFmpeg desteğine bağlı kalmamak için)."""

    def __init__(self, url):
        self.akis = urllib.request.urlopen(url, timeout=10)
        self.tampon = b""

    def read(self):
        while True:
            bas = self.tampon.find(b"\xff\xd8")
            son = self.tampon.find(b"\xff\xd9", bas + 2) if bas >= 0 else -1
            if son >= 0:
                jpg, self.tampon = self.tampon[bas:son + 2], self.tampon[son + 2:]
                kare = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                return kare is not None, kare
            parca = self.akis.read(32768)
            if not parca:
                return False, None
            self.tampon = (self.tampon + parca)[-8_000_000:]

    def release(self):
        self.akis.close()


class KlasorOkuyucu:
    def __init__(self, klasor, sure):
        self.yollar = sorted(p for p in Path(klasor).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not self.yollar:
            raise SystemExit(f"klasörde görüntü yok: {klasor}")
        self.sure, self.bas, self.son_i, self.kare = sure, time.time(), -1, None

    def read(self):
        i = int((time.time() - self.bas) / self.sure) % len(self.yollar)
        if i != self.son_i:
            self.kare, self.son_i = cv2.imdecode(np.fromfile(str(self.yollar[i]), np.uint8), cv2.IMREAD_COLOR), i
        time.sleep(1 / 30)
        return self.kare is not None, None if self.kare is None else self.kare.copy()

    def release(self):
        pass


def kaynak_ac(kaynak: str, genislik: int, yukseklik: int, sure: float):
    if kaynak.startswith(("http://", "https://")):
        return MjpegOkuyucu(kaynak)
    if os.path.isdir(kaynak):
        return KlasorOkuyucu(kaynak, sure)
    if kaynak == "imx219":
        cap = cv2.VideoCapture("v4l2src device=/dev/video-imx219-cam0 io-mode=dmabuf ! "
                               f"video/x-bayer, width={genislik}, height={yukseklik}, format=rggb ! bayer2rgb ! videoconvert ! "
                               "video/x-raw, format=BGR ! appsink drop=true max-buffers=1 sync=false", cv2.CAP_GSTREAMER)
    elif kaynak.isdigit() or kaynak.startswith("/dev/video"):
        cap = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    else:
        cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        raise SystemExit(f"kaynak açılamadı: {kaynak}")
    return cap


class EnYeniKare(threading.Thread):
    """Kaynağı sürekli okur, yalnızca en yeni kareyi tutar."""

    def __init__(self, cap, dosya_mi):
        super().__init__(daemon=True)
        self.cap, self.dosya_mi = cap, dosya_mi
        self.kosul, self.kare, self.no, self.bitti = threading.Condition(), None, 0, False

    def run(self):
        hata = 0
        while not self.bitti:
            try:
                ok, kare = self.cap.read()
            except OSError:
                ok, kare = False, None
            if not ok:
                hata += 1
                if self.dosya_mi or hata > 100:
                    break
                time.sleep(0.05)
                continue
            hata = 0
            with self.kosul:
                self.kare, self.no = kare, self.no + 1
                self.kosul.notify_all()
            if self.dosya_mi:
                time.sleep(1 / 30)
        with self.kosul:
            self.bitti = True
            self.kosul.notify_all()

    def al(self, son_no):
        with self.kosul:
            self.kosul.wait_for(lambda: self.no != son_no or self.bitti, timeout=5)
            return (None, son_no) if self.no == son_no else (self.kare, self.no)


class Durum:
    def __init__(self):
        self.kilit = threading.Lock()
        self.jpg, self.kare_no, self.bilgi = None, 0, {}
        self.isi = True


def web_sunucusu(durum: Durum, port: int):
    sayfa = (KLASOR / "arayuz.html").read_bytes()

    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def gonder(self, tur, veri):
            self.send_response(200)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(len(veri)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(veri)

        def do_GET(self):
            try:
                if self.path == "/":
                    self.gonder("text/html; charset=utf-8", sayfa)
                elif self.path == "/durum.json":
                    with durum.kilit:
                        veri = json.dumps(durum.bilgi, ensure_ascii=False).encode("utf-8")
                    self.gonder("application/json; charset=utf-8", veri)
                elif self.path in ("/isi/ac", "/isi/kapat"):
                    durum.isi = self.path.endswith("ac")
                    self.gonder("text/plain", b"ok")
                elif self.path == "/akis.mjpg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                    self.end_headers()
                    son = -1
                    while True:
                        with durum.kilit:
                            jpg, no = durum.jpg, durum.kare_no
                        if jpg is not None and no != son:
                            son = no
                            self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.02)
                else:
                    self.send_error(404)
            except OSError:  # istemci bağlantıyı kapattı
                pass

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
    sunucu.daemon_threads = True
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"web arayüzü: http://<kart-ip>:{port}", flush=True)


def isi_bindir(bolge: np.ndarray, harita: np.ndarray, guc: float = 0.5) -> np.ndarray:
    """Sınıf haritasını (h x w) bölgenin üstüne yarı saydam çizer; yalnızca sınıf lehine olan yerler boyanır."""
    h = np.clip(harita, 0, None)
    if h.max() <= 1e-6:
        return bolge
    h = cv2.resize((h / h.max()).astype(np.float32), (bolge.shape[1], bolge.shape[0]), interpolation=cv2.INTER_CUBIC)
    h = np.clip(h, 0, 1)
    renkli = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    a = (np.clip((h - 0.35) / 0.65, 0, 1) * guc)[..., None]
    return (bolge * (1 - a) + renkli * a).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak", default="/dev/video2")
    p.add_argument("--genislik", type=int, default=1280)
    p.add_argument("--yukseklik", type=int, default=720)
    p.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine yalnız CPU (karşılaştırma)")
    p.add_argument("--artifacts", type=Path, default=ARTIFACTS, help="TIDL derlemesi (hızlı yedek: model/artifacts_8bit)")
    p.add_argument("--web-port", type=int, default=8765, help="0: web arayüzü kapalı")
    p.add_argument("--ekran", action="store_true", help="HDMI ekranda OpenCV penceresi")
    p.add_argument("--kaydet", type=Path, help="işaretli görüntüyü videoya yaz")
    p.add_argument("--gunluk", type=Path, help="kararlı teşhisleri CSV'ye yaz")
    p.add_argument("--yumusatma", type=float, default=0.7, help="üstel ortalama katsayısı (0: yumuşatma yok)")
    p.add_argument("--klasor-sure", type=float, default=3.0, help="klasör kaynağında görüntü başına saniye")
    p.add_argument("--sure", type=float, default=0, help="bu kadar saniye sonra dur (0: sınırsız)")
    a = p.parse_args()

    siniflar = (KLASOR.parent / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").split()
    bilgi = json.loads((KLASOR / "bilgi.json").read_text(encoding="utf-8"))
    model = Siniflandirici("cpu" if a.cpu else "tidl", artifacts=a.artifacts)
    cap = kaynak_ac(a.kaynak, a.genislik, a.yukseklik, a.klasor_sure)
    dosya_mi = os.path.isfile(a.kaynak)
    okuyucu = EnYeniKare(cap, dosya_mi)
    okuyucu.start()
    durum = Durum()
    if a.web_port:
        web_sunucusu(durum, a.web_port)

    yazici = kayit_boyutu = None
    ort_p = ort_h = None
    zamanlar, model_sureleri = collections.deque(maxlen=40), collections.deque(maxlen=40)
    gecmis, ardisik, son_karar, son_yazilan = collections.deque(maxlen=8), 0, None, None
    no, toplam, basla = 0, 0, time.time()
    print(f"başladı: {model.saglayici}, girdi {model.boy}x{model.boy}, kaynak {a.kaynak}. Durdurmak için Ctrl+C.", flush=True)
    try:
        while not (a.sure and time.time() - basla > a.sure):
            kare, no = okuyucu.al(no)
            if kare is None:
                if okuyucu.bitti:
                    break
                continue
            h, w = kare.shape[:2]
            k = max(1, round(min(h, w) * PAY))
            y0, x0 = (h - k) // 2, (w - k) // 2
            bolge = kare[y0:y0 + k, x0:x0 + k]
            x = tensore(cv2.resize(bolge, (model.boy, model.boy), interpolation=cv2.INTER_AREA if k > model.boy else cv2.INTER_LINEAR))
            t = time.perf_counter()
            logit, harita = model.calistir(x)
            model_sureleri.append((time.perf_counter() - t) * 1000)
            olas = model.olasilik(logit)
            y = a.yumusatma
            ort_p = olas if ort_p is None else y * ort_p + (1 - y) * olas
            ort_h = harita if ort_h is None else y * ort_h + (1 - y) * harita
            i = int(ort_p.argmax())
            sinif, emin = siniflar[i], bool(ort_p[i] >= model.guven_esigi)
            zamanlar.append(time.perf_counter())
            fps = (len(zamanlar) - 1) / max(1e-6, zamanlar[-1] - zamanlar[0]) if len(zamanlar) > 1 else 0.0
            model_ms = float(np.mean(model_sureleri))
            toplam += 1

            karar = sinif if emin else None
            ardisik = ardisik + 1 if karar == son_karar else 1
            son_karar = karar
            if karar is None and ardisik >= KARARLI_KARE:
                son_yazilan = None  # yaprak çekildi; aynı hastalık yeniden gelirse tekrar yazılsın
            if karar and ardisik == KARARLI_KARE and karar != son_yazilan:
                son_yazilan = karar
                satir = {"saat": time.strftime("%H:%M:%S"), "sinif": sinif, "etiket": SINIF_ADLARI[sinif], "guven": float(ort_p[i])}
                gecmis.appendleft(satir)
                if a.gunluk:
                    yeni = not a.gunluk.exists()
                    with a.gunluk.open("a", newline="", encoding="utf-8") as f:
                        yz = csv.writer(f)
                        if yeni:
                            yz.writerow(["tarih", "sinif", "guven"])
                        yz.writerow([time.strftime("%Y-%m-%d ") + satir["saat"], sinif, f"{satir['guven']:.3f}"])

            renk = RENK["emin_degil" if not emin else "saglikli" if sinif == "saglikli" else "hastalik"]
            if durum.isi and emin and sinif != "saglikli":
                kare[y0:y0 + k, x0:x0 + k] = isi_bindir(bolge, ort_h[i])
            kal = max(2, k // 160)
            cv2.rectangle(kare, (x0, y0), (x0 + k - 1, y0 + k - 1), renk, kal)

            if a.web_port:
                g = kare if max(h, w) <= 960 else cv2.resize(kare, (round(w * 960 / max(h, w)), round(h * 960 / max(h, w))), interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 80])
                sira = np.argsort(-ort_p)[:3]
                with durum.kilit:
                    if ok:
                        durum.jpg, durum.kare_no = jpg.tobytes(), durum.kare_no + 1
                    durum.bilgi = {"sinif": sinif, "etiket": SINIF_ADLARI[sinif], "emin": emin, "guven": float(ort_p[i]),
                                   "esik": model.guven_esigi, "saglayici": model.saglayici, "model_ms": model_ms, "fps": fps,
                                   "boy": model.boy, "kare": toplam, "isi": durum.isi, "bilgi": bilgi[sinif],
                                   "ilk3": [[SINIF_ADLARI[siniflar[j]], float(ort_p[j])] for j in sira], "gecmis": list(gecmis)}
            if a.kaydet or a.ekran:
                s = max(0.5, w / 1280)
                metin = f"{SINIF_ADLARI[sinif]} %{100 * ort_p[i]:.0f}" if emin else f"Emin değilim ({SINIF_ADLARI[sinif]}?)"
                cv2.rectangle(kare, (0, 0), (w, int(76 * s)), (20, 20, 20), -1)
                cv2.putText(kare, metin.translate(ASCII), (int(14 * s), int(36 * s)), cv2.FONT_HERSHEY_SIMPLEX, s, renk, max(1, int(2 * s)), cv2.LINE_AA)
                cv2.putText(kare, f"{model.saglayici} | model {model_ms:.1f} ms | {fps:.1f} kare/sn | T3 Gemstone O1", (int(14 * s), int(64 * s)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (220, 220, 220), 1, cv2.LINE_AA)
            if a.kaydet:
                if yazici is None:
                    kayit_boyutu = (w, h)
                    yazici = cv2.VideoWriter(str(a.kaydet), cv2.VideoWriter_fourcc(*"mp4v"), 15, kayit_boyutu)
                yazici.write(kare if (w, h) == kayit_boyutu else cv2.resize(kare, kayit_boyutu))
            if a.ekran:
                cv2.imshow("Yaprak Hekimi", kare)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        okuyucu.bitti = True
        okuyucu.join(timeout=2)
        cap.release()
        if yazici is not None:
            yazici.release()
        if a.ekran:
            cv2.destroyAllWindows()
    if toplam:
        print(f"bitti: {toplam} kare, ortalama model süresi {np.mean(model_sureleri):.2f} ms, {fps:.1f} kare/sn ({model.saglayici})")


if __name__ == "__main__":
    main()
