"""Canlı uygulama: kameradan gelen görüntüde domates yaprağı hastalığını kart üzerinde teşhis eder.

Görüntünün ortasındaki kare bölge (ekranda çerçeveyle gösterilir) modele verilir. Son karelerin olasılıkları
üstel ortalamayla yumuşatılır; en yüksek olasılık güven eşiğinin (model/esik.json) altındaysa "emin değilim"
gösterilir. Çıkarım tamamen T3 Gemstone O1 üzerinde yapılır; internet gerekmez.

Sonuç üç yoldan izlenebilir:
  --web-port 8765   kart üzerinde çalışan yerel web sayfası (aynı yerel ağdaki bilgisayar/telefon tarayıcısından
                    http://<kart-ip>:8765). Görüntü ve Türkçe teşhis metni sayfada gösterilir.
  --ekran           karta bağlı HDMI ekranda OpenCV penceresi (masaüstü/X oturumu gerekir)
  --kaydet a.mp4    işaretlenmiş görüntüyü dosyaya yazar

Kaynaklar (--kaynak):
  /dev/video2 ya da 2      USB UVC kamera (V4L2, MJPG)
  imx219                   MIPI CSI Raspberry Pi Kamera V2 (GStreamer; önce gem-camera-setup, README'ye bakın)
  http://...               yerel ağdaki MJPEG akışı (ör. telefon kamera uygulaması)
  video.mp4 / klasör/      dosyadan deneme

Örnek (kartta, root):
  sudo su; source /opt/t3-edgeai-env
  python3 src/canli.py --kaynak /dev/video2 --web-port 8765
"""
import argparse
import collections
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Siniflandirici  # noqa: E402
from onisleme import SINIF_ADLARI, kirp_ve_olcekle, tensore  # noqa: E402

ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
RENK = {"saglikli": (60, 180, 60), "emin_degil": (0, 200, 255), "hastalik": (40, 40, 230)}


class MjpegOkuyucu:
    """Yalnız standart kütüphaneyle HTTP MJPEG akışı okur (OpenCV FFmpeg desteğine bağlı kalmamak için)."""

    def __init__(self, url):
        self.akis = urllib.request.urlopen(url, timeout=10)
        self.tampon = b""

    def read(self):
        while True:
            bas = self.tampon.find(b"\xff\xd8")
            son = self.tampon.find(b"\xff\xd9", bas + 2) if bas >= 0 else -1
            if bas >= 0 and son >= 0:
                jpg, self.tampon = self.tampon[bas:son + 2], self.tampon[son + 2:]
                kare = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                return kare is not None, kare
            parca = self.akis.read(16384)
            if not parca:
                return False, None
            self.tampon += parca
            if len(self.tampon) > 8_000_000:
                self.tampon = self.tampon[-1_000_000:]

    def release(self):
        self.akis.close()


class KlasorOkuyucu:
    def __init__(self, klasor, bekle=1.0):
        self.yollar = sorted(p for p in Path(klasor).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        self.i, self.bekle, self.son = 0, bekle, 0.0

    def read(self):
        if not self.yollar:
            return False, None
        yol = self.yollar[self.i % len(self.yollar)]
        if time.time() - self.son >= self.bekle:
            self.i += 1
            self.son = time.time()
        return True, cv2.imread(str(yol))

    def release(self):
        pass


def kaynak_ac(kaynak: str, genislik: int, yukseklik: int):
    if kaynak.startswith(("http://", "https://")):
        return MjpegOkuyucu(kaynak)
    if os.path.isdir(kaynak):
        return KlasorOkuyucu(kaynak)
    if kaynak == "imx219":
        hat = ("v4l2src device=/dev/video-imx219-cam0 io-mode=dmabuf ! "
               f"video/x-bayer, width={genislik}, height={yukseklik}, format=rggb ! "
               "bayer2rgb ! videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1 sync=false")
        cap = cv2.VideoCapture(hat, cv2.CAP_GSTREAMER)
    elif kaynak.isdigit() or kaynak.startswith("/dev/video"):
        cap = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        raise SystemExit(f"kaynak açılamadı: {kaynak}")
    return cap


class Durum:
    def __init__(self):
        self.kilit = threading.Lock()
        self.jpg = None
        self.bilgi = {}


def web_sunucusu(durum: Durum, port: int):
    sayfa = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>Yaprak Hekimi</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:0;padding:12px;text-align:center}
img{max-width:100%;border-radius:8px}#t{font-size:2em;font-weight:700;margin:.4em 0}
#d{opacity:.8}table{margin:8px auto;border-collapse:collapse}td{padding:2px 10px;text-align:left}</style>
<h2>Yaprak Hekimi · T3 Gemstone O1</h2><img src="/akis.mjpg"><div id="t">-</div><div id="d"></div><table id="o"></table>
<script>
async function g(){try{const r=await fetch('/durum.json');const d=await r.json();
const t=document.getElementById('t');t.textContent=d.emin?d.etiket:'Emin değilim ('+d.etiket+'?)';
t.style.color=d.emin?(d.sinif==='saglikli'?'#4c4':'#f55'):'#fc0';
document.getElementById('d').textContent='Güven %'+(100*d.guven).toFixed(1)+' · '+d.saglayici+' · model '+d.model_ms.toFixed(1)+' ms · '+d.fps.toFixed(1)+' kare/sn';
document.getElementById('o').innerHTML=d.ilk3.map(x=>'<tr><td>'+x[0]+'</td><td>%'+(100*x[1]).toFixed(1)+'</td></tr>').join('');}catch(e){}}
setInterval(g,300);</script></html>""".encode("utf-8")

    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(sayfa)
            elif self.path == "/durum.json":
                with durum.kilit:
                    veri = json.dumps(durum.bilgi, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(veri)
            elif self.path == "/akis.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.end_headers()
                try:
                    while True:
                        with durum.kilit:
                            jpg = durum.jpg
                        if jpg:
                            self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.05)
                except OSError:  # istemci bağlantıyı kapattı
                    pass
            else:
                self.send_error(404)

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"web arayüzü: http://<kart-ip>:{port}")


def ciz(kare, kutu, sinif, olas, emin, siniflar, saglayici, model_ms, fps):
    x0, y0, x1, y1 = kutu
    renk = RENK["emin_degil"] if not emin else RENK["saglikli" if sinif == "saglikli" else "hastalik"]
    cv2.rectangle(kare, (x0, y0), (x1, y1), renk, 3)
    etiket = SINIF_ADLARI[sinif] if emin else f"Emin degilim ({SINIF_ADLARI[sinif]}?)"
    metin = f"{etiket.translate(ASCII)}  %{100 * olas.max():.0f}"
    cv2.rectangle(kare, (0, 0), (kare.shape[1], 70), (0, 0, 0), -1)
    cv2.putText(kare, metin, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, renk, 2, cv2.LINE_AA)
    alt = f"{saglayici} | model {model_ms:.1f} ms | {fps:.1f} kare/sn | T3 Gemstone O1"
    cv2.putText(kare, alt, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    return kare


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak", default="/dev/video2")
    p.add_argument("--genislik", type=int, default=1280)
    p.add_argument("--yukseklik", type=int, default=720)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--web-port", type=int, default=0)
    p.add_argument("--ekran", action="store_true")
    p.add_argument("--kaydet", type=Path)
    p.add_argument("--yumusatma", type=float, default=0.5, help="üstel ortalama katsayısı (0: yumuşatma yok)")
    p.add_argument("--kutu-orani", type=float, default=0.8, help="modele verilen orta kare bölgenin kısa kenara oranı")
    a = p.parse_args()

    siniflar = (Path(__file__).resolve().parents[1] / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").split()
    model = Siniflandirici("cpu" if a.cpu else "tidl")
    cap = kaynak_ac(a.kaynak, a.genislik, a.yukseklik)
    durum = Durum()
    if a.web_port:
        web_sunucusu(durum, a.web_port)
    yazici = None
    ortalama = None
    sureler = collections.deque(maxlen=30)
    print(f"başladı: {model.saglayici}, kaynak {a.kaynak}. Durdurmak için Ctrl+C.")
    try:
        while True:
            t0 = time.perf_counter()
            ok, kare = cap.read()
            if not ok or kare is None:
                if isinstance(cap, cv2.VideoCapture) and not a.kaynak.startswith("/dev") and not a.kaynak.isdigit():
                    break
                time.sleep(0.01)
                continue
            h, w = kare.shape[:2]
            kenar = int(min(h, w) * a.kutu_orani)
            x0, y0 = (w - kenar) // 2, (h - kenar) // 2
            bolge = kare[y0:y0 + kenar, x0:x0 + kenar]
            x = tensore(kirp_ve_olcekle(bolge))
            t1 = time.perf_counter()
            olas = model.olasilik(model.logit(x))
            model_ms = (time.perf_counter() - t1) * 1000
            ortalama = olas if ortalama is None or a.yumusatma <= 0 else a.yumusatma * ortalama + (1 - a.yumusatma) * olas
            i = int(ortalama.argmax())
            emin = bool(ortalama[i] >= model.guven_esigi)
            sureler.append(time.perf_counter() - t0)
            fps = len(sureler) / sum(sureler)
            ciz(kare, (x0, y0, x0 + kenar, y0 + kenar), siniflar[i], ortalama, emin, siniflar, model.saglayici,
                model_ms, fps)
            if a.web_port:
                ok_j, jpg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 80])
                sira = np.argsort(-ortalama)[:3]
                with durum.kilit:
                    durum.jpg = jpg.tobytes() if ok_j else durum.jpg
                    durum.bilgi = {"sinif": siniflar[i], "etiket": SINIF_ADLARI[siniflar[i]], "emin": emin,
                                   "guven": float(ortalama[i]), "saglayici": model.saglayici, "model_ms": model_ms,
                                   "fps": fps, "ilk3": [[SINIF_ADLARI[siniflar[j]], float(ortalama[j])] for j in sira]}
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
        cap.release()
        if yazici is not None:
            yazici.release()
        if a.ekran:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
