"""Modeli test-seti/ üzerinde çalıştırıp sonuc.json yazar (olcum/README.md biçimi).

Ana metrik: 8 sınıflı makro-F1. Sınıflar dengesizdir ve her hastalığın kaçırılması aynı derecede önemlidir;
makro-F1 her sınıfa eşit ağırlık verir ve çoğunluk sınıfını iyi bilen bir modeli ödüllendirmez.
Ek metrikler: doğruluk, top-2 doğruluk, sınıf başına F1, "emin değilim" eşiğinde kabul oranı ve kabul edilenlerde
doğruluk, karışıklık matrisi (cikti/karisiklik.json) ve örnek bazında tahminler (cikti/tahminler.csv).

Süre: model çıkarımı (hazır tensörden logit'e) ve uçtan uca (diskten okuma + ön işleme + çıkarım) ayrı ölçülür;
fps ve gecikme alanları model çıkarımıdır.

Kullanım:
  python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json         (kartta, TIDL)
  python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json --cpu   (yalnız CPU)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Siniflandirici  # noqa: E402
from onisleme import hazirla, oku  # noqa: E402

ISINMA = 10


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine yalnız ARM/x86 CPU")
    a = p.parse_args()

    siniflar = [s.strip() for s in (a.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    ornekler = []
    for i, s in enumerate(siniflar):
        ornekler += [(y, i) for y in sorted((a.test_seti / "goruntuler" / s).glob("*")) if y.suffix.lower() in (".jpg", ".png")]
    if not ornekler:
        raise SystemExit("test-seti/goruntuler/ boş")

    model = Siniflandirici("cpu" if a.cpu else "tidl")
    x0 = hazirla(oku(ornekler[0][0]))
    for _ in range(ISINMA):
        model.logit(x0)

    k = len(siniflar)
    karisiklik = np.zeros((k, k), dtype=np.int64)  # satır: gerçek, sütun: tahmin
    model_ms, uctan_uca_ms, satirlar = [], [], []
    top2, kabul, kabul_dogru = 0, 0, 0
    for yol, etiket in ornekler:
        t0 = time.perf_counter()
        x = hazirla(oku(yol))
        t1 = time.perf_counter()
        logit = model.logit(x)
        t2 = time.perf_counter()
        model_ms.append((t2 - t1) * 1000)
        uctan_uca_ms.append((t2 - t0) * 1000)
        olas = model.olasilik(logit)
        sira = np.argsort(-olas)
        tahmin = int(sira[0])
        karisiklik[etiket, tahmin] += 1
        top2 += int(etiket in sira[:2])
        emin = bool(olas[tahmin] >= model.guven_esigi)
        kabul += int(emin)
        kabul_dogru += int(emin and tahmin == etiket)
        satirlar.append([str(yol.relative_to(a.test_seti)).replace("\\", "/"), siniflar[etiket], siniflar[tahmin],
                         f"{olas[tahmin]:.4f}", int(emin)])

    tp = np.diag(karisiklik).astype(float)
    fp = karisiklik.sum(0) - tp
    fn = karisiklik.sum(1) - tp
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(k), where=(2 * tp + fp + fn) > 0)
    n = len(ornekler)
    m = np.array(model_ms)
    u = np.array(uctan_uca_ms)
    sonuc = {
        "metrik_adi": "makro-F1 (8 sınıf)",
        "metrik_degeri": round(float(f1.mean()), 4),
        "fps": round(float(1000 / m.mean()), 1),
        "gecikme_ort_ms": round(float(m.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(m, 95)), 2),
        "ornek_sayisi": n,
        "ek_metrikler": {
            "dogruluk": round(float(tp.sum() / n), 4),
            "top2_dogruluk": round(top2 / n, 4),
            **{f"f1_{s}": round(float(f1[i]), 4) for i, s in enumerate(siniflar)},
            "guven_esigi": model.guven_esigi,
            "kabul_orani": round(kabul / n, 4),
            "kabul_edilenlerde_dogruluk": round(kabul_dogru / kabul, 4) if kabul else 0.0,
            "uctan_uca_gecikme_ort_ms": round(float(u.mean()), 2),
            "tidl_hizlandirici": 1 if model.saglayici == "TIDL" else 0,
        },
    }
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.sonuc.parent / "karisiklik.json").write_text(
        json.dumps({"siniflar": siniflar, "satir_gercek_sutun_tahmin": karisiklik.tolist()}, ensure_ascii=False),
        encoding="utf-8")
    with open(a.sonuc.parent / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "gercek", "tahmin", "olasilik", "emin"])
        w.writerows(satirlar)
    print(f"{model.saglayici}: {json.dumps(sonuc, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
