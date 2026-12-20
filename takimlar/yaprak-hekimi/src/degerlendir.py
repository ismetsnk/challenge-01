"""Modeli test-seti/ üzerinde çalıştırıp sonuc.json yazar (olcum/README.md biçimi).

Ana metrik: 8 sınıflı makro-F1. Sınıflar dengesizdir ve her hastalığın kaçırılması aynı derecede önemlidir;
makro-F1 her sınıfa eşit ağırlık verir ve çoğunluk sınıfını iyi bilen bir modeli ödüllendirmez.
Test seti iki gruptan oluşur. ANA METRİK yalnızca zor olan TARLA grubundan (218 PlantDoc fotoğrafı: gerçek arka plan,
ışık ve birden çok yaprak) hesaplanır. Dosya adı "lab_" ile başlayan LABORATUVAR grubu (PlantVillage, düz arka plan)
yalnızca ek metriktir; laboratuvar-tarla farkı gizlenmesin diye iki sonuç karıştırılmaz.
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
from cikarim import ARTIFACTS, Siniflandirici  # noqa: E402
from onisleme import oku  # noqa: E402

ISINMA = 10


def sinif_f1(m):
    tp = np.diag(m).astype(float)
    payda = m.sum(0) + m.sum(1)
    return np.divide(2 * tp, payda, out=np.zeros(len(m)), where=payda > 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine yalnız ARM/x86 CPU")
    p.add_argument("--artifacts", type=Path, default=ARTIFACTS, help="TIDL derlemesi (hızlı yedek: model/artifacts_8bit)")
    p.add_argument("--ornek", type=int, default=0, help="eşit aralıkla seçilmiş bu kadar görüntü (yalnız hız karşılaştırması için)")
    a = p.parse_args()

    siniflar = [s.strip() for s in (a.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    ornekler = []
    for i, s in enumerate(siniflar):
        ornekler += [(y, i) for y in sorted((a.test_seti / "goruntuler" / s).glob("*")) if y.suffix.lower() in (".jpg", ".png")]
    if a.ornek and a.ornek < len(ornekler):
        ornekler = [ornekler[i] for i in np.linspace(0, len(ornekler) - 1, a.ornek).astype(int)]
    if not ornekler:
        raise SystemExit("test-seti/goruntuler/ boş")

    model = Siniflandirici("cpu" if a.cpu else "tidl", artifacts=a.artifacts)
    x0 = model.hazirla(oku(ornekler[0][0]))
    for _ in range(ISINMA):
        model.calistir(x0)

    k = len(siniflar)
    # karışıklık matrisleri; satır: gerçek, sütun: tahmin
    gruplar = {"tarla": np.zeros((k, k), np.int64), "laboratuvar": np.zeros((k, k), np.int64)}
    model_ms, uctan_uca_ms, satirlar = [], [], []
    top2, kabul, kabul_dogru = 0, 0, 0
    for yol, etiket in ornekler:
        t0 = time.perf_counter()
        x = model.hazirla(oku(yol))
        t1 = time.perf_counter()
        logit, _ = model.calistir(x)
        t2 = time.perf_counter()
        model_ms.append((t2 - t1) * 1000)
        uctan_uca_ms.append((t2 - t0) * 1000)
        olas = model.olasilik(logit)
        sira = np.argsort(-olas)
        tahmin = int(sira[0])
        grup = "laboratuvar" if yol.name.startswith("lab_") else "tarla"
        tarla = grup == "tarla"
        gruplar[grup][etiket, tahmin] += 1
        top2 += int(tarla and etiket in sira[:2])
        emin = bool(olas[tahmin] >= model.guven_esigi)
        kabul += int(tarla and emin)
        kabul_dogru += int(tarla and emin and tahmin == etiket)
        satirlar.append([str(yol.relative_to(a.test_seti)).replace("\\", "/"), siniflar[etiket], siniflar[tahmin],
                         f"{olas[tahmin]:.4f}", int(emin)])

    karisiklik = gruplar["tarla"]
    tp = np.diag(karisiklik)
    f1 = sinif_f1(karisiklik)
    grup_metrik = {}
    for ad, m_ in gruplar.items():
        if m_.sum():
            var = m_.sum(1) > 0  # grupta örneği olan sınıflar
            grup_metrik[f"makro_f1_{ad}"] = round(float(sinif_f1(m_)[var].mean()), 4)
            grup_metrik[f"dogruluk_{ad}"] = round(float(np.trace(m_) / m_.sum()), 4)
            grup_metrik[f"ornek_{ad}"] = int(m_.sum())
    n = int(karisiklik.sum())
    m = np.array(model_ms)
    u = np.array(uctan_uca_ms)
    sonuc = {
        "metrik_adi": "makro-F1 (8 sınıf, tarla görüntüleri)",
        "metrik_degeri": round(float(f1.mean()), 4),
        "fps": round(float(1000 / m.mean()), 1),
        "gecikme_ort_ms": round(float(m.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(m, 95)), 2),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": {
            "dogruluk": round(float(tp.sum() / n), 4),
            "top2_dogruluk": round(top2 / n, 4),
            **grup_metrik,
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
        json.dumps({"siniflar": siniflar, "satir_gercek_sutun_tahmin": {ad: m_.tolist() for ad, m_ in gruplar.items()}}, ensure_ascii=False),
        encoding="utf-8")
    with open(a.sonuc.parent / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "gercek", "tahmin", "olasilik", "emin"])
        w.writerows(satirlar)
    print(f"{model.saglayici}: {json.dumps(sonuc, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
