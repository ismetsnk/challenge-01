"""Eğitim, doğrulama ve test bölmelerini hazırlar; test-seti/ klasörünü ve kalibrasyon karelerini yazar.

Kaynaklar (yalnızca domates, 8 ortak sınıf):
  - PlantVillage (laboratuvar, düz arka plan): yalnızca eğitim ve doğrulamada kullanılır.
  - PlantDoc (tarla/internet, gerçek arka plan, CC BY 4.0): test seti tamamen buradan gelir.

Yapılanlar:
  1. Görüntüler okunur; açılamayan ya da kısa kenarı 64 pikselden küçük olanlar atılır.
  2. Her görüntünün 64 bitlik dHash'i hesaplanır. PlantDoc içinde Hamming uzaklığı <= ESIK_KOPYA olan
     görüntüler aynı kümeye konur; bir küme hiçbir zaman iki bölüme bölünmez (sızıntı olmaz).
  3. PlantDoc'un resmî test görüntüleri ve kümeleri teste gider. Her sınıf, en fazla 30 ya da sınıfın
     %35'i kadar test örneğine ulaşana dek PlantDoc eğitim kümelerinden tabakalı seçimle tamamlanır.
  4. Test görüntülerine Hamming uzaklığı <= ESIK_SIZINTI olan her PlantVillage görüntüsü eğitimden atılır.
  5. Kalan PlantDoc'un %15'i ve PlantVillage'ın %10'u doğrulamaya ayrılır.
  6. test-seti/ (Test Seti Biçimleri: sınıflandırma) ve training/kalibrasyon/ yazılır; bölme listesi
     ve rapor JSON olarak kaydedilir.

Kullanım:
  python training/veri_hazirla.py --plantvillage <PlantVillage>/raw/color --plantdoc <plantdoc_domates> \
      --calisma <çalışma klasörü>
"""
import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

TOHUM = 20261218
ESIK_KOPYA = 8
ESIK_SIZINTI = 6
TEST_UST_SINIR = 30
TEST_ORANI = 0.35
DOGRULAMA_ORANI_PD = 0.15
DOGRULAMA_ORANI_PV = 0.10

# Model sınıf sırası. test-seti/siniflar.txt de bu sırayla yazılır.
SINIFLAR = [
    "saglikli",
    "bakteriyel_leke",
    "erken_yaniklik",
    "gec_yaniklik",
    "yaprak_kufu",
    "septorya_yaprak_lekesi",
    "sari_yaprak_kivircikligi",
    "mozaik_virusu",
]
PLANTVILLAGE = {
    "Tomato___healthy": "saglikli",
    "Tomato___Bacterial_spot": "bakteriyel_leke",
    "Tomato___Early_blight": "erken_yaniklik",
    "Tomato___Late_blight": "gec_yaniklik",
    "Tomato___Leaf_Mold": "yaprak_kufu",
    "Tomato___Septoria_leaf_spot": "septorya_yaprak_lekesi",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "sari_yaprak_kivircikligi",
    "Tomato___Tomato_mosaic_virus": "mozaik_virusu",
}
PLANTDOC = {
    "Tomato leaf": "saglikli",
    "Tomato leaf bacterial spot": "bakteriyel_leke",
    "Tomato Early blight leaf": "erken_yaniklik",
    "Tomato leaf late blight": "gec_yaniklik",
    "Tomato mold leaf": "yaprak_kufu",
    "Tomato Septoria leaf spot": "septorya_yaprak_lekesi",
    "Tomato leaf yellow virus": "sari_yaprak_kivircikligi",
    "Tomato leaf mosaic virus": "mozaik_virusu",
}


def oku(yol: Path):
    """Windows'ta Unicode yolları da açabilmek için np.fromfile + imdecode."""
    try:
        veri = np.fromfile(str(yol), dtype=np.uint8)
        return cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None
    except OSError:
        return None


def dhash(bgr) -> int:
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kucuk = cv2.resize(gri, (9, 8), interpolation=cv2.INTER_AREA)
    bitler = (kucuk[:, 1:] > kucuk[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bitler) if b))


def hamming_matrisi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(a[:, None], b[None, :])
    return np.unpackbits(x.view(np.uint8).reshape(len(a), len(b), 8), axis=2).sum(axis=2)


def kisa_kenar(bgr, hedef: int):
    h, w = bgr.shape[:2]
    s = hedef / min(h, w)
    if s >= 1:
        return bgr
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def uzun_kenar(bgr, hedef: int):
    h, w = bgr.shape[:2]
    s = hedef / max(h, w)
    if s >= 1:
        return bgr
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def jpg_yaz(yol: Path, bgr, kalite: int = 92) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, kalite])
    if not ok:
        raise RuntimeError(f"yazılamadı: {yol}")
    buf.tofile(str(yol))


def topla(kok: Path, eslem: dict, kaynak: str, bolum_adi=None):
    kayitlar, atilan = [], Counter()
    for klasor, sinif in eslem.items():
        for yol in sorted((kok / klasor).glob("*")):
            if not yol.is_file():
                continue
            g = oku(yol)
            if g is None or min(g.shape[:2]) < 64:
                atilan[sinif] += 1
                continue
            kayitlar.append({"yol": str(yol), "sinif": sinif, "kaynak": kaynak,
                             "resmi_bolum": bolum_adi, "dhash": dhash(g),
                             "boyut": [int(g.shape[1]), int(g.shape[0])]})
    return kayitlar, atilan


def kumele(hashler: np.ndarray, esik: int) -> list:
    """Birleşim-bul ile yakın kopya kümeleri."""
    n = len(hashler)
    ata = list(range(n))

    def bul(i):
        while ata[i] != i:
            ata[i] = ata[ata[i]]
            i = ata[i]
        return i

    d = hamming_matrisi(hashler, hashler)
    for i, j in zip(*np.where(np.triu(d <= esik, k=1))):
        ata[bul(i)] = bul(j)
    return [bul(i) for i in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plantvillage", type=Path, required=True, help="PlantVillage raw/color klasörü")
    p.add_argument("--plantdoc", type=Path, required=True, help="train/ ve test/ içeren PlantDoc domates klasörü")
    p.add_argument("--calisma", type=Path, required=True, help="önbellek ve bölme listesinin yazılacağı klasör")
    p.add_argument("--takim", type=Path, default=Path(__file__).resolve().parents[1])
    a = p.parse_args()
    rnd = random.Random(TOHUM)

    pd_egitim, at1 = topla(a.plantdoc / "train", PLANTDOC, "plantdoc", "train")
    pd_test, at2 = topla(a.plantdoc / "test", PLANTDOC, "plantdoc", "test")
    pv, at3 = topla(a.plantvillage, PLANTVILLAGE, "plantvillage")
    pd = pd_egitim + pd_test
    print(f"PlantDoc: {len(pd)} görüntü (atılan {sum((at1 + at2).values())}); "
          f"PlantVillage: {len(pv)} (atılan {sum(at3.values())})")

    # 1) PlantDoc içi yakın kopya kümeleri
    pd_hash = np.array([k["dhash"] for k in pd], dtype=np.uint64)
    kume = kumele(pd_hash, ESIK_KOPYA)
    for k, c in zip(pd, kume):
        k["kume"] = int(c)
    kumeler = defaultdict(list)
    for i, k in enumerate(pd):
        kumeler[k["kume"]].append(i)
    karisik_kume = sum(1 for ids in kumeler.values() if len({pd[i]["sinif"] for i in ids}) > 1)

    # 2) Test: resmî test kümeleri + tabakalı tamamlama
    test_kumeleri = {pd[i]["kume"] for i in range(len(pd)) if pd[i]["resmi_bolum"] == "test"}
    sinif_toplam = Counter(k["sinif"] for k in pd)
    hedef = {s: min(TEST_UST_SINIR, round(TEST_ORANI * sinif_toplam[s])) for s in SINIFLAR}

    def test_sayisi():
        return Counter(pd[i]["sinif"] for c in test_kumeleri for i in kumeler[c])

    aday = [c for c in kumeler if c not in test_kumeleri]
    rnd.shuffle(aday)
    for c in aday:
        siniflar = Counter(pd[i]["sinif"] for i in kumeler[c])
        mevcut = test_sayisi()
        if all(mevcut[s] + n <= hedef[s] for s, n in siniflar.items()):
            test_kumeleri.add(c)

    # 3) Doğrulama (PlantDoc) ve eğitim
    kalan = [c for c in kumeler if c not in test_kumeleri]
    rnd.shuffle(kalan)
    dogrulama_kumeleri, dsay = set(), Counter()
    kalan_sinif = Counter(pd[i]["sinif"] for c in kalan for i in kumeler[c])
    for c in kalan:
        siniflar = Counter(pd[i]["sinif"] for i in kumeler[c])
        if all(dsay[s] + n <= round(DOGRULAMA_ORANI_PD * kalan_sinif[s]) for s, n in siniflar.items()):
            dogrulama_kumeleri.add(c)
            dsay.update(siniflar)
    for k in pd:
        k["bolum"] = ("test" if k["kume"] in test_kumeleri
                      else "dogrulama" if k["kume"] in dogrulama_kumeleri else "egitim")

    # 4) PlantVillage: test görüntülerine yakın olanları at, kalanını böl
    test_hash = np.array([k["dhash"] for k in pd if k["bolum"] == "test"], dtype=np.uint64)
    pv_hash = np.array([k["dhash"] for k in pv], dtype=np.uint64)
    sizinti = np.zeros(len(pv), dtype=bool)
    for bas in range(0, len(pv), 2000):
        sizinti[bas:bas + 2000] = (hamming_matrisi(pv_hash[bas:bas + 2000], test_hash) <= ESIK_SIZINTI).any(1)
    pv_sinif = defaultdict(list)
    for i, k in enumerate(pv):
        if sizinti[i]:
            k["bolum"] = "atildi_sizinti"
        else:
            pv_sinif[k["sinif"]].append(k)
    for s, liste in pv_sinif.items():
        rnd.shuffle(liste)
        n_dog = round(DOGRULAMA_ORANI_PV * len(liste))
        for j, k in enumerate(liste):
            k["bolum"] = "dogrulama" if j < n_dog else "egitim"

    # 5) Önbellek (PlantDoc görüntüleri büyük; kısa kenar 320'ye indirilir)
    onbellek = a.calisma / "onbellek"
    for k in pd:
        if k["bolum"] in ("egitim", "dogrulama"):
            hedef_yol = onbellek / k["sinif"] / f"pd_{Path(k['yol']).stem}.jpg"
            if not hedef_yol.exists():
                jpg_yaz(hedef_yol, kisa_kenar(oku(Path(k["yol"])), 320))
            k["onbellek"] = str(hedef_yol)

    # 6) test-seti/
    test_dizini = a.takim / "test-seti"
    goruntuler = test_dizini / "goruntuler"
    if goruntuler.exists():
        shutil.rmtree(goruntuler)
    (test_dizini / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
    test_kayit = sorted((k for k in pd if k["bolum"] == "test"), key=lambda k: (k["sinif"], k["yol"]))
    sayac = Counter()
    kaynak_satirlari = []
    for k in test_kayit:
        sayac[k["sinif"]] += 1
        ad = f"{k['sinif']}_{sayac[k['sinif']]:03d}.jpg"
        jpg_yaz(goruntuler / k["sinif"] / ad, uzun_kenar(oku(Path(k["yol"])), 512))
        orijinal = Path(k["yol"])
        kaynak_satirlari.append([f"goruntuler/{k['sinif']}/{ad}", k["sinif"],
                                 f"{k['resmi_bolum']}/{orijinal.parent.name}/{orijinal.name.split('_', 1)[1]}"])
    with open(test_dizini / "kaynaklar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "sinif", "plantdoc_kaynagi"])
        w.writerows(kaynak_satirlari)

    # 7) Kalibrasyon kareleri: yalnızca PlantDoc eğitim bölümünden, sınıf başına 5
    kal_dizini = a.takim / "training" / "kalibrasyon"
    if kal_dizini.exists():
        shutil.rmtree(kal_dizini)
    for s in SINIFLAR:
        secim = [k for k in pd if k["bolum"] == "egitim" and k["sinif"] == s]
        rnd.shuffle(secim)
        for j, k in enumerate(secim[:5]):
            jpg_yaz(kal_dizini / f"kal_{s}_{j + 1}.jpg", kisa_kenar(oku(Path(k["yol"])), 256), 90)

    # 8) Bölme listesi ve rapor
    tum = pd + pv
    bolme = [{"yol": k.get("onbellek", k["yol"]), "sinif": k["sinif"], "etiket": SINIFLAR.index(k["sinif"]),
              "kaynak": k["kaynak"], "bolum": k["bolum"]} for k in tum if k["bolum"] in ("egitim", "dogrulama")]
    a.calisma.mkdir(parents=True, exist_ok=True)
    (a.calisma / "bolme.json").write_text(json.dumps(bolme, ensure_ascii=False), encoding="utf-8")

    def tablo(kaynak):
        t = defaultdict(Counter)
        for k in tum:
            if k["kaynak"] == kaynak:
                t[k["bolum"]][k["sinif"]] += 1
        return {b: {s: c[s] for s in SINIFLAR} | {"toplam": sum(c.values())} for b, c in sorted(t.items())}

    rapor = {
        "siniflar": SINIFLAR,
        "tohum": TOHUM,
        "esikler": {"yakin_kopya_hamming": ESIK_KOPYA, "pv_test_sizinti_hamming": ESIK_SIZINTI},
        "atilan_okunamayan": {"plantdoc": sum((at1 + at2).values()), "plantvillage": sum(at3.values())},
        "plantdoc_yakin_kopya_kumeleri": {
            "kume_sayisi": len(kumeler), "goruntu_sayisi": len(pd),
            "birden_fazla_goruntulu_kume": sum(1 for v in kumeler.values() if len(v) > 1),
            "farkli_siniflar_iceren_kume": karisik_kume},
        "plantvillage_test_sizintisi_atilan": int(sizinti.sum()),
        "plantdoc": tablo("plantdoc"),
        "plantvillage": tablo("plantvillage"),
    }
    (a.takim / "docs" / "veri_raporu.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
