"""İkinci sürümün verisi: ek sera/tarla setlerini ekler, sızıntıyı denetler, laboratuvar testini ayırır.

veri_hazirla.py'nin ayırdığı 218 PlantDoc (tarla) test görüntüsü DEĞİŞMEZ; bu betik onlara dokunmaz.

Ek kaynaklar (CC BY 4.0): ad_sera (Abu Dabi ticari serası, 4 sınıf), imtiaz (Bangladeş tarlaları; numaralı
sınıflardan yalnızca görüntüden kesin olarak doğrulanan "sağlıklı" kullanılır).
Denenip ELENEN kaynak: tomatica (Endonezya, 1.849 görüntü). Kendi bölgesinde 5 katlı doğrulamada bile makro-F1
0,45, bölgeler arasında 0,21-0,25 çıktı; etiketleri PlantDoc ile uyuşmuyor (docs/veri_kaynagi_denemesi.json).

Sızıntı denetimi iki ayrı yöntemle yapılır: 64 bit dHash (Hamming <= 8) ve DINOv2 gömme benzerliği (kosinüs >=
KOSINUS_ESIGI). İkisinden birine takılan eğitim görüntüsü atılır.

Dış görüntüler (domates yaprağı olmayan; yalnız eğitimde ve red ölçümünde): PlantDoc'un diğer bitkileri ve COCO
val2017'nin insan içermeyen kareleri. Model bunlarda "emin değilim" demeyi öğrenir.

Çıktılar: <calisma>/onbellek_v2.npz, <calisma>/dis.npz, test-seti/goruntuler/*/lab_*.jpg, test-seti/kaynaklar.csv,
docs/ek_veri_raporu.json

Kullanım:
  python training/ek_veri.py --bolme <calisma>/bolme.json --ek <ek klasörü> --dis <dış klasörü> --calisma <calisma>
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "training"))
from veri_hazirla import SINIFLAR, dhash, hamming_matrisi, jpg_yaz, oku, uzun_kenar  # noqa: E402

TOHUM = 20261220
BOY = 352
DHASH_ESIGI = 8
KOSINUS_ESIGI = 0.92       # eğitim/test sızıntısı
KUME_ESIGI = 0.90          # aynı yaprağın ardışık çekimleri
LAB_TEST = 30              # sınıf başına PlantVillage test görüntüsü
PV_UST_SINIR = 700         # sınıf başına PlantVillage (laboratuvar) görüntüsü

AD_SERA = {"bakteriyel": "bakteriyel_leke", "erken": "erken_yaniklik", "saglikli": "saglikli", "mozaik": "mozaik_virusu"}


def kaynaklari_topla(ek: Path):
    liste = [(y, s, "ad_sera") for k, s in AD_SERA.items() for y in sorted((ek / "ad_sera" / k).glob("*.jpg"))]
    return liste + [(y, "saglikli", "imtiaz") for y in sorted((ek / "imtiaz" / "2").glob("*.jpg"))]


def kucult(g):
    return cv2.cvtColor(cv2.resize(g, (BOY, BOY), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).transpose(2, 0, 1)


@torch.no_grad()
def gomme(goruntuler: np.ndarray) -> torch.Tensor:
    import timm
    ag = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).cuda().eval()
    ort = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
    cikti = []
    for i in range(0, len(goruntuler), 128):
        x = torch.from_numpy(goruntuler[i:i + 128]).cuda().float() / 255
        x = F.interpolate(x, size=224, mode="bilinear", antialias=True, align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            cikti.append(F.normalize(ag((x - ort) / std).float(), dim=1))
    return torch.cat(cikti)


def en_yakin(a, b):
    return torch.cat([(a[i:i + 1024] @ b.T).max(1).values for i in range(0, len(a), 1024)]).cpu().numpy()


def kumele(e: torch.Tensor, esik: float) -> np.ndarray:
    ata = np.arange(len(e))

    def bul(i):
        while ata[i] != i:
            ata[i] = ata[ata[i]]
            i = ata[i]
        return i

    for bas in range(0, len(e), 1024):
        for i, j in (e[bas:bas + 1024] @ e.T >= esik).nonzero().cpu().numpy():
            if bas + i < j:
                ata[bul(bas + i)] = bul(j)
    return np.array([bul(i) for i in range(len(e))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bolme", type=Path, required=True)
    p.add_argument("--ek", type=Path, required=True)
    p.add_argument("--dis", type=Path, required=True)
    p.add_argument("--calisma", type=Path, required=True)
    a = p.parse_args()
    rng = np.random.default_rng(TOHUM)

    # 1) Adaylar: ilk sürümün eğitim+doğrulama bölümü ve ek kaynaklar
    aday, pv = [], defaultdict(list)
    for b in json.loads(a.bolme.read_text(encoding="utf-8")):
        (aday if b["kaynak"] == "plantdoc" else pv[b["sinif"]]).append((Path(b["yol"]), b["sinif"], b["kaynak"]))
    kalan_pv = []
    for s in SINIFLAR:
        sec = rng.permutation(len(pv[s]))
        ust = min(PV_UST_SINIR, len(sec) - 150)  # az örnekli sınıfta da teste pay kalsın
        aday += [pv[s][i] for i in sec[:ust]]
        kalan_pv += [pv[s][i] for i in sec[ust:ust + 150]]
    aday += kaynaklari_topla(a.ek)

    def yukle(liste):
        G, et, kay, oran, hsh, yol = [], [], [], [], [], []
        for y, s, k in liste:
            g = oku(y)
            if g is None or min(g.shape[:2]) < 64:
                continue
            G.append(kucult(g)); et.append(SINIFLAR.index(s) if s else -1); kay.append(k)
            oran.append(g.shape[1] / g.shape[0]); hsh.append(dhash(g)); yol.append(str(y))
        return (np.stack(G), np.array(et), np.array(kay), np.array(oran, np.float32), np.array(hsh, dtype=np.uint64), np.array(yol))

    G, et, kay, oran, hsh, yol = yukle(aday)
    e = gomme(G)

    # 2) Sızıntı: sabit tarla testine benzeyen eğitim görüntüleri atılır
    T = [oku(y) for s in SINIFLAR for y in sorted((TAKIM / "test-seti" / "goruntuler" / s).glob(f"{s}_*.jpg"))]
    t_hash = np.array([dhash(g) for g in T], dtype=np.uint64)
    te = gomme(np.stack([kucult(g) for g in T]))
    kos = en_yakin(e, te)
    ham = np.concatenate([hamming_matrisi(hsh[i:i + 2000], t_hash).min(1) for i in range(0, len(hsh), 2000)])
    atilan = (kos >= KOSINUS_ESIGI) | (ham <= DHASH_ESIGI)
    tut = ~atilan

    # 3) Çapraz doğrulama kümeleri (aynı yaprağın kopyaları tek katta kalır)
    kume = kumele(e[torch.from_numpy(tut).cuda()], KUME_ESIGI)
    np.savez(a.calisma / "onbellek_v2.npz", G=G[tut], etiket=et[tut], kaynak=kay[tut], oran=oran[tut], kume=kume, yol=yol[tut])

    # 4) Laboratuvar testi: eğitimde olmayan ve hiçbir eğitim görüntüsüne benzemeyen PlantVillage görüntüleri
    LG, let, _, _, lh, lyol = yukle(kalan_pv)
    le = gomme(LG)
    uzak = en_yakin(le, e[torch.from_numpy(tut).cuda()]) < KOSINUS_ESIGI
    uzak &= np.concatenate([hamming_matrisi(lh[i:i + 2000], hsh[tut]).min(1) for i in range(0, len(lh), 2000)]) > DHASH_ESIGI
    for eski in (TAKIM / "test-seti" / "goruntuler").rglob("lab_*.jpg"):
        eski.unlink()
    kaynak_csv = TAKIM / "test-seti" / "kaynaklar.csv"
    satirlar = [r for r in csv.reader(kaynak_csv.open(encoding="utf-8")) if r and Path(r[0]).name.startswith(r[1] + "_")]
    satirlar = [["dosya", "sinif", "kaynak_yolu", "veri_seti"]] + [r[:3] + ["PlantDoc (CC BY 4.0)"] for r in satirlar]
    sayac = Counter()
    for i in rng.permutation(np.where(uzak)[0]):
        s = SINIFLAR[let[i]]
        if sayac[s] >= LAB_TEST:
            continue
        sayac[s] += 1
        ad = f"goruntuler/{s}/lab_{sayac[s]:03d}.jpg"
        jpg_yaz(TAKIM / "test-seti" / ad, uzun_kenar(oku(Path(lyol[i])), 512))
        satirlar.append([ad, s, "/".join(Path(lyol[i]).parts[-2:]), "PlantVillage (CC BY-SA 3.0)"])
    with kaynak_csv.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(satirlar)

    # 5) Dış görüntüler
    D = {}
    for ad in ("bitki_egitim", "genel_egitim", "bitki_test", "genel_test"):
        DG, _, _, do, _, _ = yukle([(y, None, ad) for y in sorted((a.dis / ad).glob("*.jpg"))])
        D["G_" + ad], D["oran_" + ad] = DG, do
    np.savez(a.calisma / "dis.npz", **D)

    def tablo(maske):
        return {k: {s: int(((kay == k) & maske & (et == i)).sum()) for i, s in enumerate(SINIFLAR) if ((kay == k) & maske & (et == i)).any()}
                for k in sorted(set(kay[maske]))}

    rapor = {"esikler": {"dhash": DHASH_ESIGI, "dinov2_kosinus": KOSINUS_ESIGI, "yaprak_kumesi_kosinus": KUME_ESIGI},
             "egitim": tablo(tut), "egitim_toplam": int(tut.sum()),
             "sizinti_nedeniyle_atilan": tablo(atilan) if atilan.any() else {}, "sizinti_toplam": int(atilan.sum()),
             "test_tarla_plantdoc": len(T), "test_laboratuvar_plantvillage": {s: sayac[s] for s in SINIFLAR},
             "egitime_benzedigi_icin_lab_testine_alinmayan": int((~uzak).sum()),
             "dis_goruntuler": {k[2:]: int(len(x)) for k, x in D.items() if k.startswith("G_")}}
    (TAKIM / "docs" / "ek_veri_raporu.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rapor, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
