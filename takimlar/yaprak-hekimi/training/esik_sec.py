"""Sıcaklığı ve "emin değilim" eşiğini seçer, TIDL kalibrasyon karelerini yazar. test-seti/ OKUNMAZ.

Sıcaklık: PlantDoc kat dışı logitlerinde (egit.py cd; her görüntünün logiti onu görmemiş modelden) log kaybını en aza
indiren değer. Eşik: aynı tahminlerde, kabul edilen kararların doğruluğu --hedef değerine (%80) ulaşan EN DÜŞÜK eşik.
Dış görüntülerin (domates yaprağı olmayan) ne kadarının bu eşikle geri çevrildiği, eğitimde kullanılmayan dış
görüntülerde son modelle ölçülür ve yalnızca raporlanır; eşiği etkilemez.

Kullanım:
  python training/esik_sec.py --calisma <calisma>/v3 --cd C2_damitma_dis_seraSiz --son son
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "training"))
sys.path.insert(0, str(TAKIM / "src"))
from egit import Dis, K, Veri, auroc, makro_f1, tahmin_ham  # noqa: E402
from model_tanimi import YaprakHekimi  # noqa: E402
from onisleme import oku  # noqa: E402


def softmax(z):
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calisma", type=Path, required=True)
    p.add_argument("--cd", required=True, help="seçilen çapraz doğrulama koşusunun adı")
    p.add_argument("--son", required=True, help="son modelin koşu adı")
    p.add_argument("--kaynaklar", nargs="*", default=["plantdoc", "plantvillage"])
    p.add_argument("--hedef", type=float, default=0.80)
    p.add_argument("--kalibrasyon-sinif-basina", type=int, default=5)
    a = p.parse_args()

    v = Veri(a.calisma / "onbellek_v2.npz", a.kaynaklar)
    d = np.load(a.calisma / a.cd / "kat_disi.npz")
    g = d["gorulen"]
    L, y = d["logit"][g], v.ynp[g]
    adaylar = np.round(np.arange(0.3, 3.0, 0.01), 2)
    kayip = [-np.log(softmax(L / T)[np.arange(len(y)), y] + 1e-9).mean() for T in adaylar]
    T = float(adaylar[int(np.argmin(kayip))])
    P = softmax(L / T)
    guven, dogru = P.max(1), P.argmax(1) == y
    egri = [(e, float((guven >= e).mean()), float(dogru[guven >= e].mean())) for e in np.round(np.arange(0.2, 0.96, 0.01), 2)]
    esik, kabul, dog = next(s for s in egri if s[2] >= a.hedef)

    dis = Dis(a.calisma / "dis.npz")
    durum = torch.load(a.calisma / a.son / "model.pt", map_location="cpu")
    m = YaprakHekimi(durum["omurga"], K, on_egitimli=False)
    m.load_state_dict(durum["model"])
    Pd = softmax(tahmin_ham(m.cuda(), dis.Gt, dis.orant, durum["boy"]).numpy() / T).max(1)
    nb = dis.bitki_test
    rapor = {
        "secilen_cd_kosusu": a.cd, "kat_disi_ornek": int(g.sum()),
        "kat_disi_makro_f1": round(makro_f1(y, P.argmax(1)), 4), "kat_disi_dogruluk": round(float(dogru.mean()), 4),
        "kat_disi_top2_dogruluk": round(float(np.mean([e in s for e, s in zip(y, np.argsort(-P, 1)[:, :2])])), 4),
        "sicaklik": T, "guven_esigi": float(esik), "hedef_dogruluk": a.hedef,
        "kat_disi_kabul_orani": round(kabul, 4), "kat_disi_kabul_edilenlerde_dogruluk": round(dog, 4),
        "geri_cevrilen_diger_bitki": round(float((Pd[:nb] < esik).mean()), 4), "diger_bitki_ornek": int(nb),
        "geri_cevrilen_genel_goruntu": round(float((Pd[nb:] < esik).mean()), 4), "genel_goruntu_ornek": int(len(Pd) - nb),
        "egri_esik_kabul_dogruluk": [[float(e), round(k, 3), round(q, 3)] for e, k, q in egri[::5]],
    }
    (TAKIM / "model" / "esik.json").write_text(json.dumps({
        "sicaklik": T, "guven_esigi": float(esik),
        "aciklama": "softmax(logit / sicaklik) en yüksek olasılığı guven_esigi'nin altında kalan karar 'emin değilim' "
                    "olarak gösterilir. Değerler yalnızca eğitim verisinin kat dışı tahminlerinden seçildi (training/esik_sec.py)."},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (TAKIM / "docs" / "esik_raporu.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: x for k, x in rapor.items() if not k.startswith("egri")}, ensure_ascii=False, indent=1))

    # Kalibrasyon kareleri: temizlenmiş PlantDoc eğitim görüntülerinden sınıf başına eşit sayıda
    siniflar = (TAKIM / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").split()
    hedef = TAKIM / "training" / "kalibrasyon"
    hedef.mkdir(exist_ok=True)
    for e in hedef.glob("*.jpg"):
        e.unlink()
    rng = np.random.default_rng(20261220)
    for c, s in enumerate(siniflar):
        ids = rng.permutation(np.where((v.kaynak == "plantdoc") & (v.ynp == c))[0])[:a.kalibrasyon_sinif_basina]
        for i, j in enumerate(ids):
            im = oku(v.yol[j])
            o = 512 / max(im.shape[:2])
            if o < 1:
                im = cv2.resize(im, None, fx=o, fy=o, interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(hedef / f"kal_{s}_{i + 1}.jpg"))
    print("kalibrasyon karesi:", len(list(hedef.glob("*.jpg"))))


if __name__ == "__main__":
    main()
