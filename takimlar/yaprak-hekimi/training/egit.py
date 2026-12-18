"""Yaprak Hekimi eğitimi (PyTorch, tek GPU).

- Veri: training/veri_hazirla.py'nin yazdığı bolme.json (PlantVillage + PlantDoc eğitim/doğrulama).
  Test seti (test-seti/) burada hiç okunmaz.
- Her yığın yaklaşık %50 PlantDoc (tarla) ve %50 PlantVillage (laboratuvar) örneği içerir; her kaynak içinde
  sınıflar dengelenir. Amaç, düz arka planlı laboratuvar görüntülerinin modele "arka plan ezberi"
  öğretmesini engellemek ve tarla koşullarına genellemektir.
- Artırma: rastgele boyutlu kırpma, yatay/dikey çevirme, döndürme, renk oynatma, bulanıklık.
- Model seçimi: doğrulama skoru = PlantDoc doğrulama makro-F1 + 0,25 × PlantVillage doğrulama makro-F1.
- Eğitim sonunda doğrulama logitleriyle sıcaklık ölçekleme (T) ve "emin değilim" güven eşiği seçilir.

Kullanım:
  python training/egit.py --calisma <çalışma klasörü> [--epok 14]
Çıktılar: <calisma>/model_en_iyi.pt, <calisma>/egitim_kaydi.json, model/esik.json, docs/egitim_raporu.json
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "src"))
sys.path.insert(0, str(TAKIM / "training"))
from model_tanimi import YaprakHekimi  # noqa: E402
from onisleme import GIRDI, hazirla, oku  # noqa: E402

TOHUM = 20261218


def makro_f1(gercek, tahmin, k):
    f1 = []
    for c in range(k):
        tp = np.sum((tahmin == c) & (gercek == c))
        fp = np.sum((tahmin == c) & (gercek != c))
        fn = np.sum((tahmin != c) & (gercek == c))
        if tp + fp + fn == 0:
            continue
        f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


class EgitimVerisi(Dataset):
    def __init__(self, kayitlar):
        self.kayitlar = kayitlar
        self.donusum = v2.Compose([
            v2.RandomResizedCrop(GIRDI, scale=(0.35, 1.0), ratio=(0.75, 1.333), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(25),
            v2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.04),
            v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        ])

    def __len__(self):
        return len(self.kayitlar)

    def __getitem__(self, i):
        k = self.kayitlar[i]
        bgr = oku(k["yol"])
        rgb = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)))
        x = self.donusum(rgb).float()  # 0-255 RGB, model kendi içinde normalize eder
        return x, k["etiket"]


class DogrulamaVerisi(Dataset):
    """Kartla aynı ön işleme: kısa kenar 256, ortadan 224 kırpma."""

    def __init__(self, kayitlar):
        self.kayitlar = kayitlar

    def __len__(self):
        return len(self.kayitlar)

    def __getitem__(self, i):
        k = self.kayitlar[i]
        return torch.from_numpy(hazirla(oku(k["yol"]))[0]), k["etiket"]


def ornekleyici(kayitlar, pd_payi: float, epok_boyu: int):
    sayim = {}
    for k in kayitlar:
        sayim[(k["kaynak"], k["etiket"])] = sayim.get((k["kaynak"], k["etiket"]), 0) + 1
    sinif_sayisi = {kay: len({e for (kk, e) in sayim if kk == kay}) for kay in ("plantdoc", "plantvillage")}
    agirlik = []
    for k in kayitlar:
        pay = pd_payi if k["kaynak"] == "plantdoc" else 1 - pd_payi
        agirlik.append(pay / (sinif_sayisi[k["kaynak"]] * sayim[(k["kaynak"], k["etiket"])]))
    return WeightedRandomSampler(agirlik, num_samples=epok_boyu, replacement=True)


@torch.no_grad()
def logitler(model, yukleyici, cihaz):
    model.eval()
    L, Y = [], []
    for x, y in yukleyici:
        with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
            L.append(model(x.to(cihaz, non_blocking=True)).float().cpu())
        Y.append(y)
    return torch.cat(L), torch.cat(Y)


def sicaklik_bul(L, Y):
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def kapanis():
        opt.zero_grad()
        kayip = F.cross_entropy(L / log_t.exp(), Y)
        kayip.backward()
        return kayip

    opt.step(kapanis)
    return float(log_t.exp())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calisma", type=Path, required=True)
    p.add_argument("--epok", type=int, default=14)
    p.add_argument("--yigin", type=int, default=64)
    p.add_argument("--epok-boyu", type=int, default=6400)
    p.add_argument("--pd-payi", type=float, default=0.5)
    p.add_argument("--lr-omurga", type=float, default=4e-4)
    p.add_argument("--lr-bas", type=float, default=2e-3)
    p.add_argument("--isci", type=int, default=6)
    p.add_argument("--red-orani", type=float, default=0.25, help="doğrulamada 'emin değilim' denecek en güvensiz pay")
    p.add_argument("--yalnizca-esik", action="store_true", help="eğitmeden, kayıtlı en iyi modelle eşiği yeniden seç")
    a = p.parse_args()

    random.seed(TOHUM); np.random.seed(TOHUM); torch.manual_seed(TOHUM)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    siniflar = (TAKIM / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").split()
    k = len(siniflar)
    bolme = json.loads((a.calisma / "bolme.json").read_text(encoding="utf-8"))
    egitim = [b for b in bolme if b["bolum"] == "egitim"]
    dog_pd = [b for b in bolme if b["bolum"] == "dogrulama" and b["kaynak"] == "plantdoc"]
    dog_pv = [b for b in bolme if b["bolum"] == "dogrulama" and b["kaynak"] == "plantvillage"]
    print(f"cihaz={cihaz} eğitim={len(egitim)} doğrulama PlantDoc={len(dog_pd)} PlantVillage={len(dog_pv)}")

    ortak = dict(num_workers=a.isci, pin_memory=True, persistent_workers=a.isci > 0)
    yuk_egitim = DataLoader(EgitimVerisi(egitim), batch_size=a.yigin, drop_last=True,
                            sampler=ornekleyici(egitim, a.pd_payi, a.epok_boyu), **ortak)
    yuk_pd = DataLoader(DogrulamaVerisi(dog_pd), batch_size=128, **ortak)
    yuk_pv = DataLoader(DogrulamaVerisi(dog_pv), batch_size=128, **ortak)

    model = YaprakHekimi(k).to(cihaz)
    opt = torch.optim.AdamW(model.parametre_gruplari(a.lr_omurga, a.lr_bas, 1e-4))
    adim_sayisi = a.epok * len(yuk_egitim)
    isinma = len(yuk_egitim)
    zamanlayici = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else 0.5 * (1 + math.cos(math.pi * (s - isinma) / (adim_sayisi - isinma))))
    olcek = torch.amp.GradScaler("cuda", enabled=cihaz == "cuda")
    kayip_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    kayit, en_iyi = [], -1.0
    if a.yalnizca_esik:
        onceki = a.calisma / "egitim_kaydi.json"
        kayit = json.loads(onceki.read_text(encoding="utf-8"))["epoklar"] if onceki.exists() else []
    for epok in range(1, 0 if a.yalnizca_esik else a.epok + 1):
        model.train()
        t0, toplam, n = time.time(), 0.0, 0
        for x, y in yuk_egitim:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
                kayip = kayip_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.step(opt)
            olcek.update()
            zamanlayici.step()
            toplam += float(kayip) * len(y)
            n += len(y)
        Lpd, Ypd = logitler(model, yuk_pd, cihaz)
        Lpv, Ypv = logitler(model, yuk_pv, cihaz)
        f1_pd = makro_f1(Ypd.numpy(), Lpd.argmax(1).numpy(), k)
        f1_pv = makro_f1(Ypv.numpy(), Lpv.argmax(1).numpy(), k)
        dog_pd_acc = float((Lpd.argmax(1) == Ypd).float().mean())
        skor = f1_pd + 0.25 * f1_pv
        satir = {"epok": epok, "egitim_kaybi": round(toplam / n, 4), "dog_pd_makro_f1": round(f1_pd, 4),
                 "dog_pd_dogruluk": round(dog_pd_acc, 4), "dog_pv_makro_f1": round(f1_pv, 4),
                 "skor": round(skor, 4), "sure_sn": round(time.time() - t0, 1)}
        kayit.append(satir)
        print(json.dumps(satir, ensure_ascii=False), flush=True)
        if skor > en_iyi:
            en_iyi = skor
            torch.save({"model": model.state_dict(), "siniflar": siniflar, "epok": epok}, a.calisma / "model_en_iyi.pt")

    # En iyi modelle sıcaklık ve güven eşiği
    durum = torch.load(a.calisma / "model_en_iyi.pt", map_location=cihaz)
    model.load_state_dict(durum["model"])
    Lpd, Ypd = logitler(model, yuk_pd, cihaz)
    Lpv, Ypv = logitler(model, yuk_pv, cihaz)
    T = sicaklik_bul(torch.cat([Lpd, Lpv]), torch.cat([Ypd, Ypv]))
    olasilik = F.softmax(Lpd / T, 1)
    guven, tahmin = olasilik.max(1)
    dogru = (tahmin == Ypd).numpy()
    guven = guven.numpy()
    # Eşik: PlantDoc doğrulamasında en güvensiz %25'lik dilim "emin değilim" sayılır.
    esik = float(round(float(np.quantile(guven, a.red_orani)), 3))
    kabul = guven >= esik
    esik_bilgi = {"sicaklik": round(T, 4), "guven_esigi": esik,
                  "aciklama": "Canlı uygulamada softmax(logit / sicaklik) en yüksek olasılığı guven_esigi'nin altında "
                              "kalan karar 'emin değilim' olarak gösterilir. Değerler yalnızca doğrulama bölümünden seçildi."}
    (TAKIM / "model" / "esik.json").write_text(json.dumps(esik_bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    rapor = {
        "en_iyi_epok": durum["epok"], "epoklar": kayit,
        "ayarlar": {k_: (str(v) if isinstance(v, Path) else v) for k_, v in vars(a).items() if k_ != "calisma"},
        "egitim_ornek_sayisi": len(egitim), "dogrulama_plantdoc": len(dog_pd), "dogrulama_plantvillage": len(dog_pv),
        "sicaklik": round(T, 4), "guven_esigi": esik,
        "dogrulama_pd_kabul_orani": round(float(kabul.mean()), 4),
        "dogrulama_pd_kabul_edilenlerde_dogruluk": round(float(dogru[kabul].mean()), 4) if kabul.any() else None,
        "gpu": torch.cuda.get_device_name(0) if cihaz == "cuda" else "cpu",
        "torch": torch.__version__,
    }
    (a.calisma / "egitim_kaydi.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    (TAKIM / "docs" / "egitim_raporu.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k_: rapor[k_] for k_ in ("en_iyi_epok", "sicaklik", "guven_esigi",
                                               "dogrulama_pd_kabul_orani",
                                               "dogrulama_pd_kabul_edilenlerde_dogruluk")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
