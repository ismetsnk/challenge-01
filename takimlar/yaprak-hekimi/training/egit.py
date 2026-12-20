"""Yaprak Hekimi eğitimi (PyTorch, tek GPU). Veri: ek_veri.py'nin yazdığı onbellek_v2.npz. test-seti/ OKUNMAZ.

Kipler:
  cd        PlantDoc üzerinde küme bazlı çapraz doğrulama: her katta PlantDoc'un 1/K'sı doğrulamaya ayrılır.
            Veri kaynakları, model, girdi boyutu ve ayarlar yalnızca bu skorlarla seçilir.
  ogretmen  DINOv2 öğretmenini çapraz doğrulamayla eğitir; her görüntünün yumuşak etiketini, o görüntüyü
            GÖRMEMİŞ kat modelinden yazar (kat dışı tahmin).
  son       Seçilen ayarla verinin tamamında eğitir (epok sayısı cd'den sabitlenir), kat dışı logitlerle
            sıcaklık ve "emin değilim" eşiğini seçer.

Görüntüler GPU belleğinde uint8 durur; kırpma, döndürme, çevirme ve renk artırmaları GPU'da yapılır.
Her yığında önce sınıf, sonra o sınıfı içeren kaynaklardan biri (KAYNAK_AGIRLIGI), sonra görüntü seçilir.
--dis-agirlik > 0 ise yığına domates yaprağı olmayan görüntüler de eklenir ve bunlarda modelin çıktısı eşit
dağılıma itilir (outlier exposure): model tanımadığı bir şeye güvenle hastalık demez.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "training"))
from model_tanimi import Ogretmen, YaprakHekimi  # noqa: E402

TOHUM = 20261220
K = 8
KAYNAK_AGIRLIGI = {"plantdoc": 4.0, "tomatica_gunungmanik": 1.0, "tomatica_samarang": 1.0, "ad_sera": 1.0,
                   "imtiaz": 1.0, "plantvillage": 1.0}


def makro_f1(y, t, yalniz_var_olan=False):
    f1 = []
    for c in range(K):
        tp, fp, fn = np.sum((t == c) & (y == c)), np.sum((t == c) & (y != c)), np.sum((t != c) & (y == c))
        if yalniz_var_olan and not (y == c).any():
            continue
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f1))


class Veri:
    def __init__(self, npz: Path, kaynaklar=None):
        d = np.load(npz, allow_pickle=False)
        self.sec = np.where(np.isin(d["kaynak"], kaynaklar))[0] if kaynaklar else np.arange(len(d["etiket"]))
        self.toplam = len(d["etiket"])
        self.G = torch.from_numpy(d["G"][self.sec]).cuda()
        self.ynp = d["etiket"][self.sec]
        self.y = torch.from_numpy(self.ynp).long().cuda()
        self.oran = torch.from_numpy(d["oran"][self.sec]).float().cuda()
        self.kaynak, self.kume, self.yol = d["kaynak"][self.sec], d["kume"][self.sec], d["yol"][self.sec]

    def katlar(self, n):
        """PlantDoc kümelerini n kata böler. Kat: PlantDoc doğrulama indeksleri."""
        rng = np.random.default_rng(TOHUM)
        pd = np.where(self.kaynak == "plantdoc")[0]
        kat = np.full(len(self.ynp), -1)
        say = np.zeros((n, K))
        kumeler = rng.permutation(np.unique(self.kume[pd]))
        for c in kumeler:
            ids = pd[self.kume[pd] == c]
            s = np.bincount(self.ynp[ids], minlength=K)
            kat_no = min(range(n), key=lambda f: ((say[f] * (s > 0)).sum(), say[f].sum()))
            kat[ids] = kat_no
            say[kat_no] += s
        return kat


class Dis:
    """Domates yaprağı olmayan görüntüler (diğer bitkiler ve insansız genel sahneler)."""

    def __init__(self, npz: Path):
        d = np.load(npz)
        al = lambda ek: (torch.from_numpy(np.concatenate([d["G_bitki_" + ek], d["G_genel_" + ek]])).cuda(),  # noqa: E731
                         torch.from_numpy(np.concatenate([d["oran_bitki_" + ek], d["oran_genel_" + ek]])).float().cuda())
        self.G, self.oran = al("egitim")
        self.Gt, self.orant = al("test")
        self.bitki_test = len(d["G_bitki_test"])
        nb, ng = len(d["G_bitki_egitim"]), len(d["G_genel_egitim"])
        self.w = torch.cat([torch.full((nb,), 0.5 / nb), torch.full((ng,), 0.5 / ng)]).cuda()


def auroc(icerde, disarda):
    """Domates yaprağının güveninin, dış görüntününkinden yüksek olma olasılığı."""
    h = np.concatenate([icerde, disarda])
    r = np.empty(len(h)); r[np.argsort(h)] = np.arange(1, len(h) + 1)
    return float((r[:len(icerde)].sum() - len(icerde) * (len(icerde) + 1) / 2) / (len(icerde) * len(disarda)))


def orneklem_agirligi(v: Veri, maske: np.ndarray) -> torch.Tensor:
    w = np.zeros(len(v.ynp))
    for c in range(K):
        kaynaklar = [k for k in np.unique(v.kaynak[maske & (v.ynp == c)])]
        top = sum(KAYNAK_AGIRLIGI[k] for k in kaynaklar)
        for k in kaynaklar:
            m = maske & (v.ynp == c) & (v.kaynak == k)
            w[m] = KAYNAK_AGIRLIGI[k] / top / K / m.sum()
    return torch.from_numpy(w).cuda()


def ornekle(G, oran, cx, cy, w, h, aci, yon, boy):
    """Kırpma+döndürme+çevirme tek afin örneklemede. Birimler: yükseklik=1, genişlik=oran."""
    n = len(G)
    t = torch.linspace(-1 + 1 / boy, 1 - 1 / boy, boy, device=G.device)
    v_, u_ = torch.meshgrid(t, t, indexing="ij")
    u, v = u_[None] * yon[:, 0, None, None], v_[None] * yon[:, 1, None, None]
    c, s = torch.cos(aci)[:, None, None], torch.sin(aci)[:, None, None]
    du, dv = u * w[:, None, None] / 2, v * h[:, None, None] / 2
    x = (cx[:, None, None] + c * du - s * dv) / oran[:, None, None] * 2 - 1
    y = (cy[:, None, None] + s * du + c * dv) * 2 - 1
    return F.grid_sample(G.float(), torch.stack([x, y], -1), mode="bilinear", padding_mode="reflection", align_corners=False)


def artir(G, oran, boy, olcek_alt=0.3):
    n, d = len(G), G.device
    r = lambda a, b: torch.rand(n, device=d) * (b - a) + a  # noqa: E731
    alan = r(olcek_alt, 1.0) * torch.minimum(oran, 1 / oran).clamp(0.6, 1)
    en_boy = torch.exp(r(math.log(0.75), math.log(1.333)))
    w = torch.minimum(torch.sqrt(alan * oran * en_boy), oran)
    h = torch.sqrt(alan * oran / en_boy).clamp(max=1)
    cx, cy = w / 2 + torch.rand(n, device=d) * (oran - w), h / 2 + torch.rand(n, device=d) * (1 - h)
    yon = torch.where(torch.rand(n, 2, device=d) < 0.5, -1.0, 1.0)
    aci = r(-0.6, 0.6) + (torch.rand(n, device=d) < 0.3).float() * math.pi / 2
    x = ornekle(G, oran, cx, cy, w, h, aci, yon, boy) / 255
    s4 = lambda t: t[:, None, None, None]  # noqa: E731
    x = x * s4(r(0.65, 1.35)) * (1 + 0.12 * (torch.rand(n, 3, 1, 1, device=d) * 2 - 1))       # ışık, beyaz dengesi
    ort = x.mean((1, 2, 3), keepdim=True)
    x = (x - ort) * s4(r(0.7, 1.35)) + ort                                                     # kontrast
    gri = (x * torch.tensor([0.299, 0.587, 0.114], device=d).view(1, 3, 1, 1)).sum(1, keepdim=True)
    x = gri + (x - gri) * s4(r(0.6, 1.4))                                                      # doygunluk
    b = torch.rand(n, device=d) < 0.2
    if b.any():                                                                               # odak/hareket bulanıklığı
        x[b] = F.avg_pool2d(F.pad(x[b], (2, 2, 2, 2), mode="reflect"), 5, 1)
    x = x + torch.randn_like(x) * 0.02 * s4(torch.rand(n, device=d))                            # algılayıcı gürültüsü
    return x.clamp(0, 1) * 255


def orta_kirp(G, oran, boy, pay):
    """Kart ön işlemesiyle aynı geometri: kısa kenarın 'pay' katı büyüklüğünde ortadan kare."""
    k = torch.minimum(oran, torch.ones_like(oran)) * pay
    n, d = len(G), G.device
    return ornekle(G, oran, oran / 2, torch.full((n,), 0.5, device=d), k, k, torch.zeros(n, device=d),
                   torch.ones(n, 2, device=d), boy).clamp(0, 255)


@torch.no_grad()
def tahmin_ham(model, G, oran, boy, pay=0.95, yigin=128):
    model.eval()
    L = []
    for i in range(0, len(G), yigin):
        with torch.autocast("cuda", dtype=torch.float16):
            L.append(model(orta_kirp(G[i:i + yigin], oran[i:i + yigin], boy, pay)).float().cpu())
    return torch.cat(L)


def tahmin(model, v, ids, boy):
    j = torch.as_tensor(ids, device="cuda")
    return tahmin_ham(model, v.G[j], v.oran[j], boy)


def egit(v, maske, a, dogrulama=None, yumusak=None, ogretmen=False, tohum=TOHUM, dis=None):
    torch.manual_seed(tohum)
    model = (Ogretmen(a.ogretmen_ag, K, a.boy) if ogretmen else YaprakHekimi(a.omurga, K)).cuda()
    govde = [p for n_, p in model.named_parameters() if p.requires_grad and not n_.startswith(("bas.", "ag.head"))]
    bas = [p for n_, p in model.named_parameters() if p.requires_grad and n_.startswith(("bas.", "ag.head"))]
    opt = torch.optim.AdamW([{"params": govde, "lr": a.lr}, {"params": bas, "lr": a.lr * (20 if ogretmen else 5)}],
                            weight_decay=0.05 if ogretmen else 0.02)
    adim = a.epok * a.epok_boyu // a.yigin
    zam = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / (0.08 * adim)) * 0.5 * (1 + math.cos(math.pi * s / adim)))
    olcek = torch.amp.GradScaler("cuda")
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995), use_buffers=True)
    w = orneklem_agirligi(v, maske)
    t0, kayit = time.time(), []
    for s in range(adim):
        model.train()
        i = torch.multinomial(w, a.yigin, replacement=True)
        x = artir(v.G[i], v.oran[i], a.boy)
        hedef = F.one_hot(v.y[i], K).float() * 0.9 + 0.1 / K
        if yumusak is not None:
            hedef = (1 - a.damitma) * hedef + a.damitma * yumusak[i]
        if torch.rand(1).item() < a.karisim:  # mixup ya da cutmix
            p = torch.randperm(a.yigin, device="cuda")
            lam = float(np.random.default_rng(tohum * 7 + s).beta(0.4, 0.4))
            if s % 2:
                x = lam * x + (1 - lam) * x[p]
            else:
                kes = int(a.boy * math.sqrt(1 - lam)); y0, x0 = (int(torch.randint(0, a.boy - kes + 1, (1,))) for _ in range(2))
                x[:, :, y0:y0 + kes, x0:x0 + kes] = x[p][:, :, y0:y0 + kes, x0:x0 + kes]; lam = 1 - (kes / a.boy) ** 2
            hedef = lam * hedef + (1 - lam) * hedef[p]
        nd = a.yigin // 4 if dis is not None else 0
        if nd:
            j = torch.multinomial(dis.w, nd, replacement=True)
            x = torch.cat([x, artir(dis.G[j], dis.oran[j], a.boy)])
        with torch.autocast("cuda", dtype=torch.float16):
            lp = F.log_softmax(model(x).float(), 1)
            kayip = -(hedef * lp[:a.yigin]).sum(1).mean()
            if nd:
                kayip = kayip + a.dis_agirlik * (-lp[a.yigin:].mean(1) - math.log(K)).mean()
        opt.zero_grad(set_to_none=True)
        olcek.scale(kayip).backward()
        olcek.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        olcek.step(opt); olcek.update(); zam.step(); ema.update_parameters(model)
        if dogrulama is not None and ((s + 1) % (adim // a.ara_olcum) == 0 or s + 1 == adim):
            satir = {"adim": s + 1, "sure": round(time.time() - t0)}
            for ad, ids in dogrulama.items():
                t = tahmin(ema.module, v, ids, a.boy).argmax(1).numpy()
                satir[ad] = round(makro_f1(v.ynp[ids], t, True), 4)
            kayit.append(satir)
            print("   ", json.dumps(satir), flush=True)
    return ema.module, kayit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kip", choices=["cd", "ogretmen", "son"])
    p.add_argument("--calisma", type=Path, required=True)
    p.add_argument("--omurga", default="regnetx_016.tv2_in1k")
    p.add_argument("--ogretmen-ag", default="vit_base_patch14_dinov2.lvd142m")
    p.add_argument("--boy", type=int, default=288)
    p.add_argument("--epok", type=int, default=14)
    p.add_argument("--epok-boyu", type=int, default=6400)
    p.add_argument("--yigin", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--karisim", type=float, default=0.5)
    p.add_argument("--damitma", type=float, default=0.7)
    p.add_argument("--kat", type=int, default=4)
    p.add_argument("--katlar", type=int, nargs="*", help="yalnız bu katlar")
    p.add_argument("--yumusak", type=Path, help="öğretmenin kat dışı olasılıkları (npz)")
    p.add_argument("--ara-olcum", type=int, default=3)
    p.add_argument("--kaynaklar", nargs="*", default=["plantdoc", "plantvillage", "ad_sera", "imtiaz"])
    p.add_argument("--dis-agirlik", type=float, default=0.0)
    p.add_argument("--ad", required=True)
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True
    v = Veri(a.calisma / "onbellek_v2.npz", a.kaynaklar)
    n = len(v.ynp)
    print(f"{a.ad}: {n} görüntü, kaynaklar", dict(zip(*np.unique(v.kaynak, return_counts=True))), flush=True)
    kat = v.katlar(a.kat)
    pd = v.kaynak == "plantdoc"
    yum = torch.from_numpy(np.load(a.yumusak)["olasilik"][v.sec]).float().cuda() if a.yumusak else None
    dis = Dis(a.calisma / "dis.npz") if a.dis_agirlik > 0 else None
    cikti = a.calisma / a.ad
    cikti.mkdir(exist_ok=True)

    if a.kip == "ogretmen":
        # Tüm görüntüler K kata bölünür (PlantDoc kümeleri + diğer kaynakların kümeleri)
        rng = np.random.default_rng(TOHUM)
        tum_kat = kat.copy()
        for c in rng.permutation(np.unique(v.kume[~pd])):
            m = (v.kume == c) & ~pd
            if m.sum() > 60:  # zincirleme birleşmiş laboratuvar kümesi: katlara dağıt
                tum_kat[m] = rng.integers(a.kat, size=m.sum())
                continue
            varolan = kat[(v.kume == c) & pd]
            tum_kat[m] = varolan[0] if len(varolan) else rng.integers(a.kat)
        L = torch.zeros(n, K)
        for f in range(a.kat):
            m, _ = egit(v, tum_kat != f, a, {"pd": np.where(pd & (tum_kat == f))[0]}, ogretmen=True, tohum=TOHUM + f)
            ids = np.where(tum_kat == f)[0]
            L[ids] = tahmin(m, v, ids, a.boy)
            del m; torch.cuda.empty_cache()
        t = L.argmax(1).numpy()
        print("ÖĞRETMEN kat dışı PlantDoc makro-F1", round(makro_f1(v.ynp[pd], t[pd]), 4), "doğruluk", round(float((t[pd] == v.ynp[pd]).mean()), 4))
        T = torch.zeros(v.toplam, K); T[v.sec] = L
        np.savez(cikti / "yumusak.npz", olasilik=F.softmax(T, 1).numpy(), logit=T.numpy())
        return

    if a.kip == "cd":
        L = torch.zeros(n, K); gorulen = np.zeros(n, bool); sonuc = {"ayar": {k: str(x) for k, x in vars(a).items()}, "katlar": []}
        for f in (a.katlar if a.katlar else range(a.kat)):
            ayrilan = kat == f
            kumeler = np.unique(v.kume[ayrilan])
            maske = ~np.isin(v.kume, kumeler)
            dogr = {"pd": np.where(ayrilan)[0]}
            m, kayit = egit(v, maske, a, dogr, yum, tohum=TOHUM + f, dis=dis)
            if dis is not None:
                ic = F.softmax(tahmin(m, v, dogr["pd"], a.boy), 1).max(1).values.numpy()
                ds = F.softmax(tahmin_ham(m, dis.Gt, dis.orant, a.boy), 1).max(1).values.numpy()
                kayit.append({"auroc_bitki": round(auroc(ic, ds[:dis.bitki_test]), 4), "auroc_genel": round(auroc(ic, ds[dis.bitki_test:]), 4)})
                print("   ", kayit[-1], flush=True)
            L[dogr["pd"]] = tahmin(m, v, dogr["pd"], a.boy); gorulen[dogr["pd"]] = True
            sonuc["katlar"].append({"kat": f, "kayit": kayit})
            del m; torch.cuda.empty_cache()
        t = L.argmax(1).numpy()
        sonuc["pd_kat_disi_makro_f1"] = round(makro_f1(v.ynp[gorulen], t[gorulen]), 4)
        sonuc["pd_kat_disi_dogruluk"] = round(float((t == v.ynp)[gorulen].mean()), 4)
        sonuc["pd_ornek"] = int(gorulen.sum())
        y_, t_ = v.ynp[gorulen], t[gorulen]
        sonuc["sinif_f1"] = [round(2 * float(((t_ == c) & (y_ == c)).sum()) / max(1, int((t_ == c).sum() + (y_ == c).sum())), 3)
                             for c in range(K)]
        np.savez(cikti / "kat_disi.npz", logit=L.numpy(), gorulen=gorulen)
        (cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
        print("SONUÇ", a.ad, {k: x for k, x in sonuc.items() if k not in ("katlar", "ayar")}, flush=True)
        return

    m, _ = egit(v, np.ones(n, bool), a, None, yum, dis=dis)
    torch.save({"model": m.state_dict(), "omurga": a.omurga, "boy": a.boy,
                "ayar": {k: str(x) for k, x in vars(a).items()}}, cikti / "model.pt")
    print("son model yazıldı:", cikti / "model.pt")


if __name__ == "__main__":
    main()
