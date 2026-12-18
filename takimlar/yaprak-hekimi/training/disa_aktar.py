"""Eğitilmiş modeli ONNX'e aktarır, sadeleştirir ve PyTorch çıktısıyla karşılaştırır.

Girdi adı "goruntu" (1x3x224x224, RGB, 0-255 float32), çıktı adı "logit" (1x8). Şekiller sabittir; TIDL
derleyicisi sabit şekil ister. opset 13 kullanılır.

Kullanım:
  python training/disa_aktar.py --agirlik <calisma>/model_en_iyi.pt --cikti model/yaprak_hekimi.onnx
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "src"))
sys.path.insert(0, str(TAKIM / "training"))
from model_tanimi import YaprakHekimi  # noqa: E402
from onisleme import GIRDI, hazirla, oku  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agirlik", type=Path, required=True)
    p.add_argument("--cikti", type=Path, default=TAKIM / "model" / "yaprak_hekimi.onnx")
    a = p.parse_args()

    durum = torch.load(a.agirlik, map_location="cpu")
    model = YaprakHekimi(len(durum["siniflar"]), on_egitimli=False)
    model.load_state_dict(durum["model"])
    model.eval()

    ornek = torch.zeros(1, 3, GIRDI, GIRDI)
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    disa_aktar_args = dict(input_names=["goruntu"], output_names=["logit"], opset_version=13, do_constant_folding=True)
    try:
        torch.onnx.export(model, ornek, str(a.cikti), dynamo=False, **disa_aktar_args)
    except TypeError:  # eski torch sürümlerinde dynamo argümanı yok
        torch.onnx.export(model, ornek, str(a.cikti), **disa_aktar_args)

    m = onnx.load(str(a.cikti))
    try:
        import onnxsim
        m, ok = onnxsim.simplify(m)
        assert ok, "onnxsim doğrulaması geçmedi"
    except ImportError:
        print("uyarı: onnxsim yok, sadeleştirme atlandı")
    # Kalan Constant düğümlerini (Clip'in min/max değerleri) initializer'a çevir: TIDL grafiğinde yalnızca
    # hesaplama düğümleri kalsın ve ağ tek alt grafik olarak hızlandırıcıya atansın.
    sabitler = [d for d in m.graph.node if d.op_type == "Constant"]
    for d in sabitler:
        deger = next(at.t for at in d.attribute if at.name == "value")
        deger.name = d.output[0]
        m.graph.initializer.append(deger)
        m.graph.node.remove(d)
    m.producer_name = "yaprak-hekimi"
    onnx.checker.check_model(m)
    onnx.save(m, str(a.cikti))

    dugumler = {}
    for d in m.graph.node:
        dugumler[d.op_type] = dugumler.get(d.op_type, 0) + 1
    print("düğüm türleri:", dict(sorted(dugumler.items())), "toplam:", len(m.graph.node))

    # PyTorch ve ONNX Runtime (CPU) çıktısı karşılaştırması: kalibrasyon kareleri
    oturum = ort.InferenceSession(str(a.cikti), providers=["CPUExecutionProvider"])
    farklar, uyum = [], 0
    kareler = sorted((TAKIM / "training" / "kalibrasyon").glob("*.jpg"))
    for yol in kareler:
        x = hazirla(oku(yol))
        with torch.no_grad():
            t = model(torch.from_numpy(x)).numpy()
        o = oturum.run(None, {"goruntu": x})[0]
        farklar.append(float(np.abs(t - o).max()))
        uyum += int(t.argmax() == o.argmax())
    print(f"PyTorch/ONNX en büyük mutlak fark: {max(farklar):.2e}; top-1 uyumu {uyum}/{len(kareler)}")
    sha = hashlib.sha256(a.cikti.read_bytes()).hexdigest()
    print(f"yazıldı: {a.cikti} ({a.cikti.stat().st_size / 1e6:.2f} MB, sha256 {sha})")


if __name__ == "__main__":
    main()
