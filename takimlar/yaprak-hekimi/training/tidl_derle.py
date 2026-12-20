"""ONNX modelini T3 Gemstone O1'in C7x/MMA hızlandırıcısı için TIDL ile derler (AM67A / J722S, SDK 11.00).

Ortam: x86_64 Ubuntu 22.04, Python 3.10, TI edgeai-tidl-tools 11_00_06_00 (SOC=am67a). Kartın C7x
yazılımı 11_00_00_00 ile uyumlu sürüm budur. Kurulum ve çalıştırma adımları training/tidl_derle_colab.ipynb
içindedir (Google Colab'da tarayıcıdan çalışır).

Kalibrasyon kareleri training/kalibrasyon/ altındaki 40 PlantDoc eğitim görüntüsüdür (test setinden değil).
Ön işleme kartla aynıdır (src/onisleme.py).

Derleme ayrı bir süreçte yapılır: onnxruntime_tidl 1.15.0, derleme oturumu aynı süreçte kapatılırken çöküyor
(dosyalar o ana kadar tamamen yazılmış oluyor). --asama ile iki adım ayrı ayrı da çalıştırılabilir.

Derleme sonrası test-seti/ görüntülerinden eşit aralıkla seçilen 120'sinde CPU (float) ile TIDL (x86 öykünmesi) çıktılarının uyumu ölçülür ve
docs/tidl_derleme_raporu.json yazılır. Uyum ölçümü etiketleri kullanmaz; başarım yalnızca --dogruluk verilirse
hesaplanır. Böylece derleme ayarı seçerken test başarımına bakılmamış olur.

Kullanım:
  export TIDL_TOOLS_PATH=<edgeai-tidl-tools>/tools/AM67A/tidl_tools
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
  python3 training/tidl_derle.py --model model/yaprak_hekimi.onnx --artifacts model/artifacts [--bit 8] [--olcek-turu 4]
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "src"))
from onisleme import hazirla, oku  # noqa: E402

C7X_SURUMU = "11_00_00_00"   # karttaki t3-gem-o1-edgeai 11.0 paketinin C7x aygıt yazılımı
KART_NET_SURUMU = 0x20250429  # bu aygıt yazılımının kabul ettiği derlenmiş ağ başlığı


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=TAKIM / "model" / "yaprak_hekimi.onnx")
    p.add_argument("--artifacts", type=Path, default=TAKIM / "model" / "artifacts")
    p.add_argument("--kalibrasyon", type=Path, default=TAKIM / "training" / "kalibrasyon")
    p.add_argument("--bit", type=int, default=8, choices=[8, 16])
    p.add_argument("--olcek-turu", type=int, default=4, choices=[0, 1, 4], help="nicemleme ölçeği: 0 tensör başına, "
                                                                                  "1 ikinin kuvveti, 4 asimetrik ve kanal başına")
    p.add_argument("--iterasyon", type=int, default=10)
    p.add_argument("--dogruluk", action="store_true", help="test etiketleriyle doğruluğu da hesapla (yalnız son model)")
    p.add_argument("--uyum-ornek", type=int, default=120, help="uyum ölçümünde eşit aralıkla seçilen görüntü sayısı (0: hepsi); "
                                                              "x86 öykünmesi yavaştır")
    p.add_argument("--asama", choices=["hepsi", "derle", "karsilastir"], default="hepsi")
    p.add_argument("--rapor", type=Path, default=TAKIM / "docs" / "tidl_derleme_raporu.json")
    a = p.parse_args()

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar:
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil (edgeai-tidl-tools/tools/AM67A/tidl_tools)")
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise SystemExit(f"TIDLCompilationProvider yok: {ort.get_available_providers()}. "
                         "TI onnxruntime_tidl paketini kurun (tidl_derle_colab.ipynb).")

    if a.asama == "hepsi":
        subprocess.run([sys.executable, *sys.argv, "--asama", "derle"], check=True)
    if a.asama == "derle":
        derle(a, araclar)
        sys.stdout.flush()
        os._exit(0)  # oturum kapatma çökmesini atla
    karsilastir(a, araclar)


def derle(a, araclar):
    kareler = sorted(a.kalibrasyon.glob("*.jpg"))
    cpu = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    boy = cpu.get_inputs()[0].shape[2]
    girdiler = [hazirla(oku(y), boy) for y in kareler]
    print(f"kalibrasyon karesi: {len(girdiler)}")

    shutil.rmtree(a.artifacts, ignore_errors=True)
    a.artifacts.mkdir(parents=True)
    # TI edgeai-tidl-tools örneklerindeki (examples/osrt_python/common_utils.py) varsayılan seçenekler
    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(a.artifacts),
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": a.bit,
        "debug_level": 0,
        "max_num_subgraphs": 16,
        "deny_list": "",
        "deny_list:layer_type": "",
        "deny_list:layer_name": "",
        "model_type": "",
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(girdiler),
        "advanced_options:calibration_iterations": a.iterasyon,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:quantization_scale_type": a.olcek_turu,
        "advanced_options:c7x_firmware_version": C7X_SURUMU,
        "ti_internal_nc_flag": 1601,
    }
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    t0 = time.time()
    oturum = ort.InferenceSession(str(a.model), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenekler, {}], sess_options=so)
    giris = oturum.get_inputs()[0].name
    for i, x in enumerate(girdiler, 1):
        oturum.run(None, {giris: x})  # son karede kalibrasyon ve derleme çalışır
        print(f"kare {i}/{len(girdiler)} ({time.time() - t0:.0f} sn)", flush=True)
    print(f"derlendi ({time.time() - t0:.0f} sn) -> {sorted(os.listdir(a.artifacts))}")


def karsilastir(a, araclar):
    t0 = time.time()
    shutil.rmtree(a.artifacts / "tempDir", ignore_errors=True)
    cpu = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
    giris, boy = cpu.get_inputs()[0].name, cpu.get_inputs()[0].shape[2]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

    # Ağ başlığı karttaki aygıt yazılımıyla uyuşmuyorsa model kartta açılmaz ya da yanlış sonuç verir
    net_surumu = {f.name: struct.unpack("<I", f.read_bytes()[:4])[0] for f in sorted(a.artifacts.glob("*_tidl_net.bin"))}
    if not net_surumu or any(v != KART_NET_SURUMU for v in net_surumu.values()):
        raise SystemExit(f"derlenmiş ağ başlığı kartla uyumsuz: { {k: hex(v) for k, v in net_surumu.items()} }")

    # Hızlandırıcıya atanan düğümler
    # allowedNode.txt: alt graf sayısı; ardından her alt graf için düğüm sayısı ve düğüm numaraları
    d = [int(k) for k in (a.artifacts / "allowedNode.txt").read_text().split()]
    izinli, konum = 0, 1
    for _ in range(d[0]):
        izinli, konum = izinli + d[konum], konum + 1 + d[konum]
    meta = (a.artifacts / "onnxrtMetaData.txt").read_text() if (a.artifacts / "onnxrtMetaData.txt").exists() else ""
    toplam_dugum = next((int(s.split("=")[1]) for s in meta.splitlines() if s.startswith("numGraphNodes")), None)
    alt_graf = sum(1 for s in meta.splitlines() if ":subGraphName=" in s)

    # CPU (float) ile TIDL öykünmesi (x86) karşılaştırması
    tidl = ort.InferenceSession(str(a.model), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"tidl_tools_path": araclar, "artifacts_folder": str(a.artifacts)}, {}],
                                sess_options=so)
    siniflar = (TAKIM / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").split()
    test = []
    for i, s in enumerate(siniflar):
        test += [(y, i) for y in sorted((TAKIM / "test-seti" / "goruntuler" / s).glob("*.jpg"))]
    if a.uyum_ornek and not a.dogruluk and a.uyum_ornek < len(test):
        test = [test[i] for i in np.linspace(0, len(test) - 1, a.uyum_ornek).astype(int)]
    uyum, dogru_cpu, dogru_tidl, farklar, kayit = 0, 0, 0, [], []
    for n_, (yol, etiket) in enumerate(test, 1):
        if n_ % 20 == 0:
            print(f"uyum ölçümü {n_}/{len(test)} ({time.time() - t0:.0f} sn)", flush=True)
        x = hazirla(oku(yol), boy)
        c = cpu.run(None, {giris: x})[0][0]
        t = tidl.run(None, {giris: x})[0][0]
        farklar.append(float(np.abs(c - t).max()))
        kayit.append((c, t))
        uyum += int(c.argmax() == t.argmax())
        dogru_cpu += int(c.argmax() == etiket)
        dogru_tidl += int(t.argmax() == etiket)
    rapor = {
        "araclar": "edgeai-tidl-tools 11_00_06_00, SOC=am67a",
        "c7x_firmware_version": C7X_SURUMU,
        "derlenmis_ag_basligi": {k: hex(v) for k, v in net_surumu.items()},
        "tensor_bits": a.bit,
        "quantization_scale_type": a.olcek_turu,
        "kalibrasyon_karesi": len(list(a.kalibrasyon.glob("*.jpg"))),
        "kalibrasyon_iterasyonu": a.iterasyon,
        "onnx_dugum_sayisi": toplam_dugum,
        "hizlandiriciya_atanan_dugum": izinli,
        "alt_graf_sayisi": alt_graf,
        "uyum_ornek_sayisi": len(test),
        "cpu_tidl_top1_uyumu": round(uyum / len(test), 4),
        "logit_mutlak_fark_ortalama": round(float(np.mean(farklar)), 4),
        "logit_mutlak_fark_en_buyuk": round(float(np.max(farklar)), 4),
    }
    if a.dogruluk:
        rapor["cpu_float_dogruluk"] = round(dogru_cpu / len(test), 4)
        rapor["tidl_oykunme_dogruluk"] = round(dogru_tidl / len(test), 4)
    a.rapor.parent.mkdir(parents=True, exist_ok=True)
    a.rapor.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez(a.artifacts.parent / f"{a.artifacts.name}_logit.npz", dosya=[str(y.relative_to(TAKIM)).replace("\\", "/") for y, _ in test],
             cpu=np.stack([k[0] for k in kayit]), tidl=np.stack([k[1] for k in kayit]))
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
