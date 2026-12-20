"""ONNX Runtime oturumu: kartta TIDL hızlandırıcısı (C7x/MMA), gerekirse yalnız CPU.

TIDL oturumu, model/artifacts/ altındaki derlenmiş alt grafiği kullanır. Hızlandırıcıya erişim root ister;
olcum/calistir.py betiği root olarak çalışır ve /opt/t3-edgeai-env ortamını kendisi yükler.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from onisleme import hazirla  # noqa: E402

TAKIM = Path(__file__).resolve().parents[1]
MODEL = TAKIM / "model" / "yaprak_hekimi.onnx"
ARTIFACTS = TAKIM / "model" / "artifacts"
ESIK = TAKIM / "model" / "esik.json"


class Siniflandirici:
    def __init__(self, saglayici: str = "tidl", model: Path = MODEL, artifacts: Path = ARTIFACTS):
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if saglayici == "tidl":
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                raise SystemExit("TIDLExecutionProvider yok. Kartta root olarak ve /opt/t3-edgeai-env yüklüyken "
                                 "çalıştırın ya da --cpu verin.")
            if not (artifacts / "allowedNode.txt").exists():
                raise SystemExit(f"TIDL derleme çıktısı yok: {artifacts}")
            self.oturum = ort.InferenceSession(
                str(model), so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"tidl_tools_path": "null", "artifacts_folder": str(artifacts),
                                   "core_number": 1}, {}])
            etkin = self.oturum.get_providers()
            if not etkin or etkin[0] != "TIDLExecutionProvider":
                raise SystemExit(f"TIDL etkinleşmedi, CPU'ya sessiz düşüş engellendi: {etkin}")
            self.saglayici = "TIDL"
        else:
            self.oturum = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
            self.saglayici = "CPU"
        self.giris = self.oturum.get_inputs()[0].name
        self.boy = int(self.oturum.get_inputs()[0].shape[2])
        esik = json.loads(ESIK.read_text(encoding="utf-8")) if ESIK.exists() else {}
        self.sicaklik = float(esik.get("sicaklik", 1.0))
        self.guven_esigi = float(esik.get("guven_esigi", 0.0))

    def calistir(self, x: np.ndarray):
        """(logit [K], harita [K,h,w]) döndürür. Harita, sınıf kararının konuma göre dağılımıdır."""
        logit, harita = self.oturum.run(["logit", "harita"], {self.giris: x})
        return logit.reshape(-1), harita[0]

    def hazirla(self, bgr: np.ndarray) -> np.ndarray:
        return hazirla(bgr, self.boy)

    def olasilik(self, logit: np.ndarray) -> np.ndarray:
        z = logit / self.sicaklik
        z = np.exp(z - z.max())
        return z / z.sum()
