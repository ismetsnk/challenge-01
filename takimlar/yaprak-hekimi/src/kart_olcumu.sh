#!/usr/bin/env bash
# Kart oturumunda tek komutla ölçüm: resmî betik + hızlandırıcı/CPU karşılaştırması + ortam bilgisi.
# Repo kök dizininden root olarak çalıştırın:  sudo su; bash takimlar/yaprak-hekimi/src/kart_olcumu.sh
# Çıktılar takimlar/yaprak-hekimi/docs/kart_olcumu/ altına yazılır.
set -euo pipefail
KOK="$(cd "$(dirname "$0")/../../.." && pwd)"
TAKIM="$KOK/takimlar/yaprak-hekimi"
CIKTI="$TAKIM/docs/kart_olcumu"
[ "$(id -u)" = 0 ] || { echo "root olarak çalıştırın (sudo su)"; exit 1; }
mkdir -p "$CIKTI"

echo "== 1/3 Resmî değerlendirme (olcum/calistir.py, internetsiz)"
cd "$KOK"
python3 olcum/calistir.py --takim yaprak-hekimi --cikti /tmp/yaprak-sonuc
cp /tmp/yaprak-sonuc/ozet.json "$CIKTI/ozet.json"
cp /tmp/yaprak-sonuc/yaprak-hekimi/durum.json "$CIKTI/durum.json"
cp /tmp/yaprak-sonuc/yaprak-hekimi/cikti/* "$CIKTI/"

echo "== 2/3 Karşılaştırma: 8 bit derleme (bütün test seti) ve yalnız CPU (40 görüntü)"
set +u; source /opt/t3-edgeai-env; set -u
cd "$TAKIM"
python3 src/degerlendir.py --test-seti test-seti --artifacts model/artifacts_8bit --sonuc /tmp/hiz_8bit/sonuc.json
python3 src/degerlendir.py --test-seti test-seti --ornek 40 --sonuc /tmp/hiz_cpu/sonuc.json --cpu
cp /tmp/hiz_8bit/sonuc.json "$CIKTI/sonuc_8bit.json"
cp /tmp/hiz_cpu/sonuc.json "$CIKTI/hiz_40_cpu.json"

echo "== 3/3 Ortam"
{ date -Is; uname -srm; . /etc/os-release; echo "$PRETTY_NAME"; dpkg -l | awk '/edgeai|tidl|onnxruntime/{print $2, $3}'; git -C "$KOK" rev-parse HEAD; } | tee "$CIKTI/ortam.txt"
echo "Bitti. Sonuçlar: $CIKTI"
