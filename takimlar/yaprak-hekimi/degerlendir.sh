#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasöründe, internetsiz ve root olarak çalıştırır
# (ayrıntılar: olcum/README.md). Tanımlı ortam değişkenleri: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI.
#
# Model (RegNetX-1.6GF) T3 Gemstone O1'in C7x/MMA hızlandırıcısında TIDL ile çalışır; derlenmiş alt grafik
# model/artifacts/ altındadır. Ana metrik: tarla fotoğraflarında 8 sınıflı makro-F1. Ek çıktılar CIKTI_DIZINI'ne yazılır:
# karisiklik.json (karışıklık matrisi) ve tahminler.csv (örnek bazında tahminler).
set -euo pipefail

python3 src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
