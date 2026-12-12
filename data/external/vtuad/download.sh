#!/bin/sh
# Downloads VTUAD v1.3.2 strict-interval WAV archives (CC BY 4.0) from Zenodo record 23037895.
cd "$(dirname "$0")/raw"
B="https://zenodo.org/api/records/23037895/files"
for f in vtuad_strict_wav_vessel.zip.part01 vtuad_strict_wav_vessel.zip.part02 vtuad_strict_wav_vessel.zip.part03 vtuad_strict_wav_background.zip; do
  ( curl -sSL -C - --retry 20 --retry-delay 5 -o "$f" "$B/$f/content" && echo "done $f" ) &
done
for f in metadata.csv registry_anonymized.csv clip_acoustic_stats.csv strict_interval_wav_SHA256SUMS.txt SHA256SUMS.txt dataset_card.md CITATION.cff license_evidence_v131.md README_vtuad_strict_wav_vessel_parts.txt; do
  curl -sSL --retry 5 -o "$f" "$B/$f/content"
done
wait
echo ALLDONE
