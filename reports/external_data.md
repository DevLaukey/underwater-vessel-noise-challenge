# External data: provenance, licences, use

## 1. VTUAD v1.3.2 (used: passage references for controlled additions)

| Item | Value |
|---|---|
| Title | VTUAD: An AIS-Auto-Labeled Vessel-Type Underwater Acoustic Dataset Reconstructed from Ocean Networks Canada Archives |
| Authors | Hao Yuan, Wenbo Wang, Tian Li, Guici Chen, Lingjiang Zeng, Sixian Liu |
| DOI / URL | https://doi.org/10.5281/zenodo.23037895 (Zenodo record 23037895), version 1.3.2 |
| Licence | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); upstream ONC data CC BY 4.0 per ONC data policy (see `license_evidence_v131.md` in the record) |
| Upstream | Ocean Networks Canada, Oceans 3.0, https://www.oceannetworks.ca/ ; re3data 10.17616/R3RW43. icListen hydrophone ICLISTENAF2523, Strait of Georgia, BC, Canada, May 2016 – May 2017 |
| Access | Public download, no account, no payment |
| Files used | `vtuad_strict_wav_vessel.zip.part01-03` (509 clips), `vtuad_strict_wav_background.zip` (16 clips), `registry_anonymized.csv`, `clip_acoustic_stats.csv`, `strict_interval_wav_SHA256SUMS.txt`, `SHA256SUMS.txt`, documentation files |
| Integrity | Every downloaded part and the reassembled archive (SHA-256 `96564721…f8ac6`) and all 525 extracted WAVs verified against the published ledgers |
| Relevance | The organisers' starter notebook states that the added vessel-passage components in the test derive from VTUAD v1.3.2. |
| Download | `sh data/external/vtuad/download.sh`, then the extraction step in `README.md` |

Preprocessing (`src/synth/vtuad_features.py`): the organisers' reference conversion from the starter notebook (2 s segments, mean removal, Hann periodogram, decidecade band integration 31.6 Hz – 7.94 kHz, all supported because fs = 32 kHz), kept at 2 s resolution. Output units are uncalibrated digital full-scale², since no hydrophone calibration was applied. Clips were mapped to the anonymised registry by verified index/duration correspondence (525/525), and `hull_id` is used for vessel-level validation folds. MMSI is not used.

Role in training: VTUAD band powers are time-manipulated, spectrally filtered and energy-scaled by the simulator, then added in linear energy to real SA background windows. The target is computed by definition. VTUAD labels (vessel type) are **not** used as targets, and an ONC "ship passage" does not itself define the challenge target.

Caveats:
* 22 clips in the strict *vessel* folder carry registry label "background".
* The clips include Strait of Georgia ambient noise and the icListen instrument response. This is part of the "passage reference" whose full energy the target counts.
* The 16 background clips are used only for a scientific control (`src/analysis/real_data.py`), never as additions in training.

**Action required by the team:** the challenge rules require external data sources to be shared on the Zindi discussion board. This could not be done from this environment. Post the DOI above, the licence, and a note that it is the organiser-cited VTUAD source.

## 2. Natural Earth 1:50m land polygons (used: map background only)
https://github.com/nvkelso/natural-earth-vector, tag v5.1.2, `geojson/ne_50m_land.geojson`. Public domain. Not used in any model.

## 3. HearMyShip (round 5: spectral colour templates only)

| Item | Value |
|---|---|
| Source | https://hearmyship.fer.hr/ public vessel API (`/api/vessels?page=N`), fetched 2026-10-23 by `src/synth/hms_prepare.py` |
| Reference | Shipton et al., *Scientific Data* 2025, doi:10.1038/s41597-025-04584-x; raw data doi:10.57760/sciencedb.13099 |
| Permission | The SA README names HearMyShip as a source to be "obtained separately from their providers under the competition rules". The provider's attribution statement is kept in `data/external/hearmyship/ATTRIBUTION.txt`. The licence of the ScienceDB record was not checked from this environment. |
| Integrity | SHA-256 of every API page in `data/external/hearmyship/raw/SHA256SUMS.txt` |
| Content used | One-third-octave source-level spectrum at CPA per transit (Sibenik channel, Croatia); 1,100 of the transits have all 25 bands 31.5 Hz – 8 kHz (710 motorboats, 188 sailboats, 123 yachts, 61 tour boats, 18 ferries) |

Role: only the normalised spectral *shape* is used. With probability `p_recolour`, the simulator rescales each band of a VTUAD passage by a constant so that its time-averaged spectrum equals a HearMyShip shape. VTUAD supplies the time trajectory (`simulator.recolour`). HearMyShip vessels are hashed into their own 5 folds and held out together with the VTUAD hull fold. Vessel categories, speeds and lengths are not used. Compared with VTUAD, the median HearMyShip shape has 5–10 dB less relative energy below 125 Hz (small craft).

**Action required by the team:** declare this source on the Zindi discussion board, as for VTUAD.

## 3b. ONC raw archive (assessed, not used)
Public under CC BY 4.0, but it needs an Oceans 3.0 account/API token and a bulk download. VTUAD already provides ONC audio in the curated form the organisers cite, so a direct ONC download would add domain mismatch without a defined target.

## 4. AIS (not used)
No AIS data were supplied or obtained. No analysis in this project uses AIS, and no claim links acoustic patterns to specific vessels.
