# Data quality and exploratory analysis

Code: `src/analysis/sa_audit.py`, `src/analysis/vtuad_eda.py`, `src/data/sa_windows.py`. Tables: `reports/tables/`. Figures: `figures/eda_*.png`.

## 1. Energy representation (decisive for everything else)
* All band values are **levels in dB** (source-export convention, 0.1 dB resolution in both SA and test, verified on 100 % of finite cells).
* Per the organisers' reference code, level = 10·log10(band mean-square / ref), so **relative linear energy = 10^(L/10)**. This is an energy (power) convention, not amplitude (20·log10).
* dB values are never summed or averaged. Window, band and minute aggregates are energy means over **observed** cells, converted back to dB.
* Absolute calibration differs between recorders. Median 25-band spectra of the 17 recorder deployments span about 30 dB (`figures/eda_spectra_sa_vs_test.png`), so absolute level is a recorder property, not a vessel cue.
* Linear energy is extremely skewed (test cell skewness ≈ 199; dynamic range 124 dB), while dB levels are nearly symmetric (skew ≈ 0). Models therefore see dB-scale (log-energy) inputs, and physical aggregation is done in linear energy.

## 2. Test set
| Check | Result |
|---|---|
| Rows / unique IDs | 1,500 / 1,500; same order as the template |
| Columns | 375 = 15 minutes × 25 bands, verified order m01..m15 × 31.6 Hz..7.94 kHz |
| Missing cells | 3.26 %, **whole minutes only** (0 partial minutes) |
| Missing minutes per window | 0: 775, 1: 717, 2: 7, 3: 1 |
| Missing by position | minute 1: 41.6 %, minute 15: 6.7 %, others ≤ 0.3 % |
| Range | 29.3–152.9 dB, no infinities, no sentinel values |
| Median window level | 103.2 dB |

## 3. South African archive
| Check | Result |
|---|---|
| Rows | 1,715,779; 10 sites, 17 site×recorder deployments, 2015-04 → 2025-12 |
| Key duplicates (site, recorder, t) | 0 |
| NaN in 25 common bands | 0 (test has NaN minutes; SA gaps are absent rows instead) |
| Sentinel/invalid | 654 rows ≤ 0 dB (min −156.5 dB), all Richards Bay recorder 5708; 653 rows with < 1 dB spread across bands |
| Repeated band vectors | 3,252 (mostly Richards Bay 7005; stuck exports) |
| dur ≠ 60 s | 36,234 rows; 16,896 < 55 s (file-boundary 58 + 2 s splits, Fish Hoek short records) |
| Sampling | Continuous 1-min for most recorders; Cape Recife and Riy Banks 13 min/h; Fish Hoek ST300_201650217 5 on / 5 off; St Francis has 27k gaps |
| Timestamps | export clock; timezone unverified (hour-of-day analyses are flagged accordingly) |
| `sample_rate_hz` | filename-derived and unverified. The 12 kHz recorder has finite 6.3/7.9 kHz bands, which is physically inconsistent with fs = 12 kHz; kept as is and flagged |

Per-recorder statistics: `reports/tables/sa_recorder_summary.csv`; per-band missingness: `sa_band_missingness_by_recorder.csv`.

### Background window bank
Screening (a minute is NaN if any rule fails): dur ≥ 55 s; all 25 bands finite and > 20 dB; band spread ≥ 1 dB; not identical to the previous minute. 15-minute clock-aligned windows with ≤ 3 missing minutes (the test maximum). The grid offset per recorder is chosen to maximise usable windows, which recovers duty-cycled sites. Windows are capped at 4,000 per recorder by random selection with a fixed seed.

Result: **41,841 windows** from 16 deployments at all 10 sites. Fish Hoek ST300_201650217 yields none: its 5-on / 5-off duty cycle is incompatible with the test format. Of the bank windows, 38,137 are complete, 2,363 / 1,315 / 26 miss 1 / 2 / 3 minutes.

**The 1.7 M minutes are not 1.7 M independent examples.** Minutes within a window, windows within a day, and days within a deployment are strongly dependent, and site and recorder effects dominate the variance. This is why validation is grouped by site (see `validation_strategy.md`).

## 4. Relationships and shift
* Band levels are highly co-modulated in both datasets: mean inter-band correlation at minute level is 0.825 (SA) and 0.829 (test).
* **Within-window temporal variability is much higher in the test.** The median within-window s.d. of broadband level is 3.72 dB (test) vs 1.93 dB (SA bank), consistent with transient passage additions.
* **Spectral shape:** the test median normalised spectrum lies between the SA backgrounds and the VTUAD references, which are flatter and relatively high-frequency rich (`figures/eda_vtuad_passages.png`). This is consistent with substantial added VTUAD energy in many test windows.
* Both observations are **diagnostics only**. No model, prior or calibration was fitted to the test inputs.
* Broadband level distributions overlap (test 70–150 dB; SA 45–175 dB). Test lacks the very quiet (< 70 dB) SA mode, which is consistent with test backgrounds from other periods or stations and/or with added energy.

## 5. VTUAD passage references
* 509 vessel clips, 2–23 min (median 3 min), 32 kHz. The 25 bands are fully supported (top edge 8.9 kHz < 16 kHz Nyquist).
* Within-clip broadband p90–p10 range has a median of 4 dB, with a long tail up to 37 dB. Some clips contain impulsive transients of +20–28 dB.
* The normalised spectral shape of VTUAD vessel clips is nearly identical to VTUAD *background* clips. The dominant spectral signature is the recording site/instrument, not the vessel. This shapes the interpretation of what the model learns (see the real-data report).

## 6. Does preprocessing preserve physical meaning?
Yes, within the stated limits: aggregation in linear energy over observed cells only, no imputation of missing minutes (they stay NaN, and the CNN receives zeros *plus* a mask channel), and no rescaling of individual bands. Level-invariant features subtract the window's energy-mean level, which is a pure change of reference in dB. Unit tests check that a missing minute is not treated as silence and that shape, temporal and physics features are invariant to a global level offset.
