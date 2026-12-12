# Test-set EDA: what the 1,500 windows contain

Code: `src/analysis/test_eda.py` (`main()` and `deeper()`), plus the clip matcher `src/models/round9_match.py`.
Tables: `reports/tables/eda_*.csv|json`. Figures: `figures/eda_test_*.png`.
Everything here is label-free. Test inputs are only described: nothing is trained, tuned or calibrated on them. Reference sets are real SA background windows (`SA bank`), `m3_base` (vessel excerpts only) and `m10_dist100` (vessel excerpts plus uncounted VTUAD background-class excerpts).

## 1. Headline: three kinds of event, one of which counts

A burst in a test window is one of the following:

| Event kind | How identified | Test windows containing it | Counted in the target? |
|---|---|---|---|
| **VTUAD vessel excerpt** | best clip-library match is a vessel-passage clip (residual ≤ 1 dB) | 525 (35 %) | **yes** (a "passage reference") |
| **VTUAD background-class excerpt** | best match is one of the 16 background recordings | 505 (34 %) | almost certainly no |
| **Natural SA event** | burst that no VTUAD clip explains, behaving like released SA bursts under any channel fit | ≈ 436 (29 %) | no ("other acoustic activity") |
| No burst | 1–4 kHz contrast < 6 dB | 209 (14 %) | none |

The counts overlap: 148 windows have both a vessel and a background-class event. Vessel and background-class events occur roughly independently (P(both) 0.099 against 0.118 if independent).

**Consequence:** only about a third of windows hold anything that counts, yet roughly 80 % show a VTUAD-like or natural burst. A model that measures "visible added-looking energy" overpredicts badly. That is our leaderboard failure: presence AUC 0.52 and a constant benchmark of 0.754 beating us.

## 2. VTUAD vessel and background-class events are built the same way

Figures: `eda_test_event_source.png`, `eda_test_event_props.png`.

| Property (test, median) | Vessel-clip events | Background-clip events |
|---|---|---|
| Events (residual ≤ 1 dB) | 608 | 560 |
| Peak SNR over floor | 11.1 dB | 12.5 dB |
| Span | 3 min | 3 min |
| Fitted channel tilt | −0.4 dB/decade | −0.2 dB/decade |
| Fraction of window energy | 0.15 | 0.20 |
| Peak position | uniform over minutes 2–14 | uniform over minutes 2–14 |

The two kinds are **indistinguishable by strength, duration, placement or channel**. The organisers used one placement procedure for both and only the source recording differs. Telling them apart therefore needs the *spectral identity* of the source. The fit-margin histogram (best background clip against best vessel clip) is clearly bimodal on test and reproduces `m10_dist100`, not `m3_base`.

## 3. Scaling: the addition is set relative to the background

Figure: `eda_test_scaling_position.png` (left).

| Set | Slope of event level against window floor (1–4 kHz) | Correlation |
|---|---|---|
| **Test**, vessel events | **0.99** | 0.84 |
| **Test**, background events | **1.00** | 0.83 |
| m3_base (our simulator) | 0.78 | 0.72 |

- A slope of exactly 1 means each addition is scaled **relative to its window's background (an SNR)**, not placed at an absolute level. This answers the open question in threads 35624 and 35632.
- The same clip reused in different windows varies in gain by about 15–16 dB (s.d.), matching the spread of floor levels (13 dB).
- Peak-minute SNR over the floor at 1–4 kHz (p10/50/90): test **6 / 15 / 28 dB**, m3_base 7 / 19 / 35 dB. Our simulator's additions are somewhat too strong and too widely spread.

## 4. Which clips and which part of a clip

- **Reuse:** vessel events come from **184 distinct clips** (most reused: 28 times). Background-class events use **all 16** background recordings (up to 96 times each).
- **Vessel types** among matched events, against the strict library: tug 227 (library 188), cargo 156 (97), fishing 65 (34), passengership 44 (71), pleasurecraft 37 (32), **tanker 26 (5)**, other 18 (40), dredger 12 (8), **pilotvessel 9 (2)**. Rare types are over-represented, so the organisers likely sampled with some balance across vessel types rather than uniformly over clips.
- **Excerpt position within the clip** (right panel): roughly uniform in loudness rank (mean 0.52). Excerpts are not chosen around closest approach. Background-class excerpts are uniform over the 30-minute recordings.

## 5. Backgrounds: busier, and partly from unseen stations

Figure: `eda_test_stations.png`, `eda_test_typology.png`.

| Window type | SA bank | m3_base | m10_dist100 | **Test** |
|---|---|---|---|---|
| Flat (contrast < 6 dB) | 82 % | 26 % | 8 % | **14 %** |
| Single burst | 14 % | 54 % | 48 % | **53 %** |
| Multiple bursts | 5 % | 20 % | 44 % | **33 %** |

- **Station fingerprint** (kNN on floor spectra): test floors look most like Richards Bay (496), St Francis (462), St Croix (250) and Saldanha Bay (237). But their distance to the nearest SA floor is far larger than SA-to-SA (median 7.1 against 3.9). 27 % lie beyond the SA 95th percentile, consistent with withheld stations and periods.
- **St Francis-like windows are different:** 62 % have no matched VTUAD event, against about 30 % elsewhere. They are either noisier backgrounds that hide additions, or a withheld station type with fewer additions.
- **Natural bursts are common:** test backgrounds carry far more natural events than a random draw from the SA bank. The organisers evidently picked active periods, or busier withheld stations such as the Saldanha harbour station.

## 6. Format checks

- **Missing minutes:** minute 1 missing in 41.6 %, minute 15 in 6.7 %, and almost nothing else (775 windows complete, 717 missing one minute). Minute-1 gaps are more common in windows with no matched event (54 % against 24–37 %).
- **No duplicated minute vectors** across the 21,766 observed test minutes, so no background period is reused between windows.
- **Precision:** every cell is on the 0.1 dB grid, as in the SA exports. No formatting leak.
- **Mixing rule:** power (linear energy) mixing fits better than amplitude mixing in 92 % of matched windows (round 9).

## 7. Implications for the model

1. **Train on three event kinds.** Vessel excerpts are counted. VTUAD background-class excerpts and natural SA bursts are added to the background and not counted. Round 10 covers the second kind only.
2. **Sample busier backgrounds:** oversample SA windows that contain natural bursts, so their rate approaches the test's (about 30 %, against 18 % in a random bank draw).
3. **Scale additions to the background** with a narrower SNR distribution (peak-minute SNR around 6–28 dB at 1–4 kHz), as in the test.
4. **Sample vessel clips with type balance**, and draw excerpts uniformly within clips.
5. **Use source identity as model input:** the matcher's fit margin (background against vessel), the fitted vessel-event energy and the fitted background-event energy are the most direct evidence of what counts. A model with these inputs can learn the counted share instead of total visible energy.
