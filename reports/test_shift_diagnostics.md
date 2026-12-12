# Test-vs-constructed shift diagnostics (2026-10-22)

Label-free, distribution-level comparison of test inputs with our constructed windows, approved by the user as a diagnostic. No test labels, no leaderboard scores, no per-window matching of test windows to SA recordings. Nothing here was used to fit a submission model. The starter notebook says "Do not train or calibrate on test inputs", so whether these findings may shape the simulator is an open question (see the end of this report).

Code: `src/analysis/test_shift.py`. Tables: `reports/tables/shift_*.csv`.

## 1. The test set is trivially separable from our constructed data
Five-fold LightGBM, test (1,500) vs constructed (20,000):

| Features | AUC vs `default` | AUC vs `bgaug_strong` |
|---|---|---|
| all | 0.976 | 0.982 |
| no level | 0.974 | 0.979 |
| temporal only (14) | 0.925 | 0.921 |
| shape only | 0.909 | 0.924 |
| level only | 0.853 | 0.877 |

Background augmentation does not reduce the gap. The top separating features are the per-band max at 2.5 kHz and the spectral step size between minutes.

## 2. What differs
* **Spectral shape** of test windows matches our *present* windows (slope median −4.9 vs −4.8 dB/decade; absent −11.8). So either most test windows contain an addition or the withheld backgrounds are brighter.
* **Within-window variability at 1–4 kHz:** a median of 7 dB in test windows, 0.6 dB in SA backgrounds and 4 dB in our present windows.
* **Trajectory shape.** High-band (1–4 kHz) level aligned on its peak:

| Offset (min) | −3 | −2 | −1 | 0 | +1 | +2 | +3 |
|---|---|---|---|---|---|---|---|
| test | −15.5 | −14.9 | −3.1 | 0 | −2.9 | −13.7 | −15.3 |
| ours (present) | −6.7 | −5.1 | −3.3 | 0 | −3.3 | −5.0 | −6.7 |

  The test windows show a sharp burst of about 3 minutes on a flat floor. Ours show a broad envelope.
* **Burst duration:** usually 2–3 minutes within 6 dB of the peak; never more than 7 minutes more than 3 dB above the window median. VTUAD vessel clips last 2 / 3 / 6 minutes (10th / 50th / 90th percentile), so this matches clips used whole at close to natural speed.
* **Burst position:** the peak is uniform over minutes 2–14 and rare at minutes 1 and 15 (14 and 30 of 1,500 windows). The clips appear to be placed fully inside the window. Ours often peak at the edges (truncated placement, envelope mode).
* **Flat windows:** about 130 of 1,500 have no burst (14 or more minutes within 6 dB of the peak).
* **Peak-to-median contrast** at 1–4 kHz: 4.5 / 15.5 / 28.8 dB (10th / 50th / 90th percentile).
* **Missing minutes:** test median 0, ours 1. Our first-minute masking plus the bank's gaps over-mask.

## 3. Implication
The mismatch is in the time trajectory, not in the channel or the background spectra:

| Simulator assumption | Apparent test construction |
|---|---|
| stretch 0.75–5× (log-uniform) | ≈1× (clip length preserved) |
| 50 % window-filling CPA envelope | none apparent |
| placement may truncate at window edges | whole clip inside the window |
| presence 50 % | high (most windows show a burst) |

## 4. Open compliance question
Changing the simulator to match these findings would mean choosing training-data parameters from test-input analysis. That arguably counts as "calibrating on test inputs", which the starter notebook forbids. The options are to ask the organisers, or to justify each change independently of the test set (e.g. "a passage clip is used whole at natural speed" is a plain reading of the construction note) and document that it was also seen in the diagnostics.

## 5. Round 3 result (whole-clip construction)
Suite RMSE (`reports/tables/round3_suite.csv`), worst case over 10 scenarios including `eval_whole_clip`:

| Candidate | eval_whole_clip | worst | mean |
|---|---|---|---|
| R3_strong_nolevel (round-2 model) | 0.100 | 0.176 | 0.131 |
| R3_mix_all (mostly whole clips) | 0.091 | 0.177 | 0.132 |
| R3_whole_all (whole clips only) | 0.085 | 0.291 | 0.208 |

Test-vs-constructed AUC (no level): 0.974 (default), 0.958 (whole_clip), 0.965 (whole_clip_mix).

Conclusion: whole-clip placement is real but small. The old model already scores 0.100 on it, and the shift barely drops. It cannot explain RMSE 0.36.

## 6. Bursts also occur in real backgrounds with nothing added
Share of windows with a 1–4 kHz burst (peak more than 6 dB above the window median, 1–7 minutes more than 3 dB above it), computed on the SA background bank with no addition:

| Site | Burst rate | Median contrast (dB) |
|---|---|---|
| 3 Cape Recife | 1.00 | 14.5 |
| 6 Riy Banks | 0.95 | 7.9 |
| 7 St Francis | 0.66 | 8.8 |
| 1 Richards Bay | 0.36 | 3.0 |
| other 6 sites | 0.03–0.18 | 0.4–2.2 |
| **test** | **0.86** | **15.6** |

Cape Recife backgrounds alone reproduce the test signature without any addition. (Cape Recife and Riy Banks are both 13 min/h duty-cycled. Whether their bursts are natural sound or an artefact of the duty cycle is not yet checked.) If withheld test stations behave like this, our models will read natural bursts as additions. That fits the starter notebook's warning that "real backgrounds can already contain vessels", and it is a better candidate for the gap than the passage shape.

## 7. Check: are the background bursts real sound?
Per-minute 1–4 kHz level relative to its recording-run median (raw SA parquet):

| Site | First minute of run | Minutes 2+ | Last minute |
|---|---|---|---|
| Cape Recife | +14.3 dB | 0 | 0 |
| Riy Banks | +7.9 dB | 0 | 0 |
| Richards Bay | +24.5 dB (2 s partial), then +7.1 dB | 0 | 0 |
| St Francis | 0 | 0 | 0 |

* **Cape Recife and Riy Banks bursts are recorder start-up transients** at the beginning of each 13-minute duty-cycle run, not ambient sound. Richards Bay shows the same artefact in the second minute after each file split (the first is the 2 s partial minute, already screened out). The section 6 lead is therefore mostly an artefact.
* **Bug in our background bank:** screening keeps these first-minute transients (they have dur = 60 s and pass every rule), so training contains spurious bursts labelled share 0. The bank should drop the first minute of each run (two at Richards Bay).
* **St Francis events are real:** 6.2 % of minutes exceed a 1-hour rolling median by more than 6 dB. They are not linked to run boundaries, are commoner by day (≈7.8 % vs ≈5 % at night), last mostly 1–2 minutes and have broadband excess peaking at 0.6–2.5 kHz (10–13 dB). Above 4 kHz the excess is ≈0, whereas test bursts keep ≈14 dB up to 8 kHz, so their spectra differ from the test bursts.
