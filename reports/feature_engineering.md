# Feature engineering

Code: `src/features/acoustic.py` (tested in `tests/test_core.py`). All features are fixed per-window transforms of the (15 × 25) dB window. Nothing is fitted on any dataset, so there is no leakage route through feature statistics. Aggregation is done in linear energy over observed cells only. Missing minutes stay missing.

| Family | n | Definition | Physical rationale |
|---|---|---|---|
| `level` | 26 | window energy-mean level (dB); per-band energy-mean level | Added energy raises level, but absolute calibration differs between recorders (≈ 30 dB), so it is a weak and recorder-confounded cue |
| `shape` | 37 | per-band share of window energy (dB); least-squares spectral slope (dB/decade); centroid, spread and entropy over log f; low (31.6–200 Hz) / mid (251–1585 Hz) / high (2–7.9 kHz) energy fractions; per-minute slope and high/low ratio variability | The passage reference has a characteristic relative spectrum (vessel source plus Strait of Georgia ambient plus icListen response), and a passage changes the spectral balance over time |
| `bandstat` | 75 | per band: min, s.d. and max over minutes relative to the band energy mean | Transient additions raise particular bands for part of the window |
| `temporal` | 14 | broadband minute series: range, s.d., max−median, median−min, mean and max absolute step, minutes > median + 3 dB, trend, lag-1 autocorrelation; spectral step size (RMS dB change between consecutive minutes); co-modulation (mean inter-band correlation of band time series, overall / low / high) | Passages are sustained, smoothly varying, broadband sources that drive many bands together. Natural backgrounds are more stationary or band-specific (e.g. snapping shrimp at high frequency) |
| `physics` | 12 | share of window energy above a per-band temporal floor (min, p25, p50), overall and per region | Direct physical estimator of transient added energy under a stationary-background assumption |
| `rawnorm` | 375 | every cell minus the window level (NaN kept) | Lets a model learn arbitrary time-frequency patterns |
| `meta` | 1 | number of missing minutes | Format control; target sums exclude missing cells |

Transform choice: models see dB (log-energy) features, because linear energy has cell skewness ≈ 199 and a 124 dB dynamic range. Physically interpretable quantities (energy fractions) are computed in linear energy, and the raw dB values are kept as the `level` family for comparison.

The CNN (`src/models/cnn.py`) uses the raw window instead: (L − window level)/10 plus an observed-minute mask channel, with the window level entering as a single scalar.

## Ablation results
See `reports/model_report.md` §3. Leave-one-family-out and single-family runs use the selected configuration: LightGBM with cross-entropy, trained on background-augmented data, under grouped CV.
