# Project audit: Underwater Vessel Noise Challenge

Status legend used throughout: **[V]** verified directly from files or by computation in this project; **[D]** stated in organiser documentation, not independently verifiable; **[H]** hypothesis/assumption.

Machine-readable inventory with sizes and SHA-256: `reports/file_inventory.csv` (built by `python -m src.analysis.inventory`).

## 1. What the folder contained at the start

| File | Size | Content | Role |
|---|---|---|---|
| `Test (1).csv` | 2.8 MB | 1,500 rows; `ID` (24-hex) + 375 columns `mNN_TOL_<Hz>` | Scored test inputs (inference only) |
| `sample_submission.csv` | 50 KB | `ID, share_added_vessel, score_added_vessel` placeholders 0.0 / 0.5 | Authoritative submission template |
| `maritime_starter_notebook.ipynb` | 11 KB | Format notes, constant baseline (0.1/0.5), **provenance of the additions (VTUAD)**, reference audio→band conversion code | Documentation |
| `South_African_Real_Acoustics/acoustics/*.parquet` | 95 MB, 10 files | 1,715,779 minute records, 74 columns | Unlabelled real backgrounds / real-data analysis |
| `South_African_Real_Acoustics/{README,DATA_DICTIONARY}.md`, `stations.csv`, `recorders.csv`, `SHA256SUMS.txt` | small | Caveats, coordinates (unverified), recorder periods, checksums | Documentation / metadata |

There were **no existing scripts, models, predictions, configs, dependency files, or experiment results**. Nothing to preserve or correct besides the starter notebook's constant baseline (share 0.1), which is not a learned estimate.

Not present (by design, per README [D]): labelled training examples, synthetic training inputs, targets, original SA audio, AIS extracts, test-split membership, withheld stations (e.g. Saldanha *harbour*) and protected test-background periods.

Integrity: all 14 SA files match the supplied `SHA256SUMS.txt` [V].

## 2. Data structure

### Test windows [V]
* 1,500 unique IDs, identical set **and order** to `sample_submission.csv`.
* Columns are exactly `m01..m15` × 25 bands in ascending frequency; reshaping row-major to (15, 25) is verified by column-name reconstruction (`src/data/io.py`, `tests/test_data.py`).
* Band centres 31.6 … 7943.3 Hz = 10^(1.5+0.1k), base-10 decidecades [V from names; D for band edges].
* Values are dB (source-export convention), all on a 0.1 dB grid, range 29.3–152.9 dB.
* Missingness is **whole minutes only** (no partial minutes): 3.26 % of cells; 775 windows complete, 717 miss 1 minute, 8 miss 2–3. Minute 1 is missing in 41.6 % of windows, minute 15 in 6.7 %, others ≤ 0.3 %.
* No station, timestamp, AIS or background identifiers. A row-level join to the SA archive is not possible, and test backgrounds come from withheld periods/stations [D].

### South African archive [V]
* 10 sites, 17 site×recorder combinations, 2015-04 → 2025-12. Schema: provenance (`site, recorder, station_token, sample_rate_hz, file_kind, src_file, file_date`), export timestamp `t` (timezone unverified), `dur` (s), 63 `TOL_*` bands from 0.8 Hz to 288 kHz (25 common bands used), 3 QC flags.
* The 25 common bands are **never NaN** (0 of 42.9 M cells), unlike the test.
* Invalid values: 654 constant rows ≤ 0 dB (min −156.5 dB) in Richards Bay recorder 5708; 653 rows with < 1 dB spread; 3,252 exactly repeated band vectors (mostly Richards Bay 7005).
* `dur ≠ 60` in 36,234 rows (58 s + 2 s file-boundary splits; Fish Hoek short records).
* Duty cycles: Cape Recife and Riy Banks record 13 min/hour; Fish Hoek recorder ST300_201650217 records 5 min on / 5 min off, which **cannot** produce a 15-minute window with ≤ 3 missing minutes like the test. It is excluded from the background bank (documented, not silently dropped).
* No duplicate (site, recorder, t) keys.

### External passage references (obtained in this project) [V]
The starter notebook states the added passage components derive from **VTUAD v1.3.2** (Zenodo 10.5281/zenodo.23037895, CC BY 4.0; upstream ONC Oceans 3.0, CC BY 4.0). We downloaded the strict-interval WAV archives (509 vessel + 16 background clips, 32 kHz mono, 16-bit), verified every part and every clip against the published SHA-256 ledgers, and mapped strict clips to the anonymised registry (525/525 duration matches within 1 s; hull pseudonyms preserved for grouping). 22 clips in the *vessel* folder carry registry label "background" (recorded as a caveat).

## 3. How test examples were constructed

Organiser description [D] (starter notebook "Changes"): VTUAD audio converted to minute-level band energy summaries; absolute digital gain discarded; **time trajectories, relative acoustic channel and energy varied**; combined with measured SA backgrounds. Target = Σ added passage-reference energy / Σ total mixture energy over the same observed minute-band cells [D].

What is *not* published [H territory]: the distributions of the time manipulation, channel filters, energy scaling, presence rate, which VTUAD clips were used, and which SA stations/periods supplied backgrounds. We therefore re-implement the process with broad randomised assumptions (`src/synth/simulator.py`) and test robustness to misspecification instead of claiming a reconstruction. **We do not and cannot reconstruct the true test targets.**

## 4. Energy convention [V/D]
Notebook: band level = 10·log10(band mean-square / reference). Hence linear relative energy ∝ 10^(L/10). All averaging and summing in this project is done on 10^(L/10) over observed cells only. Absolute pressure calibration is not established; all energies are relative.

## 5. Leakage pathways identified (and how they are closed)

| Pathway | Risk | Control |
|---|---|---|
| Shared SA background windows / recorders between train and validation | Very large: random CV RMSE 0.074 vs 0.124 grouped (see validation report) | Site-level folds; all recorders of a site in one fold |
| Same VTUAD clip / same hull in train and validation | Moderate | Hull-level folds (hash of `hull_id`); primary design holds out site **and** hull |
| Recorder 6509 deployed at two sites (Bird Island, St Croix) | Instrument response shared across folds 1 and 3 | Documented residual coupling |
| Test inputs used for fitting/calibration | Prohibited | Test is only passed through fixed per-window transforms and the final models; no statistic is fitted on test |
| Test missing-minute pattern | Input-format statistic, not a label | Simulator masks minute 1 / 15 at rates of 0.40 / 0.06 to match the input format (disclosed; no effect on targets beyond excluding cells) |
| Leaderboard probing | Prohibited | Not done; no Zindi submissions made by this agent |
| ID strings | Possible ordering artefacts | IDs never used as features |

## 6. Compliance notes
* VTUAD/ONC: public, CC BY 4.0, no login or payment; attribution recorded in `reports/external_data.md`. **The challenge rules ask teams to declare external sources on the discussion board; this has to be done by the team (not possible from this environment).**
* SA data: used only inside this project under the challenge terms; not redistributed.
* No AutoML, no paid services, only open-source packages (`requirements.txt`).

## 7. Data flow

```
 SA parquet (real, unlabelled) --screen/window--> background bank (41,841 x 15 x 25 dB)  [V]
 VTUAD WAV (public, CC BY)     --notebook PSD-->  2 s band powers per clip (509 clips)    [V]
                 \                                   /
                  simulator: trajectory, channel, energy, presence, masking   [H: parameters assumed]
                  mix in linear energy -> dB rounded 0.1 -> target by definition [V: definition]
                                   |
              block design: site-fold x hull-fold  -> grouped CV (train/validate)  [V]
                                   |
                  features (fixed per-window) -> LightGBM / CNN / ensemble
                                   |
           final fit on all blocks -> inference on Test (fixed transforms only)
                                   |
             submission (ID order of template) -> independent validator -> CSV
```
Steps marked [H] are where the solution depends on assumptions; their impact is quantified by the misspecification experiments in `reports/model_report.md`.
