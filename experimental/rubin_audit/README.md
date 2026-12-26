# Rubin classification audit · 26 December 2026

This offline experiment asks how class balance, label quality and score calibration affect the archived Rubin results. The broker continues to use the frozen v9.1 LightGBM export. The hybrid chosen in the historical research report is a different model.

## What changed

On the original 321 test objects, the base ensemble matched 224 labels, the catalog stage matched 254, and the v9.1 export matched 263. The first three columns below use the historical labels, including known problems. The last two use the same subset of objects after rechecking their label sources. The subset excludes ambiguous names, outburst tags used as labels and unsupported superluminous types. The frozen score vectors still reflect the original training.

| Measure | Original v2.1 | Original v9.1 | Original blend | Filtered v9.1 | Filtered blend |
|---|---:|---:|---:|---:|---:|
| First choice correct | 224/321 | 263/321 | 268/321 | 235/285 | 243/285 |
| Four or more inputs | 120/158 | 128/158 | 130/158 | 108/132 | 114/132 |
| TNS subset | 19/41 | 21/41 | 20/41 | 21/39 | 21/39 |
| Macro F1 across represented classes | .272 | .333 | .304 | .335 | .296 |
| Mean negative log likelihood | .984 | .782 | .664 | .737 | .608 |
| Multiclass Brier score | .424 | .293 | .260 | .286 | .241 |
| Errors among scores ≥90% | 6/91 | 12/174 | 2/122 | 11/148 | 2/88 |

The filtered blend gained eleven RR Lyrae and one Type Ia match. It lost two eclipsing binaries, one stripped-envelope supernova and one dwarf nova. Twelve gains and four losses give an exact paired two-sided p-value of 0.077. The fraction of high scores fell. This matters when comparing errors above a threshold. The calibrated blend retained 125 high scores with four errors. The decline in macro F1 and losses on rare objects argue against changing live weights.

Each TNS row is part of the corresponding test total. TNS objects were sorted by first observation within each class. The dates overlap across classes. Other splits were stratified and use deterministic ordering. The data have been reviewed many times and the source labels are heterogeneous. Treat the results as retrospective checks. Historical scores are evaluated before display deferrals. Four inputs only tests the count rule. Further detectability checks can withhold additional objects.

## How to repeat the experiment

Use the archived arrays and catalog files on the original research machine. The code checks the hashes of the ordered inputs because the score caches lack identifiers. The archive includes observational records that are distributed separately. A checkout alone has enough information for the unit tests. The analysis used NumPy 2.2.6, SciPy 1.16.0, scikit-learn 1.7.1 and joblib 1.5.1.

Run from the project root and supply fresh output directories.

```sh
python3 scripts/fetch_real_rubin_v21_corpus.py --offline --output-dir tmp/strict-audit
python3 -m experimental.rubin_audit.benchmark --output tmp/archive-comparison
python3 -m experimental.rubin_audit.benchmark --strict-labels tmp/strict-audit/real_rubin_v21_corpus.npz --output tmp/filtered-comparison
```

The builder rechecks saved source strings and preserves old splits. Use `--legacy-v21` only to reproduce the earlier label policy. That policy included SLSN-II under SLSN-I and some broad cataclysmic variable labels under dwarf nova. The experiment joins the strict manifest by exact identifier, requires unchanged labels and rejects moved splits.

The added classifier uses 256 extremely randomized trees on 115 standardized features from the archived 117-column matrix, dropping its two explicit latitude columns. The original model still uses latitude. The training partition estimates the tree splits. The selection partition chooses minimum leaf size, weighting and the convex mixture with frozen scores by log loss. The forest received 30% weight on the original data and 50% on the filtered data. The calibration split fits temperature or regularized class offsets. The test labels never enter these fits. All candidates and the full selection grid are reported. The strict training run reuses historical training-only standardization.

Each output contains a local experimental forest, per-object test scores and a JSON report. It includes per-class precision and recall, confusions, ten score bins, and paired intervals from 4,000 resamples with fixed class counts. These intervals omit field correlations, retraining variability and model selection uncertainty. The class-wise F1 average uses classes with support. Broad accuracy sums probabilities in the five groups defined in `classes_lsst_v2.py` before selecting a group. The old v9 research code used a different grouping of the most likely leaf.

## Next evaluation

Freeze an object list and prediction timestamps before collecting subsequent labels. Exclude old object IDs and spatial aliases, retain difficult examples, and count deferred cases separately. Compare per-class recall and false positives at the same review volume. Require more secure dwarf-nova, eclipsing-binary and stripped-envelope labels across fields before promoting a replacement.

### Which objects enter a high-score list?

Among the 132 filtered test objects with four or more inputs, 74 frozen scores reached 90%. At the same list length, the frozen model made six errors and retained ten objects from TNS. The blend made two errors and retained none from TNS. RR Lyrae and AGN accounted for 71 of its 74 entries. This retrospective comparison shows why the class mix matters when reviewing fewer candidates. The TNS flag comes from the saved label source. Some of those objects could fail other dashboard cuts.

### Galactic and extragalactic contamination

Each cohort now includes a `domains` table for the leading class and the sum of scores by domain. Each contaminant count is divided by the number of objects **selected** for that list. An empty list has no rate. Ties within rounding precision are flagged and retain the leading domain for the audit.

Among the 132 filtered objects with at least four inputs, three of 58 selected extragalactic objects had Galactic references, and three of 74 selected Galactic objects had extragalactic references. All six had four to nine inputs. Using group sums reduced these counts to two in each list but left the exact label count unchanged when selecting the strongest class within the favored group. The archived class mix and metadata completeness affect these fractions. They cannot estimate survey-wide contamination.

## Periodic stars on matched Rubin schedules

The [periodic trial](periodic_trial.py) asks whether simulated curves help distinguish RR Lyrae, eclipsing binaries and Delta Scuti stars. This is a retrospective experiment. Production weights, dashboards and broker data are unchanged.

**The extra examples recovered one true RR Lyrae. All eleven false RR Lyrae calls remained.** On the 132 rechecked test objects with at least four inputs, the three-class specialist changed no leading labels at a fixed 25% weight in any of the five training runs. Selecting the weight and training set on a separate tuning split favored 50% with the expanded real sample. The selected setting changed one four-input Delta Scuti prediction to RR Lyrae. Both 74-object review lists contained six errors. The result provides little support for deployment.

| Training set for the specialist | Weight | Correct of 132 | Mean log loss | TNS in first 74 |
| --- | ---: | ---: | ---: | ---: |
| Frozen v9.1 | 0% | 108 | 0.7543 | 10 |
| Original real | 25% | 108 | 0.7506 | 11 |
| Synthetic | 25% | 108 | 0.7975 | 11 |
| Synthetic then original real | 25% | 108 | 0.7495 | 11 |
| Expanded real | 25% | 108 | 0.7495 | 10 |
| Synthetic then expanded real | 25% | 108 | 0.7518 | 11 |
| Expanded real, selected on validation | 50% | 109 | 0.7526 | 11 |

The 95% paired interval for the selected log loss change spans −0.0314 to +0.0261, conditional on the observed class counts and fitted models. Matches for eclipsing binaries remained 2/6 and Delta Scuti remained 0/3. The specialist can only redistribute the existing probability of these three periodic classes when one already leads. It cannot recover the two Type Ia and two dwarf nova references incorrectly called RR Lyrae. Scores for the other 17 classes stay fixed, but their position in a ranking can change.

### Experimental design

The original training set contains 325 RR Lyrae, 59 eclipsing binaries and five Delta Scuti stars. The second training set adds 97, 27 and two respectively from additional historical v2.3 training IDs with consistent VSX and Gaia matches. These additional rows have at least four inputs, unique catalog matches within one arcsecond and no other selected or original training or evaluation positions within five arcseconds. The reference labels and paths to catalog inclusion can still be biased.

For each of 389 training schedules, four draws of three waveforms produced 4,668 curves. Each triplet shares visit times, filters, measurement errors, a brightness scale and noise. The [simulator](periodic.py) uses the existing periodic generator for the phase profiles, converts magnitudes to signed residuals and varies template offsets by band. It conditions on recorded visits. In particular, simulated measurements at real detection times can fall below the discovery threshold. The simulation does not reproduce the full survey alert selection.

Each specialist uses 34 photometry features, a hidden layer with 24 units and three seeds. There are 320 updates of 48 examples per seed, with sampling weights inversely proportional to the square root of class frequency. Pretraining uses the first half of that budget. The calibration subset fits one temperature per three-seed ensemble. It contains only one Delta Scuti. Selection uses 20-class log loss on 179 validation objects. The trial records the settings before scoring the 132 historical test objects. Those objects have informed prior research. No new independent accuracy measurement is available.

### Reproduce with the private archives

The original score cache, strict manifest and additional training list are private. The runner pins their hashes and refuses to overwrite an existing output folder. The expansion CSV contains string IDs in `oid`, canonical class in `label` and catalog type in `subtype`. The original run used NumPy 2.2.6, SciPy 1.16.0 and scikit-learn 1.7.1. Use the repository root as the working directory.

~~~sh
python3 -m experimental.rubin_audit.periodic_trial \
  --strict /path/to/strict/real_rubin_v21_corpus.npz \
  --expansion /path/to/more_real/training.csv \
  --output tmp/periodic-trial
~~~

The [in-memory tests](../../tests/test_rubin_periodic.py) need no private inputs. The model files, raw records and predictions remain outside the repository.

## Does requiring detections improve short histories?

The [sparse trial](sparse_trial.py) uses complete histories of four to nine recorded inputs. It does not truncate long histories to mimic early alerts. The 457 periodic training objects include 333 from the original archive and 124 additional training objects. Their 379 RR Lyrae, 73 eclipsing binaries and five Delta Scuti stars had only detections, each with an absolute signal-to-noise ratio of at least five.

Four repetitions on each schedule gave 1,828 opportunities to generate matched triplets. Each attempt shared visit times, passbands and errors across the three classes. We kept the first entire triplet meeting the threshold at every donor detection within 16 attempts. Forced measurements would be exempt. We drew an independent, unfiltered triplet for every accepted schedule and repetition. Both arms retained 1,696 triplets on 445 distinct schedules, or 5,088 synthetic curves each. Of the unfiltered curves, 1,298 had at least one subthreshold point. This experiment conditions on the recorded schedule. It cannot reconstruct missed visits or estimate the survey selection function.

The three specialists used the same training budget as the earlier trial. Each had its own temperature fitted on 95 short periodic calibration objects. Selection on 116 short validation objects favored a 50% weight after pretraining on the thresholded simulations and fine-tuning on real histories. The alternatives included zero weight. The runner saves the choice and model before evaluating the historical test set.

| Specialist | Weight | Short matches out of 90 | All matches out of 132 | All-object mean log loss | TNS in first 74 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen v9.1 | 0% | 68 | 108 | 0.75435 | 10 |
| Real only | 25% | 69 | 109 | 0.75306 | 10 |
| Unfiltered then real | 25% | 69 | 109 | 0.75356 | 11 |
| Thresholded then real | 25% | 69 | 109 | 0.75260 | 11 |
| Thresholded then real, validation choice | 50% | 69 | 109 | 0.75793 | 11 |

**Every specialist corrected the same one object.** All 11 false RR Lyrae calls remained, including ten in short histories. The 42 longer histories kept their exact scores. The selected model increased errors in the first 74 from six to seven and worsened mean log loss. These results on a reused archive provide no evidence that conditioning improves classification over training on real examples alone. Keep the frozen model.

Use the same private files as the preceding experiment and a fresh output path.

~~~sh
python3 -m experimental.rubin_audit.sparse_trial \
  --strict /path/to/strict/real_rubin_v21_corpus.npz \
  --expansion /path/to/more_real/training.csv \
  --output tmp/periodic-short-trial
~~~

The [synthetic tests](../../tests/test_rubin_sparse_trial.py) check matched schedules, signed detection thresholds, forced measurements, reproducibility and unchanged scores outside the input range.
