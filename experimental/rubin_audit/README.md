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
