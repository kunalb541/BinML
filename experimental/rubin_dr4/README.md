# Rubin physics stage

One small step after the live Rubin score. It uses numbers that the alerts already carry (brightness before and after,
shape, repeat history) to fix the largest errors of the live list.

Status: tested offline, **not connected to the site**. The code that scores one object now lives in
`broker/second_opinion/`, ready for a second opinion beside the live class.

## Result

17,756 objects from the site on 26 December 2026. The stage was fitted on four fifths of the sky and judged on the
last fifth, five times. Both columns are counted the same way. Intervals are 95% and come from resampling sky areas.

| | Site now | With the stage | Change in points |
|---|---|---|---|
| AGN found (1,760) | 75.3% | 89.5% | +14.1 (+8.7 to +24.9) |
| AGN called transients | 5.7% | 1.2% | -4.5 (-6.4 to -3.4) |
| RR Lyrae found (411) | 90.0% | 96.1% | +6.1 (+3.4 to +9.9) |
| Eclipsing binaries found (118) | 68.6% | 71.2% | +2.5 (-3.0 to +9.0) |
| Confirmed transients kept (52) | 96.2% | 96.2% | 0.0 (-4.4 to +7.0) |
| Reported, unconfirmed transients kept (1,170) | 87.0% | 86.8% | -0.3 (-1.3 to +0.8) |

The last three changes are within the noise.

False supernovae are mostly a problem of one field:

| Supernova calls that physics contradicts | Site now | With the stage |
|---|---|---|
| COSMOS field | 71.7% of 2,619 | 0.4% of 513 |
| All other fields | 2.6% of 3,786 | 1.4% of 2,812 |

A call is contradicted when Gaia shows that the object is a star in our galaxy, or when it was clearly brighter than the
reference image on some visits and clearly fainter on others. The stage uses both facts itself, but the drop does not
depend on that: with Gaia hidden the share over all fields is 1.4% instead of 1.2%, and a stage fitted without the second
fact does as well on it.

"Supernova" is therefore shown as one category first, with the type as a best guess below it. As a category it holds up
well. These are the supernova calls whose true answer is known:

| | Site now (2,966) | With the stage (1,091) |
|---|---|---|
| Real transients | 35.9% (16.9 to 93.7) | 97.5% (96.2 to 98.7) |
| Unchanged stars | 60.5% | 0.3% |
| AGN | 3.1% | 2.0% |

Both find nearly all 50 confirmed supernovae (98.0% and 100.0%) and the same share of the 1,170 reported transients
(86.9% and 86.7%). With Gaia hidden from the stage, 97.0% of its supernova calls are real transients.

95% sets, with all transient classes counted as one answer on both sides:

| | Site now | With the stage |
|---|---|---|
| Hold the truth, AGN | 57.3% | 99.0% |
| Hold the truth, transients | 99.8% | 96.1% |
| Hold the truth, variable stars of the live classes | 93.5% | 95.5% |
| Mean size, all objects | 2.09 | 1.43 |

For other variable stars, which the live score has no class for, the sets hold the truth in only 56% of 99 cases.
The stage passes 6 of the 8 checks in `scorecard.py`, the site 3.

## How far to trust this

- **Gaia is on both sides.** Some reference labels come from Gaia, and the stage uses Gaia too. With Gaia hidden from
  the stage it still finds 87.3% of AGN and 93.4% of RR Lyrae. Eclipsing binaries fall to 66.1%.
- **Chosen on the same list.** Several versions were compared on these objects, so the numbers are a little
  optimistic. New alerts are the real test.
- **It loses some real transients.** The physics alone costs 1.5 points of the reported ones (0.6 to 2.3). The total
  stays level only because all transient classes now vote together. The stage changes 1,262 supernova calls that nothing
  contradicts. 87 of these have a label: 67 are AGN, 20 are real transients.
- **Few confirmed transients.** 48 of the 52 were used to develop the live model. One becomes "Residual": TDE 2018hyz,
  which flared eight years ago and is now close to the noise.
- **Untested answers.** 754 "Residual" answers have no Gaia match. Only two of them have a label, and both are AGN.
- **Weak classes.** Eclipsing binaries stay below the goal of 75%. "Other star" is found in 14 of 102 cases. The stage
  finds 166 of 192 SDSS quasars, the site 174. There are too few delta Scuti stars (15), dwarf novae (12) and
  Cepheids (2) to judge.
- **Probabilities** are a little too high. Answers stated at 90 to 97% are right 91% of the time.

The numbers above are in `results.json`. Those below come from separate checks.

**Supernova types are not improved, and they are weak.** The stage keeps the live order. On 98 confirmed transients
that the live network was not trained on, it names the right type for 46%. Always answering "Ia" would give 54%.

## Why the live score fails

1. It has no answer for "nothing really changed". Stars that moved since the reference image end up as supernovae.
2. In its fine-tuning set most AGN had a host match and most other objects did not, so it reads a host redshift as
   "AGN". Giving 211 variable stars an ordinary host redshift raises the share that the base network calls AGN from
   0.5% to 92%.
3. Its 95% sets hold the truth for only 57% of AGN.

Many objects have no host redshift on the site although Fink has one. Filling these in would help the live score find
AGN and cost it some real transients. With the stage it hardly matters. The table is a replay with 1,630 AGN and 568
reported transients, of which 439 and 83 would get a redshift:

| Host redshifts | AGN found, live | AGN found, stage | Reported kept, live | Reported kept, stage |
|---|---|---|---|---|
| As stored today | 78.8% | 94.4% | 93.0% | 91.2% |
| Missing ones filled in | 85.7% | 94.7% | 91.5% | 90.5% |
| None | 54.1% | 92.8% | 93.1% | 91.0% |

## How it works

In `broker/second_opinion/`, `stage.py` holds the rules, `score.py` applies them to one object and `stage.json.gz` is the
fitted stage (0.3 MB). `fit.py` in this folder makes that file.

- *Residual*: trees on alert physics.
- *AGN or transient*: the same kind of trees plus the live score, combined with two weights.
- *Which variable*: trees that re-rank AGN, RR Lyrae, eclipsing binary, delta Scuti and dwarf nova. For objects with a
  Gaia match they also use its brightness, colour, motion and class.
- A star with significant motion or parallax in Gaia, matched within 0.7 arcsec, is never called extragalactic.
- The trees of the first two never see host match, redshift, sky position, magnitude, number of points, or whether Gaia
  has a match. The live score in the second one does.

```python
from broker.second_opinion.score import PhysicsStage
stage = PhysicsStage.load()
stage.score(live_probabilities, fink_dia_sources, gaia_match)
```

The answer names the category first ("Supernova", "Microlensing", "AGN", ...) and then the likeliest type inside it as a
best guess. It needs only NumPy and pandas and takes about 85 ms per object. It returns `None` when the live model gave no class or
when there are fewer than 3 detections. Missing input raises an error.

## To connect it

**The simple way** is a second opinion: keep the live class, store the answer of the stage in a field of its own and
show it beside the class. No stored class changes, and new alerts show how good the stage really is.

1. Look up the nearest source in `gaiadr4.gaia_source` with the columns in `score.GAIA_COLUMNS` and its distance `sep`
   in arcsec. Leave the DR3 lookup alone, because the live models were trained on it.
2. Also request `r:glint_trail` from Fink. Training dropped those rows.
3. Call the stage with the stored v9.1 probabilities. If Fink or Gaia did not answer, do not score, and try again later.
4. Score the stored objects once, in small batches, because each needs a request to Fink. Refit the stage when the live
   model changes.

**Replacing the class** also needs all of this:

- *Database*: a stage name that starts with `v9`, known to the two guards in `lsst_db.py` that protect `v9.1` and
  counted in `summary_stats`. Otherwise the old class returns on the next visit.
- *Probabilities*: keep the v9.1 answer as well, because the stage must never score its own.
- *95% set*: store `set_95` as `conformal_set_95`. Otherwise the old set stays beside the new class, without an error.
- *Class lists*: `_derive_plasticc_and_superclass`, the superclasses, `domain_scores`, `lsst_agreement.py` and the TNS
  counter in `lsst_db.py` must know "Residual", "Other star", and "Transient" inside a set.
- *Page*: the same names, the note under the set, and the card that shows the v9.1 class.
- *Stored objects*: set `enriched_mjd` to NULL in batches, or the worker never picks them up.

## Tried and dropped: a retrained network

`simulate.py` makes all 20 live classes at real Rubin visit times. 112,032 objects were simulated on AWS, and the
network was retrained on Modal, once with the old and once with the new simulations.

- On 187 confirmed transients held out from the retraining, the new simulations gained 3.2 points in naming the type
  (95% interval -1.6 to +8.6). With so few objects only a gain of about 7 points would show.
- On the 98 of them that the live network was not trained on, the retrained network tells type Ia from the rest no better
  than the live one.
- So the retrained network is not used.

A review after the run found errors in the simulator: lensed stars changed their colour, constant red stars counted as
flare stars, most binary lenses looked like single ones, type IIb had the wrong class, and some transients faded too
fast. They are fixed. The run was not repeated, because this test cannot show a small gain. It makes sense again
with about a thousand confirmed transients outside the training set.

## Run it again

The four tables in DIR, the visit tables and the training data are not in this repository.

```bash
# scorecard and fitted stage, under a minute
python -m experimental.rubin_dr4.evaluate --data DIR --out experimental/rubin_dr4/results.json \
    --model broker/second_opinion/stage.json.gz

# simulate on AWS spot machines, results go to a private S3 bucket
export BINML_V2_BUCKET=<your private bucket>
python -m experimental.rubin_dr4.cloud launch --run NAME --visits visits.parquet --patches patches.parquet
python -m experimental.rubin_dr4.cloud status --run NAME

# train on Modal straight from S3
python -m experimental.rubin_dr4.cloud links --run NAME --out ~/links.json
modal run experimental/rubin_dr4/modal_finetune.py --job JOB --out OUT --plan cv1 --links ~/links.json --sims new
```

AWS keys stay on your computer. Modal only gets links to single files. The links end with your AWS login, within 15
minutes after `aws login`, so make them right before the training. `launch` prints the highest possible cost, and a
timer switches every machine off. The full simulation had a ceiling of $0.30.
