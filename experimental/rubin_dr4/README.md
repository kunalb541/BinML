# Rubin physics stage

One small step after the live Rubin score. It uses numbers that the alerts already carry (brightness before and after,
shape, repeat history) to check the original prediction.

Bramhaand includes an [opt-in broker preview](../../docs/rubin_second_opinion.md). It is disabled by default.
The experimental result sits beside the stored score. The figures below describe an offline replay.

## Result

The audit used 17,756 objects from the site on 26 December 2026. The stage was fitted on four fifths of the sky and judged on the
last fifth, five times. Both columns are counted the same way. Intervals are 95% and come from resampling sky areas.

| | Site now | With the stage | Change in points |
|---|---|---|---|
| AGN found (1,760) | 75.3% | 90.5% | +15.1 (+9.3 to +27.0) |
| AGN called transients | 5.7% | 1.2% | -4.5 (-6.4 to -3.4) |
| RR Lyrae found (411) | 90.0% | 97.6% | +7.5 (+4.7 to +10.7) |
| Eclipsing binaries found (118) | 68.6% | 83.9% | +15.3 (+3.6 to +26.9) |
| Confirmed transients kept (52) | 96.2% | 96.2% | 0.0 (-4.4 to +7.0) |
| Reported, unconfirmed transients kept (1,170) | 87.0% | 86.8% | -0.2 (-1.3 to +1.0) |

The last two changes are within the noise.

### More real stars (version 2)

The part that tells AGN and variable stars apart now also learns from up to 3,000 stars per class out of 27,645 further
Rubin objects that Gaia or VSX lists as variable. It also sees how much Gaia itself saw the star vary. The test was
[written down first](real_stars_protocol.md). 12,002 of the new stars in 22 sky cells were put aside and scored once:

| Found on sealed sky, ranking part alone | Version 1 | Version 2 |
|---|---|---|
| Eclipsing binaries (2,439) | 73.6% | 92.4% |
| RR Lyrae (1,199) | 95.1% | 95.7% |
| Delta Scuti (68) | 14.7% | 44.1% |
| Dwarf novae (16) | 75.0% | 87.5% |
| AGN (8,069) | 99.7% | 99.9% |

- The gain for eclipsing binaries is +18.9 points (+14.7 to +30.2). The two new Gaia inputs alone, without the new stars, reach 81.4%.
  For RR Lyrae they reach 97.4%, so the new stars cost that class 1.6 points.
- **On the old list the gain is borderline.** Against version 1 eclipsing binaries rise from 71.2% to 83.9%, with 17 wins and 2
  losses among 118 stars. The 95% interval was +1.0 to +29.4 in the run that fixed the setting and 0.0 to +26.8 with the final
  code, which draws another random 3,000 per class. The protocol asked for more than zero.
- **It leans on Gaia.** Most labels are Gaia classes and rest on the same brightness measurements as the new input. Of the 57 eclipsing binaries
  typed by VSX alone, version 1 finds 30 and version 2 finds 37. With Gaia hidden, eclipsing binaries on the sealed sky rise from
  8.6% to 55.4%, but RR Lyrae fall from 84.4% to 67.1%. Expect that loss for stars without a Gaia match.

### What Gaia already knows (version 3)

Version 3 changes no tree. When Gaia DR4 lists the matched source as RR Lyrae, eclipsing binary, delta Scuti or Cepheid, the answer is that
type and is marked as coming from the catalogue. The probabilities stay the model's own. When Gaia gives the matched source a quasar
probability above 0.9 and it does not move, the answer cannot be "Residual", and that share goes to AGN. The tables above leave both
steps out, because most of their reference labels are those same Gaia classes.

A name taken from Gaia is catalogue information with its source stated. It is not a calibrated gain of the model.

**Learned part against the final answer.** `final_report.py` scores both on the audit objects, each by trees that never saw its part of the
sky, and splits every class by where its label comes from (`results_final_output.json`). Of 6,431 labelled objects, 4,617 have their label from Gaia.
Labels of AGN and variable stars do not count when the object carries the development flag, which means that it, or an object close to it, was used to
develop the live model. Labels of transients (74 such objects) and unchanged stars count in any case. One unchanged star carries the flag, only because
it lies 3.8 arcsec from a tidal disruption event that was used.

| Found | Label from | Objects | Learned part | Final answer |
|---|---|---|---|---|
| AGN | Gaia | 1,025 | 95.0% | 98.4% |
| AGN | elsewhere | 640 | 96.1% | 97.2% |
| Transients | reports | 1,169 | 91.1% | 91.1% |
| RR Lyrae | Gaia | 408 | 98.3% | 100% |
| Eclipsing binaries | Gaia | 112 | 88.4% | 100% |
| Unchanged stars | Gaia | 2,947 | 98.7% | 98.7% |

**Where a name from Gaia is compared with a label from Gaia, the result proves nothing**, because the last step reads the label. That is so for
all 537 labelled objects that Gaia names, so the audit cannot test the names. The check for them is another set: 1,135 stars of
the open sky cells with a specific VSX type. The generic names that VSX took over from Gaia DR3 do not count.

| Same type as VSX (sky not used in the fit) | Ranking part alone | With the name from Gaia |
|---|---|---|
| RR Lyrae (941) | 93.4% | 97.6% |
| Eclipsing binaries (140) | 87.1% | 96.4% |

Gaia names 1,075 of these stars, and VSX has the same type for 1,054 of them:

| Name from Gaia | Same type in VSX | Share | Exact 95% interval |
|---|---|---|---|
| RR Lyrae | 911 of 915 | 99.6% | 98.9 to 99.9 |
| Eclipsing binary | 134 of 149 | 89.9% | 83.9 to 94.3 |
| Cepheid | 5 of 6 | 83.3% | 35.9 to 99.6 |
| Delta Scuti | 4 of 5 | 80.0% | 28.4 to 99.5 |

- Of the 1,135 answers, 60 change to the VSX type, 2 away from it and 3 from one other type to another. 5 of the 60 are Cepheids, a type that the ranking part cannot give.
- **VSX and Gaia are not independent**, because Gaia's classifier was trained on published types. The intervals are binomial and treat every star as
  independent. They describe agreement on these selected stars, not how often a name is right for a new alert.
- **Cepheids and delta Scuti rest on 6 and 5 stars.** That is too few to judge. Whether these two types should name the answer is to be decided before
  the second opinion is switched on. With only the other two types named, 1,093 of the 1,135 answers have the VSX type instead of 1,098.
- **AGN are left out on purpose.** 21 reported transients in the audit are on a listed AGN, and a supernova or a tidal disruption
  can happen in one. Gaia's solar-like and other weakly variable stars are left out too, because their variability does not explain an alert.
- **Cataclysmic variables are evidence only.** Gaia's class holds more than dwarf novae, so it is shown and changes nothing. Taking it for
  "dwarf nova" would have found 12 more of 74 in the audit.
- **Quasars.** The step was added after a look at 494 live alerts, where version 2 called five sure Gaia quasars "Residual". On the audit
  it changes 44 of 15,824 answers. 43 of them are labelled AGN, though mostly by Gaia itself, and all 8 with an SDSS spectrum are quasars.
  No reported transient changes.
- **Dwarf novae without a Gaia match are doubtful.** The model calls 153 objects dwarf novae although Gaia has no source there. 17 of them are
  reported transients. In COSMOS2020, the DESI Legacy Survey, X-ray and infrared catalogues, 35 of 127 have a visible counterpart: 31 are galaxies
  or active galaxies, 4 are undecided points and none is a known star. Of five VSX dwarf novae without a Gaia match the model finds one.
- **Height above the disc is a note, not a rule.** A first draft gave no dwarf-nova probability to an object that would have to lie more than
  5 kpc above the disc of the Milky Way. Codex's review stopped it: 73 of the 131 changed objects only ever faded, so their difference flux says
  nothing about the peak of an outburst, and three of the five VSX dwarf novae above lost all their probability. The dashboard now only says that such a
  call is doubtful, from the total brightness, and only when the object has brightened.

False supernovae are mostly a problem of one field:

| Supernova calls that physics contradicts | Site now | With the stage |
|---|---|---|
| COSMOS field | 71.7% of 2,619 | 0.4% of 514 |
| All other fields | 2.6% of 3,786 | 1.4% of 2,814 |

A call is contradicted when Gaia shows that the object is a star in our galaxy, or when it was clearly brighter than the
reference image on some visits and clearly fainter on others. The stage uses both facts itself, but the drop does not
depend on that: with Gaia hidden the share over all fields is 1.4% instead of 1.2%, and a stage fitted without the second
fact does as well on it.

"Supernova" is therefore shown as one category first, with the type as a best guess below it. The table includes only calls with a reference, which can be an untyped report. The two lists have different denominators.

| | Site now (2,966) | With the stage (1,092) |
|---|---|---|
| Typed or reported transients | 35.9% (16.9 to 93.7) | 97.5% (96.2 to 98.7) |
| Unchanged stars | 60.5% | 0.3% |
| AGN | 3.1% | 2.0% |

Of 3,328 stage calls, 2,236 had no reference. The other 1,092 included 50 confirmed supernovae and
1,015 untyped reports, giving 1,065/1,092 (97.5%) with a transient reference. For the original 6,405 calls,
the corresponding fraction was (49 + 1,017)/2,966 (35.9%). The labeled subsets are highly selected.
**Neither fraction measures supernova precision.** With Gaia hidden from the stage, 96.9% of its calls
with a reference coincided with a typed or reported transient.

Of the 50 confirmed supernovae in the audit, the original model selected 49 and the stage selected all 50.
Of the 1,170 untyped reports, they selected 86.9% and 86.8%, respectively. These are retrospective recovery
fractions. The overlap with model development limits generalization.

95% sets, with all transient classes counted as one answer on both sides:

| | Site now | With the stage |
|---|---|---|
| Hold the truth, AGN | 57.3% | 99.0% |
| Hold the truth, transients | 99.8% | 96.1% |
| Hold the truth, variable stars of the live classes | 93.5% | 97.3% |
| Mean size, all objects | 2.09 | 1.38 |

For other variable stars, which the live score has no class for, the sets hold the truth in only 62% of 99 cases.
The stage passes 7 of the 8 checks in `scorecard.py`, the site 3. It still rejects one typed transient as a residual.

## How far to trust this

- **Gaia is on both sides.** Some reference labels come from Gaia, and the stage uses Gaia too. With Gaia hidden from
  the stage it still finds 88.5% of AGN and 93.7% of RR Lyrae. Eclipsing binaries fall to 66.1%.
- **Chosen on the same list.** Several versions were compared on these objects, so the numbers are a little
  optimistic. New alerts are the real test.
- **It loses some real transients.** The physics alone costs 1.5 points of the reported ones (0.6 to 2.3). The total
  stays level only because all transient classes now vote together. The stage changes 1,260 supernova calls that nothing
  contradicts. 87 of these have a label: 67 are AGN, 20 are real transients.
- **Few confirmed transients.** 48 of the 52 were used to develop the live model. One becomes "Residual": TDE 2018hyz,
  which flared eight years ago and is now close to the noise.
- **Untested answers.** 743 "Residual" answers have no Gaia match. Only two of them have a label, and both are AGN.
- **Weak classes.** "Other star" is found in 27 of 102 cases. The stage
  finds 166 of 192 SDSS quasars, the site 174. There are too few delta Scuti stars (15), dwarf novae (12) and
  Cepheids (2) to judge.
- **Probabilities** are a little too high. Answers stated at 90 to 97% are right 91% of the time.

The numbers above are in `results_v2.json`. `results.json` keeps those of version 1. Those below come from separate checks.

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
fitted stage (0.6 MB). `fit.py` in this folder makes that file.

- *Residual*: trees on alert physics.
- *AGN or transient*: the same kind of trees plus the live score, combined with two weights.
- *Which variable*: trees that re-rank AGN, RR Lyrae, eclipsing binary, delta Scuti and dwarf nova. For objects with a
  Gaia match they also use its brightness, colour, motion, variability and class.
- A star with significant motion or parallax in Gaia, matched within 0.7 arcsec, is never called extragalactic.
- A star type that Gaia DR4 lists for the matched source names the answer at the end, and a sure Gaia quasar is never a residual, see version 3 above.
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

## Broker integration

The [preview](../../docs/rubin_second_opinion.md) requires four valid model inputs and four usable Fink detections.
It keeps the existing DR3 inputs for the primary model. The optional stage uses a separate DR4 match.
The frozen primary result is never replaced. Both scores need independent checks on later data.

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

The experimental simulator now models noise by band, two reference epochs and an empirical alert selection.
The earlier simulation files and checkpoints predate these fixes. Exclude them from new training.
See the [prospective evaluation protocol](lens_protocol.md) for the data and evidence needed before a fine-tune.

## Run it again

The four tables in DIR, the visit tables and the training data are not in this repository.

```bash
# Recompute the scorecard in a fresh directory, leaving the frozen artifacts alone.
out=$(mktemp -d)
python -m experimental.rubin_dr4.evaluate --data DIR --more STARS --out "$out/results.json"
```

The following cloud commands are historical examples. They incur charges and are unnecessary for the preview.

```bash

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
