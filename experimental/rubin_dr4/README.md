# Rubin physics stage

One small step after the live Rubin score. It uses numbers that the alerts already carry (brightness before and after,
shape, repeat history) to check the original prediction.

Bramhaand includes an [opt-in broker preview](../../docs/rubin_second_opinion.md). It is disabled by default.
The experimental result sits beside the stored score. The figures below describe an offline replay.

## Results on the 26 December snapshot

The audit used 17,756 objects from the site on 26 December 2026. The stage was fitted on four fifths of the sky and judged on the
last fifth, rotating through five folds. The baseline is the score stored on that date.
Intervals are 95% and come from resampling sky areas. The broad transient group below
includes eleven classes. The later supernova table counts six classes, so it excludes
the two typed tidal disruption events among the 52 typed transients.

| | Stored score | With the stage | Change in points |
|---|---|---|---|
| AGN found (1,760) | 75.3% | 90.5% | +15.1 (+9.3 to +27.0) |
| AGN called transients | 5.7% | 1.2% | -4.5 (-6.4 to -3.4) |
| RR Lyrae found (411) | 90.0% | 97.6% | +7.5 (+4.7 to +10.7) |
| Eclipsing binaries found (118) | 68.6% | 83.9% | +15.3 (+3.6 to +26.9) |
| Confirmed transients kept (52) | 96.2% | 96.2% | 0.0 (-4.4 to +7.0) |
| Reported, unconfirmed transients kept (1,170) | 87.0% | 86.8% | -0.2 (-1.3 to +1.0) |

The intervals for the two transient comparisons include zero. These numbers use the original winning class as the baseline. Below we also compare the methods with family voting on both sides.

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

Version 3 changes no tree. When Gaia DR4 lists the matched source as RR Lyrae or eclipsing binary, the answer is that
type and is marked as coming from the catalogue. Delta Scuti, Cepheid and cataclysmic variable are shown as a note and change nothing. The probabilities stay the model's own. When Gaia gives the matched source a quasar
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
all 520 labelled objects whose answer Gaia names, so the audit cannot test the names. The check for them is another set: 1,135 stars of
the open sky cells with a specific VSX type. The generic names that VSX took over from Gaia DR3 do not count.

| Same type as VSX (sky not used in the fit) | Ranking part alone | With the name from Gaia |
|---|---|---|
| RR Lyrae (941) | 93.4% | 97.7% |
| Eclipsing binaries (140) | 87.1% | 96.4% |

Gaia lists 1,075 of these stars under one of four types, and VSX has the same type for 1,054 of them. Only the first two types name the answer:

| Name from Gaia | Same type in VSX | Share | Exact 95% interval |
|---|---|---|---|
| RR Lyrae | 911 of 915 | 99.6% | 98.9 to 99.9 |
| Eclipsing binary | 134 of 149 | 89.9% | 83.9 to 94.3 |
| Cepheid | 5 of 6 | 83.3% | 35.9 to 99.6 |
| Delta Scuti | 4 of 5 | 80.0% | 28.4 to 99.5 |

- 1,093 of the 1,135 answers have the VSX type, 1,040 without the names. 54 change to the VSX type, 1 away from it and 2 from one other type to another.
- **VSX and Gaia are not independent**, because Gaia's classifier was trained on published types. The intervals are binomial and treat every star as
  independent. They describe agreement on these selected stars, not how often a name is right for a new alert.
- **Cepheids and delta Scuti rest on 6 and 5 stars.** That is too few to judge, so these two names are a note. An earlier version let them name the answer
  too, and 1,098 of the 1,135 answers then had the VSX type.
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
**can we test that claim?** The available data only tell us where diagnostic flags
concentrate. Most flagged calls in the stored scores come from COSMOS. Independent
labels would be needed to compare false positive rates between fields.

| Supernova calls with a diagnostic flag | Stored score | With the stage |
|---|---|---|
| COSMOS field | 71.7% of 2,619 | 0.4% of 514 |
| All other fields | 2.6% of 3,786 | 1.4% of 2,814 |

A flag means a Gaia match within 0.7 arcsec with parallax above 5σ or motion above
6σ, or significant difference flux of both signs with the minority sign accounting
for at least 15% of significant points. These are review flags. Neither establishes
a misclassification. The stage uses related evidence. The typed transient sample
also excludes motion-flagged stars, which limits its value for testing that exclusion.
See [reference selection](labels.py) and [feature definitions](../../broker/second_opinion/features.py).

With Gaia hidden, 1.4% of stage calls across fields have a flag, compared with 1.2%
with Gaia included.

### Supernova calls with a reference

The category groups SNIa, SNIa-91bg, SNIax, SNIbc, SNII and SLSN-I. The table includes only calls with a reference, which can be an untyped report. The two lists have different denominators.

| | Stored score (2,966) | With the stage (1,092) |
|---|---|---|
| Typed or reported transients | 35.9% (16.9 to 93.7) | 97.5% (96.2 to 98.7) |
| Gaia stars without catalogued variability | 60.5% | 0.3% |
| Variable stars | 0.5% | 0.2% |
| AGN | 3.1% | 2.0% |

Of 3,328 stage calls, 2,236 had no reference. The other 1,092 included 50 confirmed supernovae and
1,015 untyped reports, giving 1,065/1,092 (97.5%) with a transient reference. For the original 6,405 calls,
the corresponding fraction was (49 + 1,017)/2,966 (35.9%). The labeled subsets are highly selected.
**Neither fraction measures supernova precision.** With Gaia hidden from the stage, 96.9% of its calls
with a reference coincided with a typed or reported transient.

Of the 50 confirmed supernovae in the audit, the original model selected 49 and the stage selected all 50.
Of the 1,170 untyped reports, they selected 86.9% and 86.8%, respectively. These are retrospective recovery
fractions. The overlap with model development limits generalization.

### What the 95% sets contain

For comparison, all transient classes count as one answer. The stored baseline uses
a conformal set. The stage accumulates ranked probability mass to 95% after grouping
the transients. That rule gives no conformal coverage guarantee. The denominators
below count nonempty sets with a reference for that group.

| | Stored score | With the stage |
|---|---|---|
| Include the reference, AGN (1,665) | 57.3% | 99.0% |
| Include the reference, transients (1,169) | 99.8% | 96.1% |
| Include the reference, variable stars of the live classes (551) | 93.5% | 97.3% |
| Mean size of nonempty sets | 2.09 | 1.38 |

For other variable stars, which the live score has no class for, the sets hold the truth in only 62% of 99 cases.
The stage passes 7 of the 8 checks in `scorecard.py`, the site 3. It still rejects one typed transient as a residual.

## How far to trust this

- **Gaia is on both sides.** Some reference labels come from Gaia, and the stage uses Gaia too. With Gaia hidden from
  the stage it still finds 88.5% of AGN and 93.7% of RR Lyrae. Eclipsing binaries fall to 66.1%.
- **Chosen on the same list.** Several versions were compared on these objects, so the numbers are a little
  optimistic. New alerts are the real test.
- **Family voting changes the baseline.** Among the 1,170 untyped reports, the original
  winning class retained 1,018, family voting on the original scores retained 1,032,
  and the stage retained 1,016. With family voting on both sides, recovery fell from
  88.2% to 86.8% (−1.4 percentage points, 95% interval −2.3 to −0.4). Separately,
  the stage changed 1,260 supernova calls without either diagnostic flag. Of the 87
  with a reference, 67 were AGN and 20 were transients.

- **Few confirmed transients.** 48 of the 52 were used to develop the live model. One becomes "Residual": TDE 2018hyz,
  which flared eight years ago and is now close to the noise.
- **Untested answers.** 743 "Residual" answers have no Gaia match. Only two of them have a label, and both are AGN.
- **Weak classes.** "Other star" is found in 27 of 102 cases. The stage
  finds 166 of 192 SDSS quasars, the site 174. There are too few delta Scuti stars (15), dwarf novae (12) and
  Cepheids (2) to judge.
- **Calibration.** Among 808 answers scored between 90% and 97%, the mean score was 94.5%. After grouping transients, 735 of 808 (91.0%) agreed with the reference.

The [v2 scorecard](results_v2.json) records the main comparison. See [version 1](results.json) for the earlier run and the [real-star protocol](real_stars_protocol.md) for the sealed-sky results. The following checks use separate samples.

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

The simulation used for this run had errors in lens colours, constant-star labels,
binary-lens visibility, Type IIb mapping and transient fading. Exclude those files
and checkpoints from new training. The later [hard-class study](hard_classes_protocol.md)
tested corrected simulations on 96 Rubin and 1,356 dimmed ZTF objects. No tested
transient method met both criteria. See the [lens protocol](lens_protocol.md)
for the separate microlensing qualification criteria.

## Run it again

The four tables in DIR, the visit tables and the training data are not in this repository.

```bash
# Recompute the scorecard in a fresh directory, leaving the frozen artifacts alone.
out=$(mktemp -d)
python -m experimental.rubin_dr4.evaluate --data DIR --more STARS --out "$out/results.json"
```

## Historical cloud work

The offline preview requires no cloud deployment. The [simulation launcher](cloud.py)
and [training entry point](modal_finetune.py) are separate, billable workflows.
The launcher reads `BINML_V2_BUCKET` from the environment. Its `links` subcommand
requests six hours by default (`--hours`), subject to earlier credential expiry.
Keep temporary download links and their files private. The historical budget estimate
does not cap actual charges. Verify the dataset revision, plan, stop conditions
and resource cleanup for any future run.
