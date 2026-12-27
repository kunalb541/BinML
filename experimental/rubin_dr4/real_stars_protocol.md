# Test for training on many real variable stars

Written on 27 December 2026, before any of the new data was collected.

**Idea.** The physics stage tells AGN, RR Lyrae, eclipsing binaries, delta Scuti stars and dwarf novae apart from only
about 2,000 real objects, few of them rare types. Rubin has seen tens of thousands of stars that Gaia or VSX lists as
variable. Add them to the training of that part (`rank`, `rank_gaia`). Nothing else changes. The live model stays as it is.

**Data.** ANTARES objects with a Gaia DR3 variability or VSX match and one Rubin ID, not among the 17,756 objects of the
earlier evaluation and not within 2 arcsec of one. Light curves from Fink, at least 3 usable detections. Labels from
`labels.py`, unchanged: Gaia DR4 class and VSX type, conflicts dropped.

**Split.** By sky cell, before looking at any result. A hash of the cell name puts one fifth of the new cells aside as the
final test. Those stars are scored once, at the end. Choices (weights, caps, trees) are made on the other cells only.

**Adopt the new ranking part only if all of this holds:**

1. *Old list* (17,756 objects, five sky folds, as in `evaluate.py`): eclipsing binaries found at least 75%, and the gain
   over the current stage has a 95% interval above zero.
2. *Old list*: AGN and RR Lyrae found, confirmed and reported transients kept: none falls by more than 1 point.
3. *New test cells*: the mean of the shares found for the five classes rises, with a 95% interval above zero (resampling
   sky cells), and no class with at least 30 stars falls by more than 2 points.
4. *Stars typed by VSX without the help of Gaia's class*: eclipsing binaries and RR Lyrae together do not get worse.

Gaia supplies most labels and some inputs. The same comparison is therefore repeated with all Gaia inputs hidden and
reported next to the main one. The 12,661 frozen forward predictions are not opened. Some of those objects may be among
the new stars, which must be checked before that test is used to judge this model.

**Change before the final test** (27 December 2026, sealed cells still closed). More stars alone raised eclipsing binaries on
the open cells from 64.5% to 93.4% but cost RR Lyrae about 8 points, which rule 3 forbids. One input was therefore added,
which was not part of the plan above: how much Gaia itself saw the star vary (its flux scatter, with its RUWE). Twelve
settings were compared on the open cells in three rounds. The rules did not change. Gaia's variability class, which supplies most labels,
rests on the same brightness measurements, so this input makes the main comparison partly circular. Rule 4 (stars typed by VSX without
Gaia's class) and the comparison with Gaia hidden are the checks on that.

**Chosen setting:** at most 3,000 new stars per class, 200 trees, square-root class weights times 3 for RR Lyrae and times 2
for delta Scuti stars and dwarf novae, with Gaia's scatter and RUWE as inputs.

**Result** (sealed cells opened once, same day): 12,002 stars in 22 cells. Eclipsing binaries 73.6% to 92.4%, RR Lyrae 95.1% to
95.7%, delta Scuti 14.7% to 44.1%, AGN 99.7% to 99.9%. Rules 2, 3 and 4 hold. Rule 1 held in the run that fixed the setting (85.6%, gain
+1.0 to +29.4) and is on the line with the final code (83.9%, 0.0 to +26.8). See the README for what depends on Gaia.

# Second test: a million simulated events for microlensing

Added on 27 December 2026, before any of it was simulated and before the stars above had been downloaded.

**Idea.** The run with 120,000 simulated events doubled the simulated lenses found, but it also flagged more real objects,
and the gain was gone once the cut was set on real objects. Two things were missing: enough real objects that are not
lenses, and enough different observing patterns. The new stars supply both.

**Training.** About one million simulated events (lenses, and the other classes), with observing patterns taken from the
open sky cells, plus the real objects of the open cells as "not a lens". The first 30 days after the first detection, at
least 4 detections on 2 nights. The three networks behind the live model stay frozen, only a small part on top is trained.

**Comparison.** The unchanged networks on the same light curves. Each method gets its own cut, set on real objects of open
cells that were not used in training, at 1% and at 0.1% flagged. The result is then read on the sealed cells: simulated lenses made
with sealed observing patterns, real objects, and simulated events that are not lenses.

**A gain counts only if all of this holds at the 1% cut on the sealed cells:**

1. More simulated lenses are found, with a 95% interval above zero (resampling sky cells).
2. Real objects are not flagged more often than by the unchanged networks, within the 95% interval.
3. Simulated events that are not lenses are not flagged more often either. Without this check a model could win by
   learning to tell simulated from real light curves, which says nothing about lenses.

There is still no confirmed lens with Rubin alerts in hand. Passing this test makes the part a candidate for the forward test
in `lens_protocol.md`, not for the live site. If a small part on top is not enough, retraining whole networks on a rented
GPU is a separate step, at most 3 USD.

**Result (sealed cells opened once, 27 December 2026): not passed.** Condition 3 fails at the 1% cut, for the small part on top and
for the whole networks retrained. Means of three networks, 4,000 steps. 95% intervals of the change are in brackets.

| Flagged on sealed sky, 1% cut | Unchanged | Small part on top | Whole networks retrained |
|---|---|---|---|
| Simulated lenses (8,000) | 24.0% | 45.5% (+19.2 to +23.3) | 70.1% (+41.3 to +52.0) |
| Real objects (6,377) | 1.99% | 1.60% (-1.01 to +0.01) | 1.33% (-1.40 to -0.09) |
| Simulated events that are not lenses (48,000) | 1.12% | 1.43% (+0.18 to +0.54) | 2.13% (+0.64 to +1.66) |

- Conditions 1 and 2 hold for both. Of 466 real sealed transients the retrained networks flag 2.4%, the unchanged ones 0.4%.
- At the 0.1% cut simulated lenses rise from 14.8% to 28.4% and 47.2%, and neither false-alarm share rises measurably. The rule
  names the 1% cut, so this does not count as a pass. It is a reason for a new test on other sky cells.
- The training used 127 of 128 simulated files and the sealed check 5 of 6, because one never finished and one finished too late. The sealed
  simulations cover 14 sky cells. No confirmed lens was involved: the lenses are simulated on both sides.

# Third test: the same networks at a stricter cut, on new sky

Written on 27 December 2026, after the second test failed and before any data for this one exists. The 0.1% cut was picked because it
looked good in the second test, so that result cannot confirm it.

**Not possible yet.** 30 sky cells hold known variables with Rubin alerts that no earlier step used. Of the 58 objects there with a stored light
curve, none has 4 detections on 2 nights within 30 days. New simulations alone would not test real false alarms.

**Fixed now.** The three wholly retrained networks of the second test, without further training, against the unchanged ones. The score is the
mean lens log-odds. The cuts were set on 4,008 real objects of open cells at 0.1%: 1.269193 unchanged, 4.420043 retrained.

**When.** Once cells outside the list below hold at least 3,000 labelled real objects that are not lenses, in at least 10 cells, each with 4
detections on 2 nights in its first 30 days. Simulated events then use the observing patterns of those cells only. Everything is scored once.

**Pass** only if all of this holds, with 95% intervals from resampling sky cells:

1. More simulated lenses are found, interval above zero.
2. Real objects are not flagged more often: the interval of the change must not lie above zero, and the share itself is at most 0.2%.
3. The same for simulated events that are not lenses, with the interval of the change not above zero.
4. The share of real transients flagged is reported on its own, whatever the outcome.

A pass leads to `lens_protocol.md`, not to the live site.

**Files** (SHA-256, kept outside the repository): `lens_s1.pkl` `b41a25471cd0e8436daa9850c7eb110b63f8eb747b81d48d39883c92207a56df`; `lens_s2.pkl` `26c9e7a6b374bcb982898a21ab8d3a2b8c54cabd3a31d7ca1c0ffb33b314593f`; `lens_s3.pkl` `d8853429576cf7d71836d362a1facb879a1b9aaafd7f6591f0f3ae6a66e86246`.

**Cells already used:** 1_1, 2_2, 2_3, 2_4, 2_5, 3_2, 3_3, 3_4, 3_5, 3_6, 4_15, 4_16, 4_3, 4_5, 4_6, 4_7, 4_8, 5_18, 5_20, 6_22, 6_23, 6_25, 6_26, 6_27, 6_28, 6_29, 6_30, 7_20, 7_21, 7_23, 7_24, 7_25, 7_27, 7_28, 7_29, 7_30, 7_31, 7_32, 7_33, 7_34, 8_0, 8_20, 8_21, 8_30, 8_31, 8_32, 8_33, 8_34, 8_35, 9_33, 9_34, 9_35, COSMOS, ECDFS, EDFS, ELAIS-S1, M49, XMM-LSS.
