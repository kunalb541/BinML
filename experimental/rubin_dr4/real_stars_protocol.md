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
