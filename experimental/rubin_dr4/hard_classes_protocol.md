# Which technique helps the hard classes?

Written on 27 December 2026, before any of these runs. Offline only, nothing on the site changes. At most 3 USD of GPU time.

## Known before the start

*Looking the star up.* On the open cells, 1,135 stars have a specific VSX type (the generic names VSX took over from Gaia DR3 are left out).
The type that Gaia DR4 lists is right for 97% of RR Lyrae and 96% of eclipsing binaries, the current ranking for 93% and 87%. So stars that a
catalogue lists need no model. The techniques below are for the others: stars without a listed type, and supernovae.

## Part 1: variable stars

Real objects of the open cells with a first-month light curve, five folds by sky cell. Classes: AGN, RR Lyrae, eclipsing binary, delta
Scuti, dwarf nova, other star. Everything is scored twice, with Gaia visible and with Gaia hidden. Hidden stands for faint new stars.

| Technique | What changes |
|---|---|
| Current | LightGBM as in `fit.py` |
| More Gaia columns | Scatter in the blue and red bands, image shape, temperature, latitude (Gaia visible only) |
| Other learners | CatBoost, XGBoost, extra trees, and the mean of all four |
| Balance | Weights that make every class count the same |
| Network summary | The internal summary of the live networks as extra inputs |
| Fine-tuned network | The live network retrained on the real stars, alone and averaged with the trees |

*Score:* the mean of the shares found for the five star classes. *Rule:* a hash splits the cells in two halves. The best technique is picked on one
half. It counts as a gain only if the other half shows a rise with a 95% interval above zero (resampling cells), and no class with at least
30 stars there falls by more than 2 points.

## Part 2: type of a supernova

Ia, II, Ibc, superluminous or TDE, given that it is a transient. Same five folds as the earlier retraining. Two tests: confirmed Rubin transients
that the live networks never saw, and 1,378 confirmed ZTF transients cut to at most 8 detections in the first 30 days.

| Technique | What changes |
|---|---|
| Live network | Nothing |
| Earlier recipe | Fine-tuning on real objects and the old simulations |
| Corrected simulations | The same with the shards of `simulate.py` |
| Corrected simulations, more ZTF | Three times the share of ZTF and twice that of confirmed Rubin transients |
| Types only | Only typed transients, every type equally often |
| Trees | LightGBM and logistic regression on the network's summary of typed transients |

*Score:* share right, and the mean over types. "Always Ia" is shown next to it. *Rule:* a gain counts if the interval of the mean over types is above zero
on ZTF and the share right on the Rubin objects does not fall. The Rubin set is so small that only changes of about 10 points show up there.

One network per fold here, not three. The sealed cells and the frozen forward predictions stay closed. A technique that wins becomes
a candidate and is not switched on.

**Change during the run** (27 December 2026, after the unchanged live network was scored, together with the simple trees and 3 of the 20 retrained
networks). The live network calls 99% of the ZTF transients dwarf novae, because they are much brighter than what Rubin
alerts on. A rise on ZTF would only show that a technique has seen ZTF. The rule for part 2 now uses a third test instead: the same short ZTF curves,
dimmed to the peak flux and with the noise of a randomly drawn confirmed Rubin transient ("ZTF, as faint as Rubin"). These copies of the other folds
also train "types only" and the trees. "Never saw" means "was not trained on", as in the earlier retraining: 96 objects, some of which helped to choose the live network's settings.

## Result of part 1 (27 December 2026)

Score: mean share found over the five star classes, in points. "Pick" and "confirm" are the two halves of the sky. All numbers are in `results_hard_classes.json`.

| Technique | Gaia visible: pick, confirm | Change on confirm | Gaia hidden: pick, confirm | Change on confirm |
|---|---|---|---|---|
| Current | 82.3, 79.4 | | 48.5, 45.6 | |
| **More Gaia columns** | **85.7, 87.1** | **+7.7 (+2.2 to +11.8)** | | |
| Balance | 83.9, 81.0 | +1.6 (+0.5 to +4.6) | 53.0, 49.5 | +3.8 (+1.6 to +7.1) |
| Network summary | 78.8, 75.5 | -3.9 (-6.5 to 0.0) | 51.4, 48.5 | +2.9 (+2.0 to +3.9) |
| CatBoost | 83.1, 77.5 | -1.9 (-10.1 to +5.3) | 44.8, 45.6 | -0.1 (-4.5 to +3.0) |
| XGBoost | 80.0, 74.6 | -4.8 (-9.9 to -1.5) | 45.2, 46.0 | +0.4 (-3.0 to +3.6) |
| Extra trees | 73.9, 69.3 | -10.1 (-17.5 to -4.6) | 41.8, 42.4 | -3.2 (-8.1 to +0.1) |
| Mean of four learners | 81.8, 77.8 | -1.6 (-5.1 to +0.1) | 46.0, 46.3 | +0.7 (-2.3 to +3.5) |
| Fine-tuned network | 49.1, 44.9 | -34.6 (-42.1 to -25.0) | 49.3, 45.5 | -0.1 (-5.2 to +10.0) |
| Current + fine-tuned network | 77.5, 73.3 | -6.1 (-11.7 to -2.7) | 51.6, 47.3 | +1.6 (-0.9 to +4.2) |

**Gaia visible: more Gaia columns pass the rule.** On the confirm half delta Scuti stars rise from 33% to 62% (24 stars), other stars from 78% to 86%, eclipsing
binaries from 96% to 97%. RR Lyrae go from 97.0% to 96.6%. *Limit:* most labels are Gaia's own class, which rests on the same measurements.
Only 127 of the stars have a specific VSX type. There the columns do no harm (RR Lyrae 94.5% to 95.4%, of 109), but one delta Scuti star proves nothing.
A star that has a Gaia class can simply be looked up, so the gain matters for stars Gaia measured but did not classify. That case has no test yet.

**Gaia hidden: nothing passes.** The pick is "balance", and it costs RR Lyrae 9.5 points (67.3% to 57.8%). Delta Scuti stars are not found by anything (0 or 1 of 24).
A different learner does not help either. With a handful of alerts and no Gaia source the light curve does not hold the answer.

## Result of part 2 (27 December 2026): nothing passes

| Technique | Rubin, 96 objects: % right | Change | ZTF as faint as Rubin, 1,356: mean over types | Change |
|---|---|---|---|---|
| Live network | 54.2 |  | 56.2 |  |
| Always Ia | 53.1 | -1.0 (-10.4 to +8.3) | 33.3 | -22.9 (-25.5 to -20.6) |
| Earlier recipe | 45.3 | -8.9 (-17.2 to -0.5) | 57.7 | +1.4 (-0.8 to +3.6) |
| Corrected simulations | 54.7 | +0.5 (-6.2 to +7.8) | 53.2 | -3.1 (-5.4 to -0.9) |
| Corrected simulations, more ZTF | 51.6 | -2.6 (-10.4 to +5.2) | 53.6 | -2.7 (-5.1 to -0.3) |
| Types only | 38.5 | -15.6 (-26.0 to -5.2) | 72.0 | +15.7 (+13.0 to +18.3) |
| Trees, real only | 52.6 | -1.6 (-11.5 to +8.3) | 71.2 | +15.0 (+12.6 to +17.3) |
| Trees, real and simulated | 49.0 | -5.2 (-14.6 to +4.2) | 68.2 | +12.0 (+9.5 to +14.3) |
| Logistic, real only | 49.5 | -4.7 (-15.6 to +6.2) | 69.4 | +13.2 (+10.7 to +15.5) |
| Live + corrected simulations | 56.8 | +2.6 (-2.1 to +7.8) | 56.3 | +0.0 (-1.7 to +1.7) |
| Live + types only | 50.0 | -4.2 (-11.5 to +3.1) | 68.2 | +12.0 (+9.8 to +14.1) |

Everything that gains on ZTF loses on Rubin, and the corrected simulations do not gain on ZTF. The other averages with the live network are in the result file.

- **The corrected simulations repaired the earlier recipe:** +9.4 points on Rubin (+2.6 to +16.7) over the old simulations. That only brings it back level with the live network.
- **Real ZTF supernovae teach the types, but it does not carry over to Rubin.** "Types only" reaches 82% on whole ZTF curves and 38.5% on Rubin.
- **There is little to learn from.** Half of the 96 Rubin objects have 4 points or fewer. On faint ZTF curves with 3 or 4 points the best technique gets 57%.

*Exploratory, not part of the rule:* averaging the live network with a balanced simple learner that is told how common each type is gives 59% to 60% on Rubin
(+5 to +6 points, intervals from 0 to +12). About 25 combinations were tried and most of the gain comes from answering Ia more often. It needs new confirmed supernovae to test.

# Easy gains without training

1. **A star that measurably moves is not a supernova.** 1,806 of the 6,432 transient calls in the 17,756 audited objects (28%) are on stars with significant parallax or
   proper motion. None of the 57 objects with a TNS type is on one. Of 1,294 objects with a TNS name 35 are, and 33 of these are known variable stars. The second opinion has this rule.
2. **Use the type a catalogue lists.** See the top of this page. 3,179 of the 17,756 objects have a Gaia DR4 type, and the site disagrees on 705. The second opinion does not do this yet.

These counts come from the raw catalogue entries. The project's labels already leave out transients on moving stars, so they cannot test the first point.
