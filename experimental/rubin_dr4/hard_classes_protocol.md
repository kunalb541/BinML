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
