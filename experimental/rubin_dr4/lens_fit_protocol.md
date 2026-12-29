# Can a physical fit remove the false lenses?

Written on 27 December 2026, before the fit was compared with any network score.

**Why.** Networks retrained on a million simulated first months find three times as many simulated lenses as the live ones, but at the 1% cut they
also flag more simulated events that are not lenses (2.13% against 1.12%) and more real transients (2.4% against 0.4%). See the second test in
`real_stars_protocol.md`. A network can learn how simulated lenses look without checking whether a lens can explain the light curve.

**Rule under test** (`lens_fit.py`). A candidate stays only if a single lens fits all bands (p above 0.001 with 1% extra error), if the lensed source is
no brighter than the reference image, and if the fit beats a constant and a line per band (BIC) and an exponential outburst (chi-square). None of
these numbers was tuned.

**Data.** Development sky only. 4,008 real objects of the open cells that set the cut in the second test, and new simulations with the observing
patterns of those cells and new random numbers. The sealed cells of the second test stay closed. Simulated transients get the reference flux of a real
transient's host, because without a host the fit would reject them for a reason that real ones do not share.

**Comparison.** Live and retrained networks, each without the rule, without its outburst part, and with all of it. The cut is always set so that 1%
(and 0.1%) of the real objects are flagged *after* the rule.

**Worth a sealed test** if the retrained networks with the full rule, at the 1% cut, compared with the live networks alone,

1. find more simulated lenses, 95% interval above zero (resampling sky cells),
2. do not flag simulated events that are not lenses more often (interval not above zero),
3. do not flag real transients more often (interval not above zero).

The networks of the third test in `real_stars_protocol.md` stay frozen, and so does that test. A rule that passes here needs its own test on new sky.

**Known bias.** The simulated lenses follow the same formula that is fitted, so the share of them that survives is an upper limit.

## Result (27 December 2026): not worth a sealed test

All three conditions fail. 14,200 new simulations (3,600 lenses) and 4,008 real objects, of which 241 are transients. Scores of the 4,270 real objects agree with
those stored in the second test. Numbers are in `results_lens_fit.json`.

| Flagged at the 1% cut | Live | Retrained | Retrained with the full rule |
|---|---|---|---|
| Simulated lenses | 28.3% | 82.3% | 38.4% (-1.4 to +16.1 against live) |
| Simulated, not lenses | 0.7% | 1.4% | 4.4% (+1.4 to +4.5) |
| Real transients | 0.0% | 3.7% | 5.4% (+2.7 to +6.6) |

**Why.** A first month rarely holds enough points. The rule rejects 62% of the simulated lenses, mostly because a line or a constant does as well. It then has to
lower the network's cut to reach 1% of the real objects again, which lets other events in.

**The false lenses really look like lenses.** A single lens fits 93% of the 146 simulated other events that the retrained networks flag, and all 9 real transients.
Within 30 days neither a stricter fit nor a better rival model can tell them apart.

**Seen afterwards, not a test.** Rejecting only what a lens cannot explain costs almost no lenses. For the live networks it lowers the flagged simulated other events
from 0.70% to 0.27% at the 1% cut. For the retrained networks it changes little.

# Follow-up: does waiting help?

Written on 27 December 2026, after the result above and before any light curve longer than 30 days was fitted.

**Idea.** A lens returns to its old brightness and stays there. Other events fade differently, repeat, or keep varying. So flag in the first month as before, and look
again at 60 and at 90 days.

**Rule.** An object flagged at 30 days by the retrained networks (1% cut of the table above, no rule) is dropped if a single lens no longer fits (p below 0.001 with
1% extra error). Nothing else is used and nothing is tuned. Objects without a new detection after day 30 count as kept.

**Data.** Same sky cells, new simulations that run for 90 days, and the same real objects with their later detections.

**Useful** if at 90 days at least 80% of the flagged simulated lenses are kept, and at most half of the flagged simulated other events. Real objects are reported
with their numbers. They are few, so they carry no condition.

## Result (27 December 2026): not useful

The first condition holds and the second fails. 13,551 new simulations and the same 4,008 real objects. Numbers are in
`results_lens_wait_protocol.json`, made by `lens_fit_report.py --wait`.

| Flagged at 30 days, share still kept | At 60 days | At 90 days |
|---|---|---|
| Simulated lenses (2,730) | 98.8% | 98.6% |
| Simulated, not lenses (125) | 98.4% | 96.0% |
| Real objects (40) | 97.5% | 97.5% |

**Why.** Most flagged objects never get another alert: 44% of the simulated lenses, 21% of the simulated others and 13 of the 40 real objects have a detection after day 30. Alerts
stop when an object is back to normal, for a lens and for everything else. Among the 26 simulated others with later points, 81% are still kept.
What could help is the forced photometry after the last alert, which shows that nothing happened. The stored light curves do not have it.

# Corrections, 29 December 2026

Found in Codex's review of `2ae63af`.

1. **Waiting rule.** The first table of the follow-up also dropped objects without later points when the lens did not fit their first month. The protocol keeps
   them. The table above follows the protocol. The first version gave 97.1% and 95.2% at 90 days and stays in `results_lens_wait.json`.
2. **Reference flux of simulated objects.** It was looked up by the dates of the points. Two objects of one pointing with the same dates shared the reference of
   the later one. This can touch the simulated rows of both studies.
3. **Reference flux of real objects in the follow-up.** All three looks used the median of 90 days, so the first two saw later data. The first study is not
   affected, because its table ends after 30 days.

The code is corrected and tested. **The fits were not run again**, so the size of 2 and 3 in the tables is not known. Neither can change the two conclusions:

- *First study.* All three conditions had to hold. The third compares real transients under a cut that real objects set, so no simulation enters it, and it fails
  (+2.7 to +6.6 points).
- *Follow-up.* 99 of the 125 flagged events that are not lenses have no later points and are kept by rule. That is 79% before any fit is looked at, and the limit
  was half.
