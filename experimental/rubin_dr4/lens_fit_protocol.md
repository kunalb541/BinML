# Can a physical fit remove the false lenses?

Written on 27 December 2026, before the fit was compared with any network score.

**Why.** Networks retrained on a million simulated first months find three times as many simulated lenses as the live ones, but at the 1% cut they
also flag more simulated events that are not lenses (2.13% against 1.12%) and more real transients (2.4% against 0.4%). See the second test in
`real_stars_protocol.md`. A network can learn how simulated lenses look without checking whether a lens can explain the light curve.

**Rule under test** (`lens_fit.py`). A candidate stays only if a single lens fits all bands (p above 0.001 with 1% extra error) and if the fit beats a
constant and a line per band (BIC) and an exponential outburst (chi-square). In each band the lensed source may be no brighter than 1.1 times the
reference image plus 0.3 times the median measurement error. A missing reference counts as zero. None of these numbers was tuned.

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

**Known bias.** Two thirds of the simulated lenses are single lenses (2,400 of 3,600). They follow the same formula that is fitted, so the share of them
that survives may be too high. How much is not known. The other 1,200 are binary lenses, made with a two-lens model that the fit does not have. The rule can also reject one of
them because the fitted model is wrong for it.

## Result (27 December 2026): not worth a sealed test

All three conditions fail. The third fails on real objects alone, and that is enough. 14,200 new simulations (3,600 lenses: 2,400 single and 1,200 binary) and
4,008 real objects, of which 241 are transients. Scores of the 4,270 real objects agree with those stored in the second test. Numbers are in
`results_lens_fit.json`.

**The simulated rows of the last column are provisional.** The fits were made before an error in the reference flux of simulated objects was corrected, and they
were not run again (see the corrections at the end). The same holds for the shares of simulated events in the text below the table. The first two columns use no
fit, and the last row uses real objects only.

| Flagged at the 1% cut | Live | Retrained | Retrained with the full rule |
|---|---|---|---|
| Simulated lenses, single and binary | 28.3% | 82.3% | 38.4% (-1.4 to +16.1 against live), provisional |
| Simulated, not lenses | 0.7% | 1.4% | 4.4% (+1.4 to +4.5), provisional |
| Real transients | 0.0% | 3.7% | 5.4% (+2.7 to +6.6) |

**Why.** A first month rarely holds enough points. The rule rejects 62% of the simulated lenses, mostly because a line or a constant does as well. It then has to
lower the network's cut to reach 1% of the real objects again, which lets other events in.

**Most false lenses are fitted well by a lens.** A single lens fits 93% of the 146 simulated other events that the retrained networks flag, and all 9 real transients.
Asking for a good fit is therefore not enough within 30 days. Only three rivals were tried: a constant, a line and an exponential outburst. Better rivals, such as
supernova templates, were not tried and are not ruled out.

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

The second condition fails whatever the fits say. 99 of the 125 flagged simulated events that are not lenses have no detection after day 30, and the rule keeps
those. So at least 79.2% are kept, and the limit was 50%. The first condition holds with the fits below, which are provisional.

13,551 new simulations (3,394 lenses: 2,249 single and 1,145 binary) and the same 4,008 real objects. Numbers are in `results_lens_wait_protocol.json`, made by
`lens_fit_report.py --wait`. The counts of single and binary lenses are in `results_lens_wait.json`.

**This table is provisional.** Its fits were also made before the reference flux was corrected and were not run again. Which objects were flagged, and which have
later points, does not depend on the fits.

| Flagged at 30 days, share still kept (provisional) | At 60 days | At 90 days |
|---|---|---|
| Simulated lenses (2,730: 1,813 single, 917 binary) | 98.8% | 98.6% |
| Simulated, not lenses (125) | 98.4% | 96.0% |
| Real objects (40) | 97.5% | 97.5% |

**Why.** Most flagged objects never get another alert: 44% of the simulated lenses, 21% of the simulated others and 13 of the 40 real objects have a detection after day 30. Alerts
stop when an object is back to normal, for a lens and for everything else. Among the 26 simulated others with later points, 81% are still kept (provisional).
What could help is the forced photometry after the last alert, which shows that nothing happened. The stored light curves do not have it.

# Corrections, 29 December 2026

Found in Codex's review of `2ae63af`.

1. **Waiting rule.** The first table of the follow-up also dropped objects without later points when the lens did not fit their first month. The protocol keeps
   them. The table above follows the protocol. The first version gave 97.1% and 95.2% at 90 days and stays in `results_lens_wait.json`.
2. **Reference flux of simulated objects.** It was looked up by the dates of the points. Two objects of one pointing with the same dates shared the reference of
   the later one. This can touch the simulated rows of both studies.
3. **Reference flux of real objects in the follow-up.** All three looks used the median of 90 days, so the first two saw later data. The first study is not
   affected, because its table ends after 30 days.

The code is corrected and tested. **The fits were not run again**, so the size of 2 and 3 in the tables is not known, and the tables are marked as provisional.
Neither can change the two conclusions:

- *First study.* All three conditions had to hold. The third compares real transients under a cut that real objects set, so no simulation enters it, and it fails
  (+2.7 to +6.6 points).
- *Follow-up.* 99 of the 125 flagged events that are not lenses have no later points and are kept by rule. That is 79.2% before any fit is looked at, and the limit
  was half.

Single conditions that depend on simulated fits could still change. These are the first two of the first study and the first of the follow-up.

# Corrections, 30 December 2026

Found in a second review by Codex. No number in the result files changed.

1. **Pass or fail in the follow-up.** The report compared percentages that were already rounded to one decimal, so 2,183 of 2,730 (79.96%) would have passed as
   80.0%. It now compares whole counts. The report gives the same result files as before from the saved fits.
2. **Ceiling for the source.** The rule said "no brighter than the reference image". The code has always allowed 1.1 times the reference plus 0.3 times the median
   measurement error. The text now says so. The code did not change.
3. **Binary lenses.** The text said that all simulated lenses follow the fitted formula. Only the single ones do.
4. **Rival models.** The text said that no better rival model could tell the false lenses apart. Only three rivals were tried, so that was too strong.
5. **Provisional labels.** Both tables and the shares of simulated events in the text are now marked as provisional. The result of the follow-up now begins with the
   part that needs no fit. In the section of 29 December, 79% became 79.2%, and the note on the tables and the last paragraph were added.
6. **Known bias.** The text called the share of single lenses that survives an upper limit. The shared formula can make it too high, but that proves no limit.
