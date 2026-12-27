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
