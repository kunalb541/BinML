# From Roman commissioning photometry to a live broker

The proposed service would identify changes in stellar brightness early enough
to help observers decide which sources to inspect. A useful test is whether a
classifier can flag an event before the end of a season while keeping the number
of false alerts manageable. The answer depends on cadence, reference flux and
photometric quality as well as the classifier.

## What can be checked today

| Evidence | What it tests | Main limitation |
| --- | --- | --- |
| [Program 1054 in Bramhaand](roman_archive.md) | Repeatability of measured fluxes, source associations and exposure flags on WFI01 | The F146 series spans 5.37 hours. The viewer assigns no classes. |
| [Synthetic broker replay](broker.md#2-run-a-local-replay) | Ingestion of simulated histories, scoring, alert tiers and persistence | A replay clock does not measure the latency of a live survey feed. |
| [BinML paper](https://arxiv.org/abs/2612.04300) and [RMDC26 example](usage.md) | Partial-season scores and sensitivity to simulated gaps | The selection and noise assumptions limit transfer to observed stars. |
| [Ten-class study](scientific_verification_v2.md) | An alternative class list, architecture and calibration | The public Roman replay uses the six-class model. |

The [public service](https://www.bramhaand.com/) also receives live Rubin alerts.
Rubin difference fluxes, object identifiers and class definitions follow a
different contract. Keep the Roman commissioning sample, Roman simulation and
Rubin stream distinct in exported tables and user interfaces.

## Proposed validation sequence

1. **Trace the observations.** For each input, record product and processing
   version, detector, exposure, filter, time scale, flux unit, uncertainty, flags
   and source association. Preserve the original row alongside any conversion.
   Verify access and redistribution terms for the intended feed.
2. **Measure field effects.** Compare nonvariable control stars within each
   exposure. In the displayed sample the first F146 measurement is fainter than
   the subsequent median for 8,443 of 9,839 sources. Test sensitivity to that
   exposure and to blending before attributing a change to a star.
3. **Replay in observation order.** Establish a baseline using only data available
   before each decision. Record abstentions and missing inputs. Test duplicate,
   late, corrected and interrupted deliveries on an isolated store.
4. **Evaluate on unseen data.** Keep sources and fields used for fitting or tuning
   separate from evaluation. Compare a simple variability rule and the learned
   model at the same review capacity. Report recovery by brightness, cadence
   and event class, time to first alert and false alerts per monitored star-day.
   Report injection recovery separately from performance on labelled real events.
5. **Run in parallel before changing the site.** Measure sustained processing
   rate, queue age, storage growth and recovery after an outage. Check that one
   writer can resume from a recorded position without duplicating events.
   Agree on acceptance thresholds and review the measured results before
   publishing a classification or enabling an external alert feed.

## Where to contribute

The [archive exporter](../scripts/export_roman_commissioning.py) documents
the current sample. The [earlier deployment study](../experimental/deployment/README.md)
and [paired-survey experiment](../experimental/roman_rubin/README.md) provide
simulation context. For implementation and testing, start with [Contributing](../CONTRIBUTING.md).
