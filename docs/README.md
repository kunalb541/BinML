# BinML and Bramhaand documentation

[Open Bramhaand](https://www.bramhaand.com/) · [API explorer](https://www.bramhaand.com/docs) · [Release versions](releasing.md) · [Glossary](glossary.md)

## Choose the data you need

| Goal | Start here | What you can infer |
| --- | --- | --- |
| Inspect a Rubin alert, light curve or cutout | [Dashboard and API](broker.md) · [Read-only examples](../deploy/brahmaand-integration.md) | Live and historical data from ANTARES and Fink. Model scores and catalog associations are separate evidence. |
| Inspect measured Roman photometry | [Roman commissioning archive](roman_archive.md) | A fixed sample from program 1054. No classifications are assigned. |
| Try the Roman broker | [Local replay](broker.md#2-run-a-local-replay) | The default replay uses synthetic events. RMDC26 is also simulated. |
| Check ingestion and plot availability | [Operations](operations_security_scaling.md) · [Streaming history](../unified_streaming_plan.md) | Web readiness, last completed poll, recovery and replay completion answer different questions. |

## Use or evaluate a model

- **Six-class BinML.** [Python and CLI](usage.md), [architecture](architecture.md),
  [model card](model_card.md) and [legacy model](legacy_3class.md). Read the
  [methods paper](https://arxiv.org/abs/2612.04300) for the Roman-like benchmark.
- **Training and evaluation.** Start with the [local walkthrough](pipeline.md#local-training-and-evaluation).
  Consult the [data format](data_format.md), [training history](training.md),
  [split audit](leakage_audit.md) and [evaluation protocol](evaluation.md).
- **Rubin.** The [model studies](lsst_architecture.md) describe specific test cohorts.
  See [second opinion](rubin_second_opinion.md) for the optional comparison and
  [experiments](../experimental/README.md) for the evidence behind it.
- **Roman research.** The [ten-class verification log](scientific_verification_v2.md)
  documents a separate research pipeline. The [Roman proposal](proposal.md)
  describes the evidence needed before live classification.

## Maintain the project

[Contributing](../CONTRIBUTING.md) · [Shared worktrees](agent_handoff.md) ·
[Security reports](../SECURITY.md) · [Releases](releasing.md) · [Changelog](../CHANGELOG.md)

The [paper build](../paper/README.md) and [validation archive](../validation/) preserve
the research record. The [September audit](AUDIT_2026-09-09.md) and verification
logs from [11 September](VERIFICATION_2026-09-11.md), [12 September](VERIFICATION_2026-09-12.md),
[the follow-up](VERIFICATION_2026-09-12b.md) and [20 September](VERIFICATION_2026-09-20.md)
refer to their dated revisions. The [July design](design/v5_multiband_multiclass.md),
[planning notes](notes/) and [AWS study](aws_v2_credits_plan.md) document earlier
choices. Use the current operations guide for deployment.
