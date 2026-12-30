# Research experiments

The studies here are separate from the six-class BinML manuscript and its validation.
Their sample definitions and decision rules matter when comparing results. A saved
scorecard records an experiment. The [broker guide](../docs/broker.md) describes
which features the site currently uses.

| Question | Evidence and limits |
| --- | --- |
| How do historical Rubin scores compare with alternative fits? | [Rubin audit](rubin_audit/README.md) compares frozen scores, calibration fits and tree ensembles on several cohorts. |
| Can a second score flag problematic calls? | [Rubin physics stage](rubin_dr4/README.md) describes an offline evaluation. The [broker preview](../docs/rubin_second_opinion.md) is disabled by default. |
| Does adding real variable stars help? | [Real-star protocol](rubin_dr4/real_stars_protocol.md) and [hard-class comparisons](rubin_dr4/hard_classes_protocol.md) report results by class. Some Gaia measurements also contribute to reference labels. No tested transient variant passed both comparisons. |
| How should a lens classifier be evaluated? | The [lens protocol](rubin_dr4/lens_protocol.md) separates simulated sensitivity from false alerts on real data. |
| Could combining two surveys help? | [Paired Roman and Rubin simulations](roman_rubin/README.md) use synthetic sources. The [commissioning archive](../docs/roman_archive.md) has no joint classifications. |
| How might Roman ingestion work? | The [original deployment study](deployment/README.md) records an RMDC26 prototype. The [current proposal](../docs/proposal.md) describes what remains to validate. |
