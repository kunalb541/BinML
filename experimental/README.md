# experimental/

Side projects that are **not part of the BinML paper, its validation, or the released package**. Nothing here is
reviewed, versioned as a result, or used by `paper/`. Numbers in these notes are estimates or quick measurements
unless a file under `validation/` is cited.

- [`deployment/`](deployment/README.md) — how a BinML-style classifier could run on real Roman Galactic Bulge Time
  Domain Survey data: data access, alert streams, a cheap AWS plan, a CPU benchmark and an RMDC26 replay prototype.
- [Rubin model audit](rubin_audit/README.md) compares frozen scores, new calibration fits and tree ensembles on historical and filtered cohorts.
- [Paired Roman and Rubin simulations](roman_rubin/README.md) compare individual models, score averaging and joint features on synthetic sources.
- [Rubin physics stage](rubin_dr4/README.md) adds one small step after the live Rubin score. It finds more AGN and takes moving stars off the supernova list.
