# Roman v2 simulation and training on AWS

**Historical study.** The December 2026 estimate for five million events was a
planning exercise. The original [cost assumptions and proposed commands](https://github.com/kunalb541/BinML/blob/10ab7986f11c7f9fcd86df098448b15852e42df4/docs/aws_v2_credits_plan.md)
predate the current broker layout. Use the [operations guide](operations_security_scaling.md)
for Bramhaand. Training a new Roman model and preparing Rubin replay plots are
separate jobs.

## What ran

The December 10 record describes 144 shards containing 1,440,000 events (18.74 GB)
generated across nine regions. This is the v2.1 dataset milestone. The
[ten-class verification log](scientific_verification_v2.md) describes later
experiments. Neither the previous credit balance nor one run’s elapsed time
establishes what a repeat would cost.

| Task | Source | Check before reuse |
| --- | --- | --- |
| Generate a test shard | [v2 generator](../pipeline/v2/run_shard_v2.py) | Verify VBBinaryLensing, class mapping, generation settings and seed allocation. |
| Review the historical fleet | [Spot launcher](../deploy/aws_launch_v2_spot_fleet.sh) | Check region selection, instance types, limits and cleanup behavior. |
| Train locally | [Streaming trainer](../scripts/train_v2_local_ssd.py) | Size storage and memory using an actual shard. The in-memory trainer loads shards into RAM. |
| Review remote training | [Modal trainer](../deploy/modal_train_v2.py) | Identify the exact input manifest, accelerator budget and output path. |

## Planning another run

- Start with a small isolated test. Record generator revision, settings, seed
  ranges, independent evaluation split, shard counts, sizes and checksums.
- Estimate compute, retries, cross-region transfer, storage and retained volumes
  separately. Confirm authorization and an explicit budget before a paid launch.
- Use a fresh output prefix. Check shard contents before resuming a partial run.
  Verify resource termination and residual storage in every region used.
- Evaluate any new checkpoint separately from the released package. Keep the
  original data, reports and weights available for comparison.

## Original research motivations

The following comparison explains the design choices in the earlier plan.
It gives historical examples from the audit. See the verification log for
measured results and limitations.

| Original v1 audit observation | Proposed response in the v2 study |
|---|---|
| M-dwarf flares trigger `P(NonPSPL)=0.962` (8/10 false planetary alerts) | Explicit Class 9 **`StellarFlare`** (Davenport/Mendoza blue-peaked templates) + LogitNorm + Mahalanobis OOD |
| Hot Jupiter transits buried in `PeriodicVar`; Warm Neptunes killed by 0.02-mag cut | Explicit Class 4 **`Transit`** with SNR-conditioned floor $\Delta\chi^2_{\text{transit}} \ge 180$ down to ~3 mmag |
| Sub-day Free-Floating Planets split across NonPSPL/Eruptive/PSPL | Explicit Class 2 **`FFP`** (finite-source ESPL $t_E \in [0.05, 1.5]$ d) + 2.4× sharper F146 tokens (`6.75 h/token`) |
| `mag_err` ignored → doubling flat-star noise shifts `P(Flat) 0.997 → 0.349` | **`IN_CH = 9`** adds measured-flux `z_mean, z_min, z_max, intra_chi2` + **4 non-learned extrema carry lanes** (`dm_min/max, z_min/max`) |
| ~71% of wide-binary ($s>2.9$) misses caused by single-start CM-seeded LM | Multi-start peak-seeded LM fixed directly in `pipeline/assemble.py:_pspl_refit_dchi2` |
| Legacy 15-min / 46.8-s cadence, grey SEDs, faint collapse > 24.5 mag | Native **12.1-min / 66-s `ROMAN_BANDS_AUDITED`**, filter-wheel F146 displacement, Planck non-grey SEDs, `bkg_mult ~ LogU(0.5, 10)`, `m_base ∈ [18.5, 26.5]` |
| Season 1 → Season 2 prior-baseline transfer | 6 optional **prior-season summary tokens** (masked in Season 1, populated in Seasons 2–6) |
| Post-hoc calibration & finite-sample uncertainty guarantees | Built-in **Temperature + Prior-Bias** (33× ECE drop), **Mahalanobis OOD**, and **95% Mondrian Split Conformal** quantiles saved inside the `.pt` checkpoint |
