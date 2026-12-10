# Scientific Design, Literature Benchmarks & Verification Log (`Roman·BinML v1.5` & `BinML v2.1`)

> **Provenance & Paper-Reproducibility Separation Policy:**
> - **Frozen Paper Artifacts (`submitted-ac-2026-08-15`, `resubmitted-ac-2026-09-15`, `main` / [arXiv:2612.04300](https://arxiv.org/abs/2612.04300) / `ASCOM-D-26-00349`):** `binml/weights/binml.pt`, `binml/weights/binml-gapaware.pt`, `GAPAWARE_THRESHOLD = 0.9563422799110413`, `paper/results/`, and `paper/canonical_numbers.json` remain **completely unmodified**, and `pipeline/assemble.py` preserves bit-exact v1 default behavior (`multistart=False`, `ROMAN_BANDS` trained calibration; verified by `tests/test_gapaware_weights.py` and `tests/test_validation_and_invariants.py`).
> - **Operational Broker Wrapper (`broker/`, branch `feat/roman-broker`):** Consumes the frozen v1 checkpoints unchanged, stamping every API response, CSV export, and collaborator vetting record with exact model `weights_sha256` and policy thresholds.
> - **Next-Generation 10-Class Pipeline (`pipeline/v2/`, opt-in `multistart=True`):** Strictly isolated from v1 paper scripts; every design choice is anchored to the peer-reviewed literature and verified by unit tests below.

This document records the exact astrophysical literature, mathematical definitions, empirical audit findings, quantitative fixes, and reproducible local verification commands behind **Roman·BinML v1.5** (the production 6-class + OOD Galactic Bulge broker) and **BinML v2.1** (the 10-class uncertainty-aware Roman GBTDS simulator & `BinMLv6` architecture).

Every physics invariant and pipeline component below is verifiable locally with `pytest` and deterministic seeds (exploratory one-off probes on external validation splits are flagged explicitly).

---

## 1. Peer-Reviewed Literature & Official Mission Sources

| Component | Source / Reference | Exact Quantity / Constraint Adopted | Code Reference |
|---|---|---|---|
| **Roman GBTDS Cadence & Exposure** | ROTAC Final Report (2025), [arXiv:2505.10574](https://arxiv.org/abs/2505.10574); STScI RDox GBTDS APT | `F146` 12.1-min cadence, 66 s exposure; `F087` & `F213` 360-min (6 h) each, staggered +3 h; filter-wheel displacement drops coincident `F146` slots | [`pipeline/photometry.py`](../pipeline/photometry.py), [`pipeline/v2/generators_v2.py`](../pipeline/v2/generators_v2.py) |
| **WFI Zeropoints & Thermal Backgrounds** | STScI `Roman_zeropoints_20240301.ecsv` & `internal_thermal_backgrounds.ecsv`; Penny et al. (2019), *ApJS* 241, 3 | Audited AB zeropoints (`F146=27.584`, `F087=26.302`, `F213=25.863`), `t_exp=66 s`, saturation (`14.8 / 13.6 / 14.5`), 1 mmag systematic floor, `bkg_mult ~ LogU(0.5, 10)` | [`pipeline/photometry.py`](../pipeline/photometry.py) (`ROMAN_BANDS_AUDITED`) |
| **RMDC26 Pause & Season Schedule** | RGES-PIT `RMDC26_ML_Data_epoch.parquet` (pinned revision `a338d5ba`); [`validation/gulls/rmdc26_schedule.json`](../validation/gulls/rmdc26_schedule.json) | Observed RMDC26 has 6–7 pauses of `6.1–6.3 h` (plus rare merged `12.1 h` pauses); v2.1 draws 5–8 pauses of `0.22–0.29 d` (`5.3–7.0 h`) and season length `70.5–72.0 d` (RMDC26 Season 0 = `70.734 d`) | [`pipeline/v2/generators_v2.py`](../pipeline/v2/generators_v2.py) (`_audited_band_grid`) |
| **Galactic Bulge Near-IR Extinction** | Nishiyama et al. (2009), *ApJ* 696, 1407 | Power-law extinction $A_\lambda \propto \lambda^{-\alpha}$ with $\alpha = 2.0$, $A_{K_s} \in [0.20, 1.20]$ ($A_{F087} \approx 6 \times A_{F213}$) + Planck non-grey host SEDs ($T_{\text{eff}} \in [2900, 6800]\text{ K}$) | [`pipeline/photometry.py`](../pipeline/photometry.py), [`pipeline/v2/generators_v2.py`](../pipeline/v2/generators_v2.py) |
| **Binary / Planetary Microlensing** | Bozza et al. (2018), *MNRAS* 479, 5157 (`VBBinaryLensing`) | Exact contour-integration binary/planetary magnification + multi-start peak-seeded LM refit (`_pspl_refit_dchi2(..., multistart=True)`) accounting for blending $f_s$ and contiguous peak FWHM | [`pipeline/assemble.py`](../pipeline/assemble.py), [`pipeline/generators.py`](../pipeline/generators.py) |
| **Free-Floating Planets (FFPs) & Finite-Source ESPL** | Johnson et al. (2020), *AJ* 160, 123; Lee et al. (2009), *ApJ* 695, 200; Yoo et al. (2004), *ApJ* 603, 139; Witt & Mao (1994), *ApJ* 430, 505 | Sub-day to 1.5-day lenses ($t_E \in [0.05, 1.5]\text{ d}$) with large finite-source radii $\rho = \theta_*/\theta_E \in [0.05, 5.0]$ computed via exact `pipeline.generators.espl_magnification` (`rtol < 1e-6`) | [`pipeline/v2/generators_v2.py`](../pipeline/v2/generators_v2.py) (`_espl_magnification`) |
| **Roman GBTDS Exoplanet Transits** | Wilson et al. (2023), *ApJS* 269, 5, [arXiv:2305.16204](https://arxiv.org/abs/2305.16204); Mandel & Agol (2002), *ApJ* 580, L171 | Linear limb-darkened smoothstep-tapered transit approximation, $P \in [0.5, 28]\text{ d}$, Keplerian scaling $T_{14} \propto P^{1/3}$ (within ~6% of exact solar $b=0$ before scatter), depth down to ~3 mmag, SNR-conditioned $\Delta\chi^2_{\text{transit}} \ge 180$ | [`pipeline/v2/generators_v2.py`](../pipeline/v2/generators_v2.py) (`_transit_flux_delta`) |
| **Near-IR M-Dwarf Flares** | Davenport et al. (2014), *ApJ* 797, 122; Mendoza et al. (2022), *AJ* 164, 17; Kowalski et al. (2013), *ApJS* 207, 15 | Fast rise ($4\text{--}36\text{ min}$) + double-exponential decay, log-uniform NIR `F146` amplitudes (`0.04–1.5 mag`), self-consistent $8,000\text{--}11,000\text{ K}$ flare blackbody contrast over host $T_{\text{eff}} \in [2900, 3900]\text{ K}$ (`F087/F146 ≈ 2.06–4.16×`, `F213/F146 ≈ 0.53–0.73×`) | [`pipeline/v2/generators_v2.py`](../pipeline/v2/generators_v2.py) (`_flare_blackbody_ratios`, `_flare_flux_delta`) |
| **Periodogram & Analytic FAP** | Zechmeister & Kürster (2009), *A&A* 496, 577; Baluev (2008), *MNRAS* 385, 1279 | Pure-NumPy floating-mean Generalized Lomb–Scargle (GLS) periodogram with analytic 1% / 0.1% False Alarm Probability thresholds | [`broker/periodogram.py`](../broker/periodogram.py) |
| **Calibration, OOD Detection & Conformal Guarantees** | Guo et al. (2017) (Temperature scaling); Liu et al. (2020) (Logit Energy); Wei et al. (2022) (LogitNorm); Lee et al. (2018) (Mahalanobis OOD); Vovk et al. (2005) / Romano et al. (2020) (Mondrian Conformal) | Scalar $T$ + class bias $\mathbf{b}$ calibration (33× ECE drop on v1 val split), Logit Energy `OOD_NOVELTY` tier in broker, LogitNorm loss + shrinkage Mahalanobis OOD + 95% Mondrian Split Conformal quantiles in `BinMLv6` | [`binml/classifier.py`](../binml/classifier.py), [`broker/alerts.py`](../broker/alerts.py), [`pipeline/v2/calibrate.py`](../pipeline/v2/calibrate.py) |

---

## 2. Empirical Audit Findings & Verified Fixes (Before → After)

### A. Audit of Released `BinML v1` (`binml-gapaware.pt`) Leading to v1.5 Broker Guardrails
1. **Impulsive M-Dwarf Flares Poison Planetary Alerts:** Live probe on `binml-gapaware.pt` yielded `P(NonPSPL) = 0.962` (8/10 fired `ANOMALY_CANDIDATE`), but with elevated Logit Energy $E = -5.23$ vs in-distribution $-8.34$.
   - **Verified Fix (`broker/alerts.py`):** Added `OOD_NOVELTY` tier (`energy_score > -5.5` on active non-Flat stars). Verified live on the Lightsail deployment and in `test_v15_ood_energy_faint_guard_and_time_gated_persistence`.
2. **Error-Agnostic Input (`mag_err` Ignored) Created a White-Noise Shortcut:** Doubling Gaussian noise on a purely flat curve (`0.006 → 0.012 mag`) dropped `P(Flat) 0.997 → 0.349` (`PeriodicVar = 0.650`).
   - **Verified Fix (`pipeline/v2/`):** `IN_CH_V6 = 9` adds measured-flux SNR (`z_mean, z_min, z_max`) and dimensionless `intra_chi2 = log1p(mean(((dm - dm_mean)/mag_err)^2))`. Verified on 20,000 AWS S3 events: `Flat Bright (m < 21)` median `intra_chi2 = 0.629` vs `Flat Faint (m > 24)` `0.656` despite a **36× increase in raw magnitude scatter** (`0.0177 → 0.6445 mag`) — noise-ratio shortcut eliminated!
3. **Wide-Binary ($s > 2.9, q \ge 0.1$) Labeler Bug (~71% of Misses):** Single-start center-of-mass-seeded LM in `pipeline/assemble.py:_pspl_refit_dchi2` got trapped in false basins when the magnified component peaked far from CM `t0`.
   - **Verified Fix (`pipeline/assemble.py`):** Added in-window peak-seeded multi-start LM; verified in `test_assemble_v1_fixes_audited_bands_and_multistart_pspl_refit`.
4. **Post-Hoc Calibration Without Retraining (Exploratory v1 Probe):** In an exploratory probe on the v1 90,117-event validation split (external HDF5 artifact, not bundled in git), fitting scalar $T = 0.895$ + 6-class bias $\mathbf{b}$ reduced NonPSPL weighted ECE `0.0533 → 0.00163` and Brier `0.0209 → 0.00892` while leaving Average Precision invariant; the exact reusable fitter is unit-tested in `tests/test_v2_pipeline.py` (`pipeline/v2/calibrate.py`).

### B. Visual & Statistical Audit of Initial `BinML v2.0` S3 Shards (N = 20,000) → `v2.1` Fixes (`eff2a83`)
Before spending GPU credits on training, we downloaded `binml_v2_shard_0000.npz` and `0001.npz` (20,000 AWS-generated events), visually inspected all 10 raw light curves and 9-channel tensors, and ran exact literature checks. Five defects were caught and fixed in **`v2.1` (`eff2a83`)**:

| Audit Finding | Measured Before (v2.0) | Verified After (v2.1, `eff2a83`) |
|---|---|---|
| **FFP ESPL peak error at $\rho = 2.5\text{--}5.0$** | Heuristic `_espl_magnification` was `+0.173` to `+0.202 mag` too bright vs exact Lee+2009 (`a_pspl` wing leakage) | Delegates to exact `pipeline.generators.espl_magnification`: **`max|err| < 1e-6`** across $\rho \in [0.05, 5.0]$ |
| **M-dwarf flare NIR colour & amplitude** | Hardcoded `F087=2.35×, F213=0.45×`; linear-uniform amplitudes `[0.06, 2.2]` mag | Exact host-$T_{\text{eff}}$ Planck ratios (`2.29–3.52×` in `F087`, `0.57–0.70×` in `F213`) + log-uniform NIR amplitudes `[0.04, 1.5]` mag |
| **Causal prefix truncation leakage** | `7.8%` of truncated `Transit` had `peak |z| < 3.5σ`; pre-caustic `NonPSPL` not refit on `[0, t_cut]` | Exact causal prefix `dchi2_event` + multi-start PSPL refit strictly inside `[0, t_cut]` → **`lowSNR% = 0.0%`** on `Transit`, `PSPL`, `FFP`, `NonPSPL`, `Pulsator`, `Eruptive`, `StellarFlare` |
| **`m_base` brightness shortcut risk** | `Flat` median `m_base = 23.49` vs `Transit = 20.50` (2.99 mag spread) | 65% of native `Flat` proposals drawn bright (`18.5–22.5`) + **20% random `F087`/`F213` band-dropout** during training |
| **RMDC26 pause & season-end fidelity** | 3–6 pauses, fixed 72.0 d end | 5–8 pauses (`5.3–7.0 h`) + season-end drawn in `[70.5, 72.0]` d matching RMDC26 (`70.734 d`) |

---

## 3. Visual Verification Figures

### Raw Multi-Band Roman GBTDS Light Curves (All 10 Classes, Δmag Aligned + Zoom Insets)
![Raw 10-Class Multi-Band Roman Light Curves](figures/audit_01_raw_all10.png)

### Actual AWS S3 9-Channel `BinMLv6` Tensors (`dm_mean/min/max`, `z_min/z_max`, `intra_chi2`)
![Actual AWS S3 9-Channel Tensors](figures/audit_02_s3_tensors_all10.png)

### Statistical Distribution, Filter-Wheel Occupancy, Noise-Shortcut & Colour–Colour Audit
![Statistical Distribution and Shortcut Audit](figures/audit_03_distributions_and_shortcuts.png)

---

## 4. Reproducible Local Verification Commands

Anyone can reproduce every check in this document locally (zero AWS credentials required):

```bash
# 1. Full repository test suite (174+ non-slow tests: v1 paper invariants, gapaware SHA-256, broker v1.5, v2.1 physics!)
python3 -m pytest tests/ -m "not slow" -v

# 2. Targeted BinML v2.1 literature physics invariants (Lee+2009 ESPL, 9000K Planck flare, causal prefix, BinMLv6)
python3 -m pytest tests/test_v2_pipeline.py -v

# 3. Generate a 2,000-event local v2.1 verification shard (< 40s on 8 CPU cores, zero PyTorch needed!)
python3 -m pipeline.v2.run_shard_v2 --shard-id 0 --n-events 2000 --workers 8 --out /tmp/v21_verify.npz
```

---

## 5. Honest Scope Boundaries & Open Validation Items Before Season 1 (Feb 12, 2027)

1. **Synthetic Training Prior vs. Real Roman Season 1 Sky:** All `BinML v2.1` shards are simulated with audited ROTAC 2025 parameters, Nishiyama extinction, Planck SEDs, and `VBBinaryLensing`. Thresholds, calibration `(T, b)`, and Mahalanobis OOD boundaries **must** be re-verified on real Roman commissioning & early Season 1 photometry (~Feb 2027) and cross-checked on held-out RGES-PIT RMDC26 (GULLS) + real OGLE-IV/KMTNet light curves.
2. **Transit Sensitivity Limit:** A time-domain Transformer operating on 1.69-h bins targets transits with coherent in-bin SNR ($\Delta\chi^2_{\text{transit}} \ge 180$, depth $\ge 3\text{ mmag}$ — hot Jupiters, warm Neptunes, and bright mini-Neptunes). Sub-mmag Earth-sized transits require dedicated Box Least Squares (BLS) phase-folding searches (e.g., Wilson et al. 2023).
3. **Dip-Preserving Visualization vs. Raw Archive:** The broker UI compresses light-curve display blobs to `<= 1,200` points/band while explicitly retaining the 25 brightest spikes *and* 25 faintest dips; for formal scientific modelling of vetted Season 1 alerts, retain the un-decimated upstream MAST/RAPID Parquet archive.

---

## 6. Local Apple Silicon SSD Training Protocol & Measured MPS Benchmarks

To train **BinML v2.1 (`BinMLv6`)** reproducibly on the full `1,440,000`-event (`144` shards, `18.74 GB` compressed) dataset without leaking validation calibration into reported test metrics — and strictly inside 16 GB unified memory — [`scripts/train_v2_local_ssd.py`](../scripts/train_v2_local_ssd.py) enforces:

1. **Zero-Leakage 4-Way Disjoint Shard Split (Exact Split-Conformal Exchangeability):**
   - **Train:** shards `0000`–`0123` (`124` shards = `1,240,000` events, 86.1%) — train-only inverse-sqrt class weights + 20% random `F087`/`F213` band dropout.
   - **Val-Select:** shards `0124`–`0129` (`6` shards = `60,000` events, 4.2%) — best-checkpoint selection on **10-class Macro-F1**, plus unit-norm Temperature/Bias `(T, b)` and Mahalanobis $(\mu_c, \Sigma^{-1})$ fitting.
   - **Val-Cal:** shards `0130`–`0135` (`6` shards = `60,000` events, 4.2%, strictly disjoint from Val-Select) — Mahalanobis in-distribution `threshold_95`/`threshold_99` and exact finite-sample 95% Mondrian Split Conformal quantiles `q_c`.
   - **Untouched Test:** shards `0136`–`0143` (`8` shards = `80,000` events, 5.6%) — evaluated once after training for unbiased per-class Precision/Recall/F1, calibrated ECE, empirical 95% Mondrian coverage per class, Mahalanobis ID FPR, and the 10×10 normalized confusion matrix.
2. **Bounded-RAM Streaming + Crash-Proof Deterministic Resume:** Streams 4 shards (`40,000` events, ~880 MB float16) pre-shuffled inside a 1-thread async SSD prefetcher (`< 2.5 GB` peak RSS) and writes atomic `latest_resume.pt` checkpoints (with optimizer, scheduler, partial-epoch loss sums, and RNG states) mid-epoch and per-epoch.
3. **Measured Apple M5 MPS Benchmarks (`ml-base`, Python 3.11.8, PyTorch 2.10.0, true end-to-end `bfloat16` + `fp32` LogitNorm CE):**

| `BinMLv6` Configuration | Exact Params | Obs Tokens (`F146` resolution) | Measured M5 MPS Throughput | 1.24M Train Epoch | 10-Epoch Run |
|---|---:|---:|---:|---:|---:|
| **Full `v6` fixed (`d=128, L=5, stride=4`, `GroupNorm`, masked carry, true `bf16`, `bs=128`)** | `1,065,271` | `304` (`6.75 h/tok`) | **`267.6 ev/s`** | `77.2 min` | `~12.9 h` |
| `v6` (`d=128, L=5, stride=4`, `fp32`, `bs=128`) | `1,065,271` | `304` (`6.75 h/tok`) | `246.5 ev/s` | `83.8 min` | `~14.0 h` |
| `v6` compact backbone (`d=96, L=4, stride=4`, `bf16`, `bs=256`) | `577,751` | `304` (`6.75 h/tok`) | `360.1 ev/s` | `57.4 min` | `~9.6 h` |
| `v6` fast-stride (`d=128, L=5, stride=8`, `bf16`, `bs=256`) | `1,079,515` | `176` (`13.5 h/tok`) | **`574.4 ev/s`** | `36.0 min` | `~6.0 h` |
| `v6` fast compact (`d=96, L=4, stride=8`, `bf16`, `bs=256`) | `596,091` | `176` (`13.5 h/tok`) | `737.0 ev/s` | `28.0 min` | `~4.7 h` |

---

## 7. Known `v2.1` Simulator Limitations & Planned `v2.2` Physics Upgrade (4-Agent Audit Findings)

An independent 4-agent peer-review audit of `pipeline/v2/generators_v2.py` (which generated the `144`-shard `v2.1` baseline dataset) identified **six concrete physics upgrades** to implement before any `BinML v2` publication or Season-1 production deployment:
1. **`EclipsingBinary` Keplerian Eclipse Widths & Chromaticity:** `v2.1` cancels `period` in `w1 / period`, making long-period detached EBs too wide; `v2.2` will restore Keplerian $P^{-2/3}$ eclipse scaling and unequal $T_1 \ne T_2$ chromaticity.
2. **Shared Bulge Blending & Blended Eclipsing Binaries (BEBs):** `v2.1` draws `f_s ~ U(0.15, 1.0)` for microlensing vs `U(0.5, 1.0)` for other classes; `v2.2` will use a shared `LogU(0.05, 1.0)` blending prior across all classes so diluted BEBs (the #1 Roman transit false positive per Wilson+2023) are explicitly represented.
3. **Season-1 Baseline-Estimation Jitter:** `v2.1` subtracts oracle `m_base_bands[b]`; `v2.2` will inject realistic per-band baseline uncertainty ($\sigma_{\text{sys,base}} \in [2, 20]\text{ mmag}$) plus an empirical in-season baseline arm for Season-1 robustness.
4. **Richer Variable-Star & Microlensing Priors:** Restore multi-periodic OSARGs, Be-star bumpers, $\delta$ Scuti, and per-object chromatic scatter; share `tE`/`u0`/`rho` priors between `PSPL` and `NonPSPL` (including finite-source single lenses $\rho \in [0.1, 1.0]$ and FFP grazing $u_0 \le 1.4\rho$).
5. **Exact Quadratic Mandel–Agol Transits & Single-Transit Cold Planets:** Upgrade from linear limb-darkened smoothstep to quadratic Mandel–Agol with $\sqrt{1-b^2}$ duration scaling and $P > 28\text{ d}$ single transits.
6. **Audited 66-s Photometry & Schedule Polish:** Scale `F146` `background_e2` from 46.8 s (`3218`) to 66 s (`~4540`), expand filter-wheel coincidence from `0.45*dt` (88% hit) to `0.50*dt` (100% hit), include rare 12-h RMDC26 pauses, and replace `±50σ` linear `z` clipping with `asinh(z/5)`.
