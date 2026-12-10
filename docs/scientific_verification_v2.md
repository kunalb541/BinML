# Scientific Design, Literature Benchmarks & Verification Log (`Roman·BinML v1.5` & `BinML v2.2`)

> **Provenance & Paper-Reproducibility Separation Policy:**
> - **Frozen Paper Artifacts (`submitted-ac-2026-08-15`, `resubmitted-ac-2026-09-15`, `main` / [arXiv:2612.04300](https://arxiv.org/abs/2612.04300) / `ASCOM-D-26-00349`):** `binml/weights/binml.pt`, `binml/weights/binml-gapaware.pt`, `GAPAWARE_THRESHOLD = 0.9563422799110413`, `paper/results/`, and `paper/canonical_numbers.json` remain **completely unmodified**, and `pipeline/assemble.py` preserves bit-exact v1 default behavior (`multistart=False`, `ROMAN_BANDS` trained calibration; verified by `tests/test_gapaware_weights.py` and `tests/test_validation_and_invariants.py`).
> - **Operational Broker Wrapper (`broker/`, branch `feat/roman-broker`):** Consumes the frozen v1 checkpoints unchanged, stamping every API response, CSV export, and collaborator vetting record with exact model `weights_sha256` and policy thresholds.
> - **Next-Generation 10-Class Pipeline (`pipeline/v2/`, opt-in `multistart=True`):** Strictly isolated from v1 paper scripts; every design choice is anchored to the peer-reviewed literature and verified by unit tests below.

This document records the exact astrophysical literature, mathematical definitions, empirical audit findings, quantitative fixes, and reproducible local verification commands behind **Roman·BinML v1.5** (the production 6-class + OOD Galactic Bulge broker) and **BinML v2.2** (the audited 10-class uncertainty-aware Roman GBTDS simulator & `BinMLv6` architecture).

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

To train **BinML v2.2 (`BinMLv6`)** reproducibly on the full `1,440,000`-event (`144` shards, `~18 GB` compressed) dataset without leaking validation calibration into reported test metrics — and strictly inside 16 GB unified memory — [`scripts/train_v2_local_ssd.py`](../scripts/train_v2_local_ssd.py) enforces:

1. **Zero-Leakage 4-Way Disjoint Shard Split (Exact Split-Conformal Exchangeability):**
   - **Train:** shards `0000`–`0123` (`124` shards = `1,240,000` events, 86.1%) — train-only inverse-sqrt class weights + 20% random `F087`/`F213` band dropout. Static `colours` are intentionally excluded from `BinMLv6` inputs to prevent synthetic Planck-SED / field-extinction shortcuts against GULLS and real Roman fields.
   - **Val-Select:** shards `0124`–`0129` (`6` shards = `60,000` events, 4.2%) — best-checkpoint selection on **10-class Macro-F1**, plus unit-norm Temperature/Bias `(T, b)` and BLAS-accelerated Mahalanobis $(\mu_c, \Sigma^{-1})$ fitting (`0.175 s` for 60k × 128).
   - **Val-Cal:** shards `0130`–`0135` (`6` shards = `60,000` events, 4.2%, strictly disjoint from Val-Select) — Mahalanobis in-distribution `threshold_95`/`threshold_99` and exact `float64` finite-sample 95% Mondrian Split Conformal quantiles `q_c`.
   - **Untouched Test:** shards `0136`–`0143` (`8` shards = `80,000` events, 5.6%) — evaluated once after training for unbiased per-class Precision/Recall/F1, calibrated ECE, empirical 95% Mondrian coverage per class, Mahalanobis ID FPR, and the 10×10 normalized confusion matrix.
2. **Bounded-RAM Streaming + Bit-Exact Deterministic MPS Resume:** Streams 4 shards (`40,000` events, ~880 MB float16) pre-shuffled inside a 1-thread async SSD prefetcher (`< 2.5 GB` peak RSS), uses `float32` on-device loss accumulation on Apple MPS (avoiding MPS `float64` crashes), and persists CPU + MPS/CUDA RNG states (`torch.mps.get_rng_state()`), optimizer, scheduler, and partial-epoch sums in atomic `latest_resume.pt` — verified live with **`max_weight_diff = 0.00e+00`** across an interrupted mid-epoch kill & resume on Apple M5 MPS `bf16`!
3. **Measured Apple M5 MPS Benchmarks (`ml-base`, Python 3.11.8, PyTorch 2.10.0, true end-to-end `bfloat16` + `fp32` LogitNorm CE):**

| `BinMLv6` Configuration | Exact Params | Obs Tokens (`F146` resolution) | Measured M5 MPS Throughput | 1.24M Train Epoch | 12-Epoch Run |
|---|---:|---:|---:|---:|---:|
| **Full `v2.2` (`d=128, L=5, stride=4`, per-timestep `LayerNorm`, masked empty patches & carry, true `bf16`, `bs=128`)** | `1,065,271` | `304` (`6.75 h/tok`) | **`279.2 ev/s`** | `74.0 min` | `~14.8 h` |
| `v6` (`d=128, L=5, stride=4`, `fp32`, `bs=128`) | `1,065,271` | `304` (`6.75 h/tok`) | `246.5 ev/s` | `83.8 min` | `~16.8 h` |
| `v6` compact backbone (`d=96, L=4, stride=4`, `bf16`, `bs=256`) | `577,751` | `304` (`6.75 h/tok`) | `360.1 ev/s` | `57.4 min` | `~11.5 h` |
| `v6` fast-stride (`d=128, L=5, stride=8`, `bf16`, `bs=256`) | `1,079,515` | `176` (`13.5 h/tok`) | **`574.4 ev/s`** | `36.0 min` | `~7.2 h` |

---

## 7. Completed `v2.2` Physics, Architecture & Trainer Upgrades (4-Agent + Dual-Breaker Audit)

Following our independent 4-agent review and two ruthless physics/trainer "Breaker" audits, **every identified defect** was resolved and regression-tested before generating the production `v2.2` dataset:

| Audit Finding | Defect Caught Before `v2.2` | Verified `v2.2` Resolution |
|---|---|---|
| **66-s ROTAC 2025 aperture photometry & depth ordering** | Infinite-aperture ZPs gave `SNR(21.2)=139.6` and `F087` deeper than `F146` at `bkg_mult >= 5` | 3×3 aperture-corrected `ROMAN_BANDS_V22` (`SNR(21.2)=109.9`, `5σ=25.06 AB`); `F146` strictly deeper than `F087` (`+0.65 mag`) and `F213` (`+1.80 mag`) at all `bkg_mult`; `_observe_v2` injects `sys_floor_mag` scatter (`Flat` Bright vs Faint `intra_chi2` rel diff `2.3%`) |
| **100% exact filter-wheel slot replacement & 12-h RMDC26 pauses** | `0.45*dt` hit 88%; `0.5001*dt` missed 1.2% of first slots; missing merged 12-h pauses | Colour visits replace exact 12.1-min `F146` slots (0% misses across 50 seeds, 50/50 F087/F213 lead) + 15% merged `11.0–13.4 h` pauses |
| **Physically bounded Keplerian EBs + diluted BEBs** | `w_phase` cancelled `P`; 55.7% of independent `(k, d1)` draws exceeded 100% of Star 2 flux; contact EBs depressed quadrature | Keplerian $P^{-2/3}$ width, exact `occ_frac * k^2 / (1 + k^2 J_b)` bounds (0% >100% violations), quadrature-normalized flux, shared bulge blending $f_s \in [0.05, 1.0]$ across all 10 classes (`18%` of EBs `< 0.06 mag`, overlapping Transits!) |
| **Quadratic Mandel–Agol transits & cold single transits** | Smoothstep linear LD; grazing/ingress LD error `-38.9%` at `z=1`; 0% grazing small planets | Exact circle-circle overlap + eclipsed-lune midpoint quadratic LD (`<3%` error at `z=1`), grazing up to `min(0.98, 1 + 0.5k)`, 20% single-transit cold planets ($P \in [36, 300]\text{ d}$) |
| **Microlensing & Bulge contaminant fidelity** | `PSPL` 91.2% flooded by demoted `NonPSPL` (starving FSPL/parallax); circular ecliptic-pole parallax (`1.39×` overestimate); `LongPeriodVar` starved to `4.4%` | Stationary proposal + Bernoulli thinning (`PSPL` `69.8%` true single-lens with GULLS $\rho \in [0.001, 1.0]$ & Bulge $\beta=-5.5^\circ$ parallax; `Flat` `66.2%` true, `49.3%` truncated; all 10 classes `7.9%–11.6%`; exact stationary `keep_prob ∈ (0, 1]`) |
| **Continuous cooling & strictly causal `StellarFlare`** | `dt=0` jump (`-7.5%` F087 / `+4.0%` F213); `5.32%` of truncated `StellarFlare` had zero flare in `[0, t_cut]` (spotted host) | Continuous Kowalski+2013 `T(dt)` cooling (`|Δ(0^+)-Δ(0^-)| < 1e-4`), chromatic spots, and flare-only causal relabelling (`-> Pulsator` or `-> Flat` if no flare falls in `[0, t_cut]`, `0.0%` causal leak!) |
| **Observable baselines & SNR-physical jitter** | Fixed `LogU(5, 25)` mmag jitter caused `12.3%` of bright `Flat` stars to sit at `>3σ` DC shift; outburst-only `F087` created `-3 mag` colour outliers | Cap undetectable colour baselines at `3σ` survey limit, guard Season-1 quantiles against sparse outburst-only bands, SNR-physical catalog jitter (`Flat` bright `|med_z| > 3σ = 0.0%`!) |
| **`BinMLv6` temporal causality & MPS trainer fixes** | `GroupNorm` leaked post-`t_cut` zeros across time (`151.8%` L2 distortion on early tokens); empty patches unmasked; `float64` crashed Step 0 on MPS; MPS RNG not resumed | Per-timestep `_ChannelLayerNorm1d` (`0.0%` `t_cut` distortion), empty-patch `attn_mask`, `acc_dtype=float32` on MPS, `torch.mps.get_rng_state()` (`0.00e+00` mid-epoch resume diff), 61–81× faster BLAS Mahalanobis, hardened AWS Spot launcher (`set -euxo pipefail`, versioned auto-bundle, 3× S3 retry, safe shard cursor) |

---

## 8. Production `BinML v2.2` Seed-1 Training & Strictly Untouched 80k Test Benchmark

### A. Global `1,440,000`-Event (`144`-Shard) Stationary Horvitz–Thompson Audit
Before training Seed 1, all `144 / 144` production AWS Spot shards (`binml_v2_shard_0000.npz`–`0143.npz`, `1,440,000` events, `0` corrupt files) were audited globally for stationary proposal + Bernoulli thinning Horvitz–Thompson (`1 / keep_prob`) closure:
- **Horvitz–Thompson empirical vs. inverse-weight closure:** `NonPSPL` `0.0629` vs `0.0628` (`Δ = 0.0001`), `FFP` `0.6269` vs `0.6270` (`Δ = 0.0002`), `PSPL` `0.7936` vs `0.7926` (`Δ = 0.0010`), `Transit` `0.1809` vs `0.1819` (`Δ = 0.0010`), `StellarFlare` `0.4265` vs `0.4275` (`Δ = 0.0010`).
- **Purity & balance:** `Flat` true native share `70.24%` (`~51.6%` causally truncated), `PSPL` true single-lens share `74.09%`, Bright (`m < 19.5`) vs Faint (`m > 23.5`) `Flat` median `intra_chi2` `0.6581` vs `0.6542` (**`0.6%` relative drift across a 59× scatter jump**), bright `Flat` median `|med_z| = 0.20σ` (`0.6% > 3σ`).

### B. `4× NVIDIA H100` DDP + `torch.compile` Training Protocol & Results
Trained via [`scripts/train_v2_ddp.py`](../scripts/train_v2_ddp.py) and [`deploy/modal_train_v2.py`](../deploy/modal_train_v2.py) (`4× NVIDIA H100 80GB HBM3`, `bf16`, `torch.compile(DDP(BinMLv6))`, fused `AdamW`, `global_bs = 1024`, `lr = 3.0e-3`, `24` epochs, `20%` random `F087`/`F213` band-dropout, train-only inverse-sqrt class weights) with strict 4-way disjoint shard isolation (`124` Train = `1,240,000` / `6` Val-Select = `60,000` / `6` Val-Cal = `60,000` / `8` Untouched Test = `80,000`).
- **Throughput & Wall-Clock:** `17.5 s` parallel RAM load (`31` shards/rank), **`71,600–76,300 ev/s`** (`~17 s/epoch`), **`481.9 s` (`8.0 min`) total end-to-end** including calibration, OOD, conformal, test evaluation, and plot generation.
- **Full machine-readable summary:** [`results/v22/binml_v22_s1_summary.json`](../results/v22/binml_v22_s1_summary.json) (best Val-Select Epoch `21`: `val_macro_f1 = 0.9692`).

| Untouched Test Metric (`N = 80,000`, `shards 0136..0143`, 50% causally truncated) | Value | Notes |
|---|---:|---|
| **10-Class Top-1 Accuracy / Macro-F1** | **`0.9709`** / **`0.9699`** | All 10 classes `0.9165–0.9913` F1 |
| **Calibration ECE (Before → After `Temp+Bias`)** | `0.00829` → **`0.00138`** | Fitted on Val-Select (`T = 0.05444`), evaluated on untouched Test |
| **95% Mondrian Split Conformal Coverage** | **`0.9518`** | Fitted on disjoint Val-Cal; every class in `[0.9484, 0.9553]`; mean set size `0.981` |
| **128-D Mahalanobis OOD Test `FPR95` / `FPR99`** | **`0.0515`** / **`0.0107`** | Targets `0.0500` / `0.0100` (disjoint Val-Cal thresholds) |
| **Level 0 (`Flat vs Active`) ROC-AUC / PR-AUC** | **`0.99869`** / **`0.99986`** | Early streaming (`t_cut < 15 d`): `ROC = 0.99410`, `PR = 0.99859` |
| **Level 0 `Transit` Active Recall (`P(Active) >= 0.50`)** | **`0.9906`** | High sensitivity before Stage-1/2 fine classification |
| **Level 1 (5 Super-Classes) Accuracy / Macro-F1** | **`0.9759`** / **`0.9730`** | `Flat`, `Microlensing`, `Dippers`, `Periodic`, `Outbursts` |
| **Horvitz–Thompson (`1/keep_prob`) Accuracy / Macro-F1** | **`0.9325`** / **`0.9031`** | Full un-thinned raw proposal population (up-weights hard truncations) |

| Class | Test Support | Precision | Recall | F1 | 95% Mondrian Coverage |
|---|---:|---:|---:|---:|---:|
| `Flat` | 7,665 | 0.9475 | 0.9599 | 0.9537 | 0.9495 |
| `PSPL` | 7,319 | 0.9257 | 0.9075 | 0.9165 | 0.9542 |
| `FFP` | 7,287 | 0.9850 | 0.9889 | 0.9869 | 0.9516 |
| `NonPSPL` | 9,187 | 0.9821 | 0.9836 | 0.9828 | 0.9516 |
| `Transit` | 9,673 | 0.9899 | 0.9882 | 0.9890 | 0.9553 |
| `EclipsingBinary` | 7,561 | 0.9887 | 0.9861 | 0.9874 | 0.9489 |
| `Pulsator` | 7,274 | 0.9834 | 0.9843 | 0.9839 | 0.9484 |
| `LongPeriodVar` | 7,977 | 0.9462 | 0.9510 | 0.9486 | 0.9499 |
| `Eruptive` | 7,590 | 0.9617 | 0.9559 | 0.9588 | 0.9534 |
| `StellarFlare` | 8,467 | 0.9893 | 0.9934 | 0.9913 | 0.9539 |

![BinML v2.2 Seed-1 Training Curves](figures/v22_s1_training_curves.png)
![BinML v2.2 Seed-1 Untouched 80k Confusion Matrix](figures/v22_s1_confusion_matrix_test.png)
![BinML v2.2 Seed-1 Post-Hoc Reliability Diagram](figures/v22_s1_calibration_reliability_test.png)

---

## 9. Breaker Audit #3 — DDP, Hierarchical Cascade, Proper Scoring & 3.6M Stress-Test Engine

Before executing the **3,600,000-event (`360` strictly unseen S3 shards `0144..0503`)** multi-GPU stress test, an independent ruthless audit ("Breaker #3") verified every line of [`scripts/stress_test_v2.py`](../scripts/stress_test_v2.py), [`scripts/train_v2_ddp.py`](../scripts/train_v2_ddp.py), [`scripts/train_v2_local_ssd.py`](../scripts/train_v2_local_ssd.py), and [`deploy/modal_train_v2.py`](../deploy/modal_train_v2.py) live against `scikit-learn 1.8.0` and multi-rank DDP. Every confirmed defect was fixed and regression-tested (`test_breaker3_statistical_edge_cases_aurc_ties_sky_shift_and_saturation`):

| Severity & Component | Defect Proven Live Before Fix | Verified Fix & Regression Check |
|---|---|---|
| **CRITICAL-1: Selective Classification AURC & `acc@coverage`** (`stress_test_v2.py`) | Linear `[0, 1]` 1,000-bin confidence collapsed `>90%` of LogitNorm (`T≈0.04`) predictions into bin `999`, flatlining `acc@70–90%`, while `np.trapezoid(risk, cov)` dropped `[0, cov[0]]` (`-13%` to `-100%` AURC error) | Binned calibrated logit-margin `z_top - logsumexp(z_{!=top})` over `[-5, +45]` (`4,000` bins) + exact analytical bin integral `r*m + (e0 - r*n0)*ln((n0+m)/n0)` + exact crossing-bin interpolation (`< 1e-4` vs exact sample-sorted AURC; `0.050000` exact on single-bin `5%` error) |
| **CRITICAL-2: Roman Bulge 96%-Flat Sky-Prior Shift** (`stress_test_v2.py`, trainers) | Hardcoded uniform `0.10` source prior instead of empirical calibration prior (`9.1%–12.1%`) AND unnormalized `w_sky` over-weighted `Transit` rows by `+25.7%` (`+5.5 pp` fake alert-purity bias) | Save `val_select_class_counts` / `train_class_counts` in checkpoints (with `per_class_test` fallback for Seed 1), shift calibrated logits `z_cal` directly, accumulate unweighted integer `cm_sky_counts`, and row-renormalize to exact `N * ROMAN_SKY_PRIOR[c]` post-merge |
| **CRITICAL-3: Stage-0 `recall@FPR<=1e-4` LogitNorm Collapse** (`stress_test_v2.py`) | `1 - p_0` float64 cancellation + `±14` logit clip piled all `p_0 < 8.3e-7` events into bin `9999`, collapsing `fpr<=0.0001` recall from `51.1%` to `0.0%` | Compute exact calibrated log-odds `logsumexp(z_cal[:, 1:]) - z_cal[:, 0]` directly from `z_cal` in `20,000` bins over `[-45, +45]` (matches `sklearn.metrics.roc_curve` across `1%`, `0.1%`, `0.01%` FPR) |
| **CRITICAL-4: `_binary_roc_pr_auc` Tie-Breaking Bias** (`train_v2_local_ssd.py`) | Per-element `cumsum` broke tied scores by input order (`±0.50` on all-tied arrays, `-0.0069..+0.0020` AP drift on `1 - p_0 == 1.0` ties) | Collapse distinct score blocks (`np.flatnonzero(np.diff(s_sorted))`) and rank Stage-0 ROC/PR using `-p_flat` (matches `sklearn` to `dROC = 0.00e+00`, `dAP = 1.11e-16`) |
| **HIGH-1: 2× Peak RAM Double-Buffering in DDP Loader** (`train_v2_ddp.py`) | `_load_shards_parallel_ram` held both `parts` list and output arrays simultaneously (`67.8 GiB` peak for 1.44M; OOM at 2.5M+ on 96 GiB) | Pre-allocate single contiguous arrays from `_scan_shards` sizes and write disjoint slices in worker threads (cuts peak RAM 2×); added collective `len(tr_shards) < world_size` guard |
| **HIGH-2: Stage-2 `Diluted BEB vs Transit` Contamination** (`stress_test_v2.py`) | Included demoted `lab == 0` Flat BEBs (`-0.023` ROC-AUC, `-10.2 pp` recall@`1e-3` FPR) and clamped `p_4 + p_5` at `1e-12` | Use exact `z_cal[:, 4] - z_cal[:, 5]` on detectable diluted BEBs `(tc==5) & (lab==5) & (fs<0.25)` for Stage-2 Dipper ROC/PR, and report both `diluted_beb_active_to_transit` and `diluted_beb_all_to_transit` in `tail_rates` |
| **HIGH-3 & MEDIUM-1..4: Modal Hygiene & Leakage Guards** (`modal_train_v2.py`, `stress_test_v2.py`) | `stress_test_s3_batch` didn't block `test_shards` or empty metadata; `--make-manifest` accepted stray `.tmp.npz`; missing `vol.reload()`; NLL clipped at `1e-12`; `--gpus` lacked validation / per-mode LR | Block full 4-way union (`train | val_select | val_cal | test`) + empty-metadata + duplicate manifest guards; strict numbered `.npz` filter (rejects `.tmp.npz`); `vol.reload()` on all volume readers; exact unclipped `z_cal` NLL; raw `tail_hits` exported for Clopper–Pearson CIs; validate `--gpus in (1, 4)` and embed exact local `git_commit` |

---

## 10. 3,600,000-Event Strictly Unseen Stress Test, Hierarchical Cascade & Probability Audit (`shards 0144..0503`)

An independent 36-node multi-region AWS Spot fleet generated `+360` strictly unseen `BinML v2.2` shards (`binml_v2_shard_0144.npz`–`0503.npz`, `3,600,000` events, expanding the complete S3 corpus to `504 / 504` shards = `5,040,000` events, `63.82 GiB`, `0` missing/corrupt/stray files, `0` remaining EC2 nodes). All `3,600,000` unseen events were streamed directly from S3 across **8 parallel NVIDIA A10G GPUs on Modal** (`deploy/modal_train_v2.py --stress-workers 8`, enforced 4-way zero-leakage guard rejecting all `0000..0143` dev/test shards, zero approximation error under exact additive sufficient statistics) for **both** `Seed 1` ([`results/v22/binml_v22_s1_3p6m_stress_test.json`](../results/v22/binml_v22_s1_3p6m_stress_test.json)) and the **Post-Calibrated 3-Seed Ensemble** (`T_ens = 0.8655`, `q95_ens`, continuous Mahalanobis `[0.9587, 1.4010]`; [`results/v22/binml_v22_ens3_3p6m_stress_test.json`](../results/v22/binml_v22_ens3_3p6m_stress_test.json)).

### A. Headline Generalization, Proper Scoring & Uncertainty Calibration (`N = 3,600,000`)

| Metric Category | Metric (`N = 3,600,000` Strictly Unseen Events) | `Seed 1` (`3.6M`) | **Post-Cal 3-Seed Ensemble (`3.6M`)** |
|---|---|---:|---:|
| **10-Class Classification** | Unweighted Top-1 Accuracy / Macro-F1 | `0.9714` / `0.9704` | **`0.9747`** / **`0.9738`** (`-11.5%` error!) |
| **Population-Reweighted (HT)** | Inverse-`keep_prob` (`N_eff = 64.99M`) Accuracy / Macro-F1 | `0.9263` / `0.8969` | **`0.9333`** / **`0.9061`** (`+0.92 pp`) |
| **Roman Bulge 96%-Flat Sky Prior** | Exact Bayes Prior-Shifted Accuracy / Macro-F1 | `0.9951` / `0.9164` | **`0.9960`** / **`0.9323`** (`+1.59 pp`) |
| **Proper Scoring Rules** | Multi-Class Brier Score / Exact Unclipped Log-Loss (NLL) | `0.04246` / `0.08116` | **`0.03754`** / **`0.07098`** (`-12.5%` NLL) |
| **Probability Calibration** | Global 15-Bin ECE / Mean One-vs-Rest Classwise ECE | `0.00118` / `0.00057` | **`0.00130`** / **`0.00046`** (`<0.086%` all classes) |
| **Selective Abstention** | Analytical Logit-Margin AURC (`Acc@95%` / `Acc@80%` / `Acc@70%`) | `0.001508` (`98.99%` / `99.90%` / `99.97%`) | **`0.001153`** (`99.21%` / **`99.95%`** / **`99.99%`**) |
| **95% Mondrian Conformal** | Overall Coverage (per-class range) / Singleton / Empty | `0.9519` (`[0.9471, 0.9564]`) / `96.50%` / `2.70%` | **`0.9515`** (`[0.9461, 0.9551]`) / `96.56%` / `3.02%` |
| **128-D Mahalanobis OOD** | In-Distribution `FPR95` / `FPR99` (targets `0.0500` / `0.0100`) | `0.0503` / `0.0101` | **`0.0505`** / **`0.0098`** (exact!) |
| **Epistemic Disagreement (`JSD`)** | Mean JSD (`Correct` vs. `Error` Predictions) | `0.0` (single seed) | **`0.00616`** vs. **`0.06496`** (**`10.55×`** on errors!) |

### B. 3-Stage Hierarchical Cascade Performance (`Stage 0 → Stage 1 → Stage 2`, `N = 3,600,000`)

| Cascade Stage | Task (`N = 3,600,000` Unseen Events) | `Seed 1` | **Post-Cal 3-Seed Ensemble** |
|---|---|---:|---:|
| **Stage 0 (`Flat vs Active`)** | Full-season ROC-AUC / PR-AUC (early `t_cut < 15 d` ROC / PR) | `0.99865` / `0.99985` (`0.99350` / `0.99846`) | **`0.99892`** / **`0.99988`** (`0.99431` / `0.99865`) |
| **Stage 0 (`Recall @ Fixed Flat FPR`)** | Active Recall at `Flat FPR <= 1%` / `0.1%` / `0.01%` | `97.83%` / `90.96%` / `81.44%` | **`98.21%`** / **`92.81%`** / **`86.13%`** |
| **Stage 1 (`4-Way SuperClass \| Active`)** | `Microlensing` / `Dippers` / `Periodic` / `Outbursts` (`N = 3,250,862`) | Acc `0.9819`, Macro-F1 `0.9817` | Acc **`0.9838`**, Macro-F1 **`0.9837`** |
| **Stage 2 (`Intra-SuperClass`)** | `Outbursts` / `Dippers` / `Periodic` / `Microlensing` Macro-F1 | `0.9997` / `0.9982` / `0.9982` / `0.9862` | **`0.9998`** / **`0.9987`** / **`0.9986`** / **`0.9886`** |
| **Stage 2 (`Diluted Active BEB vs Transit`)** | Detectable `f_s < 0.25` EBs (`N = 102,480`) vs `Transit` (`N = 436,591`) | `ROC = 0.99989` (`Rec@0.1% = 98.38%`) | **`ROC = 0.99995`**, **`PR = 0.99999`** (`Rec@0.1% = 99.16%`, `Rec@0.01% = 93.38%`) |
| **Cascade vs. Flat Argmax** | 3-Stage Cascade (`tau_0 = 0.50`) vs. Flat 10-Way Argmax Macro-F1 | `0.9702` vs. `0.9704` | **`0.9738`** vs. **`0.9738`** (exact optimality) |

### C. `10⁻⁴ – 10⁻⁶` Tail False-Alarm Rates (Post-Cal 3-Seed Ensemble, Exact Counts & 95% Clopper–Pearson CIs)

| Tail Channel (Denominator `N`) | `p >= 0.50` (`k`) | `p >= 0.80` (`k`) | `p >= 0.90` (`k`) | `p >= 0.95` (`k`) | `p >= 0.99` (`k`, 95% CP CI) |
|---|---:|---:|---:|---:|---:|
| **`Flat → NonPSPL`** (`349,138`) | **`8.59e-6`** (`3`) | **`2.86e-6`** (`1`) | **`2.86e-6`** (`1`) | **`2.86e-6`** (`1`) | **`0.0`** (`0`, `[0, 1.06e-5]`) |
| **`Flat → FFP`** (`349,138`) | `1.50e-3` (`522`) | `8.76e-4` (`306`) | `6.39e-4` (`223`) | `4.73e-4` (`165`) | `1.78e-4` (`62`, `[1.36e-4, 2.28e-4]`) |
| **`Flat → StellarFlare`** (`349,138`) | `2.45e-3` (`855`) | `1.69e-3` (`590`) | `1.31e-3` (`459`) | `9.25e-4` (`323`) | `2.15e-4` (`75`, `[1.69e-4, 2.69e-4]`) |
| **`Flat → Transit`** (`349,138`) | `1.01e-2` (`3,518`) | `4.87e-3` (`1,702`) | `3.26e-3` (`1,137`) | `2.16e-3` (`755`) | `6.62e-4` (`231`, `[5.79e-4, 7.53e-4]`) |
| **`True PSPL → NonPSPL`** (`240,533`) | `1.29e-2` (`3,109`) | `4.95e-3` (`1,191`) | `1.93e-3` (`465`) | `7.73e-4` (`186`) | **`8.31e-5`** (`20`, `[5.08e-5, 1.28e-4]`) — **3.1× lower than Seed 1!** |
| **`Diluted Active BEB (f_s<0.25) → Transit`** (`102,480`) | `3.89e-3` (`399`) | `1.79e-3` (`183`) | `1.21e-3` (`124`) | `9.37e-4` (`96`) | **`4.10e-4`** (`42`, `[2.95e-4, 5.54e-4]`) — **1.8× lower than Seed 1!** |
| **`Transit` Recall (`P(Transit)`)** (`436,591`) | **`99.03%`** | **`98.02%`** | **`97.07%`** | **`95.67%`** | **`89.33%`** (`+4.18 pp` over Seed 1!) |

Under exact Bayes prior shift to a realistic **96%-Flat Roman Galactic Bulge sky prior** (`Flat 96%`, `PSPL 0.05%`, `FFP 0.005%`, `NonPSPL 0.01%`, `Transit 0.20%`, `EB 0.60%`, `Pulsator 1.50%`, `LPV 1.40%`, `Eruptive 0.085%`, `StellarFlare 0.15%`), the Post-Calibrated 3-Seed Ensemble reaches **`Acc = 0.9960`**, **`Macro-F1 = 0.9323`** (`+1.59 pp` over Seed 1), with alert precision **`92.7%–98.8%` across all 9 active classes**: `FFP 98.81%`, `EB 97.59%`, `Pulsator 97.47%`, `PSPL 97.31%`, `StellarFlare 96.51%`, `LPV 96.09%`, `Eruptive 95.34%`, **`NonPSPL 94.89%` (at `94.89%` recall)**, and `Transit 92.71%` (at `80.15%` recall, `+5.17 pp` over Seed 1).

### D. Three Key Scientific Failure-Mode Findings from the 3.6M Regime Audit
1. **Native `Flat` (`98.96%` Recall) vs. Causally `Truncated-to-Flat` (`88.25%` Recall):** Decomposing `label == Flat` (`349,138`) via `true_x_pred` shows that truly quiescent stars (`true_class == Flat`, `n = 245,513`) achieve **`98.96%` recall** (`0.03% PSPL`, `0.07% LPV`, `0.75% Transit`), whereas the `103,625` causally truncated pre-threshold events account for the majority of `Flat → Active` calls (`2.70% LPV`, `2.58% PSPL`, `2.57% Transit`) — showing the neural model detects emerging sub-threshold (`Δχ² < 250`) astrophysical signal slightly earlier than the simulator's binary threshold. On native `Flat` stars, the lone `0.75%` `Flat → Transit` rate arises from correlated negative Gaussian excursions mimicking single-transit cold planets ($P \in [36, 300]\text{ d}$).
2. **Faint (`m > 23.5`) & `F146-Only` Transit Support Boundary:** Across `196,567` ultra-faint `F146-only` stars (where `F087`/`F213` drop below `3σ`), only **`3` true Transits** pass `Δχ² >= 180` (`3.6 × 10⁻⁵` FPR); across `427,498` faint `m = 23.5–26.5` stars, only `100` true Transits occur (`0.011%` FPR), while `NonPSPL` remains at `F1 = 0.985` because microlensing amplifies faint sources above the detection floor.
3. **Physical Early-Prefix Degeneracy (`t_cut = 6–12 d`):** Short-timescale classes (`Transit`, `EB`, `FFP`, `NonPSPL`) are already near ceiling within Days `6–12`, while long-timescale rising wings (`PSPL`, `Eruptive`, `LPV`) improve smoothly to `0.94–0.98` by Day `60–72`, with Mondrian 95% Conformal explicitly capturing the exact astrophysical degeneracies in size-2 sets (`PSPL + LongPeriodVar`: `9,434`, `PSPL + Eruptive`: `5,279`, `Flat + PSPL`: `412`).

![BinML v2.2 Post-Calibrated 3-Seed Ensemble 3.6M Out-of-Sample Stress Test](figures/v22_ens3_3p6m_stress_test.png)

---

## 11. Strictly Zero-Shot Benchmark Across ALL 5 Public Roman / WFIRST Time-Domain Datasets (`149,997` Star-Seasons)

To stress-test `BinML v2.2` strictly **zero-shot** (never trained or fine-tuned on any external simulator or real-star data) across **every publicly available Roman / WFIRST time-domain photometry dataset**, [`deploy/modal_eval_rmdc26_all.py`](../deploy/modal_eval_rmdc26_all.py) evaluated both `Seed 1` and the Post-Calibrated 3-Seed Ensemble (`T_ens = 0.8655`, `q95_ens`, continuous Mahalanobis `[0.9587, 1.4010]`, `SNR >= 3.0` filtering) across **all 5 datasets (`149,997` star-seasons total)**. Independent verification via [`scripts/plot_roman_all5.py`](../scripts/plot_roman_all5.py) confirmed exact `scikit-learn` ROC-AUC / PR-AUC parity (`max |diff| = 4.95e-5`, 4-d.p. JSON rounding only; [`results/v22/rmdc26_ml_sklearn_parity.json`](../results/v22/rmdc26_ml_sklearn_parity.json)).

### 11.1 Dataset 1 — `RGES-PIT/MachineLearning` (`a338d5ba`): 100% of ALL `90,314` High-Cadence Detectable GULLS Events

Directly matched 1-to-1 against **all `56,975 / 56,975`** high-cadence events (`33,353` `1S1L`, `11,388` `1S2L`, `12,234` `2S2L`, `peak_amp >= 0.1 mag`, `tE in [1, 300] d`) in [`validation/gulls/rmdc26_scores.csv.gz`](../validation/gulls/rmdc26_scores.csv.gz), PLUS **all `33,277`** sub-day `1S1L` (`tE in [0.05, 1.0) d`) Free-Floating Planet events (archived in [`results/v22/rmdc26_ml_all_summary.json`](../results/v22/rmdc26_ml_all_summary.json)):

| Model (Exact Matched `N = 56,975`) | `1S1L` FA @ `0.9042` (wt) | `1S2L` Rec @ `0.9042` (wt) | `2S2L` Rec @ `0.9042` (wt) | **`1S2L` ROC / PR** | **`2S2L` ROC / PR** | **`1S2L` Rec @ 1% / 5% FPR** |
|---|---:|---:|---:|---:|---:|---:|
| `BinML v1` shipped (`binml.pt`) | `35.61%` (`38.32%`) | `50.40%` (`47.40%`) | `55.97%` (`50.49%`) | `0.6242` / `0.4182` | `0.6703` / `0.4745` | `7.8%` / `20.7%` |
| `BinML v1` gap-FT (`ft_g08e12`) | `11.65%` (`13.48%`) | `45.67%` (`51.17%`) | `49.90%` (`52.31%`) | `0.7809` / `0.5774` | `0.7886` / `0.6084` | `13.2%` / `28.8%` |
| `BinML v1` `fspl5s_seasons_g08` | `6.25%` (`8.37%`) | `42.36%` (`49.46%`) | `45.78%` (`52.30%`) | `0.7728` / `0.6308` | `0.7947` / `0.6747` | `21.1%` / `38.4%` |
| `BinML v1` 3-seed ensemble | `5.12%` (`6.58%`) | `36.98%` (`44.64%`) | `39.90%` (`46.45%`) | `0.7793` / `0.6255` | `0.7977` / `0.6642` | `19.6%` / `36.6%` |
| `BinML v2.2` Seed 1 (raw / cond) | `1.65%` (`1.56%`) | `49.38%` (`52.53%`) | `50.39%` (`54.83%`) | `0.8954` / `0.8209` (`0.9051` / `0.8292`) | `0.8864` / `0.8211` (`0.9006` / `0.8327`) | `46.2%` / `62.5%` (`47.5%` / `63.4%`) |
| **`BinML v2.2` Ens3 Post-Cal (raw)** | **`1.26%`** (**`1.36%`**) | **`49.09%`** (**`52.96%`**) | **`49.84%`** (**`55.08%`**) | **`0.9062`** / **`0.8362`** | **`0.8986`** / **`0.8371`** | **`47.8%`** / **`65.0%`** |
| **`BinML v2.2` Ens3 Post-Cal (cond)** | — | — | — | **`0.9113`** / **`0.8409`** | **`0.9079`** / **`0.8449`** | **`48.9%`** / **`65.4%`** |

- **All `33,277` Sub-Day `1S1L` (`tE in [0.05, 1.0) d`) Free-Floating Planets:** `BinML v2.2` Ens3 achieves **`93.79%`** `FFP` argmax recall (**`98.42%`** Roman Galactic rate-weighted via `final_weight`!), **`0.000%` (`0 / 33,277`)** `NonPSPL` FA @ `0.9042`, and **`4.58%`** Mahalanobis `>95%` OOD — completely resolving `BinML v1`'s sub-day collapse (`validation/gulls/transfer_subday_shipped.json`: `93.36% PeriodicVar`, `1.15% PSPL`; `transfer_subday_fspl5s_seasons_g08.json`: `74.37% PeriodicVar`, `1.59%` FA @ `0.9042`).
- **128-D Mahalanobis Manifold Alignment:** Across all `90,311` dense GULLS events, NASA's independent C++ simulator sits strictly inside `BinML v2.2`'s in-distribution 128-D embedding manifold (`1S1L`: **`4.31%`**, `Sub-Day`: **`4.58%`**, `1S2L`: **`2.84%`**, `2S2L`: **`4.16%`** above `thr95` vs `5.0%` nominal ID).

### 11.2 Dataset 2 — `RGES-PIT/FalsePositives` (`d0354dcc`, Oct 2026): 100% of ALL `7,449` Real OGLE + UKIRT + TESS Stars (`44,406` Seasons)

Resampled and filter-translated real OGLE/UKIRT/TESS stars in Roman `F146/F087/F213` (Stephan & RGES-PIT WG6; [`results/v22/rmdc26_false_positives_all.json`](../results/v22/rmdc26_false_positives_all.json)):

| Real Star Class (`N_stars` / `N_seasons`) | Peak-Season Top-1 Prediction (`Ens3`) | All-Seasons `NonPSPL` FA @ `0.9042` (`@ 0.99`) | Peak-Season `Maha95` | Peak-Season Mean `JSD` | Scientific Interpretation |
|---|---|---:|---:|---:|---|
| **`cep`** (`24` / `144`) | **`91.7%` `Pulsator`** (`8.3%` EB) | **`0.00%`** (`0.00%`) | `70.8%` | `0.0629` | Clean real-star transfer |
| **`t2cep`** (`100` / `600`) | **`98.0%` `Pulsator`** (`1.0%` EB) | **`0.00%`** (`0.00%`) | `62.0%` | `0.0358` | Clean real-star transfer |
| **`rrlyr`** (`991` / `5,946`) | **`97.1%` `Pulsator`** (`2.7%` EB) | **`0.00%`** (`0.00%`) | **`6.6%`** | **`0.0109`** | Dead-center inside ID manifold! |
| **`dsct`** (`1,000` / `6,000`) | **`80.2%` `Pulsator`** (`17.9%` EB) | **`0.00%`** (`0.00%`) | `94.6%` | `0.0485` | Ultra-short period (`P<0.2d`) flagged OOD, zero uLens FA |
| **`ecl`** (`1,000` / `5,850`) | **`94.8%` `EclipsingBinary`** (`3.0%` Puls) | **`0.99%`** (`0.55%`) | `30.3%` | `0.0311` | Strong real OGLE EB recovery |
| **`fl`** (`1,150` / `6,900`, **real TESS**) | **`75.7%` `StellarFlare`** (`16.4%` Puls) | **`0.00%`** (`0.00%`) | `29.7%` | `0.0427` | Zero microlensing FAs across `6,900` real flare seasons! |
| **`lpv`** (`991` / `5,946`) | **`74.0%` `LongPeriodVar`** (`13.7%` NonPSPL) | `5.10%` (`3.01%`) | `88.7%` | `0.1860` | Real Miras/SRVs cleanly caught by OOD/JSD when ambiguous |
| **`ell`** (`1,000` / `5,994`) | `41.4%` EB / `33.9%` NonPSPL / `16.0%` Puls | `19.62%` (`10.94%`) | `51.8%` | `0.1067` | **Domain gap:** long-period red-giant `ell` (`P=20–150 d`) absent from training priors |
| **`cv`** (`1,100` / `6,468`) | `71.2%` NonPSPL (`5.2%` Eruptive) | `6.69%` (`5.09%`) | **`60.3%`** | **`0.3891`** | **Domain gap:** GP-smoothed OGLE cadence softens sharp DN rises; caught by **62× JSD**! |
| **`hb`** (`93` / `558`, **UNSEEN OOD**) | `44.1%` LPV / `41.9%` NonPSPL | `6.27%` (`1.97%`) | **`66.7%`** | **`0.2366`** | **Unseen Heartbeat Stars** immediately trigger **38× JSD + 67% OOD alarm!** |

### 11.3 Dataset 3 — 2018 WFIRST/Roman Data Challenge (Zenodo `18041245`, `293` Events / `1,759` 2-Band Seasons, `F213` Absent)

Completely independent 2018 legacy WFIRST simulator (`W149` 15.16m + `Z087` 11.83h, **`F213` strictly absent** — simultaneous cross-decade simulator shift and real 2-band dropout test; [`results/v22/wfirst_mdc2018_all.json`](../results/v22/wfirst_mdc2018_all.json)):
- **`dcnormffp` (`tE < 1 d` FFP, `N=8`):** **`100.0%` (`8/8`) `FFP`**, `0.0%` FA, `0.0%` OOD.
- **`dcnormffp` (`PSPL`, `N=66`):** **`95.4%`** single-lens (`81.8% PSPL + 13.6% FFP`), **`0.0%` (`0/66`)** `NonPSPL` FA, `1.5%` OOD.
- **`omcassan` Bound Planets (`Δχ² ≥ 500`, `N=28` vs `PSPL`):** **`100.0%` (`28/28`) `NonPSPL`**, **ROC-AUC `0.9989`**, **PR-AUC `0.9975`** (all `39` `omcassan`: **`87.2%` `NonPSPL`**, ROC-AUC `0.9584`).
- **`ombin` Binary Lenses (`N=67` vs `PSPL`):** **`82.1%` `NonPSPL`**, **cond ROC-AUC `0.9523`**, **PR-AUC `0.9642`**.
- **`dccv` Real OGLE CVs (`N=93` peak / `558` seasons):** **`0.0%` (`0/558`)** microlensing `NonPSPL` FA, **`pEruptive` vs Microlensing ROC-AUC `0.9229`** (`PR-AUC = 0.8840`).
- **Survey-Cadence Occupancy Normalization Discovery:** Passing Roman's `12.1m` `expected_per_bin = 7.4` to WFIRST's `15.16m` cadence shifts quiescent bin occupancy to `0.80` (`9.95%` off-peak `Flat`, `18.6%` OOD); normalizing `expected_per_bin` to WFIRST's actual survey cadence (`5.937 / 0.405`) cuts off-peak OOD **`10×`** (`18.6% → 1.9%`) and lifts off-peak `Flat` `4.4×` (`9.95% → 44.1%`, `0.0%` `NonPSPL` FA) — motivating dynamic `expected_per_bin = bin_width / nominal_cadence` in the live broker.

### 11.4 & 11.5 Datasets 4–5 — Official Active Blind RMDC26 Competition Tiers (`Beginner 188` + `Experienced 2,078` → `13,518` Seasons)

Zero-shot operational dress rehearsal on the active blind RMDC26 competition parquet files ([`results/v22/rmdc26_blind_tiers_all.json`](../results/v22/rmdc26_blind_tiers_all.json)):
- **Off-Peak Background Stability:** **`98.0%` `Flat`** (`Beginner`, `941` seasons) and **`93.8%` `Flat`** (`Experienced`, `10,311` seasons with real saturation masking and `SNR >= 3` flux conversion), with **`0.000%` (`0 / 11,252`)** `NonPSPL` false alarms above `0.9042`.
- **Peak-Season Containment:** Both tiers sit cleanly inside the manifold (`Beginner`: `8.5%` `Maha95`, `JSD = 0.0277`, `94.2%` microlensing; `Experienced`: `11.1%` `Maha95`, `JSD = 0.0524`, `89.1%` microlensing).

![BinML v2.2 All-5 Public Roman/WFIRST Benchmark (149,997 Star-Seasons)](figures/v22_roman_ml_and_mdc2018.png)

![RGES-PIT/FalsePositives Real OGLE/UKIRT/TESS Zero-Shot Evaluation (44,406 Seasons)](figures/v22_roman_false_positives_real.png)

---

## 12. Post-Calibrated 3-Seed Deep Ensemble (`s1 + s2 + s3`), Epistemic JSD & Breaker Audit #5

Training two additional independent seeds (`Seed 2` and `Seed 3` via `deploy/modal_train_v2.py --gpus 4` requesting `gpu="H100:4"`, provisioned by Modal on `4× NVIDIA H200` nodes with `torch.compile`, `git=4541aa4`) verified **`0.04%` cross-seed Macro-F1 standard deviation** (`0.9699`, `0.9707`, `0.9706`) on the untouched `80,000`-event test split (`shards 0136..0143`).

An independent fifth adversarial audit (**Breaker #5**) identified four ensemble/transfer hardening improvements — all fixed, unit-tested (`10/10` passing in `tests/test_v2_pipeline.py`), and verified live:
1. **3-Stage Zero-Leakage Post-Ensemble Recalibration (`deploy/modal_train_v2.py`):** Fit scalar ensemble temperature **`T_ens = 0.8655`** on `Val-Select` (`60k`) to eliminate Rahaman & Thiery (2021) Jensen underconfidence (**3.2× lower ECE**: `0.00637 → 0.00197` on 80k test, `0.00130` on 3.6M unseen; **Sky-Prior Macro-F1** `+1.31 pp`: `0.9238 → 0.9369` on 80k, `0.9323` on 3.6M!), then calibrate disjoint `Val-Cal` (`60k`) Mondrian `q95_ens` and continuous standardized Mahalanobis thresholds `[0.9587, 1.4010]` (snapping ensemble `FPR95` from majority-vote `0.0428` right to nominal **`0.0526`** on 80k / **`0.0505`** on 3.6M!).
2. **Mandatory `override_q95` Guard & Provenance (`modal_train_v2.py`):** Multi-member S3 stress tests now refuse uncalibrated mean-quantile fallbacks (`q95_mean` broke EB coverage by `-40.6%`), require valid length-10 `q95_ens` via `--stress-ens-cal-json`, forward `--batch-size`, and embed full ensemble provenance in JSON outputs.
3. **`SNR >= 3.0` Flux-to-Mag Guard (`eval_gulls_v2.py`, `modal_eval_rmdc26_all.py`):** Eliminates faint `F087` Malmquist noise spikes (`merr <= 0.3619 mag`), plus exact log-space JSD and `_logsumexp` all-`-inf` safety.
4. **Apples-to-Apples Untouched `80,000`-Event Test Comparison (`shards 0136..0143`, [`results/v22/binml_v22_ens3_postcal_valcal_test.json`](../results/v22/binml_v22_ens3_postcal_valcal_test.json)):**

| Strictly Untouched `80,000`-Event Test Metric (`shards 0136..0143`) | `Seed 1` (`Member 0`, 80k) | `Seed 2` (80k) | `Seed 3` (80k) | **Post-Cal 3-Seed Ensemble (`T_ens=0.8655`, 80k)** |
|---|---:|---:|---:|---:|
| **10-Class Top-1 Accuracy / Macro-F1** | `0.9710` / `0.9700` | `0.9716` / `0.9707` | `0.9716` / `0.9706` | **`0.9745`** / **`0.9736`** (`-12.1%` error!) |
| **Horvitz–Thompson (`1/keep_prob`) Accuracy / Macro-F1** | `0.9330` / `0.9032` | `0.9336` / `0.9042` | `0.9311` / `0.9006` | **`0.9375`** / **`0.9121`** (`+0.89 pp`) |
| **Roman Bulge 96%-Flat Sky-Prior Accuracy / Macro-F1** | `0.9952` / `0.9206` | — | — | **`0.9962`** / **`0.9369`** (`+1.63 pp`!) |
| **Multi-Class Brier Score / Exact Unclipped NLL** | `0.04324` / `0.08280` | — | — | **`0.03793`** / **`0.07210`** (`-12.9%` NLL!) |
| **Global ECE / Mean Classwise ECE** | `0.00157` / `0.00089` | `0.00182` / — | `0.00138` / — | **`0.00197`** / **`0.00074`** (`3.2×` lower ECE vs un-recalibrated!) |
| **Selective AURC (`Acc@95%` / `Acc@80%` / `Acc@70%`)** | `0.001606` (`98.93%` / `99.90%` / `99.96%`) | — | — | **`0.001204`** (`99.21%` / **`99.94%`** / **`99.98%`**) |
| **Stage-0 `Flat/Act` ROC-AUC / `Recall @ 10⁻⁴ Flat FPR`** | `0.99869` / `86.33%` | `0.99874` / — | `0.99871` / — | **`0.99892`** / **`87.81%`** |
| **95% Mondrian Coverage (`Val-Cal` `q95`) / Mean Set Size** | `0.9518` (`[0.9486, 0.9554]`) / `0.980` | `0.9507` / `0.977` | `0.9497` / `0.975` | **`0.9514`** (`[0.9476, 0.9568]`) / **`0.973`** |
| **128-D Mahalanobis ID `FPR95` / `FPR99`** | `0.0514` / `0.0107` | — | — | **`0.0526`** / **`0.0108`** (continuous calibrated!) |
| **Epistemic JSD (`Correct` vs. `Error` Predictions)** | `0.0` | `0.0` | `0.0` | **`0.00622`** vs. **`0.06619`** (**`10.6×`** on errors!) |
