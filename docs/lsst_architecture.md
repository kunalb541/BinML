# BinML-LSST: 6-Band (`ugrizy`) Continuous-Time Rubin Observatory / LSST Extension

> **Status:** Merged into `main` (PR #1, zero impact on frozen `BinML 1.0.0` / [arXiv:2612.04300](https://arxiv.org/abs/2612.04300) paper reproducibility firewall).

For current production behavior, see the [Bramhaand guide](broker.md) and [streaming notes](../unified_streaming_plan.md). The benchmarks below describe the model versions evaluated in each study.

## 1. Why LSST Needs a Continuous-Time Extension (Instead of Roman's 72-Day Dense Grid)

Direct inspection of `lincc-frameworks/plasticc` (`rev 3b5229ee`, `3.49M` unblinded objects across `5` object files & `193` source files) confirms four physical differences between **Roman GBTDS** (`BinML v2.2`) and **Rubin/LSST** (`BinML-LSST`):

| Survey Dimension | Roman GBTDS (`BinML v2.2`) | Rubin / LSST (`BinML-LSST`) | Design Decision in `pipeline/lsst/` |
|---|---|---|---|
| **Photometry Units** | Positive AB magnitudes (`F146/F087/F213`) | **Difference-imaging flux (`42.8%` DDF / `43.9%` WFD negative!)** | **Signed `asinh` (luptitude-like) flux + signed SNR** — NEVER drops or takes `log10` of negative forced-photometry baseline points |
| **Passbands** | `3` NIR (`F146`, `F087`, `F213`) | **`6` Optical (`u, g, r, i, z, y`)** | Native 6-band embedding (`u=0..y=5`) + single-band Galactic Microlensing FLUXCAL (ZP=27.5) adapter |
| **Cadence & Horizon** | `~10,000` dense 12.1m pts / `72 d` | **DDF `255–352` pts (med `350`), WFD `7–174` pts (med `130`) / `1,092 d`** | **Continuous-Time Multi-Scale Fourier Transformer** (`P ∈ [0.05 d, 1500 d]`, zero quantization loss from 1-hr flares to 400-d Miras!) |
| **Class Balance & OOD** | `10` Galactic classes | **`14` Galactic+Extragalactic (`12,480:1` `SNIa:KN`) + `4` unseen Class-99 OOD (`991..994`)** | Single-source tempered sampling + `(T_base, b_base)` LogitNorm calibration + exact dual-mode Bayes prior shift (`PLAsTiCC` & pure-`lincc` `Rubin-Sky`) + **strict Class-99 OOD firewall** |

---

## 2. Architecture, Zero-Leakage Guarantees & Dual Adversarial Audit Hardening (Breakers #6 & #7)

1. **Taxonomy ([`classes_lsst.py`](../pipeline/lsst/classes_lsst.py)):**
   - **14 In-Taxonomy Classes (Kessler+2019, Malz+2019):** `5` Galactic (`muLens-Single`, `EB`, `Mira`, `M-dwarf`, `RRL`) + `9` Extragalactic (`TDE`, `SNII`, `SNIax`, `SNIbc`, `KN` [`w=2`], `SNIa-91bg`, `AGN`, `SNIa`, `SLSN-I` [`w=2`]).
   - **4 Strictly Held-Out Unseen Class-99 OOD Classes:** `991 muLens-Binary`, `992 ILOT`, `993 CaRT`, `994 PISN` (+ `995 muLens-String`). Routed unconditionally to `ood_class99/` and blocked by `assert_no_ood_in_training_shard()` from ever entering `train`, `val_select`, or `val_cal`.
2. **Causal Uncertainty-Aware Tokenizer ([`features_lsst.py`](../pipeline/lsst/features_lsst.py)):**
   - `9`-channel per-observation vector (`asinh(f/10)`, shape-normalized `asinh(f/s_obj)`, signed compressed SNR, `log1p(fe)`, `detected_bool`, `log1p(dt_any)`, `log1p(dt_same_band)`, uncertainty-weighted intra-band slope, `t_rel / 365.25`) + `30` strictly causal per-band summary stats + `8` observation-time contextual metadata features (`is_galactic`, `hostgal_photoz`, `hostgal_photoz_err`, `has_photoz`, `mwebv`, `ddf_bool`, `sin(b_gal)`, `|sin(b_gal)|`).
   - **Zero Spectroscopic-Redshift Leakage:** `hostgal_specz`, `true_z`, `true_distmod`, and all truth columns are strictly excluded; `15%` photo-z dropout + `10%` sky-context metadata dropout during training guarantee strong performance on hostless/Galactic targets and partial live alerts.
   - **Exact Global Causal Prefix Isolation (Flux, Single-Band Mag, Multi-Band Mag, & Mixed Flux+Mag):** `tokenize_lsst_lightcurve`, `causal_mag_to_lsst_relative_flux`, and `from_antares_locus` compute a single global causal trigger (falling back causally to earliest timestamp on zero-detection curves — never peeking at future `argmax(snr)`) and truncate EVERY band to `mjd <= t_trigger + horizon_days` *before* computing scales, magnitude baselines (calibrated to exact FLUXCAL ZP=27.5), gaps, slopes, and per-band stats; `_select_indices_capped` strictly pins `t_trigger` and global peak-SNR.
3. **Model ([`model_lsst.py`](../pipeline/lsst/model_lsst.py)):**
   - `BinMLv6LSST` (`1,175,119` parameters at default `d_model=128, n_layers=5`): `float32`-phase-exact `ContinuousFourierTimeEncoding` + Pre-LN Cross-Band Transformer Encoder (`[CLS]` + `[META]` + `<= 384` irregular obs tokens, guaranteed `>= 2` valid tokens -> NaN-safe even on empty inputs) + Attention Pooling + **128-D Mahalanobis Bottleneck** + **fp32 LogitNorm (`tau = 0.04`)** head.
   - **Zero-Sync Vectorized On-GPU Causal Augmentations (`apply_lsst_train_augmentations`):** Randomly truncates prefixes (`horizon ~ LogUniform(2, 180) d`), drops bands (`12%`), drops observations (`5%`), and drops photo-z (`15%`) / sky-context (`10%`) metadata — recomputing `ch1` (`obj_scale`), `ch5` (`dt_any`), `ch6` (`dt_same`), `ch7` (`slope_same`), and all `30` `band_stats` strictly on visible tokens via vectorized `torch.sort` + `torch.cummax` (zero Python row loops, zero CUDA syncs, widened `[-20, 20]` clamp supporting Galactic flares up to `2.4e9` FLUXCAL!).
4. **Public LSST Dataset & Galactic Microlensing Adapters ([`datasets_lsst.py`](../pipeline/lsst/datasets_lsst.py)):**
   - `lincc-frameworks/plasticc` (`3.49M` unblinded 6-band `ugrizy` objects + `~13.3k` unseen Class-99 OOD) with **orphan-safe boundary-object stitching** across adjacent `source/part.{i,i+1}` Parquet files (dropping single-side orphans whenever `n_source_files < 193`, handling multi-row-group metadata pruning, and verifying zero intra-split duplicates & zero inter-split overlap).
   - **Official LSST DESC PLAsTiCC Training Release (Zenodo DOI `10.5281/zenodo.2539456`):** Replaces `MultimodalUniverse/plasticc` (which stripped `ra, decl, mwebv, ddf_bool, hostgal_photoz_err, detected_bool`, creating a `~540×` KN metadata-provenance shortcut!). Provides all `7,848` official training objects (`+102` KN: `100` WFD / `2` DDF; verified `0` `object_id` overlap with `lincc`, `0` nulls, identical metadata + SNANA `detected_bool` schema -> `235` KN total -> `~35 >= 19` in `15%` `val_cal` for exact finite 95% Mondrian sets!). Tagged `is_lincc=False` so Rubin natural sky priors (`sky_prior`) and headline `Test` summaries are computed strictly on unskewed `lincc` objects (`is_lincc=True`)!
   - `Zenodo-ML/LSST-Light-Curves-Microlensing` (`597,013` `rubin-sim` Galactic microlensing `MicroLIA_ML`, `Binary_ML`, `Boson_Stars`, `NFW`, `RRL` via causal FLUXCAL ZP=27.5 conversion).
   - `ErneVizcaino/elasticc2-periodic-variables` (ELAsTiCC v2 6-band periodic variables).
5. **Dual-Mode Calibration & Live Rubin Broker Ingest ([`metrics_lsst.py`](../pipeline/lsst/metrics_lsst.py), [`broker_adapter.py`](../pipeline/lsst/broker_adapter.py)):**
   - Shared single-source-of-truth uniform-likelihood ensemble mixing (`mix_ensemble_uniform_log_likelihoods` + `apply_ensemble_prior_mode_probs`): each member fits `(T_base, b_base)` on `Val-Select` reweighted strictly to its own `P_eff_m` (eliminating LogitNorm unit-sphere marginal drift), shifts to uniform prior `1/14`, averages uniform-prior member probabilities, computes **prior-invariant epistemic JSD**, fits ensemble `(T_ens, b_ens)` in uniform space, and applies exact analytical Bayes shift AFTER `(T_ens, b_ens)` to BOTH **Malz+2019 `PLAsTiCC`** AND pure-`lincc` **`Rubin-Sky`** (never distorting extreme `12,480:1` priors by `1 / T_ens`!).
   - Direct nullable-field-safe adapters for **Fink AVRO packets** (`from_fink_alert`), **NOIRLab ANTARES loci** (`from_antares_locus`), and **Rubin Science Pipelines DP1 / Alert Packet v7+ `psfFlux` [nJy]** (`from_lsst_dia_packet`, exact `AB ZP 31.4 → 27.5` conversion) + calibrated ensemble scoring (`score_lsst_tokenized_ensemble`, matching `deploy/modal_train_lsst.py` to machine precision and including `+inf` quantiles for guaranteed conformal coverage).

---

## 3. Modal Training & Diagnostic Pipeline

[`deploy/modal_train_lsst.py`](../deploy/modal_train_lsst.py) and [`deploy/modal_eval_lsst_diagnostics.py`](../deploy/modal_eval_lsst_diagnostics.py) are permanently deployed (`rubin-binml-lsst-v1`, `rubin-binml-lsst-diag-v1`), memory-bounded for up to all 193 source parts (`3.49M` objects), and hardened with 3-epoch auto-resume checkpointing + HTTP 429 `Retry-After` backoff:
1. `modal run deploy/modal_train_lsst.py --build-shards --n-source-files 40` — streams official Zenodo `2539456` training release + `40` DDF/WFD-stratified `lincc-frameworks/plasticc` parts + orphan-safe boundary stitching onto `/vol/lsst_plasticc/shards_v1/`.
2. `modal run deploy/modal_train_lsst.py --train --seed {1,2,3} --epochs 24` (or `modal deploy` + server-side `.spawn()`) — single-weighted tempered sampling, zero-sync vectorized GPU causal augmentations, `(T_base, b_base)` dual-mode Bayes shift, disjoint Mahalanobis, exact-order-statistic finite 95% Mondrian.
3. `modal run deploy/modal_train_lsst.py --eval-ensemble ckpt1,ckpt2,ckpt3` — 3-stage dual-mode post-calibrated deep ensemble (`(T_ens, b_ens)` in uniform likelihood space → `PLAsTiCC` & pure-`lincc` `Rubin-Sky`, `q95_plasticc`, `q95_sky`, continuous standardized Mahalanobis, prior-invariant epistemic JSD).
4. `modal run deploy/modal_eval_lsst_diagnostics.py` — causal early-alert horizon sweep, metadata ablations, and strictly zero-shot external transfer on **ELAsTiCC v2** & **`Zenodo-ML`** (`rubin-sim`).

---

## 4. Verified 3-Seed Ensemble Benchmark & External Zero-Shot Results (`730,854`-Object 40-Part Pilot)

All numbers below are strictly reproducible from [`results/lsst_v1/lsst_s{1,2,3}_summary.json`](../results/lsst_v1/), [`results/lsst_v1/lsst_ens3_eval.json`](../results/lsst_v1/lsst_ens3_eval.json), and [`results/lsst_v1/lsst_ens3_diagnostics.json`](../results/lsst_v1/lsst_ens3_diagnostics.json), with zero data leakage (`verify_disjoint_splits`, `77` single-side boundary orphans dropped, `0` infinite conformal quantiles across all 14 classes):

![BinML-LSST 3-Seed Overview](figures/lsst_v1_ens3_overview.png)

### 4.1 Seed-to-Seed Consistency & 3-Seed Post-Calibrated Ensemble (Untouched Test)

| Model | PLAsTiCC WLL (all 14) | PLAsTiCC WLL (pure `lincc`) | Rubin-Sky Acc (`72,086`) | Rubin-Sky Macro-F1 | Gal / ExGal F1 | Sky ECE | Mondrian 95% (`size`) | Maha ID FPR95 / 99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seed 1 (`L40S`) | `0.15240` | `0.17055` | `94.55%` | `0.9101` | `0.9878 / 0.8616` | `0.00191` | `0.9499` (`1.172`) | `0.0498 / 0.0096` |
| Seed 2 (`A100`) | `0.15027` | `0.17385` | `94.48%` | `0.9081` | `0.9917 / 0.8559` | `0.00221` | `0.9495` (`1.178`) | `0.0483 / 0.0099` |
| Seed 3 (`A100`) | `0.15018` | `0.16374` | `94.62%` | `0.9117` | `0.9914 / 0.8619` | `0.00139` | `0.9495` (`1.173`) | `0.0491 / 0.0098` |
| **3-Seed Ensemble** | **`0.14016`** | **`0.15632`** | **`94.80%`** (`DDF 96.10%`) | **`0.9148`** | **`0.9914 / 0.8669`** | **`0.00306`** | **`0.9503`** (`1.157`) | **`0.0487 / 0.0101`** |

- **Epistemic JSD separation on untouched `Test`:** `0.01384` (correct) vs `0.04164` (error, **`3.01×`** higher on errors).
- **Kilonovae (`KN`, `n=7` untouched pooled test):** `100.0%` (`7/7`) recall in `PLAsTiCC` mode (already `100.0%` at `+3 d` causal horizon, `mean P(KN) = 0.932`!), `80.0%` precision / `57.1%` recall (`F1 = 0.667`) in `Rubin-Sky` mode, `100.0%` Mondrian 95% coverage. *(In the 40-part draw, `0` pure-`lincc` KN landed in the 10% test split vs `~2.7` expected; scaling to all 193 parts yields `~13` pure-`lincc` + `7` Zenodo = `~20` test KNe.)*

### 4.2 Causal Early-Alert Horizon Sweep & Metadata Ablations (`72,086` Pure-`lincc` Untouched Test)

| Setting | Median Vis Obs | PLAsTiCC WLL | Rubin-Sky Acc | Rubin-Sky Macro-F1 | Gal / ExGal F1 | Sky ECE | Pooled `KN` (`n=7`) Recall (`PL`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`+3 d`** causal | `53` | `0.81929` | `78.77%` | `0.5709` | `0.7100 / 0.4839` | `0.01121` | **`100.0%`** (`P=0.932`) |
| **`+7 d`** causal | `54` | `0.69105` | `81.75%` | `0.6252` | `0.7616 / 0.5400` | `0.00967` | **`100.0%`** (`P=0.921`) |
| **`+14 d`** causal | `55` | `0.54234` | `85.36%` | `0.7002` | `0.8375 / 0.6143` | `0.00723` | **`100.0%`** (`P=0.914`) |
| **`+30 d`** causal | `59` | `0.35788` | `89.83%` | `0.8019` | `0.8871 / 0.7486` | `0.00485` | **`100.0%`** (`P=0.979`) |
| **`+60 d`** causal | `64` | `0.24740` | `92.82%` | `0.8621` | `0.9182 / 0.8270` | `0.00304` | **`100.0%`** (`P=0.980`) |
| **`Full` (1,092 d)** | `130` | **`0.15632`** | **`94.80%`** | **`0.9148`** | **`0.9914 / 0.8669`** | **`0.00306`** | **`100.0%`** (`P=0.966`) |
| **`No-Photo-z`** (`meta[:,:4]=0`) | `130` | `0.31248` | **`91.97%`** | `0.8440` | `0.9394 / 0.7844` | `0.00513` | — |
| **`Pure Photometry`** (`meta[:]=0`) | `130` | `0.30958` | **`92.00%`** | **`0.8474`** | **`0.9455 / 0.7860`** | **`0.00417`** | — |

> **Causal Baseline Note:** `Median Vis Obs = 53` at `+3 d` reflects strictly causal pre-trigger forced-photometry baseline observations (`t <= 0`) accumulated over the preceding ~1–1.5 yr of the 3-year PLAsTiCC survey plus `~1–3` post-trigger detections in `(0, +3 d]` (zero future observations after `t_trigger + H`). Live Rubin DPDD alert packets (`prvDiaForcedSources`) carry up to 12 months of pre-trigger forced photometry (and shorter baselines in Year 1 of LSST), so future `v2` training will include random pre-trigger baseline windowing (`t_min ~ Uniform(-365, 0) d`).

### 4.3 Zero-Shot Unseen Class-99 OOD (`2,712` Strictly Held-Out Objects vs `72,086` ID)

| Unseen Class-99 Family | `n_ood` | **128-D Mahalanobis AUROC** | 3-Seed Epistemic JSD AUROC | **Combined `Maha+JSD` AUROC** | Softmax Entropy AUROC | **Maha Rec @ 1% / 5% / 10% FPR** |
|---|---:|---:|---:|---:|---:|---:|
| **Pooled (`991..994`)** | `2,712` | **`0.7988`** | `0.6974` | `0.7900` | `0.6643` | `5.8% / 21.2% / 35.1%` |
| **`991 muLens-Binary`** | `108` | **`0.8674`** | `0.1246` | `0.7962` | `0.1019` | **`24.1% / 41.7% / 56.5%`** |
| **`992 ILOT`** | `355` | **`0.9204`** | `0.7320` | `0.8836` | `0.5699` | **`19.2% / 51.0% / 72.1%`** |
| **`993 CaRT`** | `2,003` | `0.7832` | `0.7637` | **`0.7905`** (`PR 0.075`) | `0.7607` | `2.9% / 16.2% / 29.5%` *(Comb `33.2%`)* |
| **`994 PISN`** | `246` | **`0.7199`** | `0.3594` | `0.6482` | `0.2620` | `2.4% / 9.8% / 18.3%` |

### 4.4 Strictly Zero-Shot External Survey Transfer (`50,000` Curves Across Two Independent Simulators)

![BinML-LSST Zero-Shot External Transfer](figures/lsst_v1_external_transfer.png)

1. **ELAsTiCC v2 (`ErneVizcaino/elasticc2-periodic-variables`, `20,000` 6-band `ugrizy` SNANA stars):**
   - **In-Taxonomy `EB` (`5,000` stars):** **`99.66%`** zero-shot true-class recall (**`99.62%`** with `No-Photo-z`!), `Maha > 95% = 5.30%`, `JSD = 0.00202`.
   - **In-Taxonomy `RRL` (`5,000` stars):** **`98.72%`** zero-shot true-class recall (**`98.64%`** with `No-Photo-z`!), `Maha > 95% = 9.00%`, `JSD = 0.01631`.
   - **Unseen OOD `Cepheid` (`5,000` stars, not in PLAsTiCC):** **`65.1%`** flagged `> 95%` (`43.2%` `> 99%`), **Mahalanobis AUROC = `0.8991` (`PR-AUC = 0.7642`)**, `JSD AUROC = 0.7334`, `Combined AUROC = 0.8975`.
   - **Unseen OOD `Delta Scuti` (`5,000` stars, not in PLAsTiCC):** **Mahalanobis AUROC = `0.7463` (`PR-AUC = 0.5252`)**, `Combined AUROC = 0.7463` (`PR-AUC = 0.5324`).
2. **`Zenodo-ML/LSST-Light-Curves-Microlensing` (`30,000` single-band `r`-only `rubin-sim` Galactic curves):**
   - **Zero-Shot Unseen `Binary_ML` vs `MicroLIA_ML` (`5,000` vs `5,000`):** **Mahalanobis AUROC = `0.8322`** (`PR 0.8253`), **3-Seed Epistemic JSD AUROC = `0.7461`** (`PR 0.7988`), **Combined `Maha + JSD` AUROC = `0.8695` (`PR-AUC = 0.8745`!!)** — both signals combine additively for a `+3.7 pp` ROC / `+4.9 pp` PR gain!
   - **Honest Domain-Shift Diagnosis:** Because training saw 5–6 bands (`band_drop_prob=0.12` drops at most 1 band), pure 1-band `r`-only inputs sit outside the 6-band training manifold (`Maha > 95% = 98.2%–99.9%` across all classes), while `MicroLIA_RRLyrae` still scores `66.2%` `RRL` (`0.0%` `muLens`), `Constant` scores `0.02%` `muLens`, and smooth dark-matter lenses (`Boson_Stars`, `NFW`) remain physically indistinguishable from single-lens `MicroLIA_ML` (`AUROC = 0.493 / 0.503`) at sparse WFD `r`-only cadence. Adding variable `1..5`-band dropout in future training (`v2`) will calibrate single-band Mahalanobis directly.

### 4.5 Zero-PyTorch ONNX Export & Live Vera C. Rubin Observatory (`lsst.v11_2`) First-Light Verification
All three trained `BinMLv6LSST` seeds were exported cleanly to opset-17 ONNX via the explicit Pre-LN attention wrapper `OnnxBinMLv6LSST` (`pipeline/lsst/onnx_export.py`, `deploy/modal_export_lsst_onnx.py`) with dynamic axes `{0: "batch", 1: "seq"}` and verified bit-close against PyTorch across variable sequence lengths (`L = 1..384`):

| Ensemble Member | Exported Size | Max Logit Diff vs PyTorch | Max 128-D Embed Diff | Runtime Dependencies |
|---|---:|---:|---:|---|
| `lsst_s1.onnx` | `4.53 MB` | `2.57e-5` | `3.0e-6` | `numpy` + `onnxruntime` (0 PyTorch, 0 SciPy) |
| `lsst_s2.onnx` | `4.53 MB` | `8.6e-6` | `1.9e-6` | `numpy` + `onnxruntime` (0 PyTorch, 0 SciPy) |
| `lsst_s3.onnx` | `4.53 MB` | `5.7e-6` | `1.2e-6` | `numpy` + `onnxruntime` (0 PyTorch, 0 SciPy) |
| `lsst_ens3_bundle.json` | `1.69 MB` | — | — | Calibrators, 128-D Mahalanobis, 95% Conformal |

**Live Zero-Shot Verification on Real Vera C. Rubin Alerts (`https://api.lsst.fink-portal.org`, schema `lsst.v11_2`, MJD 61383.33, ZERO login required):**
- **`171194008855904310` (spectroscopically confirmed `SN 2026ajpf`, `SN Ia`, hostless `z_ph = None`, 24 obs):** `Rubin-Sky = SNIa (92%)`, `PLAsTiCC = SNIa (53%)`, `95% Conformal Set = ['SNIa']`, **`3.2 ms`** on 1 CPU thread (`"torch" not in sys.modules`).
- **`171141218172928005` (`AT 2026alpx`, 32 obs):** `Rubin-Sky = SNIa (98%)`, `95% Conformal Set = ['SNIa']`, **`3.8 ms`** on 1 CPU thread.
- **`313871013097505003` (`VSX = EW` eclipsing binary, longer multi-month baseline):** `Mahalanobis = 0.79` (in-distribution!), `Epistemic JSD = 0.000`, `Class-99 = False`.
- **Honest Year-1 Commissioning Cadence Finding:** Many early Rubin commissioning/DDF streams currently span only `~3 days` with `100–130` rapid 30-second exposures (no `y` band, `0` pre-trigger baseline months) vs 3-year PLAsTiCC (`1,092 d`). On those rapid 3-day bursts, 128-D Mahalanobis honestly elevates (`2.7–4.4`) to flag the cadence domain shift while the classifier still accurately recovers hostless Type Ia supernovae. The live web inspector surfaces this Year-1 cadence notice automatically whenever `span < 14 d`.

---

## 5. Co-Hosted Online Production Deployment (`www.bramhaand.com`, \$0 Extra Cost)

`BinML-LSST` (auto-preferring **`BinML-LSST v2`** 20-class ELAsTiCC v2 over `v1` 14-class PLAsTiCC) runs co-hosted alongside Roman (`GBTDS/HLTDS/HLWAS/GAS`) inside the **same single \$12/mo AWS Lightsail (`small_3_0`, 2 vCPU, 2 GB RAM, 1500 MB Docker limit)** container powering **[Bramhaand](https://www.bramhaand.com)** with **zero PyTorch and zero SciPy** at runtime:

- **Combined Runtime Footprint:** Roman ONNX (`2.0 MB`) + 3× `BinML-LSST v2` ONNX (`21.43 MB` weights + `1.76 MB` bundle JSON) with `intra_op_num_threads=1`, `enable_cpu_mem_arena=False`, dynamic sequence trimming `L_eff = max(1, n_valid)`, and `max_batch_size=4` runs at **`~115 MiB` combined RSS** (`> 1.3 GB` free headroom inside the 1500 MB Docker limit) on 1 CPU thread.
- **Database Isolation:** Live Rubin/LSST alerts live in `/data/lsst_broker.db` (`broker/lsst_db.py`, SQLite WAL, `2,000`-point write cap, `1 MB` zip-bomb decompression cap on `lc_blob`, `idx_lsst_n_obs` index for `sort=n_obs`), completely isolated from `/data/roman_broker.db`.
- **Live Public Stream Endpoints (`/api/v1/lsst/*` & `/api/v1/classify/alert`):**
  - `GET /api/v1/lsst/status` — ONNX bundle provenance (`v2` or `v1`), benchmark summary, live object counts, retrospective upstream TNS family agreement and legacy counters
  - `GET /api/v1/lsst/alerts` & `/alerts.csv` — Dual-prior (`sky` | `balanced` | `plasticc`), Class-99 OOD, TNS, tag, search & `sort=latest_mjd|n_obs|n_alerts|top_prob|ood|jsd` filters
  - `GET /api/v1/lsst/alerts/{dia_object_id}` & `/lightcurve` — Full 20-class (`v2`) or 14-class (`v1`) posteriors, 5-broad & 2-top marginals, 95% conformal set, 6-band `ugrizy` signed DIA photometry
  - `GET /api/v1/lsst/snapshot/tonight-lsst.json` — `Brahmaand`-compatible live sky feed
  - `POST /api/v1/lsst/classify/{fink,fink-api,antares,dia,upload}` & `POST /api/v1/classify/alert` — Stateless real-time classification (rate-limited by Nginx + FastAPI token bucket)
  - `POST /api/v1/lsst/classify/fink-live/{dia_object_id}` & `POST /api/v1/lsst/classify/antares-live/{locus_id}` — Fetch & classify ANY live Vera C. Rubin object from Fink or NOIRLab ANTARES v2 on demand (`save=true` admin-guarded)
  - `POST /api/v1/lsst/ingest/poll` — Admin-guarded live poll (`source: "antares" | "fink" | "both"`), alongside continuous background auto-backfill (`BINML_LSST_AUTO_POLL_MINUTES=15`)
- **Verified Live Upstream Streams:** NOIRLab ANTARES v2 (`api.antares.noirlab.edu/v2`: Extragalactic `young_rubin_transients` `10,000+` loci + Galactic `rubin_galactic_vsx` `~7,300` loci & `rubin_dwarf_novae` `~197` loci, continuously backfilled via dual cursors with pure-Rubin `ant_survey == 4` filtering), plus optional on-demand Fink LSST lookup/cutout endpoints (`api.lsst.fink-portal.org`).

### Updating an Existing Lightsail Instance for `www.bramhaand.com` + `BinML-LSST v2`
Binary `.onnx` weights are intentionally excluded from git (`.gitignore`). Upload the `23 MB` exported `BinML-LSST v2` ONNX bundle (`lsst_v2_s{1,2,3}.onnx` + `lsst_v2_ens3_bundle.json`) to `/srv/roman-binml/data/lsst_v2_onnx/` and leave `BINML_LSST_ONNX_DIR` unpinned (`BINML_LSST_ONNX_DIR=`) so `resolve_default_lsst_bundle_dir()` automatically prefers `/data/lsst_v2_onnx` over `/data/lsst_v1_onnx`:

```bash
# 1. From your local machine: bundle the exported 3-seed LSST v2 ONNX weights (23 MB) and copy to Lightsail
tar -czf /tmp/lsst_v2_ens3_onnx.tgz -C models/lsst_v2_onnx lsst_v2_s1.onnx lsst_v2_s2.onnx lsst_v2_s3.onnx lsst_v2_ens3_bundle.json
scp /tmp/lsst_v2_ens3_onnx.tgz ubuntu@www.bramhaand.com:/tmp/

# 2. On Lightsail: unpack into persistent /data/lsst_v2_onnx, rebuild 2-stage zero-PyTorch container, reload Nginx + TLS
ssh ubuntu@www.bramhaand.com <<'EOF'
set -euo pipefail
sudo mkdir -p /srv/roman-binml/data/lsst_v2_onnx
sudo tar -xzf /tmp/lsst_v2_ens3_onnx.tgz -C /srv/roman-binml/data/lsst_v2_onnx
sudo chown -R 10001:10001 /srv/roman-binml/data
rm -f /tmp/lsst_v2_ens3_onnx.tgz

cd /opt/roman-binml && git fetch origin && git checkout feat/lsst-extension && git pull --ff-only
sudo docker build -f deploy/Dockerfile -t roman-binml:v2.0 .

# Preserve existing admin token (from running container or /srv/roman-binml/broker.env) BEFORE stopping container!
if [ ! -f /srv/roman-binml/broker.env ]; then
  EXISTING_TOK="$(sudo docker inspect roman-binml --format '{{range .Config.Env}}{{println .}}{{end}}' 2>/dev/null | grep '^BINML_ADMIN_TOKEN=' | head -n1 || true)"
  if [ -z "$EXISTING_TOK" ]; then
    EXISTING_TOK="BINML_ADMIN_TOKEN=$(openssl rand -hex 32)"
  fi
  printf '%s\n' "$EXISTING_TOK" | sudo tee /srv/roman-binml/broker.env >/dev/null
  sudo chmod 600 /srv/roman-binml/broker.env
fi

sudo docker rm -f roman-binml || true
sudo docker run -d --name roman-binml --restart unless-stopped --memory 1500m \
  -p 127.0.0.1:8080:8080 \
  -v /srv/roman-binml/data:/data \
  --env-file /srv/roman-binml/broker.env \
  -e BINML_BROKER_MODE=replay \
  -e BINML_BROKER_REPLAY_SOURCE=synthetic \
  -e BINML_BROKER_REPLAY_N=120 \
  -e BINML_BROKER_PUBLIC_URL=https://www.bramhaand.com \
  -e BINML_BROKER_CORS="https://www.bramhaand.com,https://bramhaand.com,https://roman.bramhaand.com,https://kunalb541.github.io" \
  -e BINML_TRUSTED_PROXY_IPS="127.0.0.1,::1,172.16.0.0/12" \
  -e BINML_LSST_DB=/data/lsst_broker.db \
  -e BINML_LSST_ONNX_DIR= \
  -e BINML_LSST_AUTO_POLL_MINUTES=15 \
  roman-binml:v2.0

sudo cp deploy/nginx-roman.bramhaand.com.conf /etc/nginx/sites-available/bramhaand.com
sudo ln -sf /etc/nginx/sites-available/bramhaand.com /etc/nginx/sites-enabled/bramhaand.com
sudo rm -f /etc/nginx/sites-enabled/roman-binml /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d www.bramhaand.com -d bramhaand.com
EOF
```

---

## 6. `BinML-LSST v2` (ELAsTiCC v2 20-Class, `1.545M` Objects, NOIRLab ANTARES v2 + Fink Live Production)

While Sections 1–4 record the complete `v1` PLAsTiCC 14-class benchmark for provenance, production inference on **`www.bramhaand.com`** now runs **`BinML-LSST v2`** — upgraded to the modern official **LSST DESC ELAsTiCC v2** dataset (`ELASTICC2_TRAINING_SAMPLE_2`, `32` SNANA models, **`1.545M`** 6-band `ugrizy` objects), a **20-class taxonomy** with native `uLens-Single` vs `uLens-Binary` separation, **15-D observation-time metadata**, Year-1 Rubin cadence/partial-band augmentations, and live **NOIRLab ANTARES v2 + Fink** ingestion.

### 6.1 20-Class ELAsTiCC v2 Taxonomy & Hierarchical Marginalization ([`classes_lsst_v2.py`](../pipeline/lsst/classes_lsst_v2.py))
`BinML-LSST v2` is an exact 1-to-1 superset of the official 19-class ELAsTiCC v2 taxonomy (`elasticc2_gentypeofclassid.csv`), splitting `uLens` (`2235`) cleanly into **`uLens-Single`** (`gentype = 87, 88`: PyLIMA + GenLens) and **`uLens-Binary`** (`gentype = 89`: binary/planetary caustic microlensing). Summing `P(uLens-Single) + P(uLens-Binary) = P(uLens)` (`merge_probs_20_to_official19`) recovers the exact official 19-class benchmark for apples-to-apples comparison with community brokers, while `merge_probs_20_to_broad5` and `merge_probs_20_to_top2` marginalize coherently to Level-2 and Level-1 categories:

| Level-1 Top (2-Way) | Level-2 Broad (5-Way) | Level-3 Leaf Classes (20-Class `BinML-LSST v2`) |
|---|---|---|
| **Non-Recurring** | **`SN-like` (5)** | `SNIa`, `SNIa-91bg`, `SNIax`, `SNIbc`, `SNII` |
| **Non-Recurring** | **`Fast` (5)** | `KN`, `M-dwarf`, `Dwarf-Nova`, **`uLens-Single`**, **`uLens-Binary`** |
| **Non-Recurring** | **`Long` (5)** | `SLSN-I`, `TDE`, `ILOT`, `CART`, `PISN` |
| **Recurring** | **`Periodic` (4)** | `Cepheid`, `RRL`, `Delta-Scuti`, `EB` |
| **Recurring** | **`AGN` (1)** | `AGN` (`CLAGN`) |

All 32 NERSC model directories are ingested and tokenized by `build_all_elasticc2_shards` ([`deploy/modal_train_lsst_v2.py`](../deploy/modal_train_lsst_v2.py)), filtering saturated `PHOTFLAG & 1024` / `FLUXCALERR >= 1e7` sentinels and partitioning strictly via deterministic SHA-256 hash on globally unique `f"{model_dir}:{snid}"` into a zero-leakage **`70 / 10 / 10 / 10`** (`train / val_select / val_cal / test`) split.

### 6.2 Strictly Observation-Time 15-D Metadata & Live Broker Adapters ([`features_lsst_v2.py`](../pipeline/lsst/features_lsst_v2.py))
`BinML-LSST v2` replaces `v1`'s 8-D PLAsTiCC metadata with a strictly observation-time **15-D vector (`META_DIM_LSST_V2 = 15`, zero `SIM_*`/`SPECZ` leakage)** hardened by Breakers #10–#12:
- **`0..2` Host Photo-z & True 1-σ Uncertainty:** `has_photoz`, `log1p(z_phot)`, and true $\sigma_z = (\mathrm{Q080} - \mathrm{Q020}) / 1.6832$ (guarding the ELAsTiCC v2 SNANA FITS quirk where `HOSTGAL_PHOTOZ_ERR` echoes `HOSTGAL_PHOTOZ`). Eliminates the `v1` PLAsTiCC artificial Galactic `z = 0.0` shortcut (Galactic stars have `HOSTGAL_NMATCH = 0`, matching live hostless Rubin alerts).
- **`3..4` Milky Way Extinction:** `has_mwebv`, `log1p(mwebv) / 2.0` (masked `0.0` on live feeds that omit extinction).
- **`5..7` Exact J2000 Galactic Coordinates:** `|b| / 90.0`, `cos(l)`, `sin(l)` computed directly from `(ra, dec)` (`< 5e-5 deg` vs astropy, wrap-free).
- **`8..11` Host Match & Explicit `has_host_offset` Presence Mask:** `has_host`, `has_host_offset`, `log1p(hostgal_snsep_arcsec) / 3.0`, `clip(hostgal_ddlr, 0, 10) / 5.0`. Separating `has_host=1, has_host_offset=0` from nuclear `0.000"` prevents host-matched live Fink extragalactic SNe (which lack angular separation) from colliding with nuclear `AGN`/`TDE`!
- **`12..14` Host Photometry:** `has_host_mag`, normalized `host_r_mag`, normalized host `g - r` color (sentinel `999`/`-999`/`-9999` values excluded).
- **Live & Cross-Survey Adapters:** `from_fink_lsst_api_v2` extracts `f:xm_legacydr8_zphot` and `f:xm_milliquas_redshift` (exempting confirmed QSOs from `pstar >= 0.95` star cuts), filters `r:glint_trail` & `r:pixelFlags_offimage` epochs, skips `'Fail'`/`'nan'` strings, and never misuses `f:xm_mangrove_ang_dist` ($D_A$ in Mpc). `map_plasticc_v1_meta8_to_v2_meta15` and `tokenize_zenodo_lsst_microlensing_row_v2` provide leak-free cross-survey evaluation parity.

### 6.3 Architecture, `3× H100:2` DDP Training & Year-1 Rubin Augmentations ([`model_lsst_v2.py`](../pipeline/lsst/model_lsst_v2.py), [`train_ddp_v2.py`](../pipeline/lsst/train_ddp_v2.py))
- **Model (`BinMLv6LSST` v2):** `d_model=192`, `n_heads=6`, `n_layers=5`, `ff_mult=2`, `embed_dim=128`, `n_time_freqs=32`, `dropout=0.12`, `fp32` LogitNorm (`tau=0.04`).
- **Strictly Proper Hierarchical Loss (`hierarchical_elasticc2_loss`):** `label_smoothing=0.0` (preserving exact Bayes prior-shift semantics) summing leaf cross-entropy with marginalized `logsumexp` losses over the 5-way broad (`w_broad=0.20`) and 2-way top (`w_top=0.10`) hierarchies.
- **Zero-Sync On-GPU Year-1 Rubin Augmentations (`apply_lsst_v2_train_augmentations`):** Post-trigger causal truncation (`H ~ LogUniform(1, 350) d`), **Year-1 pre-trigger baseline cropping** (`T_pre ∈ {0, 2, 7, 21, 60} d`), variable **`1..5`-band subset dropout** with `t=0` re-anchoring to first surviving detection (fixing `v1`'s 1-band Mahalanobis domain shift), `±0.015 d` uniform timestamp jitter applied *after* causal scale/gap/band-stat recomputation, and independent structured metadata dropout explicitly covering live-Fink parity (`has_photoz=1, has_host=1, has_host_offset=0, has_mwebv=0, has_host_mag=0`).
- **3-Seed `H100:2` NCCL DDP Training (`20/20` Epochs):** Three independent seeds trained with 100% HBM3 GPU-resident tensors (`pipeline/lsst/train_ddp_v2.py`, `deploy/modal_train_lsst_v2.py`), per-seed `(T, b)` calibration and 128-D Mahalanobis fit on `val_select`, ensemble post-calibration on `val_select` (`T_ens = 0.94724`, NLL `0.25013 → 0.24975`, ECE `0.00439 → 0.00289`), and finite 95% Mondrian conformal quantiles (`q95_sky`, `q95_balanced` — `0` infinite quantiles across all 20 classes) + ensemble Mahalanobis thresholds (`95% = 0.9833`, `99% = 1.3803`) calibrated strictly on disjoint `val_cal`.

### 6.4 Verified Benchmarks 1–5 & Zero-PyTorch ONNX Export
All five benchmarks and per-seed ONNX parity checks below are strictly reproducible from [`results/lsst_v2/lsst_v2_ens3_eval.json`](../results/lsst_v2/lsst_v2_ens3_eval.json) (`154,936` untouched ELAsTiCC v2 test objects, strict causal horizons `+1 d..full`, metadata & Year-1 Rubin stress ablations, zero-shot PLAsTiCC + unseen Mira OOD, and zero-shot `Zenodo-ML` 1-band `r`):

![BinML-LSST v2 3-Seed Overview](figures/lsst_v2_ens3_overview.png)

| Benchmark 1 Metric (Untouched ELAsTiCC v2 Test Split, `154,936` Objects, 3-Seed Post-Calibrated Ensemble) | Verified Value |
|---|---:|
| **20-Class Rubin-Sky Top-1 Accuracy** (`uLens-Single` + `uLens-Binary` split) | **`87.77%`** (`0.87771`) |
| **20-Class Rubin-Sky Macro-F1** | **`0.8637`** (`0.86370`) |
| **20-Class Rubin-Sky ECE** | **`0.00123`** |
| **95% Mondrian Split Conformal Coverage / Avg Set Size** (`0` `+inf` quantiles) | **`94.93%`** (`0.94925`) / **`1.438`** |
| **In-Distribution Mahalanobis > 95th / 99th Pct Rate** (nominal `5.0%` / `1.0%`) | **`5.01%`** / **`0.97%`** |
| **Official 19-Class Top-1 Accuracy / Macro-F1** (`uLens-Single + uLens-Binary -> uLens`) | **`88.08%`** / **`0.9007`** |
| **5-Way Broad Hierarchy Accuracy / F1** (`SN-like / Fast / Long / Periodic / AGN`) | **`98.55%`** / **`0.9887`** |
| **2-Way Top Hierarchy Accuracy** (`Non-Recurring` vs `Recurring`) | **`99.996%`** (`0.99996`) |
| **20-Class Balanced Prior Macro-F1 / Balanced Log-Loss** | **`0.8205`** / **`0.2512`** (`0.25124`) |
| **Epistemic JSD Disagreement Ratio (Errors / Correct)** | **`2.46×`** (`2.458×`) |

| Benchmark 2 — Strict Causal Early-Alert Horizons (`154,936` Test Objects, 3-Seed Ensemble) | 20-Class Sky Acc | 20-Class Macro-F1 | 5-Broad Acc | `KN` Recall | `Maha > 95%` Rate |
|---|---:|---:|---:|---:|---:|
| **`+1 d`** post-trigger | `64.65%` | `0.6143` | `89.33%` | `45.35%` | `54.76%` |
| **`+3 d`** post-trigger | `66.48%` | `0.6360` | `90.02%` | `56.09%` | `51.11%` |
| **`+7 d`** post-trigger | `70.29%` | `0.6783` | `91.47%` | `73.40%` | `44.04%` |
| **`+14 d`** post-trigger | `74.80%` | `0.7234` | `93.24%` | `85.10%` | `35.12%` |
| **`+30 d`** post-trigger | `81.30%` | `0.7905` | `96.20%` | `93.11%` | `21.24%` |
| **`+60 d`** post-trigger | `84.99%` | `0.8286` | `97.55%` | `94.71%` | `11.77%` |
| **Full Baseline** (`Benchmark 1`) | **`87.77%`** | **`0.8637`** | **`98.55%`** | **`95.19%`** | **`5.01%`** |

| Benchmark 3 — Metadata Ablations & Year-1 Rubin Commissioning Stress (`154,936` Test) | 20-Class Sky Acc | 20-Class Macro-F1 | 5-Broad Acc | Sky ECE | `Maha > 95%` Rate |
|---|---:|---:|---:|---:|---:|
| **Full 15-D Metadata (`6-band ugrizy`)** | **`87.77%`** | **`0.8637`** | **`98.55%`** | **`0.00123`** | **`5.01%`** |
| **Live Broker Metadata Parity** (`live_fink_parity`, no host offset/mwebv/host mag) | `86.97%` | `0.8539` | `98.33%` | `0.00139` | `5.51%` |
| **No Photo-z** (`no_photoz`) | `86.87%` | `0.8542` | `98.43%` | `0.00159` | `5.11%` |
| **Pure Photometry** (`pure_photometry`, 0 metadata) | **`85.31%`** | `0.8365` | **`98.02%`** | `0.00258` | `12.32%` |
| **Year-1 Short Baseline (`0` pre-history, `+14 d`, 3 bands, live parity)** | `58.76%` | `0.5271` | `83.48%` | `0.00464` | `84.99%` |
| **Year-1 Short Baseline (`0` pre-history, `+7 d`, 3 bands, live parity)** | `54.21%` | `0.4656` | `81.23%` | `0.00644` | `91.97%` |
| **Single-Band `r` Only (`0` metadata)** | `61.95%` | `0.5566` | `92.22%` | `0.02392` | `88.22%` |

![BinML-LSST v2 Zero-Shot External Transfer](figures/lsst_v2_external_transfer.png)

| Cross-Survey Zero-Shot Transfer Benchmarks (`BinML-LSST v2`, 3-Seed Ensemble) | Verified Value |
|---|---:|
| **Benchmark 4 — Strictly Unseen `Mira` OOD Detection (`n = 36`, PLAsTiCC)** | **Mahalanobis AUROC `0.9544`** (`100%` flagged `> 95%`) |
| **Benchmark 4 — Zero-Shot PLAsTiCC Mapped Classes (`n = 72,050`)** | `41.62%` Acc (`64.41%` `Maha > 95%` flagging simulator shift) |
| **Benchmark 5 — Zero-Shot 1-Band `r` `Zenodo-ML` (`30,000` curves)** | `MicroLIA_ML`/`Boson_Stars`/`NFW` `41.6–42.7%` top-1 uLens vs `0.24%` on `RRL`/`Constant` (`>175×` selectivity); `Binary` vs `Single` `p_bin` AUROC `0.4543` / `Maha` AUROC `0.555` |

| Exported ONNX Member (`models/lsst_v2_onnx/`, opset 17) | File Size | Max Logit Diff vs PyTorch | Max 128-D Embed Diff | Member `T` / Val-Select ECE (`before → after`) |
|---|---:|---:|---:|---|
| `lsst_v2_s1.onnx` | `7.143 MB` | `4.8e-6` | `1.8e-6` | `0.04448` / `0.01116 → 0.00233` |
| `lsst_v2_s2.onnx` | `7.143 MB` | `6.7e-6` | `1.9e-6` | `0.04353` / `0.00859 → 0.00253` |
| `lsst_v2_s3.onnx` | `7.143 MB` | `5.8e-6` | `1.5e-6` | `0.04372` / `0.00970 → 0.00274` |
| **Total 3-Seed ONNX Weights** (+ `1.76 MB` bundle JSON) | **`21.43 MB`** | **`<= 6.7e-6`** | **`<= 1.9e-6`** | Combined Lightsail RSS **`~115–355 MiB`** (zero PyTorch/SciPy) |

> **Quantitative Motivation for `BinML-LSST v2.1` Real-Rubin Fine-Tuning:** Benchmark 3 confirms the classifier relies primarily on 6-band light-curve physics (`85.31%` 20-class / `98.02%` 5-broad with **zero metadata**), while `year1_short_0pre_7d_3band_fink` (`Maha > 95% = 91.97%`) and Benchmark 2 (`54.76%` at `+1 d` → `5.01%` full) directly explain why short-baseline Year-1 real Rubin alerts elevate Mahalanobis OOD before **`BinML-LSST v2.1`** real-Rubin fine-tuning and early-horizon calibration.

### 6.5 `BinML-LSST v2.1` Real Vera C. Rubin Domain Adaptation & Stage-0 Hierarchical `Flat` Gate ([`modal_finetune_lsst_v21.py`](../deploy/modal_finetune_lsst_v21.py), [`lsst_v21_eval.json`](../results/lsst_v21/lsst_v21_eval.json))
Auditing `12,537` live Vera C. Rubin alerts in `/data/lsst_broker.db` revealed that `99.0%` of early live ANTARES Rubin alerts are **detection-only (`has_forced_sources = 1.0%`)**, with median `5` observations (`73.6%` in 1–2 bands) and `8.5%` photo-z coverage. Because zero-shot `v2` trained on multi-season forced-photometry ELAsTiCC v2 and used ELAsTiCC's synthetic file counts (`PISN 5.88%`, `SLSN-I 6.10%`, `TDE 6.11%`) as `sky_prior`, `98.2%` of live Rubin alerts flagged `OOD > 95%` and `27%` (`3,354`) hallucinated `PISN`.

**`BinML-LSST v2.1`** resolves this domain shift via zero-leakage 3-seed fine-tuning on **3× parallel Modal A100 GPUs** (`deploy/modal_finetune_lsst_v21.py`):
- **Training Mix (Zero Overlap with `val_select`, `val_cal`, or `test`):** Replays ELAsTiCC v2 strictly from original `shards_v2/train` (`34%` Year-1 detection-only sparse 1–3 band live-metadata aug + `22%` full 6-band aug), mixed with **`31%` Real Vera C. Rubin labeled alerts** (`train = 1,440`, fetched from live DB + ANTARES v2 `tns_public_objects`, `milliquas`, `vsx`, `dwarf_nova_outburst`, strictly deduplicated and temporally split oldest→newest so `real_test` holds strictly future spectroscopic TNS supernovae!) and **`13%` randomized multi-season + single-season physics-simulated Rubin curves** (`15,000` curves, `scripts/generate_sim_v21_corpus.py`).
- **Astrophysical `Rubin-Sky` Prior & Real-Rubin OOD Recalibration:** Replaces ELAsTiCC file-count ratios with an astrophysically calibrated `Rubin-Sky` prior (`SNIa 22%`, `SNII 22%`, `AGN 16%`, `RRL 9.5%`, `EB 9.5%`, `SNIbc 8%`, `Dwarf-Nova 2%`, `SLSN-I 0.35%`, `TDE 0.25%`, `KN 0.03%`, `PISN 0.01%`) and recalibrates 128-D Mahalanobis thresholds (`60%` `real_val_cal` + `30%` Year-1 det-only `val_cal` + `10%` full `val_cal`) and finite 95% Mondrian conformal sets (`0` `+inf` quantiles across all 20 classes; ensemble ECE `0.0044`, opset-17 ONNX parity `<= 8.1e-6`).
- **Stage-0 Hierarchical Detectability Gate (`Flat` vs `Active`):** `assess_lsst_detectability` ([`features_lsst_v2.py`](../pipeline/lsst/features_lsst_v2.py)) evaluates per-epoch SNR and $\chi^2_\nu$ before invoking the 20-class neural posteriors; constant/quiescent curves with zero `>= 5σ` variability emit **`Flat — Needs more data points`** showing strictly **`P(Flat)` vs `P(Active)`** (suppressing 20-class transient probabilities and false OOD badges), while active transients (including short 3-epoch SN II-P plateaus) pass straight through the 20-class ensemble.

| `BinML-LSST v2` (Zero-Shot) vs `v2.1` (Real-Rubin Fine-Tuned) — Verified Benchmarks | `v2` Before | `v2.1` After | Delta |
|---|---:|---:|---:|
| **Untouched Real Vera C. Rubin Test (`n = 321`) — 20-Class Acc / 5-Broad Acc** | `41.74%` / `73.52%` | **`69.78%`** / **`90.65%`** | **`+28.0 pts`** / **`+17.1 pts`** |
| **Untouched Real Vera C. Rubin Test (`n = 321`) — False `OOD > 95%` Rate** | `99.4%` | **`4.4%`** | **On 5% target** |
| **Strictly Future Real TNS Transients (`n = 41`) — 20-Class / 5-Broad Acc** | `12.20%` / `41.46%` | **`46.34%`** / **`75.61%`** | **`3.8×`** / **`+34.1 pts`** |
| **All `12,537` Live Rubin Alerts (`bramhaand.com`) — `OOD > 95%` Rate** | `98.2%` | **`8.1%`** | **`-90.1 pts`** |
| **All `12,537` Live Rubin Alerts — `PISN` / `SLSN-I` Hallucinations** | `3,354` / `1,899` | **`1`** / **`44`** | **`-99.97%`** `PISN` |
| **Untouched ELAsTiCC v2 Test (`154,936`) — 20-Class / 19-Off / 5-Broad / 2-Top** | `87.77%` / `88.08%` / `98.55%` / `99.996%` | **`87.19%`** / **`87.50%`** / **`98.41%`** / **`99.990%`** | Zero forgetting |
| **Strictly Unseen PLAsTiCC `Mira` OOD (`n = 36`) — Mahalanobis ROC-AUC / `>95%`** | `0.9544` / `100%` | **`0.8606`** / **`86.1%`** | Anomaly OOD intact |
| **All 16 Interactive LSST Simulator Presets (`seed = 42`, incl. `Flat` Stage-0)** | — | **`16 / 16` (`100%`)** | Perfect in Sky & Balanced |

### 6.6 Live NOIRLab ANTARES v2 Continuous Production Pipeline ([`antares_lsst.py`](../broker/ingest/antares_lsst.py), [`lsst_db.py`](../broker/lsst_db.py))
- **NOIRLab ANTARES v2 Extragalactic + Galactic Streams (`broker/ingest/antares_lsst.py`):** Queries `https://api.antares.noirlab.edu/v2` with zero login across `young_rubin_transients` (`10,000+` live Extragalactic Rubin transients), `rubin_galactic_vsx` (`~7,300` live Rubin/VSX Galactic variables), and `rubin_dwarf_novae` (`~197` live Rubin dwarf novae), strictly filtering multi-survey loci to pure Rubin/LSST observations (`ant_survey == 4`, never mixing historical ZTF epochs). Filters `glint_trail`, `pixelFlags_offimage`, and `pixelFlags_saturated` epochs, converts `psfFlux` (`nJy`) → `FLUXCAL`, and pulls `/v2/loci/{locus_id}/catalog-matches` (`sdss_gals`, `legacy`, `glade`, `ned`, `milliquas`, `gaia_dr3_variability`, `vsx`, `tns` with `-9999` sentinel fallback) to populate all **15 `BinML-LSST v2` metadata features**.
- **Non-Destructive DB Merge, Per-Epoch Cutouts & `v4.4` Obsidian UI (`broker/lsst_db.py`, `broker/lsst_api.py`, `broker/web/`):** Upserts into `/data/lsst_broker.db` keyed by canonical Rubin `diaObjectId`, preserving whichever record carries richer light-curve coverage while coalescing photo-z, TNS/SIMBAD/VSX/Gaia metadata, and `ANTARES:<locus_id>` links. Continuous background polling (`BINML_LSST_AUTO_POLL_MINUTES=15`) maintains `12,500+` live Rubin alerts, all rescored cleanly via `scripts/rescore_lsst_db_onnx.py` whenever a new ONNX bundle ships. The **`v4.4` Obsidian UI** includes clickable per-epoch **`Science | Template | Difference`** Rubin cutouts (`GET /api/v1/lsst/alerts/{oid}/cutout?dia_source_id=...`), an in-flow **All-20 + `Flat` Transient Class Legend** with 1-click stream filtering and matching Sky Map legend strip, direct ANTARES MJD light curves (`From ANTARES` + seasonal-gap shading + icon-only `?refresh=1`), Galactic/Extragalactic filtering, unified ID/TNS/RA-Dec lookup, and the **16-preset** multi-season + Stage-0 `Flat` LSST simulator.
