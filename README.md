<h1 align="center">BinML</h1>

<p align="center">
  <b>Six-class classification of simulated Roman light curves and a live Rubin alert broker.</b><br>
  <a href="https://www.bramhaand.com/">Explore Bramhaand</a> ·
  <a href="docs/broker.md">Broker guide</a> ·
  <a href="https://www.bramhaand.com/docs">API explorer</a> ·
  <a href="unified_streaming_plan.md">Rubin images and data coverage</a>
</p>

<p align="center">
  <a href="https://www.bramhaand.com"><img src="https://img.shields.io/badge/Live_Dashboard-bramhaand.com-0ea5e9.svg" alt="Live Dashboard: bramhaand.com"></a>
  <a href="https://arxiv.org/abs/2612.04300"><img src="https://img.shields.io/badge/arXiv-2612.04300-b31b1b.svg" alt="arXiv:2612.04300"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/pytorch-2.0%2B-orange.svg" alt="PyTorch">
  <a href="https://github.com/kunalb541/BinML/actions"><img src="https://github.com/kunalb541/BinML/actions/workflows/tests.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT"></a>
</p>

> [!IMPORTANT]
> **Paper Provenance Firewall (`ASCOM-D-26-00349` / [arXiv:2612.04300](https://arxiv.org/abs/2612.04300)):**
> - **Frozen Manuscript Tags (`BinML 1.0.0`, under review at *Astronomy and Computing*):** The archival tags [`submitted-ac-2026-08-15`](https://github.com/kunalb541/BinML/releases/tag/submitted-ac-2026-08-15) (`08337ed`) and [`resubmitted-ac-2026-09-15`](https://github.com/kunalb541/BinML/releases/tag/resubmitted-ac-2026-09-15) (`fd29a01`) are immutable. All `paper/` manuscript sources & results, `binml/weights/`, `pipeline/photometry.py`, and `binml.__version__ == "1.0.0"` remain untouched on `main`.
> - **Bramhaand** shows live Rubin/LSST alerts, archived Roman commissioning observations and a separate synthetic Roman replay. Broker, dashboard and model versions advance separately from the paper package.

---

BinML classifies simulated Roman-like light curves into **six operational classes** from three
photometric bands (F146 at 15-min cadence, F087/F213 at 6-h). It is designed for triage as a
season is revealed. The present evidence is simulation-only and does not establish autonomous
real-time planet triggering.

The released checkpoint uses a **legacy Cycle-7-inspired schedule**, not the current GBTDS
definition: one 72-day season, 15-min F146 sampling, and separate 6-h colour visits. The current
design uses approximately 12-min F146 sampling, 66-s exposures, staggered F087/F213 visits, and a
multi-season programme. Results below describe the released legacy-schedule benchmark.

| class | meaning |
|---|---|
| **Flat** | no detectable event (baseline / noise) |
| **PSPL** | single-lens microlensing |
| **NonPSPL** | detectable non-PSPL structure from stellar- or planetary-mass-ratio binary lenses |
| **PeriodicVar** | short-period variables (RR Lyrae, eclipsing binaries, δ Scuti) |
| **LongPeriodVar** | Miras, semiregulars, OSARGs — the dangerous microlensing impostor |
| **Eruptive** | dwarf novae, Be outbursts |

Two design choices set it apart from a standard classifier:

1. **Detectability-conditioned labelling.** An event is labelled by what is *observable*, not by
   what we simulated. A microlensing event whose peak falls outside the season, or whose
   amplitude is buried by noise, is **Flat**. A binary whose caustic anomaly is below the noise
   floor is assigned **PSPL** under the adopted synthetic detectability rule. This rule prevents
   the classifier from being scored against injected structure that the simulation declares
   undetectable; the floor is a modelling choice, not a theorem about real data.

2. **A partial-season cascade objective.** During truncation training, a simulated binary is
   relabelled **Flat → PSPL → NonPSPL** as more of the season is exposed. The transition uses
   a truth-informed, noise-free anomaly-onset proxy. It therefore tests streaming behaviour in a
   controlled simulation; it is not an observable alert timestamp available to a live broker.

## The model

The network is a **convolutional stem feeding a small transformer encoder** — **505,479
parameters** — deliberately small, because the task is not data-starved (millions of simulated
events) but inference-heavy at survey scale.

- **Input: 3 bands → 156 tokens × 5 channels.** In the released legacy schedule, F146 is the workhorse (15-min cadence, 6912
  epochs / 72-day season); F087 and F213 are the colour bands (6-h, 288 epochs). Each band is
  binned into fixed token slots (F146→864, colour→96) and every bin carries `mean, min, max,
  observed-fraction, observed-mask`.
- **Conv stem with non-learned min/max carry lanes.** The stem downsamples each band to its
  token count (F146 864→108, colour 96→24, total **156 tokens**). A learned averaging filter
  would smear a ~2.9-mag caustic spike down to ~0.36 mag — the size of ordinary PSPL curvature,
  erasing the PSPL-vs-NonPSPL distinction. So two stem channels are reserved as **non-learned
  max/min pooling lanes** carried through every downsampling step: the caustic extremum survives
  *by construction*.
- **Transformer:** 4 pre-norm blocks, 4 heads, `d_model=96`, fused SDPA. Absent colour bands are
  masked out of attention (F087 drops out in ~38% of events, F213 in ~1%, under extinction).
- **Head:** masked attention-pooling → a flat **6-way** classifier. (A hierarchical head was
  tested and shipped worse.)

Details: [`docs/architecture.md`](docs/architecture.md).

## Results (held-out final-test set: 360,472 events)

Per-class F1 (population-weighted, selection-corrected):

| Flat | PSPL | NonPSPL | PeriodicVar | LongPeriodVar | Eruptive |
|---|---|---|---|---|---|
| 0.97 | 0.96 | 0.82 | 0.97 | 0.91 | 0.88 |

> The NonPSPL F1 (0.82) is precision-limited; its recall is 0.95. Of its false positives, 94.4%
> (final test, argmax, weighted) were generated as binaries but demoted to PSPL by the adopted detectability floor. They remain
> false positives for the stated observational task. This diagnostic may reflect sensitivity to
> sub-threshold structure or correlated simulation properties and is not a second precision
> estimate.

- **Completeness at fixed purity: 0.879** (the headline triage metric, rather than accuracy or
  F1). Average precision 0.952. NonPSPL-versus-rest calibration has weighted ECE **0.0533** and
  weighted Brier score **0.0209**.
- **The cascade, measured event by event (n=1000, F146 only, 0.5 d steps):** the model alerts on
  **89.0%** of eligible binaries within the season. Among detections that were not premature,
  the median first crossing is **+5.0 days** after a truth-informed, noise-free anomaly-onset
  proxy. The first crossing is *premature* relative to that proxy for
  **1.6%** of eligible binaries (95% CI 1.0–2.6%), rising to **4.5%** under a stricter definition
  of onset that requires the anomaly to stay detectable. The premature rate depends on the alert
  policy and on the onset definition far more than on the model — see
  `validation/cascade_reproduce_result.json`, which reports it under coarser grids, a
  two-crossing persistence rule, multi-band revealing, and an argmax rule.
- **Cascade ablation:** the matched 400-event comparison is an exploratory risk–coverage curve.
  Its thresholds and paired outcomes were selected on the same events, so its conditional
  McNemar values are descriptive and do not support confirmatory population-level inference.
- **Streaming scope:** the 1,000-event prefix scan contains eligible binaries only and measures conditional
  detection timing. An every-class scan of two held-out-pool shards (15,016 events; `validation/referee_round.json`, `mixed_class_stream{,_f146}`; shipped model, frozen complete-season threshold) measures the burden on our simulator: with all three bands revealed no flat or variable-star event alerts, and the scan raises 0.77 alerts per 1,000 events per day, 89% of them detectable anomalies at the simulated 5.5% prevalence (58% at 1% and 12% at 0.1% by prior shift); with F146 alone it raises 0.98 per day, 67% of them detectable anomalies (26% at 1%), and 4 eruptive variables alert. With three bands nearly all false alerts come from binaries whose anomaly falls below the detectability policy (29 of 32; 3 of the 1,759 generated single lenses with a PSPL label alert); with F146 alone 51 of those single lenses alert as well. The threshold is still the complete-season one; a streaming threshold calibrated on disjoint prefixes is untested.
- **Stress testing:** the full suite (14.9 million events) was scored with the **stage-5 checkpoint**, the
  released model's predecessor. Its first shards per quoted regime were regenerated with the same seeds, class mix
  and peak-time draw (a new realisation, not the same events: the cloud fleet's software was not pinned) and
  scored with both (`validation/stress_rescore_local.json`, paper Table `tab:stress`): on the same-prior part the
  released model reproduces its held-out macro-F1 (0.919 vs 0.919). The out-of-range sweeps expose failures; the
  low-q regime and faint sources at m 23.5-25 (below the sweep's 25-27.5) were training pools from stage 4, and stage 6 added pools overlapping the
  wide-separation and sub-day sweeps, so they are diagnostics of how far targeted coverage carries, not evidence of
  broad population validity.

Full methodology and the honest reading of each number: [`docs/evaluation.md`](docs/evaluation.md).

## Install

Install the six-class inference package from source. It includes the trained weights and uses PyTorch ≥ 2.0 and NumPy.
```bash
pip install git+https://github.com/kunalb541/BinML.git
```
For the full simulation, validation, and paper pipeline, install all optional dependencies
(including `VBBinaryLensing`):
```bash
git clone https://github.com/kunalb541/BinML.git && cd BinML
pip install -e ".[all]"
```
The conda environment is an alternative:
```bash
conda env create -f environment.yml && conda activate binml
```

## Classify a light curve (Python)

```python
import binml
clf = binml.Classifier()                      # BinML 1.0 (6-class), CPU, weights bundled

# multi-band: {band: (time_days, magnitude)}; F146 required, colour bands optional
r = clf.predict({"F146": (t146, m146), "F087": (t087, m087), "F213": (t213, m213)},
                m_base_ref=22.1)              # F146 baseline magnitude (recommended)

print(r)                    # <BinML NonPSPL 0.98 | microlensing 0.99 anomalous 0.98>
r.probabilities            # {'Flat':.., 'PSPL':.., 'NonPSPL':.., 'PeriodicVar':.., ...}
r.is_microlensing          # P(PSPL)+P(NonPSPL)
r.is_anomalous             # P(NonPSPL) -- anomalous binary-lens score

# single band (F146 only) is fine:
r = clf.predict(t146, m146, m_base_ref=22.1)

# streaming probabilities as the season is revealed
days, probs = clf.predict_evolution({"F146": (t146, m146)}, m_base_ref=22.1)
```
Command line: `binml classify lc.csv --m-base 22.1` (`--m-base` is required; see `--estimate-baseline` for the caveated fallback). More: [`docs/usage.md`](docs/usage.md).

## Train / evaluate from scratch

```bash
# one shard of simulated data (all 6 classes) -> cache -> train -> evaluate
python -m pipeline.run_shard --shard 0 --n-shards 1 --out data/raw
mkdir -p data/cache
python -c "from pipeline.cache import build_cache; import glob; \
build_cache(sorted(glob.glob('data/raw/*.h5')), 'data/cache/shard_00000.h5')"
python -m pipeline.to_memmap --in-dir data/cache --out data/mm
python -m pipeline.train    --cache data/mm --out runs/binml.pt --epochs 6 --device mps
python -m pipeline.evaluate --ckpt runs/binml.pt --cache data/mm --out eval/ --device cpu  # use a disjoint test memmap for final scoring
```
File-by-file walkthrough: [`docs/pipeline.md`](docs/pipeline.md).

## Simulating data at scale (AWS)

The simulator runs at two scales from one codebase — a single shard on a laptop, or thousands
across a transient cloud fleet — because the modules take `--bucket`/`--prefix` and write locally
if you omit the bucket. Generation is embarrassingly parallel:

- **Index-addressed shards.** One process builds one shard (an HDF5 file of a few thousand light
  curves), with `seed = seed_base + shard * 7919`. Workers HEAD the key
  `prefix/shard_NNNNN.h5` and skip it if present, so a Spot interruption costs at most one shard
  within a frozen run configuration. This is **not content addressing**: the skip check does not
  compare source, simulator configuration, regime, or seed base. Use a new prefix for every such
  change and preserve a run manifest. Work is split by a modulo partition
  (`--worker W --workers N`).
- **`--seed-base` makes evaluation honest.** Train/val/test used base `20260720`; a far-off base
  (e.g. `900000000`) gives a different PCG64 stream — parameter tuples the model did not see in
  training. The full stress suite has a 4.5M same-prior subset, 8.7M events in 12 targeted regimes (all of them
  enriched pools also used in training) and 1.7M in 17 out-of-range sweeps (scored with stage 5; the released model's
  numbers come from a regenerated subset).
- **Binning & inference run in-region.** Raw shards are ~312 MB each (~125 GB for a full run);
  binning them to compact caches (~46 MB) and running the model *in the S3 region* means the
  light curves never leave — only the compact predictions (~30 floats/event) come back.
- **Self-terminating fleets.** Free-tier Spot instances install deps from a code tarball, refuse
  to start without `VBBinaryLensing` (else binary lenses silently degrade to single-lens and
  ruin the dataset), generate → upload → shut down; a watchdog force-terminates any stragglers.

The `aws/` launch scripts are account-specific infra (hard-coded bucket/region/IAM) and are kept
out of the public tree; the `pipeline` modules underneath them are what run. See
[`docs/pipeline.md`](docs/pipeline.md).

## Bramhaand and the research pipelines

### 1. [Bramhaand](https://www.bramhaand.com/) · Broker v2.47.6 · Dashboard v5.22.0

**Opening a Rubin object.** The inspector shows stored photometry while ANTARES responds. Exact image cutouts can be reused. The [replay queue](docs/operations_security_scaling.md#rubin-replay-backfill) prepares plots for every stored history, including new and corrected observations. A prepared curve opens with every distinct observing time. When an observation arrives, the broker can reuse compatible portions of the previous curve. A history still being calculated opens with a preview. The percentage refers to that object's epochs.

**Reading a Rubin prediction.** For a supernova or microlensing candidate, the dashboard shows the family of the leading BinML class first. Its score sums the subtypes in that family. The subtype below it is the model’s best guess. A catalog type and a model prediction represent different evidence. A high score alone cannot confirm a discovery. Objects with at most three valid model inputs stay Flat.

The [experimental second opinion](docs/rubin_second_opinion.md) can compare a current v9.1 sky result with Fink photometry and Gaia DR4. It is disabled by default and leaves primary scores intact. The [offline audit](experimental/rubin_dr4/README.md) distinguishes untyped reports from confirmed supernovae.

**On a phone**, choose a Rubin alert to open its detail view. **Light curve** jumps to the photometry. **Rubin alerts** returns to your place in the list. Open **Filters** for classes, unusual objects, supernova candidates, the legend and exports.

[**Rubin sky map**](https://www.bramhaand.com/?view=skymap) shows the latest 5,000 objects with valid coordinates. Choose **Scored only** to hide Flat and earlier predictions, or select a class to fit its positions. Switch between class and score colors. Select a point to open its light curve. On a phone, use the class picker and tap a crowded group to zoom in. If points still overlap, choose an object by its exact ID.

**Classification replay** follows each distinct stored Rubin observation time. The server queues every stored Rubin history in the background and rechecks new or corrected measurements. The [backfill](docs/operations_security_scaling.md#rubin-replay-backfill) resumes across restarts. Flat and earlier results keep their existing display rules. A prepared plot opens with every epoch in one response. If a plot is new or its inputs have changed, the first 20 epochs and a few later scores appear first. The chart fills in every remaining epoch. **Enter an epoch or drag the slider** to see its score and date before the full replay finishes. The first complete run can take several minutes on a long history. In **Calendar**, blue shading marks scores still loading. Gray bands mark gaps of at least 60 days between stored measurements. Use **Observation #** to inspect crowded intervals or **First 20 epochs** to separate early visits. Dates appear with MJD (TAI). Calendar time uses UTC when available. Gray ticks mark deferred scores. Simultaneous measurements share a score. All valid measurements enter the filter summaries, and the base model reads up to 384 individually.

In the Rubin light curve, **Signed flux** shows which detections are brighter or fainter than the template. Expand **Compare** when available to inspect opposite residuals in the same band within a minute. The comparison leaves model scores unchanged.

| Track | Data on the public site | Where to check |
| --- | --- | --- |
| Rubin/LSST | Live six-band alerts via ANTARES and Fink, plus historical retrieval. The v2.1 ONNX ensemble produces initial scores. Stage B v9.1 refines eligible objects. | [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) shows worker progress, scoring stages, catalog retries and scan coverage. |
| [Roman archive](https://www.bramhaand.com/?view=roman) | 9,839 selected sources and 424,340 measurements in program 1054. Search by source number or decimal RA and Dec. Share an exposure or export three filters with original image flags. No event labels. | [Source selection, calibration caveats and reproduction](docs/roman_archive.md). |
| Roman simulator | Synthetic replay of 120 events using the six-class BinML model. | [Roman status](https://www.bramhaand.com/api/v1/status) gives the current mode and model provenance. [Readiness](https://www.bramhaand.com/api/v1/ready) checks the web app, database and disk. |

**Review Galactic and extragalactic predictions.** Choose **Domain changes with prior** in the class menu to find objects that switch groups. Open a result to compare class scores and nearby catalog evidence. Test & Upload also compares a v2 base score with and without supplied host information. [How to interpret the checks](docs/broker.md#rubin-domain-checks).

**Sort the Rubin stream.** The default **Most alerts** ranks by reported detections, excluding forced measurements. **Most model inputs** ranks by the base sequence, capped at 384. Full history plots all usable points from the displayed source. [Check the alert order](https://www.bramhaand.com/api/v1/lsst/alerts?sort=n_alerts&limit=10). The CSV follows the same filters and sort.

**Read a Flat label.** The Rubin dashboard waits for at least four valid model inputs before displaying a physical class. BinML can defer a classification even with more data. A Flat label can therefore appear alongside a known variable star. [Filter the dashboard list](https://www.bramhaand.com/api/v1/lsst/alerts?dashboard=true&top_class=Flat&limit=10) or compare `display_class` with the original model output in the dashboard CSV.

**Rubin history checks.** When a moving object crosses a stationary source, Bramhaand verifies their identifiers separately and excludes the moving detections from the stationary light curve. The [operations guide](docs/operations_security_scaling.md) explains catalog delays and backfill progress.

**Inspect a Rubin observation.** Select a light-curve point to compare Science, Template and Difference at the same detection ID. Negative difference flux can make the source appear brighter in the reference template. A `Flat` result can mean that more observations are needed. See the [observing guide](unified_streaming_plan.md#reading-rubin-images) for examples of both signs.

**Check coverage.** See [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) for the last check, the number of objects with stored photometry and any gaps in the local TNS catalog. The worker rechecks recent intervals and retries missed ANTARES loci separately from historical scans. When an ANTARES locus groups multiple Rubin IDs, choose an ID in live lookup to inspect its own observations. [Identity checks](unified_streaming_plan.md#rubin-object-identity-in-v2400) explain when the worker can separate older records. Counts include historical observations and cannot establish coverage of every ID. Run `python scripts/check_rubin_coverage.py --limit 3 --json` for a small read-only sample.

**Compare observation and report times.** The [TNS candidate list](https://www.bramhaand.com/api/v1/lsst/tns/candidates?limit=10&offset=0) shows stored Rubin detections that predate receipt of a report by the Transient Name Server. A nearby position alone cannot establish identity or discovery priority. [Read the timing guide](unified_streaming_plan.md#local-tns-comparisons-in-v2410).

**Run a local Roman replay** from a checkout with Python 3.10 or 3.11.

```bash
pip install -e ".[broker,onnx]"
binml-broker serve --source synthetic --n-events 120 --bootstrap-days 32 --port 8080
```

Open [the local dashboard](http://127.0.0.1:8080/) or [Swagger UI](http://127.0.0.1:8080/docs). For Rubin scoring, supply the separately exported ONNX bundle using `BINML_LSST_ONNX_DIR`. The production worker runs separately from the web server.

[Broker setup and API](docs/broker.md) · [OpenAPI schema](https://www.bramhaand.com/openapi.json) · [Operations and recovery](docs/operations_security_scaling.md) · [Release history](CHANGELOG.md)

### 2. `BinML-LSST v2` (`pipeline/lsst/`) — 20-Class Continuous-Time Rubin / LSST Classifier
Continuous-time 6-band (`ugrizy`) signed-flux Fourier Transformer (`BinMLv6LSST`, `d_model=192`, `6` heads, `5` layers, 128-D Mahalanobis bottleneck, `fp32` LogitNorm) trained on the full official **ELAsTiCC v2** corpus (`1.545M` objects across 32 SNANA models, zero-leakage SHA-256 `70/10/10/10` split):
- **20-Class Taxonomy & 15-D Observation-Time Metadata:** Exact superset of the official 19-class ELAsTiCC v2 taxonomy splitting `uLens` cleanly into **`uLens-Single`** and **`uLens-Binary`** (exact probability marginalization to 19-class, 5-broad, and 2-top hierarchies), paired with strictly observation-time 15-D metadata (`(Q080 - Q020) / 1.6832` photo-z uncertainty with echo guard, Galactic `|b|, cos(l), sin(l)`, `mwebv`, explicit `has_host_offset` mask, `hostgal_snsep`, `hostgal_ddlr`, host `r` mag & `g - r` color; zero `SIM_*`/`SPECZ` leakage).
- **3-Seed `H100:2` DDP Ensemble — All 5 Benchmarks Complete ([`results/lsst_v2/lsst_v2_ens3_eval.json`](results/lsst_v2/lsst_v2_ens3_eval.json), `21.43 MB` total opset-17 ONNX, `< 6.7e-6` logit parity vs PyTorch):**
  - **Benchmark 1 (`154,936` Untouched Test):** **20-Class Rubin-Sky `87.77%` Acc / `0.8637` F1 / `0.00123` ECE** (`94.93%` 95% Mondrian coverage, avg set `1.44`, `0` `+inf`); **Official 19-Class `88.08%` / `0.9007` F1**; **5-Broad `98.55%`**; **2-Top `99.996%`**; **Balanced Prior `0.8205` F1 / `0.2512` Bal-LL**; **JSD `2.46×`** higher on errors.
  - **Benchmark 2 (Strict Causal Horizons):** `64.65%` (`+1d`) → `70.29%` (`+7d`) → `74.80%` (`+14d`) → `81.30%` (`+30d`) → `84.99%` (`+60d`) → `87.77%` (`full`), with `KN` recall reaching `85.1%` at `+14d` and `95.2%` full.
  - **Benchmark 3 (Ablations & Year-1 Stress):** `86.97%` live-broker metadata parity, `86.87%` no-photo-z, **`85.31%` (`98.02%` 5-broad) pure photometry (0 metadata)**; Year-1 short-baseline `0`-pre-history 3-band (`+7d/+14d`) reaches `54.21% / 58.76%` (`81.2% / 83.5%` 5-broad) with elevated `Maha95` (`92.0% / 85.0%`), directly motivating `v2.1` real-Rubin fine-tuning.
  - **Benchmarks 4 & 5 (Zero-Shot External Transfer):** Strictly unseen `Mira` OOD **Mahalanobis AUROC `0.9544`** (`100%` flagged `> 95%`) on PLAsTiCC v1; `>175×` microlensing selectivity (`41.6–42.7%` top-1 uLens vs `0.24%` on `RRL`/`Constant`) on 1-band `r` `Zenodo-ML`. Full tables and figures in [`docs/lsst_architecture.md`](docs/lsst_architecture.md).
- **`BinML-LSST v2.1 + FixConf`, `v3.2` Catalog Fusion & `v4` ZTF BTS Transfer ([`results/lsst_v21/lsst_v21_eval.json`](results/lsst_v21/lsst_v21_eval.json), historical evaluation):**
  - 3-seed parallel Modal A100 domain adaptation (`deploy/modal_finetune_lsst_v21.py`) mixing original `shards_v2/train` (Year-1 detection-only sparse 1–3 band + full replay), `2,515` deduplicated real Vera C. Rubin labeled alerts (`train=1,440` / `val_select=377` / `val_cal=377` / `test=321` including `41` objects with TNS labels), and `15,000` physics-simulated curves, plus an astrophysically calibrated `Rubin-Sky` prior, Stage-0 `Flat` vs `Active` detectability gate, finite-sample `FixConf` 95% Mondrian conformal calibration, and an optional pure-NumPy (`< 0.5 ms` CPU) **`v3.2` Factored Gaia DR3 (`<= 2"`) + AllWISE (`<= 3"`)** residual fusion head (`gaia_wise_fusion_v32.json`).
  - **December 2026 evaluation sample of 12,537 Rubin alerts.** False `OOD > 95%` **`98.2% → 8.1%`**, `PISN` hallucinations **`3,354 → 1`** (`-99.97%`), while passing **`16/16`** interactive simulator presets (including Stage-0 `Flat`).
  - **Historical Rubin benchmarks.** The 41 TNS objects are a subset of the 321 test objects. Their first observation dates are ordered within each class and can overlap training dates in other classes. The remaining objects use stratified splits. The original labels include ambiguous dwarf-nova examples and two SLSN-II objects mapped to SLSN-I. The historical table retains those results. See the [classification audit](experimental/rubin_audit/README.md) for stricter labels, scores by input count and the experimental fits. The live weights remain frozen.

  | Model / Stage | RealTest (`n=321`) | RealTest Macro-F1 | RealTest C95 | TNS subset (`n=41`) | ELAsTiCC (19c) | Mira OOD AUROC | Presets |
  |---|---|---|---|---|---|---|---|
  | `BinML-LSST v2.1 + FixConf` *(photometry + 15-D meta, live)* | **69.8%** | 0.272 | **93.8%** | **46.3%** *(B5 75.6%)* | **87.5%** *(87.2% 20c)* | **0.861** | **16/16** |
  | `+ v8-Hard21` Learned 21st `Flat/Undetectable` *(single-spike veto, live)* | 66.0% *(0% false Flat)* | 0.244 | — | — *(96.7% bogus spike catch)* | **88.05%** *(20c)* | — | **16/16** |
  | `+ v3.2` Factored Gaia DR3 + AllWISE Fusion *(live xmatch)* | **79.1%** *(78.2% val-cal)* | **0.313** *(0.337)* | **94.4%** *(sz 3.48)* | **48.8%** *(F1 0.180)* | — *(catalog head)* | — | — |
  | `+ v5` Cutout Morphology Fusion *(3-ch Sci/Tpl/Diff, 343 KB NumPy, live)* | **80.1%** *(ValSel 81.4%)* | 0.306 *(ValSel 0.375)* | **94.7%** *(sz 3.40)* | **48.8%** *(**F1 0.224**)* | — *(cutout head)* | — | — |
  | `+ v6` Physics Multimodal *(+ DIA ext/flux + 18 LC phys + Forced Phot / LS)* | **81.0%** *(ValSel 81.7%)* | **0.322** *(ValSel 0.376)* | **95.0%** *(sz 3.31)* | **51.2%** *(F1 0.234)* | — *(physics head)* | — | — |
  | **`+ v9.1` Sky-Invariant Pure-Physics LightGBM** *(117-D + 6-band `diaObject` SEDs, 3.2 MB NumPy, **live**)* | **81.9%** *(ValSel **83.3%**)* | **0.333** *(ValSel **0.391**)* | **95.0%** *(sz **3.19**)* | **51.2%** | — *(physics head)* | — | — |
  | `v4` ZTF BTS Transfer *(exploratory OOD/transfer)* | — | — | — | — | — | **0.914** | — |

### 3. `BinML v2.2` (`pipeline/v2/`, `v2.2.0`) — 10-Class Uncertainty-Aware Roman GBTDS Pipeline
Completed extension of the 6-class legacy benchmark to **10 Galactic Bulge time-domain classes** (`0: Flat`, `1: PSPL`, **`2: FFP`**, `3: NonPSPL`, **`4: Transit`**, **`5: EclipsingBinary`**, **`6: Pulsator`**, `7: LongPeriodVar`, `8: Eruptive`, **`9: StellarFlare`**) under audited **ROTAC 2025** 66-s photometry (`12.1 min` F146, exact filter-wheel slot replacement, Nishiyama extinction, non-grey bulge SEDs, RMDC26 6–12 h pauses, `5.04M`-event / `504`-shard S3 corpus):
- **`BinMLv6` (`1.065M` params, `IN_CH=9`):** Adds per-bin measured-flux SNR (`z_mean, z_min, z_max`) + dimensionless `intra_chi2`, `1024 → 256` F146 tokens (`6.75 h/token`), per-timestep `_ChannelLayerNorm1d` (zero temporal prefix leakage), empty-patch masking, 4 non-learned extrema carry lanes, `LogitNorm` loss + post-calibrated 3-seed ensemble (`T_ens = 0.8655`) + 128-D Mahalanobis OOD + exact finite-sample 95% Mondrian Split Conformal sets.
- **Verified Generalization & 5-Dataset Zero-Shot Validation ([`docs/scientific_verification_v2.md`](docs/scientific_verification_v2.md)):**
  - **Untouched 80k Test (`shards 0136..0143`):** `0.9745` Top-1 Acc, `0.9736` Macro-F1, `ECE = 0.00197`, `95.14%` Mondrian coverage, **`10.6×`** higher epistemic JSD on errors.
  - **`3.6M` Strictly Unseen Stress Test (`shards 0144..0503`):** `0.9747` Acc, `0.9738` Macro-F1, `ECE = 0.00130`, Roman Bulge 96%-Flat Sky-Prior **`0.9960` Acc / `0.9323` Macro-F1**, and **`0 / 349,138`** `Flat → NonPSPL` false alarms at `p >= 0.99`.
  - **All 5 Public Roman / WFIRST Datasets Zero-Shot (`149,997` star-seasons):** On all `56,975` matched `RGES-PIT/MachineLearning` GULLS events cuts `1S1L` false alarms @ `0.9042` from `35.61%` (shipped v1) / `6.25%` (v1 gap-aware) to **`1.26%`** (`1.36%` weighted) with `1S2L` ROC-AUC **`0.9062`** (`0.9113` cond), recovers **`93.79%`** (`98.42%` weighted) of `33,277` sub-day FFPs with **`0 / 33,277`** `NonPSPL` FA, and validates zero-shot on `RGES-PIT/FalsePositives` (`7,449` real OGLE/UKIRT/TESS stars / `44,406` seasons), the `2018 WFIRST Data Challenge` (`293` events / `1,759` 2-band seasons), and active blind RMDC26 `Beginner` + `Experienced` (`13,518` seasons, `0 / 11,252` off-peak FA).

### 4. Branch & Tag Provenance Map

| Git Ref | Scope | Paper (`arXiv:2612.04300` / `ASCOM-D-26-00349`) Status |
|---|---|---|
| Tag `submitted-ac-2026-08-15` (`08337ed`) | Initial *Astronomy and Computing* submission | Immutable archival tag |
| Tag `resubmitted-ac-2026-09-15` (`fd29a01`) | Revised submission with RMDC26 & `binml-gapaware.pt` | Immutable archival tag |
| Branch `main` *(current)* | Frozen `BinML 1.0.0` paper release + merged **Bramhaand** (`www.bramhaand.com`) live Rubin/LSST + Roman archive and synthetic replay, `BinML-LSST v1/v2` (all 5 benchmarks), and `BinML v2.2` | Science code, `paper/paper.tex`, `paper/results/`, `binml/weights/` & `pipeline/photometry.py` bit-exact since `fd29a01` |
| Tag `broker-v1.5.0-v2.1-data` (`5ccb75a`) | Verified v1.5 Lightsail broker + audited 1.44M v2.1 dataset & local SSD trainer | Historical milestone |
| Branch `feat/roman-broker` (`2be53a4`) | Completed `BinML v2.2` 3-seed ensemble (`5.04M` corpus, `3.6M` stress test, 5-dataset Roman zero-shot) + `broker v1.5.0` | Merged into `main` via PR #1 |
| Branch `feat/lsst-extension` | Development branch for `BinML-LSST v1/v2` + Bramhaand live broker | Merged into `main` via PR #1 (`0c99020`) |

## Repository layout

```
binml/             pip package — frozen BinML 1.0.0 6-class inference API + paper weights
binml/legacy/      the earlier 3-class (Flat/PSPL/Binary) model, preserved for provenance
broker/            Bramhaand web app and ingestion worker, SQLite WAL, ONNX scorers and dashboard
pipeline/          BinML v1 simulation, training & evaluation modules (`python -m pipeline.<mod>`)
pipeline/v2/       BinML v2.2 10-class audited Roman simulator, BinMLv6 model, calibration/OOD/conformal
pipeline/lsst/     BinML-LSST v1 (14-class PLAsTiCC) & v2 (20-class ELAsTiCC v2, 15-D meta, DDP, ONNX export)
scripts/           training, 3.6M stress-testing, audit, local v2 evaluation & plotting utilities
deploy/            2-stage ONNX Dockerfile, AWS Lightsail/Spot launchers, Nginx/Caddy configs, Modal H100/A100 trainers
docs/              architecture, pipeline, evaluation, broker, LSST architecture, ops/security, scientific verification v2
models/            local ONNX exports and manifests, supplied separately
results/           committed evaluation artifacts (`results/v22/`, `results/lsst_v1/`)
paper/             frozen software paper + references (unmodified vs `main`)
examples/, tests/  usage examples, notebooks, and automated unit, security & invariant tests
```

## Limitations & intended use

- **Legacy Roman-like cadence.** Trained on dense 15-min F146 sampling for one 72-day season.
  The current survey design differs in cadence, exposure, colour interleaving, and multi-season
  structure. Binary *characterization*
  needs that density — the short caustic anomaly must be observed. On sparse ground-survey
  cadence (LSST, multi-day gaps) detection degrades and characterization is not recoverable.
- **The shipped checkpoint requires a continuous F146 season; the survey as simulated in RMDC26
  is not one.** Found 2026-08-23, after submission. The RGES-PIT RMDC26 release (a GULLS simulation
  of the survey) pauses F146 for 43-44 h per season, in six or seven pauses whose phases differ from
  season to season (`validation/gulls/rmdc26_schedule.json`). The training grid has no such gaps, and
  the model reads an empty mid-season bin as evidence against a single lens: imposing the pauses on
  our own held-out seasons collapses single-lens and Flat recall and also degrades the eruptive and
  long-period variables and NonPSPL (`validation/gulls/schedule_finetune.json`). A single gap of
  0.5 h costs nothing; one gap of 1-2 h at mid-season (day 43) already costs about 7 points of single-lens recall
  (the cost depends on where the gap falls).
  **For a gapped schedule use the recommended gap-aware checkpoint**, shipped as `binml/weights/binml-gapaware.pt`
  (`binml.Classifier(weights="gapaware")`, CLI `binml classify --weights gapaware`; identical to
  `validation/gulls/weights/ft_fspl5s_seasons_g08.pt`: finite-source single lenses and the measured RMDC26
  season pauses in training) at its own threshold, 0.956 (`binml.GAPAWARE_THRESHOLD`), chosen at 90% purity on our own simulated
  seasons with the measured pauses imposed (68% of validation slices: 0.947-0.965). On 56,975 RMDC26 events
  it flags 2.4% of single lenses at that threshold (1.8-3.1% across the slice spread; 3.5% weighted by
  RMDC26's event rates) with planetary recall 0.29 / 0.33 (1S2L / 2S2L); at the shipped threshold it
  flags 6.3% against the shipped weights' 35.6%. It replaced the earlier finite-source checkpoint
  `ft_fspl5s_g08.pt` (threshold 0.957, 1.6%, recall 0.24 / 0.27) on 2026-09-12: the two tie at matched
  false-alarm budgets per simulated event, and the new one is ahead when events are weighted by rate and
  on our own held-out seasons with the pauses (clean 0.929 vs 0.931). Two further training seeds of the same recipe, trained afterwards, trail
  `ft_fspl5s_g08.pt` per event (recall 0.349 / 0.358 against 0.390 at a 5.2% false-alarm budget) and tie it
  weighted, so RMDC26 does not separate the two recipes; the released run has the highest planetary recall of the three
  seeds at every table budget and at its own threshold, although another seed flags fewer single lenses at the
  shipped threshold.
  RMDC26 also guided the diagnosis and the choice of this checkpoint, so these numbers are optimistic for it. Under our own label policy 44-46% of the selected RMDC26 planetary
  events carry no anomaly the policy would claim within one season; on those with one, recall at 0.956
  is 0.41 / 0.48. The shipped weights are unchanged so that the submitted numbers stay exact. Full
  account, including what did not work and what eight verification rounds corrected, in
  [`paper/REVISION.md`](paper/REVISION.md) §1½, [`docs/VERIFICATION_2026-09-11.md`](docs/VERIFICATION_2026-09-11.md)
  [`docs/VERIFICATION_2026-09-12.md`](docs/VERIFICATION_2026-09-12.md) and
  [`docs/VERIFICATION_2026-09-12b.md`](docs/VERIFICATION_2026-09-12b.md) (with its addenda); the post-submission
  reference check and code self-check are in [`docs/VERIFICATION_2026-09-20.md`](docs/VERIFICATION_2026-09-20.md). The RMDC26 tables regenerate
  from a clone via `validation/gulls/rmdc26_scores.csv.gz` (the `command_from_clone` field of
  `validation/gulls/transfer_tradeoff_all.json` is the exact `gulls_summary_tables.py --scores` invocation); the scan,
  sub-day, relabelling, floor, between-season, occupancy, noise-model, schedule and dataset-fact results need a rerun on
  the pinned release (paper, Data availability).
- **Known weak spots** (documented in [`docs/model_card.md`](docs/model_card.md)): within the training prior, wide
  binaries at s > 2.9 and q >= 0.1 (argmax recall 0.70; over half of all argmax misses); in targeted out-of-range tests:
  faint sources m>25 (noise-dominated: 12% of faint microlensing events without a detectable anomaly exceed the
  operating threshold, against 0.9% in the natural population), detectable sub-day single lenses tE 0.2-1 d (69%
  called anomalies, 35% above the operating threshold), wide caustics s>5 (anomaly recall 0.33 on 64 events, in a
  regenerated sweep that labels 27% fewer detectable anomalies than the suite).
- **Synthetic support, not a population forecast.** The simulator uses broad analytic training
  supports, including an authored truncated-lognormal timescale distribution anchored to a
  literature mean. Variable-star curves are analytic or phenomenological shapes, not sampled
  OGLE templates. The 0.02-mag detectability floor has not been validated on Roman data.
- **Known colour-photometry mismatch.** Relative to the current Roman calibration, the released
  simulator's F087 and F213 zeropoints are optimistic by about 0.10 and 0.14 mag, respectively;
  its F087 saturation limit was carried from a longer exposure and is too faint (at equal exposure
  F087 saturates ~1.3 mag brighter than F146, not fainter), and its colour-band
  background ratios do not reproduce the published thermal backgrounds. Measured on our simulator (`validation/referee_round.json`, 15,016 events of two held-out-pool shards): with the audited colour photometry the shipped model's anomaly ranking is unchanged (AP 0.958 vs 0.957), but the variable classes lose precision (periodic 0.949 to 0.908, eruptive 0.806 to 0.776; F1 0.970 to 0.949 and 0.891 to 0.871) because more flat sources are called periodic and more single lenses eruptive; recall is unchanged. Short fine-tunes on each calibration (one seed each) keep AP; the audited-calibration fine-tune falls to periodic-variable F1 0.750 on the old photometry (0.872 at its last epoch), against 0.961 (0.972) for the old-calibration fine-tune; on the audited photometry the two differ at the kept epoch (0.957 vs 0.917) but not at the last (0.967 vs 0.967). The released model has not been retrained with corrected values.
- **Provide `m_base_ref`.** The model input is baseline-relative; give the F146 quiescent
  magnitude when you have it (a catalogue value). The faint-tail estimate is only reliable for
  short, well-sampled events.
- **Intended use:** research triage/vetting of partial Roman-like seasons. The +5-day conditional
  latency does not demonstrate response during a short planetary perturbation. Use the output to
  prioritise modelling and review, not as an autonomous discovery or follow-up trigger.

## Documentation

- [Usage](docs/usage.md) · [Pipeline](docs/pipeline.md) · [Architecture](docs/architecture.md) · [Changelog](CHANGELOG.md) · [Releasing & PyPI](docs/releasing.md)
- **[Bramhaand live Rubin alerts and Roman replay](docs/broker.md)** · **[`BinML-LSST` Architecture & `v1`/`v2` Benchmarks](docs/lsst_architecture.md)** · **[Operations, Security, Cost & Scaling](docs/operations_security_scaling.md)** · **[BinML v2.2 Scientific Verification & Literature Audit](docs/scientific_verification_v2.md)** · [System Proposal](docs/proposal.md)
- [Evaluation](docs/evaluation.md) · [Data format](docs/data_format.md) · [Model card](docs/model_card.md) · [AWS & Training Plan](docs/aws_v2_credits_plan.md)
- [Glossary](docs/glossary.md) · [Leakage audit](docs/leakage_audit.md) · [Legacy 3-class model](docs/legacy_3class.md)
- Runnable example: [`examples/quickstart.py`](examples/quickstart.py)
- Notebooks (executed, with plots; run by the test suite):
  - [`examples/00_quickstart_synthetic.ipynb`](examples/00_quickstart_synthetic.ipynb): offline, under a minute:
    simulate events, classify them, and plot the class probabilities as a season is revealed.
  - [`examples/01_classify_roman_event.ipynb`](examples/01_classify_roman_event.ipynb): fetch an event from the
    RGES-PIT RMDC26 release (GULLS simulation of the Roman bulge survey, pinned Hugging Face revision; needs network
    access), classify it with the gap-aware checkpoint at its own threshold, plot its light curve and P(NonPSPL) as
    the season is revealed in half-day steps, score an event that peaks between seasons, and read the population
    numbers from the committed artifacts.

## Citing

The methods paper is under review at *Astronomy and Computing* and available on arXiv:

> Bhatia, K. (2026). *BinML: Detectability-Conditioned Anomaly Triage for Synthetic Roman-like Partial
> Light Curves.* arXiv:2612.04300. https://arxiv.org/abs/2612.04300 (earlier SSRN preprint: https://doi.org/10.2139/ssrn.7295158)

```bibtex
@article{Bhatia2026BinML,
  author        = {Bhatia, Kunal},
  title         = {{BinML: Detectability-Conditioned Anomaly Triage for Synthetic
                   Roman-like Partial Light Curves}},
  journal       = {arXiv e-prints},
  year          = {2026},
  eprint        = {2612.04300},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM},
  doi           = {10.48550/arXiv.2612.04300},
  url           = {https://arxiv.org/abs/2612.04300}
}
```

For the software itself, see [`CITATION.cff`](CITATION.cff). The initial and revised journal submission
states are archived at tags [`submitted-ac-2026-08-15`](https://github.com/kunalb541/BinML/releases/tag/submitted-ac-2026-08-15)
and [`resubmitted-ac-2026-09-15`](https://github.com/kunalb541/BinML/releases/tag/resubmitted-ac-2026-09-15).
