# Bramhaand live Rubin alerts and Roman replay

[Live dashboard](https://www.bramhaand.com) · [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) · [Streaming plan and release history](../unified_streaming_plan.md)

**Broker v2.47.1 · Dashboard v5.19.1 · 27 December 2026.** Rubin receives live observations from ANTARES and Fink over HTTPS. Roman runs a synthetic replay of 120 events. One Lightsail host runs the web app and a separate ingestion worker. The release number identifies the application. Each prediction has its own model version.

1. **Vera C. Rubin Observatory / LSST Live Track (`BinML-LSST v2`, `/api/v1/lsst/*`):**
   - Polls new six-band (`ugrizy`) objects, checks recent intervals for missed observations and works backward through older ANTARES data. Counts include historical objects. See [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) for scan progress and outstanding retries.
   - Uses the three-seed **BinML-LSST v2.1** ensemble for initial scores. The 20-class **ELAsTiCC v2** model runs in ONNX and supports the v2 class hierarchy (splitting `uLens` into `uLens-Single` & `uLens-Binary`, 15-D strictly observation-time metadata, dual `Rubin-Sky` / `Balanced` priors, 5-broad & 2-top hierarchies, finite 95% Mondrian conformal sets, and 128-D Mahalanobis + 3-seed epistemic JSD Class-99 OOD detection). See [`docs/lsst_architecture.md`](lsst_architecture.md).
2. **Nancy Grace Roman Space Telescope Track (`GBTDS / HLTDS / HLWAS / GAS`, `/api/v1/*`):**
   - Powered by the frozen **BinML 1.0.0** gap-aware checkpoint (`binml-gapaware.pt` auto-exported to ONNX, `505,479` params, `2.0 MB`, `GAPAWARE_THRESHOLD = 0.9563422799110413`; methods paper [arXiv:2612.04300](https://arxiv.org/abs/2612.04300)) for high-cadence Galactic Bulge Time-Domain Survey (**GBTDS**) 6-class stellar monitoring (`NonPSPL`, `PSPL`, `Eruptive`, `PeriodicVar`, `LongPeriodVar`, `Flat`) + Logit Energy `OOD_NOVELTY` (`E > -5.5`).
   - Supports universal Roman alert packets across **all Roman surveys (`GBTDS`, `HLTDS`, `HLWAS`, `GAS`, Commissioning)** and all 8 WFI imaging filters (`F062`–`F213`) via `POST /api/v1/classify/roman`, plus survey-agnostic auto-routing of any Rubin/LSST or Roman packet via `POST /api/v1/classify/alert`, and **14 interactive simulator presets** (10 GBTDS Galactic Bulge + 4 non-GBTDS `HLTDS`/`HLWAS`).

---

## 1. Co-Hosted Multi-Survey Architecture & Operational Timelines

### A. Live Vera C. Rubin Observatory / LSST Stream (Active Today)
1. **NOIRLab ANTARES v2 (`broker/ingest/antares_lsst.py`):** Queries the public REST API (`https://api.antares.noirlab.edu/v2`, zero login required) across both **Extragalactic** (`young_rubin_transients`) and **Galactic** (`rubin_galactic_vsx`: `properties.survey.lsst` + `vsx` catalog; `rubin_dwarf_novae`: `properties.survey.lsst` + `dwarf_nova_outburst`) Elasticsearch streams using `offset`/`limit` pagination (up to 100 loci/page, guarded at Elasticsearch's `9,950` result window), strictly keeping Rubin/LSST (`ant_survey == 4` / `lsst_diaSource_psfFlux`) photometry even on multi-survey Galactic VSX loci. Filters `lsst_diaSource_glint_trail`, `pixelFlags_offimage`, and `pixelFlags_saturated` artifacts, converts `psfFlux` (`nJy`, AB ZP `31.4`) to exact `FLUXCAL` (ZP `27.5`), and fetches `/v2/loci/{locus_id}/catalog-matches` (`sdss_gals`, `legacy`, `glade`, `ned`, `milliquas`, `gaia_dr3_variability`, `vsx`, `tns`) concurrently (`ThreadPoolExecutor`) to populate all **15 observation-time metadata features**.
2. **Fink LSST** supplies additional alerts, forced photometry and Rubin cutouts. The worker tracks failed tag requests across restarts. A temporary outage can delay Fink results while ANTARES and scoring continue.
3. **Recent observations and historical retrieval.** The fast ANTARES poll can fill its batch midway through a set of objects sharing a timestamp. A second `rubin_all` scan includes that boundary and the preceding 15 minutes. Its upper bound stays fixed while pages are read. During quiet periods the worker revisits the interval after an hour. Recent and historical scans alternate, save their positions independently and split dense intervals. Failed ANTARES loci go into a persistent retry queue. Late arrivals outside the overlap, revised histories with unchanged observation times and changing upstream page order can still cause gaps.
   A locus can contain both Solar System and stationary detections. The worker checks the shared history against the locus count, source identifiers, times and object membership. Only verified stationary visits contribute to the saved object position, epoch and fluxes. A newer moving detection alone does not trigger rescoring.
4. **Stage B** refines up to 20 eligible predictions per cycle using available measurements, catalog data and image features. The worker reserves five places in a full batch for older observations. In [Rubin status](https://www.bramhaand.com/api/v1/lsst/status), `alerts.enrichment` separates current v9.1 scores, fallback attempts, pending records and objects awaiting usable data. A missing catalog can be checked later. Matches labeled `post_score` leave the saved classification unchanged.

### B. Roman GBTDS planning timeline (STScI / IPAC / ROTAC)

The schedule below records the original planning assumptions. Check the configured data source before interpreting Roman events as live observations.

| Milestone | Date | Broker Status |
|---|---|---|
| Roman launch (Falcon Heavy → Sun–Earth L2) | **August 30, 2026** | Completed |
| First commissioning images released | **December 7, 2026** | Completed |
| Routine science operations begin | **January 1, 2027** | Hook up & validate live RAPID Kafka + MAST S3 ingestors on early fields |
| **GBTDS Season 1** (first 72-day bulge season) | **February 12 – April 24, 2027** | Live bulge L2 arrives in hours–48 h; earliest RAPID/MSOS bulge streaming **~Feb 15–20, 2027** once initial L3 reference templates exist |
| **GBTDS Season 2** | **August 16 – October 27, 2027** | Full prior-season Roman baselines available from Day 0 |

### C. Planned Roman data flow
1. **Upstream DIA & Alert Stream — RAPID (Caltech/IPAC PIT):** Pulls calibrated Level-2 WFI exposures from STScI SOC (hours to ~48 h after Ka-band downlink), runs ZOGY/SFFT difference imaging + Real-Bogus **< 1 h** after L2, broadcasts a public **Apache Kafka** stream, and archives HATS-partitioned Parquet light curves at MAST.
2. **Upstream Baselines & Bulge Light Curves — IPAC SSC MSOS:** Builds **L3 supersampled reference frames**, **L4 Fiducial Catalogs** (quiescent `m_base_ref` baselines), weekly **L4 Periodic Catalogs**, and per-exposure **L4 Light Curve Catalogs** on **MAST AWS S3 (`us-east-1`)**.
   - **RAPID access.** The stream is given [on request](https://github.com/Caltech-IPAC/rapid/tree/main/rapid_alert_packet#following-the-stream) (contact: rapid@ipac.caltech.edu). RAPID sends a personal `rapid.properties` file and the topic names. Keep the file out of Git, run `chmod 600` on it, and use only consumer groups that start with the issued username and a hyphen. Bramhaand has no access yet.
   - **Connect.** Install RAPID's reader (`pip install "git+https://github.com/Caltech-IPAC/rapid#subdirectory=rapid_alert_packet"`, Python 3.11 or later). Set `BINML_BROKER_MODE=live`, `BINML_BROKER_LIVE_SOURCE=rapid_kafka`, `BINML_RAPID_PROPERTIES` to the file path and `BINML_KAFKA_TOPICS` to the topic names.
   - **What is scored.** Only objects with total F146 flux (`scienceFlux`). RAPID's `psfFlux` is a difference flux and is never read as brightness. The baseline comes from the reference image, which can already contain light from an ongoing event. Alerts marked as simulated, as solar system objects or below RAPID's own real/bogus cut are skipped. `BINML_RAPID_ACCEPT_SIMULATED=1` keeps simulated ones under `ROMANSIM-` identifiers.
   - **History.** An alert carries 30 days of forced photometry as shipped, so a season builds up over successive alerts. A schema newer than the installed reader stops ingestion without committing offsets.
3. **Broker on Lightsail.** The current Roman replay uses `/data/roman_broker.db`, separate from the Rubin store at `/data/lsst_broker.db`. The planned live path uses per-star `IncrementalEventBins`, batched CPU ONNX inference and cached catalog matches. RAPID Kafka and MAST S3 require source configuration and validation. The optional ten-class Roman v2.2 scorer still needs a validated ONNX bundle and calibration metadata.

---

## 2. Quick Start (Local Multi-Survey Observatory Dashboard)

Install with broker and ONNX extras:
```bash
pip install -e ".[broker,onnx]"
```

### Option A: Run Rubin polling and Roman replay in one local process
Place the exported `BinML-LSST v2` ONNX bundle in `models/lsst_v2_onnx/` (auto-discovered by `resolve_default_lsst_bundle_dir()`, preferring `v2` over `v1`; Roman works even if LSST weights are omitted) and launch:
```bash
BINML_LSST_AUTO_POLL_MINUTES=15 \
  binml-broker serve --source synthetic --n-events 120 --bootstrap-days 24 --port 8080
```
Open [the local dashboard](http://127.0.0.1:8080). This example schedules polling inside the web app. Set `BINML_LSST_AUTO_POLL_MINUTES=0` when using the dedicated worker.

### Option B: RGES-PIT RMDC26 (GULLS) simulated Roman replay
Fetches stratified Season 1 events from the pinned Hugging Face revision (`binml.gulls.REVISION`), computes **strictly causal Season 0 F146 median baselines** (zero lookahead), caches them locally as Parquet, and replays Season 1 in 2-day increments:
```bash
binml-broker serve --source rmdc26 --n-events 60 --bootstrap-days 24 --port 8080
```
Use `--source hybrid` to combine simulated RMDC26 microlensing events with Galactic Bulge variable/eruptive/flat stars.

### Option C: Real Roman commissioning stars
Replays real bulge stars from commissioning program 1054 ("Early GBTDS observations"), which MAST has published since December 2026:
```bash
binml-broker serve --source commissioning --n-events 500 --bootstrap-days 2 --port 8080
```
The first start downloads 45 source catalogs (one field, detector WFI01) and caches the matched light curves as Parquet. Each star has up to 35 F146 exposures over 5.4 hours on 2026-09-29/30, then up to five each in F087 and F213. The replay leaves out the program's 2026-09-15 visits, whose fluxes disagree with the later ones by 0.3 to 0.9 mag.

This source tests reading and scoring of real data. It does not measure how well BinML classifies events:
- **All 16,199 stars seen in at least 80% of the F146 exposures were scored.** 16,195 came back Flat, two PSPL and two Eruptive. None reached the microlensing or binary alert thresholds. The four exceptions jump by 0.3 to 0.8 mag between consecutive exposures, probably because the catalogs merge and split close neighbours. The stars have no known classes.
- **5.4 hours is too short to name an event.** Microlensing signals added to 600 of these stars, 1.3 to 2.5 mag at peak, mostly came back PeriodicVar (383 to 600 of 600, depending on the signal). None came back PSPL.
- **Photometry:** the typical scatter is 0.02 mag, about eight times the catalogs' quoted errors, and the catalogs reach only about F146 = 19.
- **Baseline:** the median over the same hours, so a change slower than the run is absorbed into it.

### Option D: Export the Roman model for ONNX deployment
```bash
pip install onnx onnxruntime
binml-broker export-onnx --weights gapaware --out deploy/binml-gapaware.onnx
binml-broker serve --weights deploy/binml-gapaware.onnx --backend onnx --port 8080
```

---

## 3. Alert Tiers, OOD Guardrails, Persistence & Reproducibility

Every run records exact scientific provenance in SQLite (`meta_state` + `ingest_runs` for Roman; `lsst_state` + bundle manifest for Rubin/LSST) and exposes it at `GET /api/v1/status` and `GET /api/v1/lsst/status`:
- **Rubin uncertainty.** The sky and balanced priors use different class frequencies. Both retain available catalog and image evidence. The nominal 95% set uses class-specific cutoffs. The highest score can fall outside the set. The dashboard marks this for review. A 95% target across calibration objects does not imply 95% reliability on the current stream.
- **Unusual inputs.** Read the current distance cutoffs from `model.ens_maha_thresholds` in [Rubin status](https://www.bramhaand.com/api/v1/lsst/status). Saved flags describe the base model at scoring time. The unusual flag combines distance above the 99th percentile, distance above the 95th with ensemble disagreement at least 0.08, or an empty finite base sky set. A later refinement can have a different prediction set.
- **Retrospective TNS agreement.** In the same response, `prospective_tns.named_agreement` counts sky-prior predictions against stored upstream types. It reports evaluated rows, top family matches, reference families in the prediction set, and an always-Ia comparison on those same rows. See `by_stage`, `by_family`, `excluded` and `excluded_types`. Repeated names, missing names, ambiguous types, unavailable classes, Flat and stale scores are excluded. The legacy counters include looser type mappings and withheld scores. Neither comparison verifies an association, rules out training overlap or establishes when the prediction occurred. [Historical model audit](../experimental/rubin_audit/README.md).
- **Roman Model & Weights SHA-256:** Frozen `binml-gapaware.pt` (`GAPAWARE_THRESHOLD = 0.9563422799110413`, chosen at 90% purity on gapped simulated seasons), optional 3-seed ensemble (`--weights gapaware_ensemble`), and optional Temperature + Prior-Bias calibration (`BINML_BROKER_CAL_TEMP` / `BINML_BROKER_CAL_BIAS`).
- **Roman Time-Gated Persistence & Guardrails (`broker/alerts.py`):**
  - `ANOMALY_CONFIRMED`: `P(NonPSPL) >= 0.9563` for ≥ 2 consecutive updates spaced **≥ 1.5 days apart** (`persistence_required = 2`, `min_persistence_gap_days = 1.5`)
  - `ANOMALY_CANDIDATE`: 1st crossing of `0.9563`, or `P(NonPSPL) >= 0.65` with rising `ΔP >= +0.15`
  - `OOD_NOVELTY`: active non-Flat star with Logit Energy `E(x) > -5.5` (isolates impulsive M-dwarf flares & unmodeled rapid events)
  - `ERUPTIVE_OUTBURST`: `P(Eruptive) >= 0.85` (dwarf novae, Be outbursts)
  - `MICROLENSING`: `P(PSPL) + P(NonPSPL) >= 0.80` (persisted or `>= 0.90`)
  - `VARIABLE_ACTIVE`: `max(P(PeriodicVar), P(LongPeriodVar)) >= 0.85`
  - `WATCH`: elevated activity or faint low-SNR guard (`m_base_ref > 24.5`, tag `faint_source_caution`)
- **100k-Star Storage & Streaming Scale:** Isolated SQLite WAL stores (`/data/roman_broker.db` and `/data/lsst_broker.db`) with dip+spike-preserving zlib columnar blobs (`lc_blobs`, `1 MB` zip-bomb cap), 256-star micro-batches (< 80 MB peak RAM), per-thread read-only WAL pools (`?mode=ro`, `cache_size = -2000`), and $O(1)$ causal baseline shifts (`IncrementalEventBins.shift_baseline()`).

### Rubin domain checks

The Galactic and extragalactic filters follow the leading class under the selected prior. These groups describe model classes. They cannot establish a source distance. The v2 alternate prior is balanced across classes. Its historical API fields retain the suffix `_plasticc`.

- Choose **Domain changes with prior** in the class selector or use [`prior_flip=true`](https://www.bramhaand.com/api/v1/lsst/alerts?dashboard=true&prior_flip=true&limit=10) on alerts, CSV and Atom. This compares the two leading classes before pagination. It excludes unknown, stale, Flat and sparse predictions. Either domain filter can further restrict the API query.
- **Split scores** means the classes in the leading domain add up to half or less of the stored model weight, allowing for five-decimal rounding. The details response reports `domain_evidence.sky`, `balanced`, `prior_flip` and `nearby`. The dashboard CSV gives the prior, both group totals and the split and prior-change indicators. These scores have no independent domain calibration.
- Catalog reviews require the current object, coordinates and epoch, a successful match and exactly one neighbor reported within the search radius. The displayed separation must be at most 1″ for selected VSX and SIMBAD types. The Gaia review looks for a star within 0.5″ with positive parallax at least ten times its uncertainty, total proper motion at least 5 mas/yr and RUWE in (0, 1.4]. These exploratory thresholds limit review volume. A foreground object could be unrelated. A catalog may already contribute features to the score or become available later.
- A v2 simulation or uploaded light curve with host features also returns `without_host` for a visible class. This repeats the base classification with only host redshift, association and host photometry removed. Sky coordinates, extinction and visits are unchanged. The comparison cannot validate a host or reproduce live v9.1 refinement.

### Observatory dashboard v5.19.1 (`broker/web/`)

**Class and category.** The inspector reports the family of the highest-scoring class and its summed probability for supernovae and microlensing. The original leading subtype is shown separately. If another family has a larger sum, the inspector says so. Sorting by class score and the 80% unmatched supernova filter use the leading individual score. Dashboard exports separate `display_category_prob` from `top_prob`. Three or fewer valid model inputs still display Flat. The chart explains plotted detections and upper limits separately from stored alerts and the model sequence.

**Experimental comparison.** See [second opinion](rubin_second_opinion.md) for the optional worker and API. The flag defaults to off. When enabled for both services, the sky-prior filter **Supernova · both agree** requires a current primary vote and a ready second opinion. Coverage is partial. A shared prediction does not establish a type.


- **Unified Multi-Survey Shell:** Clean `<title>Bramhaand</title>`, charcoal `#14171F` topbar with bold **BRAMHAAND** wordmark (`Powered by BinML · See Paper ↗ · See GitHub ↗`), unified topbar search pill (`ID, TNS or RA/Dec` with `/` shortcut & coordinate cone search), public **Sync** button, **Feed** modal, and single-click navigation across **Rubin / LSST**, **Roman**, **Sky Map**, **Test & Upload**, and **API**.
- **[Rubin sky map](https://www.bramhaand.com/?view=skymap)** plots up to 5,000 recent objects with coordinates, independent of the queue filters. Right ascension increases to the left and declination increases upward. Both axes are linear in degrees. The display stretches to fit the field, so use coordinates for angular separations.
  - Filter counts describe the snapshot. **In view** counts objects inside the current bounds. **Scored only** excludes Flat and Earlier score. Gray points have no current score to display. Selecting a class fits its extent.
  - Drag to pan, use the wheel or zoom buttons, and choose **Fit** to reset. Select a point for the full object. On touch screens, use the class picker and tap a crowded area to zoom. An object chooser disambiguates overlapping positions. With the map focused, use left and right arrows to browse, Enter to open, plus or minus to zoom and Home to fit.
- **Phone navigation.** At widths through 740 CSS pixels, the Rubin list fills the page. Domain totals and sort remain visible. **Filters** reveals additional choices and exports. An explicit selection opens the object after both ID checks succeed. **Light curve** jumps to photometry. **Rubin alerts** restores the list position and focus. A direct object link opens its detail view. Wider layouts keep the existing inspector and automatic first selection.
- **Rubin / LSST Dossier:**
  - Streamlined triage bar: **`All Sky | Galactic | Extragalactic`** domain toggle (with live counts), **`Unusual`** OOD toggle, 20-class dropdown, and default **`sort=n_alerts` ("Most alerts")** keeping side-by-side equal-height queue and light curve synced (`Load next 200` / `Show all` paginated cleanly at `500`/page).
  - **Most alerts** (`sort=n_alerts`) orders by reported detections (`n_dia_sources`), latest observation and then object ID. Forced measurements are separate. An external history may have additional detections. **Most model inputs** uses the base sequence (`n_valid_obs`), capped at 384. Exported lists use the selected sort.
  - **Flat** means classification deferred. The dashboard applies this rule for `n_valid_obs <= 3` and whenever the model withholds a class. Inputs may include forced measurements and multiple points from a single night. Four points allow a class to be shown but provide no guarantee of reliability. The light curve and catalog matches remain available.
  - **Research exports.** With `dashboard=true`, the list and CSV add `display_class` for the selected prior. The class, domain and supernova filters use it before pagination. Flat rows are excluded from minimum score and unusual selections and follow scored objects when sorted by confidence. The dashboard Atom feed also accepts the flag. Omit the flag to use the raw model filters. `top_class` and `top_prob` retain the stored sky prior output in both modes.
  - **Catalog interpretation.** A reported SLSN-II is outside the current 20-class model. The inspector identifies that limitation and shows the model output separately. High scores are displayed as bounds near 100%. The blue check on the unmatched supernova control indicates that its filter is active.
  - **Classification replay** follows each distinct stored observation time, grouping simultaneous measurements. For long histories the dashboard requests an early view of the first 20 epochs plus four or eight later scores through the last observation. The next batch completes the first 64. Further batches expand up to twelve intervals in parallel on the chart. Every epoch is still scored. The progress bar measures loaded epochs. Blue shading marks pending spans. Calendar lines break across gray bands where consecutive stored epochs are at least 60 days apart. These gaps say nothing about observations outside the broker. **Observation #** uses cumulative measurement counts. **First 20 epochs** spaces the first 20 times equally. All views show dates and MJD (TAI). Dates use UTC when available and TAI otherwise. Threshold dates use only consecutive results, starting at four valid measurements. Gray ticks mark deferred scores.
  - **Loading and reuse.** The chart begins near the viewport, then requests one page at a time even while you scroll elsewhere. A hidden tab pauses further requests. Changing objects cancels the replay. The server can return up to 40 consecutive cached pages in one response. Page reuse requires the same object, photometry, metadata, ordering, catalog context and loaded scorer. The browser can retain up to three complete public score histories in local storage for reuse within 24 hours, with a combined limit of two million characters. Only the points and validation metadata are saved. On reload, the first page must match the object, input revision, loaded scorer, epoch count and preview points. Catalog context comes from the current first page. If browser storage is unavailable, paging continues normally.
  - **Model inputs.** Each replay step uses current position and host information, the Rubin sky prior and stored photometry available through that time. All valid measurements contribute to per-filter summaries. The sequence contains up to 384 individual measurements, including the trigger and highest absolute signal-to-noise point. The final replay score can differ from a later catalog or image refinement. Replay dates cannot establish when a classification was issued.
  - **Light curve.** Full history uses every plottable point in the returned ANTARES series or the stored fallback. It can differ from the stored detection count, the forced measurements and the 384-input model limit. Click a detection to inspect its source ID, band and observation time. Diamonds mark negative difference flux. Their plotted magnitudes use the absolute value of the flux. Open triangles mark upper limits. The photometry CSV preserves the sign.
  - **Signed flux** plots detections with measured signed difference flux in nJy and available errors. The default AB view includes limits and magnitude-only detections. The signed view reports how many points it omits.
  - **Compare visits** pairs each eligible point with the nearest earlier opposite sign in the same filter within 60 seconds. Each must have a unique source ID and absolute flux at least five times its positive uncertainty. Pairs are ordered by the smaller absolute signal-to-noise ratio, largest first. Expand the comparison to fetch the two Difference images. Select either timestamp for all three image types. A source, band or time mismatch beyond 0.1 s leaves the image unavailable. Check the images before interpreting a reversal. The dashboard makes no automated artifact or class decision from this test.
  - **Science, Template and Difference.** Science shows the exposure, Template shows the reference and Difference shows the signed residual after subtraction. Each image has its own display stretch. A negative residual can occur when the source was brighter in the reference. A missing or ambiguous observation leaves its image unavailable. Sky imagery appears only in Sky mode.
  - **Which observation?** The upper preview shows the latest verified observation and keeps its ID when switching image types. The three panels below the light curve show the clicked detection. Each panel has its own brightness scale. The plotted AB magnitude uses the absolute difference flux. When a model uses image features, it selects the detection with the highest absolute signal-to-noise ratio. The model panel identifies the source when available.
  - **Object list.** The first row after the queue header is a Rubin object when results are available. Select a row to inspect the object's photometry and catalog matches. The [status endpoint](https://www.bramhaand.com/api/v1/lsst/status) provides stream coverage and catalog review data.
- **Roman Observatory (`Coming Soon`):**
  - Clean muted gray **`Coming Soon`** stage (GBTDS Season 1 opens Feb 12, 2027) with shortcuts to the **Roman Simulator** and live **Rubin / LSST Stream**. The map shows Rubin positions only.
- **Dual-Survey Event Simulator Lab & Custom Upload (`Test & Upload`):**
  - Simulate **15 Rubin / LSST 6-band `ugrizy` templates** — **9 Multi-Season (2–3 yr)** events with realistic ~180-day solar-conjunction gaps (`agn`, `slsn`, `pisn`, `tde`, `dwarf_nova`, `ulens_long`, `cepheid`, `rrl`, `eb`) and **6 Single-Season** events (`snia`, `snii`, `kn`, `ulens_single`, `ulens_binary`, `mdwarf_flare`), all supporting `1–3` observing seasons with `All | Multi-Season | Single-Season` filter tabs, shaded solar gaps, MJD axes, and quantile-spaced post-trigger probability evolution scored live by 20-class `BinML-LSST v2` — **OR 14 Roman WFI time-series families**, OR upload any Roman WFI or Rubin/LSST 6-band `ugrizy` CSV (`flux/flux_err` or `mag/mag_err`, auto-routed to the matching model!).
- **10-Class `BinML v2.2` Upgrade Path:** The completed 10-class `BinML v2.2` 3-seed ensemble (`5.04M` corpus, `3.6M` unseen stress test, 5-dataset zero-shot Roman/WFIRST validation across `149,997` star-seasons) is documented in [`docs/scientific_verification_v2.md`](scientific_verification_v2.md).

### Scientific Scope & Honest Caveats
1. **Triage and monitoring.** Use the predictions to prioritize follow-up, modeling and human review. Confirm the identification independently before acting on an alert.
2. **Simulation-trained weights & Year-1 Rubin cadence shift:** Both `BinML-LSST v2` (trained on ELAsTiCC v2 with Year-1 pre-trigger cropping & `1..5`-band dropout) and `BinML 1.0.0` (`binml-gapaware.pt`, validated on 56,975 RMDC26 events) are simulation-trained; thresholds and calibration must continue to be validated against live Rubin Year-1 alerts and real Roman Season 1 photometry (Feb–Apr 2027).
3. **Coverage.** The worker processes bounded batches on a single host. Object totals combine multiple sources and observation periods. See the [operations guide](operations_security_scaling.md) for queue monitoring and capacity estimates.

---

## 4. Complete REST API Reference (Rubin/LSST, Roman & Universal)

Most endpoints return JSON. Exports, feeds and cutouts return CSV, Atom XML or PNG. The [Swagger interface](https://www.bramhaand.com/docs) and [ReDoc reference](https://www.bramhaand.com/redoc) use the same [OpenAPI schema](https://www.bramhaand.com/openapi.json). In this release the schema’s `info.version` and the `broker_version` field on health, readiness and status responses report `2.47.1`.

### A. Core Health, Universal & Roman Endpoints (`/api/v1/*`)
| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | Fast liveness check (`status: ok`, UTC timestamp, active mode) |
| `GET /api/v1/ready` | Web and Roman database readiness. Check `/api/v1/lsst/status` separately for the Rubin worker. |
| `GET /api/v1/status` | Live health, Roman season day, `lsst_online`, model SHA-256, alert/OOD/vetting counts, verified Roman timeline, ingest latencies |
| `GET /api/v1/alerts` | Filterable Roman stream (`tier`, `label`, `vetting=UNVETTED\|VETTED`, `min_p_nonpspl`, `min_p_micro`, `search`, spherical cone `ra,dec,radius`, `sort=priority\|n_obs\|...`) |
| `GET /api/v1/alerts.csv` | Bulk Roman CSV export honoring active filters + `#` provenance headers + CSV formula-injection neutralization |
| `GET /api/v1/feeds/alerts.atom` | Native Atom 1.0 subscription feed honoring active tier, probability, and cone filters |
| `GET /api/v1/alerts/{oid}` | Event summary, 6-class probs, Energy/OOD/epistemic diagnostics, evolution, catalog matches, vetting log, Brahmaand link |
| `GET /api/v1/alerts/{oid}/lightcurve` | Dip+spike-preserving multi-band photometry (`F146`, `F087`, `F213`) |
| `GET /api/v1/alerts/{oid}/periodogram` | Generalized Lomb–Scargle periodogram, analytic Baluev 1%/0.1% FAP thresholds, and top-5 peaks |
| `GET /api/v1/alerts/{oid}/probabilities` | `ClassProb[]` (`?format=brahmaand` drop-in array) + Energy/OOD + streaming `evolution` |
| `GET /api/v1/alerts/{oid}/catalogs` | Read cached SIMBAD / AAVSO VSX / ESA Gaia DR3 cross-match records |
| `POST /api/v1/alerts/{oid}/xmatch` | Rate-limited cached cross-match against **SIMBAD TAP**, **AAVSO VSX**, and **ESA Gaia DR3 TAP** (`BINML_ADMIN_TOKEN` for live mode & `?force=true`) |
| `GET / POST /api/v1/alerts/{oid}/vetting` | Read/record collaborator dispositions + notes stamped with model SHA-256 (`BINML_ADMIN_TOKEN` guarded when set) |
| `GET /api/v1/vetting/export.csv` | Full collaborator vetting log CSV export |
| `GET /api/v1/alerts/{oid}/export.csv` | Per-star Roman photometry CSV with model provenance header |
| `POST /api/v1/replay/step` & `/reset` | Advance or reset replay season window (`BINML_ADMIN_TOKEN` guarded; `403` in live mode) |
| `GET /api/v1/snapshot/tonight-roman.json` | `Brahmaand` static/live Roman snapshot schema |
| `GET /api/v1/skymap` | Bounded sky-map payload (active/alerted stars + 2D background density grid) |
| `GET /api/v1/simulate/presets` | **14 Roman time-series presets** (10 GBTDS Galactic Bulge + 4 non-GBTDS `hltds_snia`, `hltds_tde`, `hltds_kilonova`, `hlwas_agn_drw`) |
| `POST /api/v1/simulate/preview` | Stateless 72-day multi-band simulation + BinML streaming evolution + OOD diagnostics |
| `POST /api/v1/simulate/periodogram` | Stateless Generalized Lomb–Scargle periodogram on custom/simulated arrays |
| `POST /api/v1/simulate/inject` | Inject a custom simulated star into the live replay stream (replay mode only; `BINML_ADMIN_TOKEN` guarded) |
| `POST /api/v1/classify/upload` | Stateless drag-and-drop Roman / OGLE / KMTNet / TESS CSV/TSV/ASCII light-curve classifier + 72-day evolution + OOD diagnostics |
| `POST /api/v1/classify/roman` | **Universal Roman alert classifier** across **GBTDS, HLTDS, HLWAS, GAS & Commissioning** (all 8 WFI filters `F062`–`F213`, `mag`/`flux_uJy`/`psfFlux` nJy, auto-anchored 72-d window; optional admin-guarded `save=true`) |
| `POST /api/v1/classify/alert` | **Universal survey-agnostic alert endpoint** auto-detecting and routing ANY Rubin/LSST (Fink, ANTARES v2, Rubin DIA) OR Roman (GBTDS, HLTDS, HLWAS, GAS, RAPID) alert packet (optional `survey` override; optional admin-guarded `save=true`) |

### B. Live Vera C. Rubin Observatory / LSST Endpoints (`/api/v1/lsst/*`)
| Endpoint | Purpose |
|---|---|
| `GET /api/v1/lsst/status` | Loaded model, benchmark summary, TNS matches and `alerts` fields including `last_sync_cycle`, `enrichment`, `backfill_audit`, `catalog_retries` and `catalog_review`. See `alerts.history_audit` for [historical i-band screening](../unified_streaming_plan.md#rubin-history-checks-in-v2420). Check `alerts.tns_catalog` for [local TNS catalog status](operations_security_scaling.md#local-tns-catalog). |
| `GET /api/v1/lsst/tns/candidates?limit=10&offset=0` | Earlier stored Rubin detections with one TNS object within one arcsecond. The [timing guide](../unified_streaming_plan.md#local-tns-comparisons-in-v2410) explains the comparison with report receipt. |
| `GET /api/v1/lsst/skymap` | Latest 5,000 valid positions, ordered by latest observation and then ID. The response includes the normalized prior and points with string `id`, `ra`, `dec`, `label`, `score` and `tns`. Deferred scores are null. Each prior has a 20-second server cache. |
| `GET /api/v1/lsst/alerts` | Add `compact=true` for queue fields only. Filterable live Rubin stream (`prior_mode=sky\|balanced\|plasticc`, `domain=galactic\|extragalactic`, `top_class`, `ood_only`, `tns_only`, `tag`, `search`, `sort=n_obs\|n_alerts\|latest_mjd\|top_prob\|ood\|jsd`, `limit`, `offset`) |
| `GET /api/v1/lsst/alerts.csv` | Streaming CSV export of matching live Rubin alerts (formula-injection neutralized, supports the same filters, `sort=n_obs`, `sort=n_alerts` and `offset`) |
| `GET /api/v1/lsst/alerts/{dia_object_id}` | Full 20-class `Rubin-Sky` & `Balanced` posteriors, 5-broad & 2-top marginals, 95% Mondrian conformal set, 128-D Mahalanobis + JSD OOD, and TNS/SIMBAD/VSX/Gaia metadata. Check `tns_local` for a separate positional comparison with the staged TNS catalog. |
| `GET /api/v1/lsst/alerts/{dia_object_id}/lightcurve` | Stored 6-band `ugrizy` signed DIA flux (`FLUXCAL`) + forced photometry light curve. Use `summary=true` to validate the stored curve and return only the object ID. |
| `GET /api/v1/lsst/alerts/{dia_object_id}/antares-lightcurve` | Rubin magnitudes and signed difference flux. The aligned fields flux_njy and flux_err_njy use null for limits or unavailable values. Each row includes `dia_source_id`, `is_negative` and `is_upper_limit` per point. Use `?refresh=1` to bypass the cache. |
| `GET /api/v1/lsst/alerts/{dia_object_id}/photometry.csv` | Reusable in Test & Upload. Includes signed flux, error, band, detection flag and MJD (TAI). UTC is blank outside the verified conversion range. Ordinary AB magnitude is blank for negative flux. |
| `GET /api/v1/lsst/alerts/{dia_object_id}/prob-curve` | Start at page zero. Request each non-null `next_page` as `page` with the same `revision`, then sort by zero-based `epoch`. Start over on HTTP 409. The default order starts with up to 64 consecutive epochs and a preview. Set `progressive=true` on every request for the faster dashboard order on histories longer than 120 epochs. Responses can combine cached pages from `page` to `through_page` inclusive. Always follow `next_page`. The first page includes TNS context and, in paged mode, `time_gaps` measured from the full valid history. Each gap identifies the zero-based `after_epoch` and both endpoints in UTC and MJD. Paged responses include an opaque `replay_scope` for the loaded scorer. The optional `max_points` parameter retains the earlier single-page sampling mode (3–20). |
| `GET /api/v1/lsst/alerts/{dia_object_id}/cutout` | PNG for `kind=science\|template\|difference`. Pass `dia_source_id` as an exact decimal string to select an observation. Response headers identify `X-DiaSourceId`, `X-Band`, `X-Mjd-Tai` and `X-Cutout-Kind`. An unverified match returns 404. Provider errors return 502. |
| `POST /api/v1/lsst/alerts/{dia_object_id}/xmatch` | Read current catalog results or request fresh enrichment with `?refresh=true`. Returns provider information and any catalog review flag. |
| `GET /api/v1/lsst/feeds/alerts.atom` | Rubin alert feed. |
| `GET /api/v1/lsst/simulate/presets` & `POST /api/v1/lsst/simulate/preview` | Interactive **15-preset** 6-band `ugrizy` Rubin/LSST simulator (**9 multi-season 2–3 yr** + **6 single-season**, all supporting `1–3` seasons with solar-conjunction gaps) scored live with `BinML-LSST v2` |
| `POST /api/v1/lsst/refresh` | The public **Sync** button requests a quick ANTARES poll with a 45-second cooldown. The worker retains control of both scan positions. |
| `GET /api/v1/lsst/snapshot/tonight-lsst.json` | `Brahmaand`-compatible live Rubin sky-map snapshot (`schema: brahmaand-lsst-v1`) |
| `POST /api/v1/lsst/classify/fink` | Stateless classification of a raw Fink LSST AVRO/JSON packet |
| `POST /api/v1/lsst/classify/fink-api` | Stateless classification of Fink `/sources` + `/fp` + `/objects` JSON arrays (`from_fink_lsst_api_v2` on `v2`) |
| `POST /api/v1/lsst/classify/antares` | Stateless classification of a NOIRLab ANTARES locus JSON packet |
| `POST /api/v1/lsst/classify/dia` | Stateless classification of a Rubin DP1 / Alert Packet v7+ DIA JSON (`diaSources` + `forcedSources` in `nJy`) |
| `POST /api/v1/lsst/classify/upload` | Stateless classification of user-uploaded 6-band `ugrizy` CSV/TSV/ASCII photometry (`flux`/`psfFlux` + `flux_err`, or `mag` + `mag_err`) + optional 15-D host metadata |
| `POST /api/v1/lsst/classify/fink-live/{dia_object_id}` | Fetch & classify ANY live Vera C. Rubin object from Fink on demand (`save=true` admin-guarded) |
| `POST /api/v1/lsst/classify/antares-live/{locus_id}` | For a mixed locus, returns `dia_object_ids` as strings. Repeat with `?dia_object_id=…` to classify one history. The worker alone saves mixed groups. Single-object `save=true` requires admin authorization. |
| `POST /api/v1/lsst/ingest/poll` | Admin-guarded live poll (`source: "antares" \| "fink" \| "both"`, `tags`, `per_tag`, `max_total`, `include_fp`, `skip_existing`) |

See [`deploy/brahmaand-integration.md`](../deploy/brahmaand-integration.md) for cross-project feed contracts.

---

## 5. Production Deployment on AWS Lightsail (`us-east-1`) — `www.bramhaand.com`

The production host runs two containers from `roman-binml:v2.47.1`. Nginx forwards requests to the web app on `127.0.0.1:8080`. Only `roman-binml-ingestor` schedules polling. Both use `/srv/roman-binml/data:/data`, including the existing databases and model bundles.

The host uses Docker directly. [Lightsail Compose settings](../deploy/lightsail-streaming.yml) describe the equivalent layout for recovery. The generic [Compose example](../deploy/docker-compose.yml) uses a separate volume and a Kafka-capable worker. Preserve the production mount and run only one scheduled worker. See the [operations guide](operations_security_scaling.md) for checks and rollback.

---

## 6. Relationship to All-Sky Community Brokers (ANTARES / Fink / ALeRCE / Lasair)

| Dimension | All-Sky Community Brokers (ANTARES / Fink / ALeRCE / Lasair) | Bramhaand (`www.bramhaand.com`, Powered by BinML) |
|---|---|---|
| **Primary role** | Ingest large alert streams, match catalogs and distribute science tags | Classify selected Rubin alerts from ANTARES and Fink, provide Roman replay and accept individual survey packets |
| **Infrastructure** | Distributed streaming, database and compute services | One Lightsail host with separate web and worker containers and two SQLite WAL databases |
| **Uncertainty & OOD** | Broker-specific ML scores and science filters | Calibrated dual-prior posteriors, **finite-sample 95% Mondrian conformal sets**, **128-D Mahalanobis OOD**, and **3-seed epistemic JSD** |
| **Interoperability** | Upstream alert providers & partner ecosystems | Complementary **downstream micro-broker & drop-in ONNX scorer** (`21.43 MB` LSST v2 + `2.0 MB` Roman) exposing stateless `/api/v1/classify/alert` & `/api/v1/lsst/classify/*` APIs |
