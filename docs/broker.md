# Bramhaand Multi-Survey Live Broker (`Rubin/LSST + Roman`) — Powered by BinML

**Live Dashboard:** [`https://www.bramhaand.com`](https://www.bramhaand.com) · **Broker Package:** `broker/` (`v1.5.0`, **`v4.1` Obsidian Precision UI**)

A lightweight, low-cost (**\$12/month AWS Lightsail `small_3_0`, `us-east-1`, `~115–290 MiB` combined ONNX RSS, zero PyTorch/SciPy at runtime**) co-hosted multi-survey live time-domain broker and observatory workbench serving **both** the **Vera C. Rubin Observatory / LSST** and the **Nancy Grace Roman Space Telescope** in one container:

1. **Vera C. Rubin Observatory / LSST Live Track (`BinML-LSST v2`, `/api/v1/lsst/*`):**
   - Continuously ingests and classifies live 6-band (`ugrizy`) Rubin alerts directly from **NOIRLab ANTARES v2** across both **Extragalactic** (`young_rubin_transients`, `10,000+` loci) and **Galactic** (`rubin_galactic_vsx` ~7,300 loci & `rubin_dwarf_novae` ~197 loci) streams via 24/7 cursor-tracked auto-backfill (with optional on-demand Fink LSST API endpoints).
   - Runs the 3-seed **`BinML-LSST v2`** 20-class **ELAsTiCC v2** ONNX ensemble (`21.43 MB`, splitting `uLens` into `uLens-Single` & `uLens-Binary`, 15-D strictly observation-time metadata, dual `Rubin-Sky` / `Balanced` priors, 5-broad & 2-top hierarchies, finite 95% Mondrian conformal sets, and 128-D Mahalanobis + 3-seed epistemic JSD Class-99 OOD detection). See [`docs/lsst_architecture.md`](lsst_architecture.md).
2. **Nancy Grace Roman Space Telescope Track (`GBTDS / HLTDS / HLWAS / GAS`, `/api/v1/*`):**
   - Powered by the frozen **BinML 1.0.0** gap-aware checkpoint (`binml-gapaware.pt` auto-exported to ONNX, `505,479` params, `2.0 MB`, `GAPAWARE_THRESHOLD = 0.9563422799110413`; methods paper [arXiv:2612.04300](https://arxiv.org/abs/2612.04300)) for high-cadence Galactic Bulge Time-Domain Survey (**GBTDS**) 6-class stellar monitoring (`NonPSPL`, `PSPL`, `Eruptive`, `PeriodicVar`, `LongPeriodVar`, `Flat`) + Logit Energy `OOD_NOVELTY` (`E > -5.5`).
   - Supports universal Roman alert packets across **all Roman surveys (`GBTDS`, `HLTDS`, `HLWAS`, `GAS`, Commissioning)** and all 8 WFI imaging filters (`F062`–`F213`) via `POST /api/v1/classify/roman`, plus survey-agnostic auto-routing of any Rubin/LSST or Roman packet via `POST /api/v1/classify/alert`, and **14 interactive simulator presets** (10 GBTDS Galactic Bulge + 4 non-GBTDS `HLTDS`/`HLWAS`).

---

## 1. Co-Hosted Multi-Survey Architecture & Operational Timelines

### A. Live Vera C. Rubin Observatory / LSST Stream (Active Today)
1. **NOIRLab ANTARES v2 (`broker/ingest/antares_lsst.py`):** Queries the public REST API (`https://api.antares.noirlab.edu/v2`, zero login required) across both **Extragalactic** (`young_rubin_transients`) and **Galactic** (`rubin_galactic_vsx`: `properties.survey.lsst` + `vsx` catalog; `rubin_dwarf_novae`: `properties.survey.lsst` + `dwarf_nova_outburst`) Elasticsearch streams using `offset`/`limit` pagination (up to 100 loci/page, guarded at Elasticsearch's `9,950` result window), strictly keeping Rubin/LSST (`ant_survey == 4` / `lsst_diaSource_psfFlux`) photometry even on multi-survey Galactic VSX loci. Filters `lsst_diaSource_glint_trail`, `pixelFlags_offimage`, and `pixelFlags_saturated` artifacts, converts `psfFlux` (`nJy`, AB ZP `31.4`) to exact `FLUXCAL` (ZP `27.5`), and fetches `/v2/loci/{locus_id}/catalog-matches` (`sdss_gals`, `legacy`, `glade`, `ned`, `milliquas`, `gaia_dr3_variability`, `vsx`, `tns`) concurrently (`ThreadPoolExecutor`) to populate all **15 observation-time metadata features**.
2. **Optional On-Demand Fink LSST Endpoints (`broker/ingest/fink_lsst.py`):** Kept available for explicit on-demand Rubin `diaObjectId` lookup (`POST /api/v1/lsst/classify/fink-live/{oid}`), raw Fink AVRO/JSON scoring, and Rubin 63×63 Science/Difference PNG stamp cutouts (`GET /api/v1/lsst/alerts/{oid}/cutout`).
3. **Continuous 24/7 Dual-Cursor Auto-Backfill (`broker/lsst_db.py`, `broker/api.py`):** When `BINML_LSST_AUTO_POLL_MINUTES > 0`, the FastAPI lifespan poller runs live head checks across Extragalactic + Galactic ANTARES v2 streams every cycle alongside persistent cursor-tracked backfill passes (`rich` `-properties.num_alerts` → `chron` chronological walk + dedicated `antares_gal_backfill_offset` Galactic VSX cursor in polite `25s` micro-batches up to `BINML_LSST_MAX_OBJECTS=20000`, then continuous `120s` live streaming forever). Alerts merge non-destructively by canonical Rubin `diaObjectId` inside isolated `/data/lsst_broker.db` (SQLite WAL, `2,000`-point write cap, `1 MB` zip-bomb decompression cap).

### B. Verified Roman GBTDS Schedule (STScI / IPAC / ROTAC)
| Milestone | Date | Broker Status |
|---|---|---|
| Roman launch (Falcon Heavy → Sun–Earth L2) | **August 30, 2026** | Completed |
| First commissioning images released | **December 7, 2026** | Completed |
| Routine science operations begin | **January 1, 2027** | Hook up & validate live RAPID Kafka + MAST S3 ingestors on early fields |
| **GBTDS Season 1** (first 72-day bulge season) | **February 12 – April 24, 2027** | Live bulge L2 arrives in hours–48 h; earliest RAPID/MSOS bulge streaming **~Feb 15–20, 2027** once initial L3 reference templates exist |
| **GBTDS Season 2** | **August 16 – October 27, 2027** | Full prior-season Roman baselines available from Day 0 |

### C. End-to-End Roman Data Flow
1. **Upstream DIA & Alert Stream — RAPID (Caltech/IPAC PIT):** Pulls calibrated Level-2 WFI exposures from STScI SOC (hours to ~48 h after Ka-band downlink), runs ZOGY/SFFT difference imaging + Real-Bogus **< 1 h** after L2, broadcasts a public **Apache Kafka** stream, and archives HATS-partitioned Parquet light curves at MAST.
2. **Upstream Baselines & Bulge Light Curves — IPAC SSC MSOS:** Builds **L3 supersampled reference frames**, **L4 Fiducial Catalogs** (quiescent `m_base_ref` baselines), weekly **L4 Periodic Catalogs**, and per-exposure **L4 Light Curve Catalogs** on **MAST AWS S3 (`us-east-1`)**.
3. **In-Region Broker — AWS Lightsail (`us-east-1`):** Hosting **Bramhaand** in `us-east-1` puts it in the same AWS region as MAST S3 (**\$0.00 cross-region egress fees**). The broker consumes RAPID / MAST Parquet (or causal RMDC26/synthetic replay today), updates compact per-star `IncrementalEventBins` (~3–12 KB compressed/star) in isolated `/data/roman_broker.db`, runs batched CPU ONNX inference (~2.7 ms/star), and caches on-demand **SIMBAD TAP**, **AAVSO VSX**, and **ESA Gaia DR3 TAP** cross-matches in SQLite WAL.

---

## 2. Quick Start (Local Multi-Survey Observatory Dashboard)

Install with broker and ONNX extras:
```bash
pip install -e ".[broker,onnx]"
```

### Option A: Co-Hosted Rubin/LSST + Roman Local Launch (< 3 seconds startup)
Place the exported `BinML-LSST v2` ONNX bundle in `models/lsst_v2_onnx/` (auto-discovered by `resolve_default_lsst_bundle_dir()`, preferring `v2` over `v1`; Roman works even if LSST weights are omitted) and launch:
```bash
BINML_LSST_AUTO_POLL_MINUTES=15 \
  binml-broker serve --source synthetic --n-events 120 --bootstrap-days 24 --port 8080
```
Open **http://127.0.0.1:8080**.

### Option B: Real RGES-PIT RMDC26 (GULLS) Causal 2-Day Roman Replay
Fetches stratified Season 1 events from the pinned Hugging Face revision (`binml.gulls.REVISION`), computes **strictly causal Season 0 F146 median baselines** (zero lookahead), caches them locally as Parquet, and replays Season 1 in 2-day increments:
```bash
binml-broker serve --source rmdc26 --n-events 60 --bootstrap-days 24 --port 8080
```
Use `--source hybrid` to combine real RMDC26 microlensing events with Galactic Bulge variable/eruptive/flat stars.

### Option C: Export Roman ONNX for Zero-PyTorch Deployment (`~115 MiB` Combined RSS)
```bash
pip install onnx onnxruntime
binml-broker export-onnx --weights gapaware --out deploy/binml-gapaware.onnx
binml-broker serve --weights deploy/binml-gapaware.onnx --backend onnx --port 8080
```

---

## 3. Alert Tiers, OOD Guardrails, Persistence & Reproducibility

Every run records exact scientific provenance in SQLite (`meta_state` + `ingest_runs` for Roman; `lsst_state` + bundle manifest for Rubin/LSST) and exposes it at `GET /api/v1/status` and `GET /api/v1/lsst/status`:
- **Rubin/LSST Uncertainty & Class-99 OOD (`broker/lsst_scorer.py`):** Dual Bayes prior posteriors (**`Rubin-Sky`** sky-rate prior & **`Balanced`** shape-only uniform prior), exact 5-broad & 2-top marginals, finite-sample **95% Mondrian Split Conformal** prediction sets (`0` infinite quantiles across all 20 classes), 128-D Mahalanobis distance (`threshold_95 = 0.9833`, `threshold_99 = 1.3803`), and 3-seed prior-invariant **epistemic JSD** (`is_class99_anomaly_candidate` flags `> 99%` Mahalanobis, `> 95%` Mahalanobis with `JSD >= 0.08`, or empty finite conformal sets). Also tracks live prospective **TNS spectroscopic match rates** (`prospective_tns` in `/api/v1/lsst/status`).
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

### `v4.1` Obsidian Precision Observatory UI (`broker/web/`)
- **Unified Multi-Survey Shell:** Clean `<title>Bramhaand</title>`, charcoal `#14171F` topbar with bold **BRAMHAAND** wordmark (`Powered by BinML · See Paper ↗ · See GitHub ↗`), unified topbar search pill (`Lookup ID, TNS, or RA, Dec` with `/` shortcut & coordinate cone search), public **Sync** button, **Feed** modal, and single-click navigation across **Rubin / LSST**, **Roman**, **Sky Map**, **Test & Upload**, and **API**.
- **Rubin / LSST Dossier:**
  - Streamlined triage bar: **`All Sky | Galactic | Extragalactic`** domain toggle (with live counts), **`Unusual`** OOD toggle, 20-class dropdown, and default **`sort=n_obs` ("Most observations")** keeping side-by-side equal-height queue and light curve synced (`Load next 200` / `Show all` paginated cleanly at `500`/page).
  - **In-flow Sky & Rubin Cutout Picture (`Sky | Sci | Diff`):** DESI Legacy Surveys DR10 sky photo (with CDS HiPS2FITS DESI-DR10 / DSS2 all-sky fallback) and real Vera C. Rubin Observatory Science / Difference stamps (`/api/v1/lsst/alerts/{oid}/cutout`), embedded cleanly inside the observation box (zero floating overlays), plus direct **ANTARES** locus links.
  - **Direct ANTARES Light Curve (MJD):** Plots live NOIRLab **ANTARES v2** pure-Rubin AB Magnitude + `5σ` upper-limit light curves directly on a numeric **MJD** X-axis (`From ANTARES` attribution, `Galactic / Extragalactic` pill badge, `Full history | Last 30d`, `±1σ`, bands sorted by observation count, and an icon-only **Refresh** button querying `?refresh=1`).
- **Roman Observatory (`Coming Soon`):**
  - Clean muted gray **`Coming Soon`** stage (GBTDS Season 1 opens Feb 12, 2027) with shortcuts to the **Roman Simulator** and live **Rubin / LSST Stream**; Roman toggle disabled on the Sky Map until live Roman telemetry begins.
- **Dual-Survey Event Simulator Lab & Custom Upload (`Test & Upload`):**
  - Simulate **15 Rubin / LSST 6-band `ugrizy` templates** — **9 Multi-Season (2–3 yr)** events with realistic ~180-day solar-conjunction gaps (`agn`, `slsn`, `pisn`, `tde`, `dwarf_nova`, `ulens_long`, `cepheid`, `rrl`, `eb`) and **6 Single-Season** events (`snia`, `snii`, `kn`, `ulens_single`, `ulens_binary`, `mdwarf_flare`), all supporting `1–3` observing seasons with `All | Multi-Season | Single-Season` filter tabs, shaded solar gaps, MJD axes, and quantile-spaced post-trigger probability evolution scored live by 20-class `BinML-LSST v2` — **OR 14 Roman WFI time-series families**, OR upload any Roman WFI or Rubin/LSST 6-band `ugrizy` CSV (`flux/flux_err` or `mag/mag_err`, auto-routed to the matching model!).
- **10-Class `BinML v2.2` Upgrade Path:** The completed 10-class `BinML v2.2` 3-seed ensemble (`5.04M` corpus, `3.6M` unseen stress test, 5-dataset zero-shot Roman/WFIRST validation across `149,997` star-seasons) is documented in [`docs/scientific_verification_v2.md`](scientific_verification_v2.md).

### Scientific Scope & Honest Caveats
1. **Triage & monitoring, not autonomous rapid follow-up triggering:** Use outputs to prioritise spectroscopic follow-up, modelling, and human vetting rather than autonomous discovery triggers.
2. **Simulation-trained weights & Year-1 Rubin cadence shift:** Both `BinML-LSST v2` (trained on ELAsTiCC v2 with Year-1 pre-trigger cropping & `1..5`-band dropout) and `BinML 1.0.0` (`binml-gapaware.pt`, validated on 56,975 RMDC26 events) are simulation-trained; thresholds and calibration must continue to be validated against live Rubin Year-1 alerts and real Roman Season 1 photometry (Feb–Apr 2027).
3. **Scale boundary:** A single \$12/mo Lightsail `small_3_0` container handles `10k–100k` actively monitored stars cleanly (`~115 MiB` combined ONNX RSS, `< 5%` of 60 GB SSD). For full survey catalogs (`10M–200M` stars), consume pre-filtered alert streams (ANTARES / Fink / RAPID Kafka) upstream.

---

## 4. Complete REST API Reference (Rubin/LSST, Roman & Universal)

All endpoints return JSON (or CSV/Atom XML) with CORS enabled, security headers, and interactive Swagger docs at `/docs`.

### A. Core Health, Universal & Roman Endpoints (`/api/v1/*`)
| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | Fast liveness check (`status: ok`, UTC timestamp, active mode) |
| `GET /api/v1/ready` | Production readiness probe (SQLite WAL health, DB size, free disk GB, last ingest UTC; HTTP `503` when degraded) |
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
| `GET /api/v1/lsst/status` | ONNX ensemble provenance (`v2` 20-class ELAsTiCC v2 or `v1` 14-class), benchmark summary, live object counts, prospective TNS spectroscopic match summary |
| `GET /api/v1/lsst/alerts` | Filterable live Rubin stream (`prior_mode=sky\|balanced\|plasticc`, `domain=galactic\|extragalactic`, `top_class`, `ood_only`, `tns_only`, `tag`, `search`, `sort=n_obs\|latest_mjd\|top_prob\|ood\|jsd`, `limit`, `offset`) |
| `GET /api/v1/lsst/alerts.csv` | Streaming CSV export of matching live Rubin alerts (formula-injection neutralized, supports `domain` and `sort=n_obs`) |
| `GET /api/v1/lsst/alerts/{dia_object_id}` | Full 20-class `Rubin-Sky` & `Balanced` posteriors, 5-broad & 2-top marginals, 95% Mondrian conformal set, 128-D Mahalanobis + JSD OOD, and TNS/SIMBAD/VSX/Gaia metadata |
| `GET /api/v1/lsst/alerts/{dia_object_id}/lightcurve` | Stored 6-band `ugrizy` signed DIA flux (`FLUXCAL`) + forced photometry light curve |
| `GET /api/v1/lsst/alerts/{dia_object_id}/antares-lightcurve` | Live NOIRLab ANTARES v2 pure-Rubin apparent AB magnitude + `5σ` upper-limit light curve (`?refresh=1` bypasses server cache; auto-resolves ANTARES locus ID via cone lookup) |
| `GET /api/v1/lsst/alerts/{dia_object_id}/cutout` | Cached Vera C. Rubin Observatory 63×63 PNG cutout stamp (`?kind=science\|template\|difference`) |
| `GET /api/v1/lsst/simulate/presets` & `POST /api/v1/lsst/simulate/preview` | Interactive **15-preset** 6-band `ugrizy` Rubin/LSST simulator (**9 multi-season 2–3 yr** + **6 single-season**, all supporting `1–3` seasons with solar-conjunction gaps) scored live with `BinML-LSST v2` |
| `POST /api/v1/lsst/refresh` | Public coalesced live-head sync endpoint (45s cooldown, zero admin prompt) powering the header **Sync** button |
| `GET /api/v1/lsst/snapshot/tonight-lsst.json` | `Brahmaand`-compatible live Rubin sky-map snapshot (`schema: brahmaand-lsst-v1`) |
| `POST /api/v1/lsst/classify/fink` | Stateless classification of a raw Fink LSST AVRO/JSON packet |
| `POST /api/v1/lsst/classify/fink-api` | Stateless classification of Fink `/sources` + `/fp` + `/objects` JSON arrays (`from_fink_lsst_api_v2` on `v2`) |
| `POST /api/v1/lsst/classify/antares` | Stateless classification of a NOIRLab ANTARES locus JSON packet |
| `POST /api/v1/lsst/classify/dia` | Stateless classification of a Rubin DP1 / Alert Packet v7+ DIA JSON (`diaSources` + `forcedSources` in `nJy`) |
| `POST /api/v1/lsst/classify/upload` | Stateless classification of user-uploaded 6-band `ugrizy` CSV/TSV/ASCII photometry (`flux`/`psfFlux` + `flux_err`, or `mag` + `mag_err`) + optional 15-D host metadata |
| `POST /api/v1/lsst/classify/fink-live/{dia_object_id}` | Fetch & classify ANY live Vera C. Rubin object from Fink on demand (`save=true` admin-guarded) |
| `POST /api/v1/lsst/classify/antares-live/{locus_id}` | Fetch & classify ANY live Vera C. Rubin locus from NOIRLab ANTARES v2 on demand (`save=true` admin-guarded) |
| `POST /api/v1/lsst/ingest/poll` | Admin-guarded live poll (`source: "antares" \| "fink" \| "both"`, `tags`, `per_tag`, `max_total`, `include_fp`, `skip_existing`) |

See [`deploy/brahmaand-integration.md`](../deploy/brahmaand-integration.md) for cross-project feed contracts.

---

## 5. Production Deployment on AWS Lightsail (`us-east-1`) — `www.bramhaand.com`

**Bramhaand** co-hosts both Rubin/LSST (`BinML-LSST v2` 3-seed ONNX, `21.43 MB`) and Roman (`binml-gapaware.onnx`, `2.0 MB`) inside a **single \$12/mo AWS Lightsail `small_3_0`** container (2 vCPU, 2 GB RAM, 60 GB SSD, `us-east-1`) at **`~115 MiB` combined ONNX RSS** (zero PyTorch, zero SciPy at runtime, `intra_op_num_threads=1`, `enable_cpu_mem_arena=False`):

1. Provision a **\$12/mo (`small_3_0`, 2 GB RAM)** Lightsail instance in **`us-east-1`** (same region as MAST Roman S3; [`deploy/aws_launch_lightsail_broker.sh`](../deploy/aws_launch_lightsail_broker.sh)).
2. Point DNS `A` records for **`www.bramhaand.com`** and **`bramhaand.com`** (plus optional `roman.bramhaand.com` alias) to your Lightsail static IP.
3. Upload the exported 3-seed `BinML-LSST v2` ONNX bundle into `/srv/roman-binml/data/lsst_v2_onnx/` and leave `BINML_LSST_ONNX_DIR` unset (so the broker automatically prefers `lsst_v2_onnx` over `lsst_v1_onnx`).
4. Launch the 2-stage zero-PyTorch container (`deploy/Dockerfile`, `deploy/docker-compose.yml`):
   ```bash
   cd deploy && docker compose up -d --build
   ```
5. Enable HTTPS with Nginx (`deploy/nginx-roman.bramhaand.com.conf` + `certbot --nginx -d www.bramhaand.com -d bramhaand.com`) or `deploy/Caddyfile`.
6. For full `v2` ONNX deployment commands, see [`docs/lsst_architecture.md`](lsst_architecture.md#5-co-hosted-online-production-deployment-wwwbramhaandcom-0-extra-cost); for full production security hardening (Breaker #12, Nginx+FastAPI rate limits, Cloudflare WAF/caching), exact monthly cost ledger, and 4-tier scaling, see [`docs/operations_security_scaling.md`](operations_security_scaling.md).

---

## 6. Relationship to All-Sky Community Brokers (ANTARES / Fink / ALeRCE / Lasair)

| Dimension | All-Sky Community Brokers (ANTARES / Fink / ALeRCE / Lasair) | Bramhaand (`www.bramhaand.com`, Powered by BinML) |
|---|---|---|
| **Primary role** | Ingest full 10M+ nightly Rubin/ZTF Kafka alert firehose, cross-match TB-scale catalogs, broadcast filtered science tags | Ultra-light **multi-survey deep-learning classifier & observatory workbench**: consumes **NOIRLab ANTARES v2 + Fink LSST** (Rubin 20-class ELAsTiCC v2 + `uLens-Single`/`uLens-Binary` + Class-99 OOD) **and** **RAPID/MAST** (Roman 6-class Galactic Bulge + universal GBTDS/HLTDS/HLWAS/GAS) |
| **Infrastructure cost** | Multi-node Kafka + Cassandra/Mongo/HBase + Spark/GPU clusters | Single **\$12/mo AWS Lightsail (`small_3_0`, `us-east-1`)** + isolated SQLite WAL DBs + `~115 MiB` combined ONNX RSS (zero PyTorch) |
| **Uncertainty & OOD** | Broker-specific ML scores and science filters | Calibrated dual-prior posteriors, **finite-sample 95% Mondrian conformal sets**, **128-D Mahalanobis OOD**, and **3-seed epistemic JSD** |
| **Interoperability** | Upstream alert providers & partner ecosystems | Complementary **downstream micro-broker & drop-in ONNX scorer** (`21.43 MB` LSST v2 + `2.0 MB` Roman) exposing stateless `/api/v1/classify/alert` & `/api/v1/lsst/classify/*` APIs |
