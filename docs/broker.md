# Roman·BinML Galactic Bulge Time-Domain Broker (`v1.5.0`)

A lightweight, low-cost (**\$12–\$24/month AWS Lightsail `us-east-1`**) live stellar monitoring broker and observatory dashboard powered by the frozen **BinML 1.0.0** gap-aware checkpoint (`binml-gapaware.pt`, 505,479 parameters, 2.0 MB; methods paper: [arXiv:2612.04300](https://arxiv.org/abs/2612.04300)).

Unlike extragalactic optical alert brokers tuned for supernovae or sparse nightly surveys, **Roman·BinML** is built specifically for **high-cadence Galactic Bulge stellar time-domain monitoring** in Roman's Galactic Bulge Time-Domain Survey (**GBTDS**) — tracking **all six stellar classes** simultaneously as each 72-day season unfolds in ~2-day telemetry updates:

- **`NonPSPL`** — binary & planetary microlensing anomalies (caustic crossings, perturbations)
- **`PSPL`** — single-lens microlensing events
- **`Eruptive`** — dwarf novae, cataclysmic variables, and Be star outbursts
- **`PeriodicVar`** — short-period variables (RR Lyrae, eclipsing binaries, δ Scuti)
- **`LongPeriodVar`** — Miras, semiregulars, and OSARGs
- **`Flat`** — quiescent baseline stars

---

## 1. Operational Data-Arrival Architecture & Verified Roman Timeline

### Verified Roman GBTDS Schedule (STScI / IPAC / ROTAC)
| Milestone | Date | Broker Status |
|---|---|---|
| Roman launch (Falcon Heavy → Sun–Earth L2) | **August 30, 2026** | Completed |
| First commissioning images released | **December 7, 2026** | Completed |
| Routine science operations begin | **January 1, 2027** | Hook up & validate live RAPID Kafka + MAST S3 ingestors on early fields |
| **GBTDS Season 1** (first 72-day bulge season) | **February 12 – April 24, 2027** | Live bulge L2 arrives in hours–48 h; earliest RAPID/MSOS bulge streaming **~Feb 15–20, 2027** once initial L3 reference templates exist |
| **GBTDS Season 2** | **August 16 – October 27, 2027** | Full prior-season Roman baselines available from Day 0 |

### End-to-End Data Flow
1. **Upstream DIA & Alert Stream — RAPID (Caltech/IPAC PIT):** Pulls calibrated Level-2 WFI exposures from STScI SOC (hours to ~48 h after Ka-band downlink), runs ZOGY/SFFT difference imaging + Real-Bogus **< 1 h** after L2, broadcasts a public **Apache Kafka** stream (Rubin/ZTF-like schema), and archives HATS-partitioned Parquet light curves at MAST.
2. **Upstream Baselines & Bulge Light Curves — IPAC SSC MSOS:** Builds **L3 supersampled reference frames**, **L4 Fiducial Catalogs** (quiescent `m_base_ref` baselines), weekly **L4 Periodic Catalogs**, and per-exposure **L4 Light Curve Catalogs** on **MAST AWS S3 (`us-east-1`)**.
3. **In-Region Broker — AWS Lightsail (`us-east-1`):** Hosting this broker in `us-east-1` puts it in the same AWS region as MAST S3 (**zero cross-region egress fees**). The broker does **not** redo difference imaging; it consumes RAPID / MAST Parquet (or RMDC26 replay today), updates compact per-star `IncrementalEventBins` (~3–12 KB compressed/star), runs batched CPU / ONNX inference (~2.7 ms/star), and caches on-demand **SIMBAD TAP**, **AAVSO VSX**, and **ESA Gaia DR3 TAP** cross-matches in SQLite (WAL).

---

## 2. Quick Start (Local Observatory Dashboard)

Install with broker extras:
```bash
pip install -e ".[broker]"
```

### Option A: Offline 6-Class Galactic Bulge 2-Day Replay (< 2 seconds startup)
Exercises all 6 stellar classes (`NonPSPL`, `PSPL`, `Eruptive`, `PeriodicVar`, `LongPeriodVar`, `Flat`) across the 6 real Roman WFI Galactic Bulge fields with 12.1-min F146 cadence, 6-h F087/F213 colour visits, and ~6.2-h intra-season pauses:
```bash
binml-broker serve --source synthetic --n-events 120 --bootstrap-days 24 --port 8080
```
Open **http://127.0.0.1:8080**.

### Option B: Real RGES-PIT RMDC26 (GULLS) Causal 2-Day Replay
Fetches stratified Season 1 events from the pinned Hugging Face revision (`binml.gulls.REVISION`), computes **strictly causal Season 0 F146 median baselines** (zero lookahead, never using catalogue `t0`/`tE` or Season 1+ future data), caches them locally as Parquet, and replays Season 1 in 2-day increments:
```bash
binml-broker serve --source rmdc26 --n-events 60 --bootstrap-days 24 --port 8080
```
Use `--source hybrid` to combine real RMDC26 microlensing events with Galactic Bulge variable/eruptive/flat stars.

### Option C: Export ONNX for Ultra-Low-RAM Deployment (~180 MB RSS, Zero PyTorch)
```bash
pip install onnx onnxruntime
binml-broker export-onnx --weights gapaware --out deploy/binml-gapaware.onnx
binml-broker serve --weights deploy/binml-gapaware.onnx --backend onnx --port 8080
```

---

## 3. Alert Tiers, OOD Guardrails, Persistence & Reproducibility

Every run records exact scientific provenance in SQLite (`meta_state` + `ingest_runs`) and exposes it at `GET /api/v1/status`:
- **Model & Weights SHA-256:** `binml-gapaware.pt` (`GAPAWARE_THRESHOLD = 0.9563422799110413`, chosen at 90% purity on gapped simulated seasons), with optional **3-seed ensemble** (`--weights gapaware_ensemble` reporting `epistemic_std`) and optional **Temperature + Prior-Bias** calibration (`BINML_BROKER_CAL_TEMP` / `BINML_BROKER_CAL_BIAS`).
- **Time-Gated Persistence Rule:** Promoting an event to `ANOMALY_CONFIRMED` requires **2 consecutive updates spaced ≥ 1.5 days apart** (`persistence_required = 2`, `min_persistence_gap_days = 1.5`) above `GAPAWARE_THRESHOLD`, preventing rapid 12-minute Kafka re-deliveries from double-confirming a single transient spike.
- **Logit Energy OOD & Faintness Guardrails:** Out-of-distribution bulge transients (such as impulsive M-dwarf flares with Logit Energy $E(x) > -5.5$) are automatically routed to **`OOD_NOVELTY`** instead of falsely triggering planetary microlensing alerts; faint low-SNR stars (`m_base_ref > 24.5`) are capped at `WATCH` with tag `faint_source_caution`.
- **All-Star Alert Tiers (`broker/alerts.py`):**
  - `ANOMALY_CONFIRMED`: `P(NonPSPL) >= 0.9563` for ≥ 2 time-gated updates (≥ 1.5 d apart)
  - `ANOMALY_CANDIDATE`: 1st crossing of `0.9563`, or `P(NonPSPL) >= 0.65` with rising `ΔP >= +0.15`
  - `OOD_NOVELTY`: active non-Flat star with Logit Energy `E(x) > -5.5` (e.g. impulsive M-dwarf flares, unmodeled rapid events)
  - `ERUPTIVE_OUTBURST`: `P(Eruptive) >= 0.85` (dwarf novae, Be outbursts)
  - `MICROLENSING`: `P(PSPL) + P(NonPSPL) >= 0.80` (persisted or `>= 0.90`)
  - `VARIABLE_ACTIVE`: `max(P(PeriodicVar), P(LongPeriodVar)) >= 0.85`
  - `WATCH`: elevated activity or faint low-SNR guard (`m_base_ref > 24.5`)
- **100k-Star Storage & Streaming Scale:** Light curves are stored as compact dip+spike-preserving zlib columnar blobs (`lc_blobs`, preserving both narrow transit dips and caustic spikes) with automatic `bin_state` reconstruction fallback, streamed in 256-star micro-batches (< 80 MB peak RAM), and served via per-thread read-only SQLite WAL connections.
- **Causal Baseline Updates:** During GBTDS Season 1 (when no prior Roman season exists yet), `IncrementalEventBins.shift_baseline()` updates a star's `m_base_ref` in $O(1)$ whenever IPAC MSOS refines its L4 Fiducial Catalog, without re-reading raw epochs.

### Scientific Workbench & Collaborator Tools
- **Observatory Photometry Inspector:** Toggle **`Δmag Aligned | Raw AB Mag`** (aligning reddened `F087`/`F213` onto `Δm=0` so 0.03-mag transits stand out), clickable `F146/F087/F213` band toggles, **`±1σ` error bars**, shaded ~6.2 h Roman observing pauses, bidirectional LC ↔ Evolution zoom sync, and linear (overshoot-free) probability trajectories.
- **Generalized Lomb–Scargle Periodogram + 2-Cycle Phase Fold:** Pure-NumPy floating-mean GLS periodogram with analytic Baluev 1% / 0.1% FAP thresholds, clickable top-5 peaks, 30-bin phase-averaged curve, and `×½` / `×2` harmonic folding controls.
- **Event Simulator Lab + Custom CSV / ASCII Light-Curve Upload:** Simulate 10 Roman GBTDS families (transits, binary/planetary caustics, FFPs, M-dwarf flares, dwarf novae, eclipsing binaries, RR Lyrae, Miras, PSPL, Flat) OR drag-and-drop any Roman / OGLE / KMTNet / TESS CSV/TSV/ASCII light curve for instant stateless classification (`POST /api/v1/classify/upload`).
- **Collaborator Vetting Log & Atom/RSS Subscriptions:** 1-click disposition pills (`FOLLOW_UP`, `CONFIRMED_PLANET`, `BINARY_LENS`, `CONFIRMED_PSPL`, `TRANSIT_CAND`, `KNOWN_VARIABLE`, `ARTIFACT`) stamped with reviewer handle and model SHA-256 (`GET /api/v1/vetting/export.csv`), plus filterable **Atom/RSS alert feeds** (`GET /api/v1/feeds/alerts.atom`).
- **10-Class `BinML v2` Upgrade Path:** See [`docs/aws_v2_credits_plan.md`](aws_v2_credits_plan.md) for the AWS Spot CPU + Modal/GPU training pipeline (`pipeline/v2/`) upgrading to 10 audited Galactic Bulge classes (`Transit`, `StellarFlare`, `FFP`, `EclipsingBinary`, `IN_CH=9`) ahead of GBTDS Season 1, and [`docs/scientific_verification_v2.md`](scientific_verification_v2.md) for the complete peer-reviewed literature references, empirical audit logs, visual light-curve checks, and reproducible verification commands.

### Scientific Scope & Honest Caveats
1. **Triage & monitoring, not autonomous rapid follow-up triggering:** Given Roman's ~2-day L2 downlink/calibration cadence plus BinML's measured conditional onset latency (~+5 days in simulation), use outputs to prioritise modelling, catalog vetting, and stellar monitoring.
2. **Simulation-trained weights:** The released `gapaware` checkpoint is trained on synthetic curves + RMDC26 pauses and validated on 56,975 RMDC26 events; operating thresholds and calibration must be verified against real Roman Season 1 photometry in Feb–Apr 2027.
3. **Scale boundary:** A single \$12–\$24/mo Lightsail box handles **~10k–100k actively monitored/pre-filtered bulge stars** cleanly (~1.2–2.5 GB SQLite WAL + bin state, ~4.5 min ONNX CPU batch scoring at 100k stars). For the full ~100M–200M Roman bulge stellar catalog, rely on RAPID's Kafka stream or an upstream flux-excursion filter to select active candidates before scoring.

---

## 4. Collaborator REST API & `Brahmaand` Integration

All endpoints return JSON (or CSV) with CORS enabled and interactive Swagger docs at `/docs`:

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | Fast liveness check (`status: ok`, UTC timestamp, active mode) |
| `GET /api/v1/ready` | Production readiness probe (SQLite WAL size, DB health, free disk GB, last ingest UTC; HTTP `503` when degraded) |
| `GET /api/v1/status` | Live health, season day, model SHA-256, alert/OOD/vetting counts, verified Roman timeline, ingest latencies |
| `GET /api/v1/alerts` | Filterable stream (`tier`, `label`, `vetting=UNVETTED\|VETTED`, `min_p_nonpspl`, `search`, spherical cone `ra,dec,radius`, `sort`) |
| `GET /api/v1/alerts.csv` | Bulk CSV export honoring active search/cone/sort filters + `#` provenance headers + formula-injection neutralization |
| `GET /api/v1/feeds/alerts.atom` | Native Atom/RSS subscription feed honoring active tier, probability, and cone filters |
| `GET /api/v1/alerts/{oid}` | Event summary, 6-class probs, Energy/OOD/epistemic diagnostics, evolution, catalog matches, vetting log, Brahmaand link |
| `GET /api/v1/alerts/{oid}/lightcurve` | Dip+spike-preserving multi-band photometry (`F146`, `F087`, `F213`) in native & `Brahmaand` schemas |
| `GET /api/v1/alerts/{oid}/periodogram` | Generalized Lomb–Scargle periodogram, analytic Baluev 1%/0.1% FAP thresholds, and top-5 peaks |
| `GET /api/v1/alerts/{oid}/probabilities` | `ClassProb[]` (`?format=brahmaand` drop-in array) + Energy/OOD + streaming `evolution` |
| `GET /api/v1/alerts/{oid}/catalogs` | Read cached SIMBAD / AAVSO VSX / ESA Gaia DR3 cross-match records for an event |
| `POST /api/v1/alerts/{oid}/xmatch` | Rate-limited cached cross-match against **SIMBAD TAP**, **AAVSO VSX**, and **ESA Gaia DR3 TAP** (`BINML_ADMIN_TOKEN` for live mode & `?force=true`) |
| `POST /api/v1/replay/step` & `/reset` | Advance or reset replay season window (`BINML_ADMIN_TOKEN` guarded; `403` in live mode) |
| `GET / POST /api/v1/alerts/{oid}/vetting` | Read/record collaborator dispositions + notes stamped with model SHA-256 (`BINML_ADMIN_TOKEN` guarded when set) |
| `GET /api/v1/vetting/export.csv` | Full collaborator vetting log CSV export |
| `GET /api/v1/alerts/{oid}/export.csv` | Per-star photometry CSV with model provenance header |
| `GET /api/v1/snapshot/tonight-roman.json` | Exact `kunalb541/Brahmaand` static snapshot schema |
| `GET /api/v1/skymap` | Bounded sky-map payload (active/alerted stars + 2D background density grid at 10k–100k star scale) |
| `GET /api/v1/simulate/presets` | 10 Roman GBTDS time-series event templates (transits, planetary caustics, FFPs, M-dwarf flares, dwarf novae, EBs, RR Lyrae, Miras, PSPL, Flat) |
| `POST /api/v1/simulate/preview` | Stateless 72-day multi-band simulation + BinML streaming evolution + OOD diagnostics |
| `POST /api/v1/simulate/periodogram` | Stateless Generalized Lomb–Scargle periodogram on custom/simulated arrays |
| `POST /api/v1/classify/upload` | Stateless drag-and-drop CSV/TSV/ASCII light-curve classifier + 72-day evolution + OOD diagnostics |
| `POST /api/v1/simulate/inject` | Inject a custom simulated star into the live replay stream (replay mode only; `BINML_ADMIN_TOKEN` guarded) |

See [`deploy/brahmaand-integration.md`](../deploy/brahmaand-integration.md) for the exact 4-file patch connecting `roman.bramhaand.com` to `kunalb541/Brahmaand`.

---

## 5. Deploying on AWS Lightsail (`us-east-1`) + `roman.bramhaand.com`

1. Provision a **\$12/mo (`small_3_0`, 2 GB RAM) or \$24/mo (`medium_3_0`, 4 GB RAM) Lightsail** instance in **`us-east-1`** (same region as MAST Roman S3).
2. Point DNS `A` record for **`roman.bramhaand.com`** to your Lightsail static IP (leaves your existing `bramhaand.com` service completely untouched).
3. Launch the container:
   ```bash
   cd deploy && docker compose up -d --build
   ```
4. Enable HTTPS using your existing Nginx stack (`deploy/nginx-roman.bramhaand.com.conf` + `certbot --nginx -d roman.bramhaand.com`) or `deploy/Caddyfile`.
5. For scheduled 48-hour batch updates in bare-metal/systemd deployments, enable `deploy/roman-broker-ingest.timer`.
6. For full production security hardening, Cloudflare WAF/caching, exact Lightsail/S3 cost breakdown (`\$12.43/mo` in `us-east-1`), 4-tier scaling (`1k → 200M` stars), and the 30-day public launch checklist, see [`docs/operations_security_scaling.md`](operations_security_scaling.md).

---

## 6. Comparison with All-Sky Community Brokers (ANTARES / Fink / ALeRCE / Arandu)

| Dimension | All-Sky Brokers (ANTARES / Fink / ALeRCE / Arandu) | Roman·BinML Broker |
|---|---|---|
| **Primary domain** | 10M+ nightly optical/IR alerts (SNe, TDEs, AGN, asteroids, general variables) | Dedicated **12.1-min Roman Galactic Bulge 6-class stellar monitoring** (`NonPSPL`, `PSPL`, `Eruptive`, `PeriodicVar`, `LongPeriodVar`, `Flat`) |
| **Infrastructure cost** | Multi-node Kafka + Cassandra/Mongo + Spark/GPU clusters | Single **\$12–\$24/mo AWS Lightsail (`us-east-1`)** + SQLite WAL + 2 MB ONNX model |
| **Catalog matching** | Multi-TB local catalog mirrors | $0/mo on-demand cached **SIMBAD + AAVSO VSX + Gaia DR3** TAP queries for active stars |
| **Relationship** | Full all-sky broker ecosystems | Complementary **domain micro-broker**: consumes RAPID/MAST upstream and can also be plugged *into* ANTARES / Fink / Arandu as a 2 MB ONNX classifier module |
