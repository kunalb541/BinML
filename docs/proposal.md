# Roman·BinML: A Lightweight, Open 6-Class Galactic Bulge Time-Domain Broker for the Nancy Grace Roman Space Telescope

**Live Service Target:** `roman.bramhaand.com` · **Codebase:** `kunalb541/BinML` · **Methods Paper:** [arXiv:2612.04300](https://arxiv.org/abs/2612.04300) · **Operating Footprint:** \$12–\$24/month (AWS Lightsail `us-east-1`)

> *Note: For the complete v1.5 API surface (including `OOD_NOVELTY`, GLS periodograms, CSV upload, collaborator vetting, and Atom feeds), security/scaling runbook, and next-generation 10-class `BinML v2` roadmap, see [`docs/broker.md`](broker.md), [`docs/operations_security_scaling.md`](operations_security_scaling.md), and [`docs/scientific_verification_v2.md`](scientific_verification_v2.md).*

---

## Executive Summary

**Roman·BinML** is an open-source, ultra-low-cost time-domain broker and observatory dashboard built specifically for high-cadence stellar monitoring in the Nancy Grace Roman Space Telescope's **Galactic Bulge Time-Domain Survey (GBTDS)**. Rather than duplicating multi-node extragalactic broker infrastructure or redoing difference-image analysis (DIA), Roman·BinML runs in-region alongside MAST Roman data (`us-east-1`), ingests upstream **RAPID** alerts and **IPAC MSOS** light curves in ~2-day updates, and classifies active bulge stars across **six simultaneous stellar classes** (`NonPSPL`, `PSPL`, `Eruptive`, `PeriodicVar`, `LongPeriodVar`, `Flat`) using a 2.0 MB gap-aware neural classifier (**BinMLv5**). The full stack—causal 2-day streaming ingestion, SQLite state, REST/CSV API, catalog cross-matching, and web dashboard—is operational today on causal RMDC26 and 6-class bulge replay.

---

## 1. The Gap in the Roman Broker Ecosystem

Existing time-domain infrastructure leaves a clear operational gap for live, multi-class Galactic Bulge monitoring:

- **All-sky community brokers (ANTARES, Fink, ALeRCE)** are engineered around 10M+ nightly sparse optical alerts (supernovae, TDEs, AGN, solar-system objects) backed by multi-node Kafka, Cassandra/MongoDB, and Spark/GPU clusters.
- **Roman upstream & general transient services:** **RAPID** (Caltech/IPAC PIT) produces Roman DIA alerts (< 1 h after calibrated L2 arrival) and HATS-partitioned Parquet archives; **Arandu** serves as a general infrared transient broker; **IPAC SSC MSOS** runs batch bulge pipelines (L3 supersampled references, L4 Fiducial, Periodic, and Light Curve Catalogs).
- **Ground-based microlensing portals (OGLE EWS, KMTNet)** focus on ground-based microlensing alerts rather than simultaneous space-based 6-class stellar variability in Roman's `F146`/`F087`/`F213` filters.

No open, lightweight, high-cadence **6-class Galactic Bulge stellar monitor** exists to continuously triage **single-lens microlensing (`PSPL`)**, **binary/planetary anomalies (`NonPSPL`)**, **eruptive outbursts (`Eruptive`: dwarf novae, CVs, Be stars)**, **short-period variables (`PeriodicVar`: RR Lyrae, eclipsing binaries, δ Scuti)**, **long-period variables (`LongPeriodVar`: Miras, semiregulars, OSARGs)**, and **quiescent baselines (`Flat`)** as each 72-day GBTDS season unfolds.

---

## 2. Technical Design & Why It Costs \$12–\$24/Month

Roman·BinML achieves survey-relevant triage on a single **\$12/mo (`small_3_0`, 2 GB RAM)** or **\$24/mo (`medium_3_0`, 4 GB RAM)** AWS Lightsail node in **`us-east-1`** through four architectural choices:

1. **Zero DIA Duplication & Zero Egress:** Co-locating in `us-east-1` with **MAST AWS S3** eliminates cross-region egress fees. The broker consumes upstream **RAPID Kafka** alerts and **MSOS L4 Parquet / Fiducial catalogs** directly rather than reprocessing raw pixels.
2. **2.0 MB Gap-Aware Model & Compact Incremental State:** Inference uses the **505,479-parameter `BinMLv5` gap-aware checkpoint** (`binml-gapaware.pt` or **ONNX Runtime CPU** at ~180 MB RSS with zero PyTorch runtime, ~2.7 ms/star). A convolutional stem feeds a 4-block pre-norm transformer (`156 tokens × 5 channels`), reserving **non-learned min/max pooling carry lanes** so narrow caustic spikes survive downsampling by construction. Per-star light-curve state is stored in SQLite (WAL) as zlib-compressed `IncrementalEventBins` (~3–12 KB/star), supporting ~2-day L2 cadence appends and $O(1)$ Season-1 baseline (`m_base_ref`) updates via `shift_baseline()` whenever MSOS refines its L4 Fiducial Catalog.
3. **Calibrated Triage & \$0/Month Cross-Matching:** `ANOMALY_CONFIRMED` alerts require `P(NonPSPL) >= 0.9563` (`GAPAWARE_THRESHOLD = 0.956342`, set at 90% purity on gapped simulated seasons) sustained across **2 consecutive 2-day updates** (`persistence_required = 2`), alongside tiered triggers (`ANOMALY_CANDIDATE`, `ERUPTIVE_OUTBURST`, `MICROLENSING`, `VARIABLE_ACTIVE`, `WATCH`). Instead of multi-TB local catalog mirrors, active candidates trigger rate-limited, SQLite-cached **SIMBAD TAP**, **AAVSO VSX**, and **ESA Gaia DR3 TAP** queries at \$0/month.
4. **Open API, Provenance & Ecosystem Interoperability:** Every run logs exact weights SHA-256 and ingest latencies (`GET /api/v1/status`). Open CORS JSON/CSV endpoints (`/api/v1/alerts`, `/api/v1/alerts.csv`, `/api/v1/skymap`, `/api/v1/snapshot/tonight-roman.json`, Swagger at `/docs`) power both the standalone Observatory Dashboard and native **`Brahmaand`** (`kunalb541/Brahmaand`) integration. The 2 MB ONNX classifier is equally pluggable as a lightweight module inside **ANTARES, Fink, or Arandu**.

---

## 3. Verified Mission Timeline & Current Readiness

| Milestone | Date (STScI / IPAC / ROTAC) | Roman·BinML Status |
|---|---|---|
| Roman Launch (Falcon Heavy → L2) | **August 30, 2026** | Completed |
| First Commissioning Images Released | **December 7, 2026** | Completed |
| Routine Science Operations Begin | **January 1, 2027** | Hook up & validate live RAPID Kafka + MAST S3 ingestors on early fields |
| **GBTDS Season 1** (72-day bulge run) | **February 12 – April 24, 2027** | Live L2 arrives in hours–48 h; initial RAPID/MSOS streaming **~Feb 15–20, 2027** after L3 references form |
| **GBTDS Season 2** (72-day bulge run) | **August 16 – October 27, 2027** | Full prior-season Roman baselines available from Day 0 |

**Ready Today:** `binml-broker` runs end-to-end locally and in Docker on (i) **causal 2-day RGES-PIT RMDC26 (GULLS) replay** using strictly causal Season-0 `F146` median baselines with zero lookahead, and (ii) **6-class Galactic Bulge synthetic/hybrid replay** across all six WFI bulge fields.

---

## 4. Scientific Scope, Honest Limitations & Call for Collaborators

- **Triage and Monitoring, Not Sub-Hour Triggering:** Roman's ~2-day L2 downlink/calibration cadence and BinML's measured conditional onset latency (+5.0-day median in simulation) position this broker for modelling prioritization, catalog vetting, and stellar variability monitoring—not autonomous sub-hour follow-up triggering.
- **Simulation-Trained Weights Requiring Season-1 Calibration:** `binml-gapaware.pt` was trained on synthetic multi-band light curves (legacy Cycle-7-inspired 15-min `F146` / 6-h colour base cadence with imposed RMDC26 pauses) and validated on 56,975 RMDC26 events. Operating thresholds (`0.9563`) and class calibration must be empirically verified against real Season-1 Roman GBTDS photometry (~12-min `F146`, 66-s exposures) in February–April 2027.
- **Scale Boundary:** One \$12–\$24/month Lightsail instance cleanly sustains **~10k–100k pre-filtered active bulge stars** (~1.2–2.5 GB SQLite WAL + bin state, ~4.5 min ONNX CPU batch scoring at 100k stars), relying on RAPID's Kafka stream or an upstream flux-excursion filter to pre-select active targets from the ~100M–200M Roman bulge catalog.

**Call for Collaborators:** We welcome partnerships with **RGES-PIT**, **RAPID**, **Arandu**, and **Galactic Bulge stellar-variability teams** ahead of GBTDS Season 1 on: (1) validating live RAPID Kafka / MSOS L4 Parquet schemas during January 2027 early operations, (2) empirically recalibrating thresholds and 6-class priors on early Season-1 photometry, and (3) embedding the 2 MB ONNX classifier or consuming `roman.bramhaand.com` alerts in downstream modelling and variable-star workflows.
