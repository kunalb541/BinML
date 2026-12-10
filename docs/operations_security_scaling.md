# Operations, Security, Cost Ledger & Scaling Guide (`Roman·BinML`)

This document is the production runbook for hosting the public **Roman·BinML Observatory Dashboard**
(targeting **`roman.bramhaand.com`**), protecting it from abuse before general community announcement
(Roman/Rubin Slack, RGES-PIT, Reddit), tracking exact AWS Lightsail & S3 costs, and scaling cleanly
from 1,000 stars today to Roman's full Galactic Bulge Time-Domain Survey (**GBTDS**, Season 1 starts
February 12, 2027).

---

## 1. Live Infrastructure Inventory & Exact Monthly Cost Ledger

All Roman broker infrastructure runs in AWS **`us-east-1` (Northern Virginia)** — the exact same
AWS region as **MAST Roman Open Data S3 buckets** — so pulling Level-4 photometry and fiducial
catalogs incurs **\$0.00 cross-region data egress**.

| Resource | Name / ID | Region / AZ | Spec | Monthly Cost | Notes |
|---|---|---|---|---:|---|
| **AWS Lightsail Instance** | `roman-binml-broker` | `us-east-1a` | `small_3_0` — 2 vCPU (burstable), 2 GB RAM, 60 GB SSD, **3 TB/mo** outbound transfer included, Ubuntu 24.04 | **\$12.00 / mo** | Serving ONNX Runtime CPU (`~180 MB` RSS, zero PyTorch at runtime); covered by expiring AWS credits until Feb 2027 |
| **Lightsail Static IP** | `roman-binml-ip` (`<LIGHTSAIL_STATIC_IP>`) | `us-east-1` | Attached to `roman-binml-broker` | **\$0.00 / mo** | Free while attached to a running instance (\$0.005/hr if detached/idle!) |
| **Private S3 Bucket** | `s3://<YOUR_S3_BUCKET>` | `us-east-1` | `217` objects, **18.74 GB** (`144` `v2.1` shards + logs + bundle) | **\$0.43 / mo** | Standard `\$0.023/GB-mo`. Drops to **\$0.00/mo** once deleted after local SSD + archival backup *(note: Glacier Instant Retrieval is ~\$0.08/mo but carries a 90-day minimum duration and \$0.03/GB retrieval fee)* |
| **AWS Spot Generation Fleet** | *(self-terminated)* | 9 regions | `0 / 36` nodes running | **\$0.00 / mo** | One-time `1.44M` v2.1 dataset generation cost ~\$0.75 in credits; all Spot nodes self-terminated |
| **Cloudflare Free CDN / WAF** *(recommended before launch)* | `roman.bramhaand.com` | Global Edge | Free plan (DDoS, TLS, edge caching) | **\$0.00 / mo** | Proxies `roman.bramhaand.com → <LIGHTSAIL_STATIC_IP>`, hiding origin IP (rotate static IP & restrict ports 80/443 to Cloudflare CIDRs when enabling!) |
| **Catalog Cross-Match (SIMBAD / VSX / Gaia DR3)** | On-demand TAP + SQLite cache | External | Cached in SQLite WAL | **\$0.00 / mo** | Queries only active/clicked stars |
| **TOTAL LIVE RUN-RATE** | | | | **\$12.43 / mo** | (**\$12.00 / mo** once S3 shards are archived/removed) |

> **Isolation from existing `bramhaand.com` service:** Any existing root `bramhaand.com` server stays completely untouched. Connecting `roman.bramhaand.com` requires only a single subdomain DNS `A` record (proxied through Cloudflare) pointing to your Lightsail static IP.

---

## 2. Security & Basic Production Protections Checklist

Before announcing `roman.bramhaand.com` publicly on Slack or Reddit (where a single front-page post
can trigger 500–5,000 concurrent visitors and automated scanners within minutes), enforce protections
across all **four layers**:

### Layer 1 — Application Protections (Built into [`broker/api.py`](../broker/api.py))
- **Security HTTP Headers (every response) + CSP on HTML:**
  - `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, plus `Content-Security-Policy` (`object-src 'none'; frame-ancestors 'none'; base-uri 'self'`) on HTML responses.
- **Bounded Per-IP Token-Bucket Rate Limiter (`BINML_RATE_LIMIT_RPM=30`):**
  - Enforced on CPU-, export-, and external-TAP-expensive routes (`POST /api/v1/classify/upload`, `POST /api/v1/simulate/*`, `POST /api/v1/replay/*`, `POST /*/xmatch`, `POST /*/vetting`, `GET /*/periodogram`, `GET /api/v1/alerts.csv`, `GET /api/v1/vetting/export.csv`), returning HTTP `429` + `Retry-After`.
  - Only trusts `X-Real-IP` / rightmost untrusted `X-Forwarded-For` hop when the TCP peer is in `BINML_TRUSTED_PROXY_IPS` (default `127.0.0.1,::1`) — preventing client header spoofing!
  - Bounded to at most `4,096` tracked IPs (`OrderedDict` LRU) so spoofed-IP floods cannot exhaust 2 GB RAM.
- **Hard Streaming Request Body Cap (`BINML_MAX_REQUEST_BYTES=3145728` = 3 MB):**
  - Rejects oversized `POST` payloads (including chunked `Transfer-Encoding` without `Content-Length`) with HTTP `413 Payload Too Large` *before* parsing CSV uploads.
- **CSV Formula Injection & Atom XML Hardening:**
  - All string cells in `/api/v1/alerts.csv` and `/api/v1/vetting/export.csv` neutralize leading `=`, `+`, `-`, `@`, `\t`, `\r` formula characters (while preserving real numbers). Atom XML strips illegal control bytes and URL-encodes `oid`.
- **Bounded Compute Concurrency:** `asyncio.Semaphore(2)` prevents simultaneous uploads/simulations from starving the 2-vCPU Lightsail event loop.
- **Admin Bearer Auth (`BINML_ADMIN_TOKEN`):**
  - Uses constant-time `hmac.compare_digest` to guard `/api/v1/alerts/{oid}/vetting`, `/api/v1/replay/*`, `/api/v1/simulate/inject`, live-mode `/xmatch`, and **`?force=true` on `/xmatch` in BOTH replay and live modes**.
  - **Mandatory before public launch:** generate a 32-byte token (`openssl rand -hex 32`) and set `BINML_ADMIN_TOKEN` in the Lightsail container environment.
- **CORS Origin Lockdown:** Set `BINML_BROKER_CORS=https://roman.bramhaand.com,https://kunalb541.github.io` in production (note: if Cloudflare caches read-only JSON feeds, either emit `*` on public GETs or bypass cache on differing `Origin`).
- **CDN Cache Headers & Readiness Probe:** Read-only aggregate feeds emit `Cache-Control: public, max-age=30`, and `GET /api/v1/ready` returns HTTP **`503`** when DB health fails or free disk drops below `0.5 GB`.
- **SQL Injection, WAL & Memory Hygiene:** 100% parameterized SQLite queries (`?` placeholders), lock-serialized write connection + per-thread read-only WAL connections (`?mode=ro`, `cache_size = -2000` = 2 MB/thread so 40 threads stay `<= 80 MB`), `PRAGMA journal_size_limit = 64 MB`, and 1 MB zip-bomb cap on `lc_blob` decompression.

### Layer 2 — Reverse Proxy & TLS ([`deploy/nginx-roman.bramhaand.com.conf`](../deploy/nginx-roman.bramhaand.com.conf) / [`deploy/Caddyfile`](../deploy/Caddyfile))
- **HTTPS (TLS 1.2/1.3) + HSTS:** Run `sudo certbot --nginx -d roman.bramhaand.com` (or use `Caddyfile` for automatic Let's Encrypt renewal), then enable `Strict-Transport-Security`.
- **Hide Server Version & Connection Limits:** `server_tokens off;`, `limit_conn_zone` (30 concurrent connections/IP), and proxy connect/send/read timeouts.
- **Double Rate-Limiting at Nginx + Cloudflare Real-IP:** `limit_req_zone` caps both general traffic (`120r/m`, burst 40) and expensive compute/export routes (`10r/m`, burst 6) returning HTTP `429`. **Crucial when behind Cloudflare:** configure `set_real_ip_from` (Cloudflare CIDRs) + `real_ip_header CF-Connecting-IP;` in Nginx so visitors behind the same Cloudflare PoP do not share one rate-limit bucket!

### Layer 3 — Cloudflare Free Edge (Recommended Before Slack/Reddit Launch — \$0/mo)
Put `roman.bramhaand.com` behind Cloudflare DNS Proxy (orange cloud):
1. **DDoS & Bot Protection:** Automatic L3/L4/L7 DDoS absorption + Free Bot Fight Mode.
2. **Origin IP Privacy + Firewall Lockdown (Required together!):** Allocate a fresh Lightsail Static IP if previously shared publicly, point Cloudflare DNS to it, and restrict Lightsail ports `80/443` strictly to published Cloudflare IP ranges (`https://www.cloudflare.com/ips/`).
3. **Edge Caching for Reddit/Slack Spikes:** Cache `/static/*` (1 day) and `/api/v1/skymap`, `/api/v1/alerts`, `/api/v1/feeds/alerts.atom` (30–60 s) so 10,000 Reddit clicks hit Lightsail only ~1–2 times per minute — preventing burstable Lightsail CPU credit exhaustion!

### Layer 4 — AWS Lightsail Host & IAM Hygiene
Current open Lightsail firewall ports on `roman-binml-broker`: `80/tcp`, `443/tcp`, `22/tcp`.
Before public launch, execute these 5 host checks:
1. **Restrict SSH (`22/tcp`):** In Lightsail Networking, lock port `22` to **your home IP only** (or remove `0.0.0.0/0` and use AWS Lightsail browser SSH when traveling).
2. **Disable SSH Password Login & Install `fail2ban`:**
   ```bash
   sudo sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
   sudo systemctl reload ssh
   sudo apt-get update && sudo apt-get install -y fail2ban unattended-upgrades
   sudo systemctl enable --now fail2ban unattended-upgrades
   ```
3. **Zero AWS Credentials on the Web Server:** Never place AWS root keys or `~/.aws/credentials` on `roman-binml-broker`. Live MAST Roman Open Data is public (`--no-sign-request`); if uploading off-host backups to S3, use a prefix-only IAM key.
4. **Automated Daily SQLite Backup (with busy timeout + off-host sync):**
   ```bash
   # Cron daily at 03:15 UTC: safe online WAL snapshot on Docker Lightsail host path
   sqlite3 /srv/roman-binml/data/roman_broker.db ".timeout 30000" ".backup '/srv/roman-binml/data/backup_$(date +\%F).db'"
   find /srv/roman-binml/data -name 'backup_*.db' -mtime +7 -delete
   ```
   *(For bare-metal systemd installs using `deploy/roman-broker-ingest.service`, substitute `/var/lib/roman-broker/roman_broker.db`; copy snapshots off-host to S3/local storage for real durability.)*
5. **Uptime & Readiness Monitoring:** Point UptimeRobot / BetterStack at `https://roman.bramhaand.com/api/v1/ready` every 5 minutes (returns HTTP `200` when healthy, `503` when DB fails or free SSD `< 0.5 GB`).

---

## 3. 4-Tier Scaling Architecture (`1k → 200M` Roman Bulge Stars)

Because `BinML` is tiny (`~2 MB` ONNX model, `~2.7 ms/star` on 1 CPU thread, `O(1)` incremental per-star bin state), the broker scales over **four orders of magnitude** without rewriting the architecture:

| Tier | Star Count / Traffic | Infrastructure (Verified AWS Lightsail Gen-3 Specs) | Est. Monthly Cost | Key Architectural Pattern |
|---|---|---|---:|---|
| **Tier 1 (Now — Preview & Early Season 1)** | `1k – 100k` active stars; `< 50 req/s` | Single Lightsail `small_3_0` (2 burstable vCPU, 2 GB RAM, 60 GB SSD, 3 TB transfer) + Cloudflare Free | **\$12 / mo** | Single ONNX container (`~180 MB` RSS), 256-star micro-batches, SQLite WAL (~`1.2–2.5 GB` DB at 100k full-season stars, `< 5%` of 60 GB SSD) |
| **Tier 2 (Public Launch / Season 1 Peak)** | `100k – 1M` tracked stars; Reddit/Slack spikes (`500+ req/s`) | Lightsail `medium_3_0` (2 vCPU, 4 GB RAM, 80 GB SSD, **\$24/mo**), `large_3_0` (2 vCPU, 8 GB RAM, 160 GB SSD, **\$44/mo**), or `xlarge_3_0` (4 vCPU, 16 GB RAM, 320 GB SSD, **\$84/mo**) + Cloudflare caching | **\$24 – \$84 / mo** | 2–4 Uvicorn read workers (read-only WAL pools, `data_version`-keyed caches) + `1` dedicated ingest worker (`BINML_BROKER_THREADS=1`) + Cloudflare 30–60 s caching on `/alerts`, `/skymap`, `/feeds/alerts.atom` |
| **Tier 3 (1M – 10M Stars — Multi-Season Archive)** | `1M – 10M` stars across Seasons 1–6 | Decoupled **Ingest Worker** (AWS Spot `c7i-flex` every 48 h, `~\$2/mo`) + stateless Web API (Lightsail `medium_3_0`) + S3/R2 light-curve archive | **\$40 – \$75 / mo** | Batch ingest pulls MAST S3 Parquet in `us-east-1`, scores on Spot CPUs, writes compact Parquet/SQLite snapshot + sharded light-curve bundles to S3; web API serves metadata and streams light curves on demand |
| **Tier 4 (Full 200M-Star Roman GBTDS)** | All `~200M` bulge stars | Two-stage funnel: upstream **RAPID/MSOS L4** delta-flux pre-filter (`200M → ~200k–500k` variable/active stars per 48 h) → Spot ONNX pool | **\$60 – \$140 / mo** | Scoring `500k` active stars takes `~1,350 CPU-s` = **< 3 min on 8 vCPUs** (`< \$0.02`/run on Spot). Quiet stars stay untouched in MAST S3 and are fetched lazily only if queried by coordinates |

### Capacity Math & Operational Caveats (Empirically Measured)
- **Measured SQLite WAL storage per star (including `lc_blob` + `bin_state` + `prob_history` + indexes):**
  - Day 24 mid-season: `bin_state ~4.7 KB` + `lc_blob ~6.9 KB` + metadata ≈ **`~12.5 KB / star`** (`100k` stars ≈ **`~1.25 GB`**).
  - Day 72 full season: `bin_state ~12.2 KB` + `lc_blob ~9.6 KB` + `prob_history`/indexes `~3–5 KB` ≈ **`~22–25 KB / star`** (`100k` stars ≈ **`~2.3–2.5 GB`**, `< 5%` of the 60 GB Lightsail SSD; skipping `lc_blobs` for `Flat` stars cuts this by >50%).
- **ONNX CPU Throughput:** `~2.7 ms / star` single-threaded → `100,000` stars scored in **`~4.5 min`** on 1 vCPU (well inside Roman's 48-hour L2 cadence).
- **AWS Cost & Burst Guardrails:** Lightsail `small_3_0` has burstable CPU (~20% baseline), so keep Cloudflare caching enabled during Reddit/Slack spikes so burst credits do not drain; outbound transfer above `3 TB/mo` bills `\$0.09/GB`; Lightsail automated snapshots bill `\$0.05/GB-mo`.

---

## 4. 30-Day Pre-Release Testing, UI Polish & Public Launch Roadmap

Planned runway before general community announcement (**Roman/Rubin Slack, RGES-PIT, Reddit `r/astronomy` / `r/astrophysics`**):

- **Week 1 (Days 1–7) — Core Data & Model Training:**
  - **[DONE]** Generated full `504`-shard (`5.04M` events) `v2.2` corpus in S3, trained **3-seed `BinML v2.2` (`BinMLv6`, 10-class) calibrated deep ensemble** (`T_ens = 0.8655`, `ECE = 0.00197`, `q95_ens`, continuous Mahalanobis OOD, epistemic JSD), stress-tested across `3.6M` unseen S3 shards, and validated strictly zero-shot across **all 5 public Roman / WFIRST datasets (`149,997` star-seasons)** (see [`docs/scientific_verification_v2.md`](scientific_verification_v2.md)).
  - **[TODO]** Wire the calibrated `BinML v2.2` 3-seed ensemble (including dynamic survey-cadence `expected_per_bin = bin_width / nominal_cadence` normalization) into the live broker scorer, and lock down Lightsail (`BINML_ADMIN_TOKEN`, `fail2ban`, SSH IP restriction, Nginx `server_tokens off`, daily SQLite backup).
- **Week 2 (Days 8–14) — Real-Data Stress Testing & Verification:**
  - Replay real **RGES-PIT RMDC26 (GULLS)** and **`RGES-PIT/FalsePositives` (real OGLE/UKIRT/TESS)** multi-season bulge streams through the live Lightsail broker; load-test with 10k–50k simulated stars + concurrent visitor benchmark (`k6` / `locust`) to verify RSS `< 400 MB` and p95 latency `< 150 ms`.
  - Test edge cases: drag-and-drop OGLE/KMTNet/RMDC26 CSV uploads, SIMBAD/Gaia/VSX TAP timeouts, empty/malformed uploads, and Atom feed readers.
- **Week 3 (Days 15–21) — Observatory UI/UX Design Polish (Active TODO):**
  - Iterate on visual hierarchy, typography, light-curve aesthetics, mobile/tablet ergonomics, information density, onboarding tooltips, and clear scientific caveats (honest framing of synthetic vs. live Roman Season 1 data).
  - Connect **`roman.bramhaand.com`** DNS + Cloudflare Free proxy + HTTPS TLS 1.3 + `UptimeRobot` probe on `/api/v1/ready`.
- **Week 4 (Days 22–30) — Packaging, Final QA & Public Announcement:**
  - Publish **`binml==1.0.0`** to PyPI from frozen `main` (exact **arXiv:2612.04300** release; see [`docs/releasing.md`](releasing.md)), plus preview release notes for `broker v1.5` & `BinML v2.2`.
  - Final security & provenance check (headers, rate limits, admin auth, SHA-256 stamps, zero broken links).
  - Public announcement across Roman/RGES-PIT Slack, Rubin TVS, and Reddit with live `https://roman.bramhaand.com` link + `pip install binml` + arXiv:2612.04300!

---

## 5. Multi-Survey Transfer & Rubin/LSST Extension Roadmap (TODO)

Because `BinML v2.2` uses an uncertainty-normalized 9-channel representation with band-dropout invariance, 128-D Mahalanobis OOD detection, and ensemble epistemic JSD, it is positioned to expand beyond Roman GBTDS into a **multi-survey time-domain classification framework**:

### A. Near-Term High-Cadence Space & Bulge Precursor Transfer (`BinML v2.2 / v2.3`)
- **Dynamic Survey-Cadence Normalization (Broker Core TODO):** Compute `expected_per_bin = bin_width_days / nominal_survey_cadence_days` automatically from each survey's nominal cadence instead of hardcoding Roman's `12.1 min` (`7.4 pts/90m bin`). Verified on the 2018 WFIRST Data Challenge (`15.16 min` cadence), this single change reduced off-peak Mahalanobis OOD `10×` (`18.6% → 1.9%`) and protects the broker if Roman GBTDS cadence changes in flight.
- **Zero-Shot Space Photometry Adapters (TODO):** Add thin ingestion adapters mapping **TESS** (1–3 stitched sectors), **Kepler/K2** (`30 min`, `70–90 d` quarters/campaigns), and **PLATO** single-band light curves into the `F146` slot (`F087`/`F213` masked `present=False`) and benchmark on real public MAST/Lightkurve catalogs.
- **Targeted `v2.3` Real-Data & Ground-Precursor Fine-Tune (TODO):**
  - Expand training priors using the real-data gaps diagnosed on `RGES-PIT/FalsePositives`: add long-period red-giant **ellipsoidal binaries (`P = 20–150 d`)**, slower/GP-smoothed **Dwarf Nova (`CV`)** rises, and multi-cadence occupancy jitter.
  - Add a ground-based precursor adapter + fine-tune (**PRIME**, **KMTNet**, **MOA-II**, **OGLE-IV**) applying real diurnal/weather gap masks and seeing-correlated error inflation to existing S3 shards, plus benchmark on real MOA/OGLE public microlensing datasets (e.g. `golmschenk` MOA HF benchmark).

### B. Medium-Term Vera C. Rubin Observatory / LSST Extension (`BinML-LSST`, TODO)
- **Motivation — Rubin/LSST + Roman Joint Synergy (2026–2031):** Rubin/LSST enters survey operations ahead of Roman and monitors both the **Galactic Plane / Bulge (`rubin_galplane_survey`, TVS)** and wide-fast-deep extragalactic sky in **6 optical bands (`u, g, r, i, z, y`)** over multi-year baselines — providing pre-Roman optical baselines, optical color constraints, and simultaneous optical+NIR microlensing parallax once Roman launches.
- **Architecture Adaptation (`BinMLv6-LSST`):** Reuse the exact same **multi-band cross-attention + uncertainty-aware 9-channel + LogitNorm + Val-Cal Mondrian Conformal + 128-D Mahalanobis OOD + 3-Seed Epistemic JSD** stack, re-parameterized for sparse multi-year cadence:
  - **6 optical band encoders (`u, g, r, i, z, y`)** with arbitrary missing-band masking (band-dropout invariance across cadence footprints).
  - **Multi-year irregular time grid** (e.g., `365–1000 d` window at `1–2 d` bins or multi-scale short+long dual-resolution binning) matching Rubin WFD & Galactic Plane cadences (`1–3 d` visits).
  - **Two taxonomy tracks:**
    1. *Galactic Plane / Bulge Track (LSST TVS + Roman Joint):* `Flat`, `PSPL`, `FFP/Short-tE`, `NonPSPL` (binary/planetary/parallax), `EB`, `Pulsator`, `LPV/Mira`, `CV/Nova`, `YSO/Flare` — trained on LSST-cadence Galactic Plane simulations + `Zenodo-ML/LSST-Light-Curves-Microlensing` + real ZTF/OGLE cross-matched stars.
    2. *Extragalactic Transient Track (ELAsTiCC / PLAsTiCC):* SNe Ia/II/Ibc/SLSN, TDE, KN, AGN, variable stars — benchmarked directly on **ELAsTiCC** public streams.
- **Broker Stream Interoperability (TODO):** Add Kafka/AVRO ingest hooks compatible with **ANTARES**, **Fink**, **ALeRCE**, and **Lasair** alert packets so the broker can cross-match live Rubin/LSST Galactic Plane alerts with Roman GBTDS footprints automatically.
