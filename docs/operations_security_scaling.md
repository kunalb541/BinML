# Operations, Security, Cost Ledger & Scaling Guide (`Bramhaand` · Rubin/LSST + Roman)

This document is the production runbook for hosting the live co-hosted **[Bramhaand](https://www.bramhaand.com)** multi-survey observatory broker (**Vera C. Rubin Observatory / LSST** + **Nancy Grace Roman Space Telescope**, serving **`www.bramhaand.com`**), protecting it from abuse under community traffic (Roman/Rubin Slack, RGES-PIT, TVS, Reddit), tracking exact AWS Lightsail & storage costs, and scaling cleanly from today's live Rubin stream + Roman replay to full multi-survey operations (**Roman GBTDS Season 1 starts February 12, 2027**).

---

## 1. Live Infrastructure Inventory & Monthly Cost Ledger

All production broker infrastructure runs in AWS **`us-east-1` (Northern Virginia)** — the exact same AWS region as **MAST Roman Open Data S3 buckets** — so pulling Level-4 Roman photometry and fiducial catalogs incurs **\$0.00 cross-region data egress**, while live Rubin alerts stream free over HTTPS from **NOIRLab ANTARES v2** and **Fink LSST**.

| Resource | Name / ID | Region / AZ | Spec | Monthly Cost | Notes |
|---|---|---|---|---:|---|
| **AWS Lightsail Instance** | `roman-binml-broker` | `us-east-1a` | `small_3_0` — 2 vCPU (burstable), 2 GB RAM, 60 GB SSD, **3 TB/mo** outbound transfer included, Ubuntu 24.04 | **\$12.00 / mo** | Co-hosts Roman ONNX (`2.0 MB`) + 3× `BinML-LSST v2` ONNX (`21.43 MB`) at **`~115 MiB` combined RSS** (zero PyTorch/SciPy at runtime) |
| **Lightsail Static IP** | `roman-binml-ip` (`<LIGHTSAIL_STATIC_IP>`) | `us-east-1` | Attached to `roman-binml-broker` | **\$0.00 / mo** | Free while attached to a running instance (\$0.005/hr if detached/idle!) |
| **Live Rubin Upstream Feeds** | NOIRLab ANTARES v2 (Extragalactic + Galactic VSX/Dwarf-Nova) | External HTTPS | Continuous 24/7 dual-cursor backfill (`25s` backfill → `120s` live, `skip_existing=True`) | **\$0.00 / mo** | Zero login required; `young_rubin_transients` (`10k+`) + `rubin_galactic_vsx` (`~7.3k`) + `rubin_dwarf_novae` (`~197`) stored in `/data/lsst_broker.db` |
| **Catalog Cross-Match (SIMBAD / VSX / Gaia DR3)** | On-demand TAP + SQLite cache | External | Cached in SQLite WAL | **\$0.00 / mo** | Queries only active/clicked stars |
| **Cloudflare Free CDN / WAF** *(recommended before major traffic spikes)* | `www.bramhaand.com` | Global Edge | Free plan (DDoS, TLS, edge caching) | **\$0.00 / mo** | Proxies `www.bramhaand.com → <LIGHTSAIL_STATIC_IP>`, hiding origin IP (rotate static IP & restrict ports 80/443 to Cloudflare CIDRs when enabling) |
| **Optional Archival S3 Training Shards** | `s3://<YOUR_S3_BUCKET>` | `us-east-1` | `504` `v2.2` shards (`63.82 GiB` if retained in S3 Standard) | **\$0.00 – \$1.47 / mo** | Standard `$0.023/GB-mo`; **\$0.00/mo** once archived locally/deleted *(Spot generation nodes are all self-terminated)* |
| **TOTAL LIVE BROKER RUN-RATE** | | | | **\$12.00 / mo** | (**\$12.00 – \$13.47/mo** if S3 training shards are kept online) |

---

## 2. Security & Production Hardening Checklist (Breaker #12 Verified)

To withstand public community traffic and automated scanners on `https://www.bramhaand.com` without exhausting a 2 vCPU / 2 GB Lightsail host, protections are enforced across **four layers**:

### Layer 1 — Application Protections (Built into [`broker/api.py`](../broker/api.py), [`broker/lsst_api.py`](../broker/lsst_api.py), [`broker/lsst_db.py`](../broker/lsst_db.py))
- **Security HTTP Headers (every response) + CSP on HTML:**
  - `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, plus `Content-Security-Policy` (`object-src 'none'; frame-ancestors 'none'; base-uri 'self'`) on HTML responses.
- **Bounded Per-IP Token-Bucket Rate Limiter (`BINML_RATE_LIMIT_RPM=30`):**
  - Enforced across ALL compute-, ingest-, export-, and external-TAP-expensive routes:
    - `POST /api/v1/classify/*` (full prefix covering `/upload`, `/roman`, `/alert`), `POST /api/v1/simulate/*`, `POST /api/v1/replay/*`, `POST /api/v1/lsst/classify/*`, `POST /api/v1/lsst/ingest/*`, `POST /*/xmatch`, `POST /*/vetting`
    - `GET /api/v1/alerts.csv`, `GET /api/v1/vetting/export.csv`, `GET /api/v1/lsst/alerts.csv`, `GET /*/periodogram`
  - Returns HTTP `429` + `Retry-After`. Bounded to at most `4,096` tracked IPs (`OrderedDict` LRU) so spoofed-IP floods cannot exhaust 2 GB RAM.
  - Trusts `X-Real-IP` / rightmost untrusted `X-Forwarded-For` hop ONLY when the TCP peer matches `BINML_TRUSTED_PROXY_IPS` (production: `127.0.0.1,::1,172.16.0.0/12`, CIDR-aware) — preventing client header spoofing.
- **Hard Streaming Request Body Cap & Packet Bounds (Breaker #12):**
  - Rejects oversized `POST` payloads (including chunked `Transfer-Encoding` without `Content-Length`) above `BINML_MAX_REQUEST_BYTES=3145728` (`3 MB`) with HTTP `413 Payload Too Large`.
  - `_validate_packet_list_bounds` caps packet list fields (`sources`, `diaSources`, `forcedSources`, `photometry`, `prv_candidates`, `alerts`, `timeseries`, etc.) to `<= 5,000` rows; malformed non-list inputs and zero-observation packets return clean HTTP `422` (never `500`).
  - `_is_safe_oid` validates `diaObjectId` and ANTARES `locus_id` (blocking `..`, leading `.`, and path traversal); upstream Fink and ANTARES HTTP clients enforce a `10 MB` response safety cap (`MAX_FINK_RESPONSE_BYTES` / `MAX_ANTARES_RESPONSE_BYTES`).
- **CSV Formula Injection & Atom XML Hardening:**
  - All string cells in `/api/v1/alerts.csv`, `/api/v1/vetting/export.csv`, and `/api/v1/lsst/alerts.csv` neutralize leading `=`, `+`, `-`, `@`, `\t`, `\r`, `\n` formula characters while preserving real numbers. Atom XML strips illegal control bytes and URL-encodes `oid`.
- **Isolated Compute Concurrency & Non-Blocking Background Polling:**
  - `asyncio.Semaphore(2)` caps concurrent CPU classification/simulation work so uploads never starve the 2-vCPU event loop.
  - External Fink/ANTARES network I/O runs *outside* `_compute_sem()`, and the background auto-backfill loop runs under a dedicated `_lsst_poll_lock()` so upstream network latency never blocks interactive inference.
- **Admin Bearer Auth (`BINML_ADMIN_TOKEN`):**
  - Constant-time `hmac.compare_digest` guards `/api/v1/alerts/{oid}/vetting`, `/api/v1/replay/*`, `/api/v1/simulate/inject`, live-mode `/xmatch`, `?force=true` on `/xmatch`, `/api/v1/lsst/ingest/poll`, and `save=true` on `/api/v1/classify/roman`, `/api/v1/classify/alert`, `/api/v1/lsst/classify/fink-live/*`, and `/api/v1/lsst/classify/antares-live/*`.
  - Admin `save=true` on Roman alerts preserves the global replay `current_day` clock (`advance_clock=False`), and LSST `save=true` refuses empty IDs (`saved: false`).
  - Stored in `/srv/roman-binml/broker.env` (`chmod 600`, loaded via `--env-file`) so the secret never appears in `docker ps` argv or bootstrap logs.
- **CORS, CDN Cache Headers & Readiness Probe:**
  - `BINML_BROKER_CORS="https://www.bramhaand.com,https://bramhaand.com,https://roman.bramhaand.com,https://kunalb541.github.io"`.
  - Read-only aggregate feeds (`/api/v1/skymap`, `/api/v1/feeds/alerts.atom`, `/api/v1/snapshot/tonight-roman.json`, `/api/v1/simulate/presets`, `/api/v1/lsst/snapshot/tonight-lsst.json`) emit `Cache-Control: public, max-age=30`.
  - `GET /api/v1/ready` returns HTTP **`503`** when DB health fails or free disk drops below `0.5 GB`.
- **SQL Injection, WAL & Zip-Bomb Hygiene (Both DBs):**
  - 100% parameterized SQLite queries (`?` placeholders) across both `/data/roman_broker.db` and `/data/lsst_broker.db`.
  - Lock-serialized write connection + thread-local `?mode=ro` read connections (`cache_size = -2000` = 2 MB/thread), `PRAGMA journal_size_limit = 64 MB`, `2,000`-point write cap (`MAX_STORED_PHOTOMETRY_POINTS`) on `lsst_broker.db`, and `1 MB` zip-bomb decompression cap on `lc_blob` in both databases.
  - Strict word-boundary TNS spectroscopic classification regex (`_tns_type_to_expected_classes`), ANTARES `-9999` sentinel fallback, and non-destructive cross-broker upsert merge preserving richer light curves and scores.

### Layer 2 — Reverse Proxy & TLS ([`deploy/nginx-roman.bramhaand.com.conf`](../deploy/nginx-roman.bramhaand.com.conf) / [`deploy/Caddyfile`](../deploy/Caddyfile))
- **HTTPS (TLS 1.2/1.3) + HSTS:** `server_name www.bramhaand.com bramhaand.com roman.bramhaand.com;` with `sudo certbot --nginx -d www.bramhaand.com -d bramhaand.com` (or `Caddyfile` for automatic Let's Encrypt renewal), then enable `Strict-Transport-Security`.
- **Hide Server Version & Connection Limits:** `server_tokens off;`, `client_max_body_size 3m;`, `limit_conn roman_conn 30;`, and explicit proxy connect/send/read timeouts.
- **Double Rate-Limiting at Nginx + Cloudflare Real-IP:** `limit_req_zone` caps both general traffic (`120r/m`, burst 40) and expensive routes (`10r/m`, burst 6, HTTP `429`) matching the full regex:
  `^/api/v1/(replay/|simulate/(preview|periodogram|inject)|classify/|lsst/(classify/|ingest/|alerts\.csv)|alerts\.csv|vetting/export\.csv|alerts/[^/]+/(xmatch|vetting|periodogram))`
  When proxied behind Cloudflare, configure `set_real_ip_from` (Cloudflare CIDRs) + `real_ip_header CF-Connecting-IP;` so visitors sharing a PoP do not share one rate-limit bucket.

### Layer 3 — Cloudflare Free Edge (Recommended Before Major Launch Spikes — \$0/mo)
Put `www.bramhaand.com` behind Cloudflare DNS Proxy (orange cloud):
1. **DDoS & Bot Protection:** Automatic L3/L4/L7 DDoS absorption + Free Bot Fight Mode.
2. **Origin IP Privacy + Firewall Lockdown (Required together!):** Allocate a fresh Lightsail Static IP if previously exposed publicly, point Cloudflare DNS to it, and restrict Lightsail ports `80/443` strictly to published Cloudflare IP ranges (`https://www.cloudflare.com/ips/`).
3. **Edge Caching for Reddit/Slack Spikes:** Cache `/static/*` (1 day) and `/api/v1/skymap`, `/api/v1/alerts`, `/api/v1/lsst/alerts`, `/api/v1/feeds/alerts.atom` (30–60 s) so 10,000 visitors hit Lightsail only ~1–2 times per minute — preventing burstable Lightsail CPU credit exhaustion.

### Layer 4 — AWS Lightsail Host & Backup Hygiene
Current Lightsail firewall ports on `roman-binml-broker`: `80/tcp`, `443/tcp`, `22/tcp`.
1. **Restrict SSH (`22/tcp`):** In Lightsail Networking, lock port `22` to your IP only (or remove `0.0.0.0/0` and use AWS Lightsail browser SSH when traveling).
2. **Disable SSH Password Login & Install `fail2ban`:**
   ```bash
   sudo sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
   sudo systemctl reload ssh
   sudo apt-get update && sudo apt-get install -y fail2ban unattended-upgrades
   sudo systemctl enable --now fail2ban unattended-upgrades
   ```
3. **Zero AWS Credentials on the Web Server:** Never place AWS root keys or `~/.aws/credentials` on `roman-binml-broker`. Live ANTARES/Fink/MAST feeds are public; deployment uses short-lived 30-min presigned URLs ([`deploy/aws_launch_lightsail_broker.sh`](../deploy/aws_launch_lightsail_broker.sh)).
4. **Automated Daily Online SQLite WAL Backup (Both Databases):**
   ```bash
   # Cron daily at 03:15 UTC: safe online WAL snapshots for BOTH roman_broker.db & lsst_broker.db
   sqlite3 /srv/roman-binml/data/roman_broker.db ".timeout 30000" ".backup '/srv/roman-binml/data/backup_roman_$(date +\%F).db'"
   sqlite3 /srv/roman-binml/data/lsst_broker.db  ".timeout 30000" ".backup '/srv/roman-binml/data/backup_lsst_$(date +\%F).db'"
   find /srv/roman-binml/data -name 'backup_*.db' -mtime +7 -delete
   ```
5. **Uptime & Readiness Monitoring:** Point UptimeRobot / BetterStack at `https://www.bramhaand.com/api/v1/ready` every 5 minutes (HTTP `200` healthy, `503` degraded).

---

## 3. 4-Tier Scaling Architecture & Co-Hosted Capacity Math

Because both ONNX engines are compact (`2.0 MB` Roman + `21.43 MB` 3-seed `BinML-LSST v2`, running together at **`~115 MiB` RSS** on 1 CPU thread), **Bramhaand** scales over four orders of magnitude without rewriting the architecture:

| Tier | Star / Alert Count & Traffic | Infrastructure (Verified AWS Lightsail Gen-3 Specs) | Est. Monthly Cost | Key Architectural Pattern |
|---|---|---|---:|---|
| **Tier 1 (Live Now — `www.bramhaand.com`)** | `1k – 100k` combined Rubin + Roman objects; `< 50 req/s` | Single Lightsail `small_3_0` (2 burstable vCPU, 2 GB RAM, 60 GB SSD, 3 TB transfer) + Cloudflare Free | **\$12 / mo** | Single zero-PyTorch ONNX container (**`~115 MiB` combined RSS**), continuous ANTARES v2 + Fink auto-backfill (`15 min`), isolated SQLite WAL DBs (`< 6%` of 60 GB SSD even at 100k objects) |
| **Tier 2 (Public Launch / Season 1 Peak)** | `100k – 1M` tracked objects; Reddit/Slack spikes (`500+ req/s`) | Lightsail `medium_3_0` (2 vCPU, 4 GB RAM, 80 GB SSD, **\$24/mo**), `large_3_0` (2 vCPU, 8 GB RAM, 160 GB SSD, **\$44/mo**), or `xlarge_3_0` (4 vCPU, 16 GB RAM, 320 GB SSD, **\$84/mo**) + Cloudflare caching | **\$24 – \$84 / mo** | 2–4 Uvicorn read workers (read-only WAL pools) + `1` dedicated ingest worker (`BINML_BROKER_THREADS=1`) + Cloudflare 30–60 s caching on `/alerts`, `/lsst/alerts`, `/skymap`, `/feeds/alerts.atom` |
| **Tier 3 (1M – 10M Objects — Multi-Season Archive)** | `1M – 10M` stars/transients across Rubin Y1–Y10 & Roman S1–S6 | Decoupled **Ingest Worker** (AWS Spot `c7i-flex`, `~$2/mo`) + stateless Web API (Lightsail `medium_3_0`) + S3/R2 light-curve archive | **\$40 – \$75 / mo** | Batch ingest pulls ANTARES/Fink/MAST S3 in `us-east-1`, scores on Spot CPUs, writes compact Parquet/SQLite snapshot + sharded light-curve bundles to S3; web API serves metadata and streams light curves on demand |
| **Tier 4 (Full 200M-Star Roman GBTDS + Full Rubin Nightly Stream)** | All `~200M` bulge stars + `10M/night` Rubin stream | Upstream pre-filter (**ANTARES / Fink / RAPID** `→ ~200k–500k` active objects) → Spot ONNX pool | **\$60 – \$140 / mo** | Scoring `500k` active Roman stars takes `~1,350 CPU-s` = **< 3 min on 8 vCPUs** (`< $0.02`/run on Spot); quiet catalog stars remain in MAST S3 and are fetched lazily by coordinates |

### Capacity Math & Operational Caveats (Empirically Measured)
- **Measured `roman_broker.db` SQLite WAL storage per star (`lc_blob` + `bin_state` + `prob_history` + indexes):**
  - Day 24 mid-season: `bin_state ~4.7 KB` + `lc_blob ~6.9 KB` + metadata ≈ **`~12.5 KB / star`** (`100k` stars ≈ **`~1.25 GB`**).
  - Day 72 full season: `bin_state ~12.2 KB` + `lc_blob ~9.6 KB` + `prob_history`/indexes `~3–5 KB` ≈ **`~22–25 KB / star`** (`100k` stars ≈ **`~2.3–2.5 GB`**, `< 5%` of the 60 GB Lightsail SSD; skipping `lc_blobs` for `Flat` stars cuts this by `> 50%`).
- **Measured `lsst_broker.db` SQLite WAL storage per Rubin transient (`lsst_alerts` + zlib `lc_blob` + indexes):**
  - Metadata + 20-class sky/balanced JSON + 95% conformal sets ≈ `~2–3 KB/object`, plus zlib-compressed 6-band `lc_blob` (strictly capped at `<= 2,000` points) ≈ `~2–10 KB/object` → **`~5–13 KB / object`**.
  - `10,000` live Rubin objects (full `young_rubin_transients` backlog) ≈ **`~50–130 MB`**; `100,000` objects ≈ **`~0.5–1.3 GB`** (`~2%` of the 60 GB Lightsail SSD).
- **Combined ONNX CPU Throughput & RAM:**
  - Combined container RSS on Lightsail `small_3_0` (Roman `gapaware.onnx` + 3× `BinML-LSST v2` ONNX with `enable_cpu_mem_arena=False`, `intra_op_num_threads=1`, dynamic sequence trimming, `max_batch_size=4`): **`~115 MiB`** (`> 1.3 GB` free headroom inside the 1500 MB Docker limit).
  - Roman throughput: `~2.7 ms/star` single-threaded (`100k` stars in `~4.5 min`). LSST 3-seed throughput: `~5–7 ms/alert` (`150`-alert incremental ANTARES cycle scores in `~1 s` of CPU time).
- **AWS Cost & Burst Guardrails:** Lightsail `small_3_0` has burstable CPU (~20% baseline), so enable Cloudflare caching before major community announcements so burst credits do not drain; outbound transfer above `3 TB/mo` bills `$0.09/GB`; Lightsail automated snapshots bill `$0.05/GB-mo`.

---

## 4. Production Milestone Status & Launch Roadmap

### Completed Milestones (`[DONE]`)
- **`[DONE]` `BinML v2.2` 10-Class Roman Pipeline & 5-Dataset Validation:** Generated full `504`-shard (`5.04M` events) `v2.2` corpus, trained 3-seed `BinMLv6` post-calibrated ensemble (`T_ens = 0.8655`, `ECE = 0.00197`, `q95_ens`, continuous Mahalanobis OOD, epistemic JSD), stress-tested across `3.6M` unseen S3 shards (`0.9738` Macro-F1, `0.00130` ECE, `0 / 349,138` `Flat → NonPSPL` at `p >= 0.99`), and validated strictly zero-shot across **all 5 public Roman / WFIRST datasets (`149,997` star-seasons)** ([`docs/scientific_verification_v2.md`](scientific_verification_v2.md)).
- **`[DONE]` `BinML-LSST v1` (PLAsTiCC 14-Class) & `BinML-LSST v2` (ELAsTiCC v2 20-Class):** Built the continuous-time 6-band `ugrizy` Fourier Transformer, validated `v1` across PLAsTiCC + unseen Class-99 + ELAsTiCC v2 + `Zenodo-ML`, and trained the 3-seed **`BinML-LSST v2`** 20-class (`uLens-Single` + `uLens-Binary`, 15-D observation-time metadata) `H100:2` DDP ensemble on `1.545M` ELAsTiCC v2 objects (`87.77%` 20-class Acc / `0.8637` Macro-F1 / `0.00123` ECE; `88.08%` / `0.9007` official 19-class; `98.55%` 5-broad; `99.996%` 2-top; `21.43 MB` opset-17 ONNX; [`docs/lsst_architecture.md`](lsst_architecture.md)).
- **`[DONE]` Live Co-Hosted `www.bramhaand.com` Production Deployment (`Bramhaand`):** Deployed co-hosted Rubin/LSST (`BinML-LSST v2`) + Roman (`GBTDS/HLTDS/HLWAS/GAS`) on a single \$12/mo AWS Lightsail `small_3_0` (`~115–290 MiB` combined ONNX RSS, zero PyTorch/SciPy), with **`v4.1` Obsidian Precision UI**, sky & Rubin cutout stamps, **direct ANTARES MJD light curves (`From ANTARES` + `?refresh=1`)**, **`Galactic / Extragalactic`** domain toggle & graph badges, unified **`Lookup ID, TNS, or RA, Dec`** topbar search, **`sort=n_obs`** ("Most observations"), **15 Rubin/LSST (9 multi-season + 6 single-season) + 14 Roman simulator presets**, universal `POST /api/v1/classify/roman` & `POST /api/v1/classify/alert`, and continuous 24/7 **NOIRLab ANTARES v2** Extragalactic + Galactic (`rubin_galactic_vsx`, `rubin_dwarf_novae`) dual-cursor backfill (`5,500+` live Rubin alerts and growing).
- **`[DONE]` `BinML-LSST v2` Full Benchmarks 1–5 & Publication Figures:** Completed all 5 benchmarks locally on MPS ([`results/lsst_v2/lsst_v2_ens3_eval.json`](../results/lsst_v2/lsst_v2_ens3_eval.json)) — Benchmark 1 (`154,936` test: `87.77%` 20-class / `88.08%` 19-official / `98.55%` 5-broad / `99.996%` 2-top / `0.00123` ECE), Benchmark 2 (`+1d` `64.65%` → `+60d` `84.99%` → `full` `87.77%`), Benchmark 3 (`86.97%` live parity, `86.87%` no-photo-z, `85.31%` pure photometry, Year-1 3-band `7d/14d` `54.21%/58.76%` with `maha95 92.0%/85.0%`, 1-band `r` `61.95%`), Benchmark 4 (unseen Mira OOD `AUROC = 0.9544`), Benchmark 5 (`Zenodo-ML` `>175×` uLens selectivity) — and generated both visually verified figures (`docs/figures/lsst_v2_ens3_overview.png`, `docs/figures/lsst_v2_external_transfer.png`).
- **`[DONE]` Breaker #6–#12 Scientific & Security Hardening:** Enforced Nginx + FastAPI `/api/v1/classify/` & `/api/v1/lsst/*` rate limits, packet list bounds, `422` validation, OID path-traversal blocks, `10–24 MB` upstream HTTP caps, `1 MB` zip-bomb caps, non-destructive DB merge, word-boundary TNS spectroscopic matching, `BINML_ADMIN_TOKEN` Bearer auth via `broker.env`, and `BINML_LSST_ONNX_DIR` auto-preference for `v2`.

### Active & Remaining Milestones (`[TODO]`)
- **`[TODO]` `BinML-LSST v2.1` Real-Rubin Domain-Adaptation & Early-Horizon Fine-Tuning:** Export live Rubin alerts from `bramhaand.com` (`5,500–10,000+` ANTARES loci, anchored on temporally split confirmed TNS & VSX Galactic objects), fine-tune the 3-seed ensemble at low LR with short-baseline (`+1d..+45d`) & live-ANTARES metadata-dropout replay, recalibrate 128-D Mahalanobis & Mondrian conformal quantiles on real Rubin embeddings, and hot-swap the ONNX bundle live.
- **`[TODO]` Wire 10-Class `BinML v2.2` into Live Roman Broker Scorer:** Export and integrate the calibrated 3-seed `BinML v2.2` ONNX ensemble with **dynamic survey-cadence normalization** (`expected_per_bin = bin_width / nominal_cadence`, proven on 2018 WFIRST `15.16 min` data to cut off-peak OOD `10×`: `18.6% → 1.9%`) ahead of Roman GBTDS Season 1 (Feb 12, 2027).
- **`[TODO]` Edge/Host Hardening & Load Verification Before Wide Publicity:** Confirm Cloudflare orange-cloud proxy + origin firewall lockdown (`80/443` restricted to Cloudflare CIDRs), SSH IP lock + `fail2ban` + daily dual-DB backup cron (`roman_broker.db` + `lsst_broker.db`), UptimeRobot probe on `https://www.bramhaand.com/api/v1/ready`, and `k6`/`locust` load test at 10k–50k stored objects (`p95 < 150 ms`).
- **`[TODO]` PyPI Release (`binml==1.0.0`) & Public Community Announcement:** Publish frozen `binml==1.0.0` from `main` (exact [arXiv:2612.04300](https://arxiv.org/abs/2612.04300) release; [`docs/releasing.md`](releasing.md)), then announce `https://www.bramhaand.com` across Roman/RGES-PIT Slack, Rubin TVS, and Reddit.

---

## 5. Next-Phase Multi-Survey Expansion Roadmap (`[TODO]`)

With live Vera C. Rubin / LSST (`BinML-LSST v2`) and universal Roman alerting already running in production on `www.bramhaand.com`, the remaining multi-survey science upgrades focus on:

1. **Live Roman Operations Cutover (Jan–Feb 2027, `[TODO]`):** Connect `broker/ingest/roman_live.py` to live **RAPID Kafka** and **MAST S3 (`us-east-1`)** streams during commissioning/early science ops (Jan 1, 2027) and switch `BINML_BROKER_MODE=live` for GBTDS Season 1 (Feb 12, 2027).
2. **Joint Rubin/LSST + Roman Galactic Plane Cross-Match (`[TODO]`):** Automatically cross-match live Rubin Galactic Plane alerts in `lsst_broker.db` against Roman GBTDS footprints in `roman_broker.db` to surface joint optical (`ugrizy`) + NIR (`F087/F146/F213`) microlensing parallax targets.
3. **Zero-Shot Space Photometry Adapters (`[TODO]`):** Add thin adapters mapping **TESS** (1–3 stitched sectors), **Kepler/K2** (`30 min`, `70–90 d`), and **PLATO** single-band light curves into the `F146` slot (`F087`/`F213` masked) and benchmark on public MAST/Lightkurve catalogs.
4. **Targeted `BinML v2.3` Real-Data & Ground-Precursor Fine-Tune (`[TODO]`):** Close the two real-star domain gaps diagnosed on `RGES-PIT/FalsePositives` — long-period red-giant **ellipsoidal binaries (`P = 20–150 d`)** and slower/GP-smoothed **Dwarf Nova (`CV`)** rises — plus add ground-precursor diurnal/weather gap masks (**PRIME**, **KMTNet**, **MOA-II**, **OGLE-IV**).
