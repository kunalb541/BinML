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
| **AWS Lightsail Instance** | `roman-binml-broker` | `us-east-1a` | `small_3_0` — 2 vCPU, 2 GB RAM, 60 GB SSD, **3 TB/mo** outbound transfer included, Ubuntu 24.04 | **\$12.00 / mo** | Serving ONNX Runtime CPU (`~180 MB` RSS, zero PyTorch at runtime); covered by expiring AWS credits until Feb 2027 |
| **Lightsail Static IP** | `roman-binml-ip` (`50.19.86.103`) | `us-east-1` | Attached to `roman-binml-broker` | **\$0.00 / mo** | Free while attached to a running instance (\$0.005/hr only if detached/idle!) |
| **Private S3 Bucket** | `s3://roman-binml-v2-036281891592-us-east-1` | `us-east-1` | `217` objects, **18.74 GB** (`144` gold-standard `v2.1` shards + logs + bundle) | **\$0.43 / mo** | Standard `\$0.023/GB-mo`. Drops to **\$0.07/mo** on Glacier Instant Retrieval or **\$0.00/mo** once deleted after local SSD + archival backup |
| **AWS Spot Generation Fleet** | *(self-terminated)* | 9 regions | `0 / 36` nodes running | **\$0.00 / mo** | One-time `~1.44M` v2.1 dataset generation cost ~\$0.75 in credits; all Spot nodes self-terminated |
| **Cloudflare Free CDN / WAF** *(recommended before launch)* | `roman.bramhaand.com` | Global Edge | Free plan (DDoS, TLS, edge caching) | **\$0.00 / mo** | Proxies `roman.bramhaand.com → 50.19.86.103`, hiding origin IP and absorbing public traffic bursts |
| **Catalog Cross-Match (SIMBAD / VSX / Gaia DR3)** | On-demand TAP + SQLite cache | External | Cached in SQLite WAL | **\$0.00 / mo** | Queries only active/clicked stars |
| **TOTAL LIVE RUN-RATE** | | | | **\$12.43 / mo** | (**\$12.00 / mo** once S3 shards are archived/removed) |

> **Isolation from existing `bramhaand.com` service:** Your separate Lightsail instance `nbot-trader`
> (`35.73.123.90`, `ap-northeast-1`) powering `bramhaand.com` is completely untouched. Connecting
> `roman.bramhaand.com` requires only a single subdomain DNS `A` record (`roman → 50.19.86.103`) or
> Cloudflare proxied `A` record.

---

## 2. Security & Basic Production Protections Checklist

Before announcing `roman.bramhaand.com` publicly on Slack or Reddit (where a single front-page post
can trigger 500–5,000 concurrent visitors and automated scanners within minutes), enforce protections
across all **four layers**:

### Layer 1 — Application Protections (Built into [`broker/api.py`](../broker/api.py))
- **Security HTTP Headers (every response):**
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: strict-origin-when-cross-origin`
  - `Permissions-Policy: camera=(), microphone=(), geolocation=()`
- **Bounded Per-IP Token-Bucket Rate Limiter (`BINML_RATE_LIMIT_RPM=30`):**
  - Enforced on CPU- and external-TAP-expensive `POST` endpoints (`/api/v1/classify/upload`,
    `/api/v1/simulate/*`, `/api/v1/replay/*`, `/*/xmatch`, `/*/vetting`), returning HTTP `429` +
    `Retry-After`.
  - Bounded to at most `4,096` tracked IPs (`OrderedDict` LRU) so spoofed-IP floods cannot exhaust
    2 GB RAM.
- **Hard Request Body Cap (`BINML_MAX_REQUEST_BYTES=3145728` = 3 MB):**
  - Rejects oversized `POST` payloads with HTTP `413 Payload Too Large` *before* parsing CSV uploads.
- **Bounded Compute Concurrency:** `asyncio.Semaphore(2)` prevents simultaneous uploads/simulations
  from starving the 2-vCPU Lightsail event loop.
- **Admin Bearer Auth (`BINML_ADMIN_TOKEN`):**
  - Uses constant-time `hmac.compare_digest` to guard `/api/v1/alerts/{oid}/vetting`,
    `/api/v1/replay/*`, `/api/v1/simulate/inject`, and live-mode `/xmatch`.
  - **Mandatory before public launch:** generate a 32-byte token (`openssl rand -hex 32`) and set
    `BINML_ADMIN_TOKEN` in the Lightsail container/systemd environment so random visitors cannot
    pollute collaborator vetting logs or hammer upstream SIMBAD/Gaia TAP servers.
- **CORS Origin Lockdown:** Set `BINML_BROKER_CORS=https://roman.bramhaand.com,https://kunalb541.github.io`
  in production (instead of wildcard `*`).
- **CDN Cache Headers:** Read-only aggregate feeds (`/api/v1/skymap`, `/api/v1/feeds/alerts.atom`,
  `/api/v1/snapshot/tonight-roman.json`, `/api/v1/simulate/presets`) emit `Cache-Control: public, max-age=30`.
- **SQL Injection & Concurrency Safety:** 100% parameterized SQLite queries (`?` placeholders) +
  per-thread read-only WAL connections (`check_same_thread=False` avoided via thread-local pools).

### Layer 2 — Reverse Proxy & TLS ([`deploy/nginx-roman.bramhaand.com.conf`](../deploy/nginx-roman.bramhaand.com.conf) / [`deploy/Caddyfile`](../deploy/Caddyfile))
- **HTTPS (TLS 1.2/1.3) + HSTS:** Run `sudo certbot --nginx -d roman.bramhaand.com` (or use `Caddyfile`
  for automatic Let's Encrypt renewal), then enable `Strict-Transport-Security`.
- **Hide Server Version:** `server_tokens off;` in Nginx (removes `nginx/1.24.0 (Ubuntu)` banner).
- **Double Rate-Limiting at Nginx:** `limit_req_zone` caps both general traffic (`120r/m`, burst 40)
  and expensive `POST` routes (`10r/m`, burst 6) at the C-level reverse proxy before requests ever hit Python.

### Layer 3 — Cloudflare Free Edge (Recommended Before Slack/Reddit Launch — \$0/mo)
Put `roman.bramhaand.com` behind Cloudflare DNS Proxy (orange cloud):
1. **DDoS & Bot Protection:** Automatic L3/L4/L7 DDoS absorption + Free Bot Fight Mode.
2. **Origin IP Privacy:** Public DNS resolves to Cloudflare edge IPs rather than `50.19.86.103`.
3. **Edge Caching for Reddit/Slack Spikes:** Add a free Cache Rule caching `/static/*` (1 day) and
   `/api/v1/skymap`, `/api/v1/alerts`, `/api/v1/feeds/alerts.atom` (30–60 s) so 10,000 Reddit clicks
   hit Lightsail only ~1–2 times per minute!
4. **Origin Lockdown (Optional):** Once Cloudflare proxy is active, optionally restrict Lightsail
   ports `80/443` to Cloudflare IP ranges so attackers cannot bypass Cloudflare directly to `50.19.86.103`.

### Layer 4 — AWS Lightsail Host & IAM Hygiene
Current open Lightsail firewall ports on `roman-binml-broker` (verified `2026-12-10`): `80/tcp`, `443/tcp`, `22/tcp`.
Before public launch, execute these 5 host checks:
1. **Restrict SSH (`22/tcp`):** In Lightsail Networking, lock port `22` to **your home IP only** (or
   remove `0.0.0.0/0` and use AWS Lightsail browser SSH when traveling).
2. **Disable SSH Password Login & Install `fail2ban`:**
   ```bash
   sudo sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
   sudo systemctl reload ssh
   sudo apt-get update && sudo apt-get install -y fail2ban unattended-upgrades
   sudo systemctl enable --now fail2ban unattended-upgrades
   ```
3. **Zero AWS Credentials on the Web Server:** Never place AWS root keys or `~/.aws/credentials` on
   `roman-binml-broker`. When live MAST S3 read access is needed, MAST Roman Open Data is public
   (`--no-sign-request`); if writing SQLite backups to your private S3 bucket, use a bucket-prefix-only IAM key.
4. **Automated Daily SQLite Backup + Disk Alert:**
   ```bash
   # Cron daily at 03:15 UTC: safe online WAL snapshot (zero DB locking)
   sqlite3 /var/lib/roman-broker/roman_broker.db ".backup '/var/lib/roman-broker/backup_$(date +\%F).db'"
   find /var/lib/roman-broker -name 'backup_*.db' -mtime +7 -delete
   ```
5. **Uptime & Readiness Monitoring:** Point a free UptimeRobot / BetterStack monitor at
   `https://roman.bramhaand.com/api/v1/ready` every 5 minutes (checks SQLite health + free SSD > 0.5 GB).

---

## 3. 4-Tier Scaling Architecture (`1k → 200M` Roman Bulge Stars)

Because `BinML` is tiny (`~2 MB` ONNX model, `~2.7 ms/star` on 1 CPU thread, `O(1)` incremental per-star
bin state), the broker scales over **four orders of magnitude** without rewriting the architecture:

| Tier | Star Count / Traffic | Infrastructure | Est. Monthly Cost | Key Architectural Pattern |
|---|---|---|---:|---|
| **Tier 1 (Now — Preview & Early Season 1)** | `1k – 100k` active stars; `< 50 req/s` | Single Lightsail `small_3_0` (2 vCPU, 2 GB RAM, 60 GB SSD) + Cloudflare Free | **\$12 / mo** | Single ONNX container (`~180 MB` RSS), 256-star micro-batches (`< 80 MB` peak ingest RAM), SQLite WAL + compressed `lc_blobs` (~4 KB/star → `100k` stars = `~450 MB` DB!) |
| **Tier 2 (Public Launch / Season 1 Peak)** | `100k – 1M` tracked stars; Reddit/Slack spikes (`500+ req/s`) | Lightsail `medium_3_0` (4 GB RAM, **\$24/mo**) or `large_3_0` (4 vCPU, 8 GB RAM, **\$44/mo**) + Cloudflare edge caching | **\$24 – \$44 / mo** | 2–4 Uvicorn read workers (per-thread read-only WAL pools) + `1` dedicated ingest process (`BINML_BROKER_THREADS=1`) + Cloudflare 30–60 s caching on `/alerts`, `/skymap`, `/feeds/alerts.atom` |
| **Tier 3 (1M – 10M Stars — Multi-Season Archive)** | `1M – 10M` stars across Seasons 1–6 | Decoupled **Ingest Worker** (AWS Spot `c7i-flex` every 48 h, `~\$2/mo`) + stateless Web API (Lightsail `medium_3_0`) + S3/R2 light-curve archive | **\$30 – \$50 / mo** | Batch ingest pulls MAST S3 Parquet in `us-east-1`, scores on Spot CPUs, writes compact Parquet/SQLite snapshot + pushes raw light-curve shards to S3; web API serves metadata from Postgres/SQLite and streams light curves on demand |
| **Tier 4 (Full 200M-Star Roman GBTDS)** | All `~200M` bulge stars | Two-stage funnel: upstream **RAPID/MSOS L4** delta-flux pre-filter (`200M → ~200k–500k` variable/active stars per 48 h) → Spot ONNX pool | **\$50 – \$120 / mo** | Scoring `500k` active stars takes `~1,350 CPU-s` = **< 3 min on 8 vCPUs** (`< \$0.02`/run on Spot). Quiet stars stay untouched in MAST S3 and are fetched lazily only if queried by coordinates |

### Capacity Math (Verified Measurements)
- **Storage per star in SQLite WAL:** `~3.5 KB` compressed `lc_blob` + `~0.8 KB` `IncrementalEventBins` + `~0.5 KB` metadata/evolution ≈ **`~4.8 KB / star`** (`100,000` stars = **`~480 MB`**, `< 1%` of the 60 GB Lightsail SSD!).
- **ONNX CPU Throughput:** `~2.7 ms / star` single-threaded → `100,000` stars scored in **`~4.5 min`** on 1 vCPU (well inside Roman's 48-hour L2 cadence, leaving 99.8% of CPU idle for web visitors!).

---

## 4. 30-Day Pre-Release Testing, UI Polish & Public Launch Roadmap

Planned runway before general community announcement (**Roman/Rubin Slack, RGES-PIT, Reddit `r/astronomy` / `r/astrophysics`**):

- **Week 1 (Days 1–7) — Core Data & Model Training:**
  - Finish syncing all `144` gold-standard `v2.1` shards (`1.44M` events) to external SSD and train **BinML v2.1 (`BinMLv6`, 10-class)** locally in `ml-base` with zero-leakage 128/8/8 Train/Val/Test evaluation + RMDC26 cross-check.
  - Lock down live `roman-binml-broker` (`BINML_ADMIN_TOKEN`, `fail2ban`, SSH IP restriction, Nginx `server_tokens off`, daily SQLite backup).
- **Week 2 (Days 8–14) — Real-Data Stress Testing & Verification:**
  - Replay real **RGES-PIT RMDC26 (GULLS)** multi-season bulge streams through the live Lightsail broker; load-test with 10k–50k simulated stars + concurrent visitor benchmark (`k6` / `locust`) to verify RSS `< 400 MB` and p95 latency `< 150 ms`.
  - Test edge cases: drag-and-drop OGLE/KMTNet/RMDC26 CSV uploads, SIMBAD/Gaia/VSX TAP timeouts, empty/malformed uploads, and Atom feed readers.
- **Week 3 (Days 15–21) — Observatory UI/UX Design Polish (Active TODO):**
  - Iterate on visual hierarchy, typography, light-curve aesthetics, mobile/tablet ergonomics, information density, onboarding tooltips, and clear scientific caveats (honest framing of synthetic vs. live Roman Season 1 data).
  - Connect **`roman.bramhaand.com`** DNS + Cloudflare Free proxy + HTTPS TLS 1.3 + `UptimeRobot` probe on `/api/v1/ready`.
- **Week 4 (Days 22–30) — Packaging, Final QA & Public Announcement:**
  - Publish **`binml==1.0.0`** to PyPI from frozen `main` (exact **arXiv:2612.04300** release; see [`docs/releasing.md`](releasing.md)), plus preview release notes for `broker v1.5` & `BinML v2.1`.
  - Final security & provenance check (headers, rate limits, admin auth, SHA-256 stamps, zero broken links).
  - Public announcement across Roman/RGES-PIT Slack, Rubin TVS, and Reddit with live `https://roman.bramhaand.com` link + `pip install binml` + arXiv:2612.04300!
