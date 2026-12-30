# Operations, Security, Cost Ledger & Scaling Guide (`Bramhaand` · Rubin/LSST + Roman)

The [Bramhaand dashboard](https://www.bramhaand.com) serves live Rubin alerts and a [Roman commissioning archive](roman_archive.md). The separate replay API serves 120 synthetic events. This runbook describes **broker v2.47.5 and dashboard v5.22.0 on 27 December 2026**. See the [streaming plan](../unified_streaming_plan.md) for the incident record, image validation and release history.

## Experimental Rubin check

The [second opinion](rubin_second_opinion.md) defaults to off. Both processes should agree on `BINML_LSST_SECOND_OPINION`. The status endpoint reports the API setting as `second_opinion_enabled`. The additive table can remain on disk after disabling the feature or rolling back. Check idle capacity, worker memory and provider response times before enabling it. Do not run a separate production backfill for the experiment.

## Check the web app and the worker separately

The web app can respond while ingestion is stalled. Start with these read-only checks on `roman-binml-broker`. The status filter uses `jq`. [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) gives the last Rubin check, photometry counts, local TNS coverage gaps, worker diagnostics and retry queues.

```bash
curl -fsS http://127.0.0.1:8080/api/v1/health
curl -fsS http://127.0.0.1:8080/api/v1/ready
curl -fsS http://127.0.0.1:8080/api/v1/lsst/status |
  jq '{online, load_error, alerts: (.alerts | {total_objects, last_poll_utc, last_sync_cycle, enrichment, backfill_audit, catalog_retries, history_audit, tns_catalog})}'
docker stats --no-stream roman-binml roman-binml-ingestor
docker inspect --format '{{.Name}} {{.Config.Image}} {{.State.Health.Status}} restarts={{.RestartCount}}' roman-binml roman-binml-ingestor
df -h /srv/roman-binml/data
```

| Signal | Interpretation and action |
|---|---|
| Release | Compare `broker_version` in health, readiness and status responses with `info.version` in `/openapi.json`. Expect `2.47.5` and image `roman-binml:v2.47.5` on both containers. |
| `/ready` and `online` | Readiness covers the web app and Roman database. Rubin `online` indicates that the scorer loaded. Check `load_error` and the shared model mount if it is false. |
| `alerts.last_poll_utc` | The dashboard uses this timestamp for the last Rubin check. A recent poll can occur while a scheduled cycle is still running. |
| `alerts.last_sync_cycle` | Compare `finished_utc`, `elapsed_seconds` and `errors` across cycles. The worker touches `/tmp/binml-lsst-cycle` after a completed cycle, even if a source failed. The worker health check allows 10 minutes for startup and checks for a completion within 15 minutes. For stale cycles inspect `docker logs --since 15m --tail 100 roman-binml-ingestor`. |
| `alerts.enrichment` | `v91_current`, `fallback`, `pending` and `waiting_for_data` sum to `with_photometry`. Compare `pending_after` across cycles. Stage B attempts up to 20 eligible rows per cycle, reserving five slots for older records when the batch is full. |
| `alerts.backfill_audit.recent_scan` | `through_mjd` marks the last completed upper boundary. The cursor tracks an active scan. `head_mjd_watermark` in `alerts` can be ahead of this scan. The recent pass covers tied timestamps, overlaps 15 minutes and runs again after an hour without new data. |
| `alerts.backfill_audit.recovery` | Check `queued`, `next_due_utc` and `last_result`. Failed ANTARES IDs enter SQLite before the page advances. The worker can retry one due ANTARES locus after catalog work. New failures wait five minutes, then repeated failures back off from ten minutes to a day. The private queue survives rotation of the 128 historical page records. |
| `alerts.catalog_retries` | Compare `by_catalog` additions, repairs and net change since `tracking_since_utc`. Check `indexing` before comparing counts. One prediction can have several missing catalogs. Inspect `last_sync_cycle.stage_b.catalog_jobs` for SIMBAD, VSX and Gaia DR3. A successful negative lookup resolves that catalog. Deferred or failed lookups stay open. Later repairs preserve existing scores. |
| `alerts.last_sync_cycle.fink_tags` | Check the last success and next retry before interpreting an empty result. Gateway failures and timeouts defer remaining tags across restarts while other work continues. |

### Historical alerts and catalog availability

Inspect [history check counts](../unified_streaming_plan.md#rubin-history-checks-in-v2420) at `alerts.history_audit`. The checker shares a 12-second idle budget across up to four sequential histories. It requires five seconds left to start another and stops on deferral or shutdown. A partial screen is expected during initial indexing. Individual histories stay unchanged when source ownership cannot be established. Keep the pre-release SQLite backups for comparison.

Check `alerts.last_sync_cycle.stage_b.catalog_jobs` for SIMBAD and VSX availability. The reported delay is measured when the worker checked the provider. A failed VSX field stays paused even when the cache is full. A pending, failed or truncated query cannot establish that a counterpart is absent.

After a failed SIMBAD submission and its cooldown, the worker can substitute a single synchronous Harvard request for up to 26 positions. After a timeout, network failure or HTTP 5xx, a later synchronous pass can try IDIA then CDS. Each failure triggers a shared pause of at least five minutes. The worker respects rate limits, leaves truncated replies queued and records the responding mirror. Existing Harvard jobs remain on Harvard. The VSX archive uses one VizieR field per cycle at most. Harvard and IDIA share a service pause after a timeout or server error. A dated archive hit can restore a missing match. A miss still needs a direct lookup.

The worker requests revalidation of rotating TNS downloads. A stale or incorrectly dated file cannot advance contiguous coverage. Compare `through_utc`, `missing_hours` and `last_applied_utc` before interpreting a missing match. A valid replacement hour or a later complete daily snapshot can restore coverage.

## Local TNS catalog

To enable public [TNS CSV staging](https://www.wis-tns.org/content/tns-getting-started#Daily%20CSV%20staging), set `BINML_TNS_GUEST_NAME` to the operator’s real full name in the worker’s private environment only. TNS uses it to identify guest requests. No account or API key is required. Keep the value out of source control and logs.

The worker loads a full snapshot into `lsst_broker.tns.db` beside `lsst_broker.db`, then applies hourly updates. The web app reads the cache without polling TNS. Check `alerts.tns_catalog` in [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) for freshness. The dashboard uses `through_utc` for uninterrupted coverage and `missing_hours` for gaps. A later `last_applied_utc` can mean that a newer update arrived before a missing one. TNS reuses hourly filenames every 24 hours. The worker skips stale files, retries updates and reloads a full snapshot to repair gaps. An incomplete or stale catalog can miss a counterpart.

### Check mixed Rubin histories

Compare the object-specific first and latest observation times, signed fluxes and string IDs in the stored light curve with the upstream alert history. The [identity checks](../unified_streaming_plan.md#rubin-object-identity-in-v2400) also apply to retries. A prior release can read the new rows, but its worker can merge histories again. During rollback, keep ingestion paused until the affected interval and backup have been reviewed. Restoring an old database wholesale can discard later observations.

### If CPU or disk usage rises

Check both containers and compare several cycles. In the Lightsail console inspect CPU utilization and remaining burst capacity for the same period. Confirm exactly one scheduled ingestor and `BINML_LSST_AUTO_POLL_MINUTES=0` on the web app. The worker has half a CPU and 700 MiB of memory. Its 25-second interval starts after each cycle. Catalog repairs and targeted recovery share that interval. The public **Sync** button adds a separate quick ANTARES poll.

No Rubin object is left out. Objects with fewer than four usable points are stored and shown as Flat.

Recent and historical scans alternate in pages of up to 60 objects. After the first page a cycle keeps reading for `BINML_LSST_SCAN_SECONDS` (default 180, 0 means one page per cycle). It stops early when a search fails or when more objects of a page fail than succeed. With v9.1 enabled and at least 100 eligible records pending, a page is limited to 2–10 objects and refinement runs between pages. Lower the setting if the host runs out of burst credit.

Scans pause at `BINML_LSST_MAX_OBJECTS` stored objects (0 means no limit) and when less than 5 GB of disk is free, while the fast polls continue. `last_sync_cycle.scan_paused` in `/api/v1/lsst/status` then names the reason. Check it before investigating a stalled scan. A completed interval can still have unresolved IDs. They stay in the recovery queue.

ANTARES lets a query page to its first 9,950 results. The scans halve a time interval until it fits. All alerts of one exposure share one time, so a crowded exposure is divided by right ascension instead. An object observed again leaves the interval, and the rows behind it move up past the saved position. An interval of several pages is therefore read again, up to three times, until nothing new turns up.

Four of five objects have at most three alerts. The scans read their points from Fink, up to 100 objects per request, and use a history only if it has as many alerts as ANTARES reports, with the same newest alert. All other objects, and all objects for ten minutes after a failed request to Fink, are read from ANTARES one by one. Up to ten objects from the recovery queue are tried again in each cycle.

Each finished night is checked once both scans have passed it. The worker reads the Rubin ID of every object that ANTARES lists for the night, about 1,000 per request, and looks each one up in the database. Equal numbers are not enough: another object can take the place of a lost one. An ID that stands in several ANTARES records counts once a night. Up to 200 ANTARES records that need another look, because an object is lost or has a newer alert than the stored one, go to the recovery queue one by one. If there are more, the scan reads that part of the night again. One record can hold several Rubin IDs, so the limit counts records and not objects. Then the night is checked again, at most twice. Every request covers a part of the night with at most 1,000 records, so no record can move from one page to another. A part that is short or carries an error gives no result and is tried again after the others. After three failures it is read in halves, down to a single place at a single time, which then counts as `unreadable`. If no part can be read, the check goes on ten minutes later. It aims for at most a minute of a cycle, although a request that is under way can end later, and needs roughly 0.8 GB of downloads for a night of 290,000 objects.

Alerts can reach ANTARES after the scans have passed their night. Every night is therefore looked at again three days after its end. While something is missing or unreadable, further looks follow at growing distances of up to 30 days.

`alerts.backfill_audit.stream_check` in `/api/v1/lsst/status` holds the last seven checked nights: objects listed, stored and missing, `older` (ANTARES records whose newest alert is from Rubin and newer than the stored one, for example because it carries an artifact flag), `unreadable` (values in the ANTARES records that could not be read, such as an ID with decimals, and searches that always fail), and Fink's own totals. The dashboard shows the latest night and says that all objects are stored only if none is missing and nothing was unreadable. It also shows Fink's number if that is more than twice as high. ANTARES files an object under its newest alert, so its number for a night falls when objects are observed again, and is lower than Fink's.

A search that fails three times while ANTARES answers others is read in halves. Nothing is skipped. If the whole service fails, the scans wait at their positions.

Every edit of `broker/lsst_api.py` discards all prepared replays, because `replay_cache.scorer_key` includes the file. Put status and ingestion code elsewhere.

An object whose points all carry an artifact flag (saturated, trailed or off the image) is stored as `Flat` with `n_valid_obs` 0. Its points are kept under `flagged` in the light curve, apart from the usable ones, so no model reads them. The first usable point replaces the entry, and flagged points never replace usable ones. This applies to light curves from ANTARES. The reader of Fink's light curves (`pipeline/lsst/features_lsst_v2.py`) drops trailed and off-image points but keeps saturated ones, so there the models do read them.

Solar System objects have a table of their own, `lsst_solar_system`, and are not classified. ANTARES files an alert by its position, so one asteroid is spread over many of its records. The worker therefore takes only the Solar System IDs of each night from ANTARES, newest night first, and reads the whole light curve of each object from Fink, up to 20 objects per request. A step aims for about 40 seconds of each cycle: the first half for ANTARES and the remaining time for Fink. Before each request the network timeouts are set from the time that is left. They apply to connecting and to waiting separately, so a request that is under way can end later. After a failure ANTARES or Fink is left alone for ten minutes, while the other one is still used. An object is read again when a later night lists it. An object that Fink does not return stays in the queue and is asked for again, at least weekly. These objects do not count towards `BINML_LSST_MAX_OBJECTS`, but the 5 GB disk limit applies. Points are merged by their detection ID, so an old or incomplete answer never removes a stored point. Fink refuses a whole request if it does not know one of the names. Such an object is found by halving and then asked for alone, in turn with the others, so neither kind waits for the other.

`alerts.backfill_audit.solar_system` in `/api/v1/lsst/status` holds the number of stored objects and alerts, the objects still waiting, `behind` (the newest listed detection is still missing after three tries, which can also be that of a star at the same position), `unreadable` (values in the lists that could not be read, and searches that always fail), the nights listed so far, and `fink_alerts`, Fink's own total. The stored number should reach Fink's once `waiting` is 0. `/api/v1/lsst/solar-system` lists the objects, and `/api/v1/lsst/solar-system/{ss_object_id}` with `/lightcurve`, `/photometry.csv` and `/cutout` returns one of them. In the dashboard they are the entry "Solar System" of the class menu.

The counts in `/api/v1/lsst/status` read every stored object. When that takes longer than half a second, visits within the next 30 seconds share the result.

A previous connection leak exhausted file descriptors and filled the disk with repeated errors. Current SQLite readers close with their threads. Each container rotates three 10 MB log files. If disk space falls, check Docker logs, database sizes and local backup retention before intervening. Preserve the databases, their WAL files and the saved scan positions.

### Recreate or roll back the split deployment

Version 2.43.2 adds a nullable `base_score_json` column to `lsst_alerts`. Start the web process first so it can complete this additive migration before the worker opens the database. Preserve the column and database when rolling back. Older software ignores this column and cannot keep the base scores current. Recheck any records written by an older worker before resuming refinement. Avoid bulk rescoring the live database from rounded curves. Keep the original scoring metadata and a verified backup.

The host runs Docker directly. [Lightsail Compose settings](../deploy/lightsail-streaming.yml) describe the deployed layout. Both containers use `roman-binml:v2.47.5` and the existing `/srv/roman-binml/data:/data` mount. The generic Compose file uses a different volume.

1. Verify the database backups and record the active image, mount and worker scan positions. Stop the worker before the web app. Preserve the data mount.
2. Recreate the web app with the selected image, the original admin environment file, polling disabled and port `127.0.0.1:8080`. For rollback use the prior image and its matching configuration. Check readiness and the Rubin model.
3. Start one `roman-binml-ingestor` with `binml-broker ingest-daemon --poll-seconds 25` and the resource limits above. Keep the admin environment file on the web app only. Check the next completed cycle, queue counts and cursor progress.

---

## 1. Infrastructure and historical cost estimates

The broker runs in Northern Virginia (`us-east-1`). The original planning figures below cover selected resources. For current charges, compare the billing period, actual storage, snapshots, requests and transfer in the AWS account.

| Resource | Name / ID | Region / AZ | Spec | Monthly Cost | Notes |
|---|---|---|---|---:|---|
| **AWS Lightsail Instance** | `roman-binml-broker` | `us-east-1a` | `small_3_0`, 2 burstable vCPUs, 2 GB RAM, 60 GB SSD, 3 TB monthly outbound allowance | **\$12.00 / mo** | Web and ingestion containers share this host |
| **Lightsail Static IP** | `roman-binml-ip` (`<LIGHTSAIL_STATIC_IP>`) | `us-east-1` | Attached to `roman-binml-broker` | **\$0.00 / mo** | Free while attached to a running instance (\$0.005/hr if detached/idle!) |
| **Live Rubin feeds** | NOIRLab ANTARES v2 and Fink LSST | External HTTPS | Scheduled HTTP polling | **\$0.00 / mo** | Rubin objects and retry state share `/data/lsst_broker.db` |
| **Catalog matching** | SIMBAD, VSX and Gaia DR3 | External HTTPS | Scheduled and interactive checks | **\$0.00 / mo** | Saved results, provider-specific retries and labeled archive or mirror sources |
| **Cloudflare Free CDN / WAF** *(recommended before major traffic spikes)* | `www.bramhaand.com` | Global Edge | Free plan (DDoS, TLS, edge caching) | **\$0.00 / mo** | Proxies `www.bramhaand.com → <LIGHTSAIL_STATIC_IP>`, hiding origin IP (rotate static IP & restrict ports 80/443 to Cloudflare CIDRs when enabling) |
| **Optional Archival S3 Training Shards** | `s3://<YOUR_S3_BUCKET>` | `us-east-1` | `504` `v2.2` shards (`63.82 GiB` if retained in S3 Standard) | **\$0.00 – \$1.47 / mo** | Standard `$0.023/GB-mo`; **\$0.00/mo** once archived locally/deleted *(Spot generation nodes are all self-terminated)* |
| **Original budget** | | | | **\$12.00 / mo** | Up to \$13.47/mo with the listed optional S3 storage |

---

## 2. Security & Production Hardening Checklist (Breaker #12 Verified)

To withstand public community traffic and automated scanners on `https://www.bramhaand.com` without exhausting a 2 vCPU / 2 GB Lightsail host, protections are enforced across **four layers**:

Rubin replay uses the shared two-slot compute semaphore. A progressive page can borrow the second slot only if available, and returns slots between groups of up to eight epochs after the two preview pages. A focused request uses the same rate limiter and one original model batch. The process-local cache holds at most 512 pages and 12 MiB of encoded replay payloads. Pages expire after 30 minutes. A separate in-memory cache retains up to 24,000 prefix scores or 16 MiB of encoded values for up to 12 hours. The key covers object identity, encoded metadata, every normalized measurement through that epoch and the batch dimensions. Each loaded scorer has its own cache. A change to a measurement invalidates reuse from its epoch forward. These two memory caches clear on restart.

### Rubin light curves and cutouts

The object inspector fetches the stored light curve alongside its metadata. It
shows available signed measurements and limits while ANTARES responds. Unit,
range and error-bar changes share an outstanding lookup. The browser keeps up
to 20 results for up to 30 minutes and checks the object ID, update stamp,
latest observation and count before reuse. Refresh bypasses that result.

A sustained pointer hover can request one exact difference image, at most once
per ten seconds. This is disabled on phones and for data saver. The web
process shares overlapping requests for the same verified image and reuses
connections. Only requests pinned to a source ID use browser caching. An
unqualified latest image is always checked again. Each panel still checks
source ID, band, time and kind before display.

### Rubin replay backfill

Set `BINML_REPLAY_CACHE_DIR=/data/replay-cache` and `BINML_REPLAY_PREWARM=1` on one web process. The process scans every stored Rubin ID on startup and schedules the next full scan 30 minutes after completion. Each pass has a fixed upper row number. Between scans it checks for inserts and revisits the 512 most recent observations by object, using the index on `latest_mjd`. It checks between work slices, targeting a 15-second interval or one second when a 512-row insert batch fills. Work and CPU rest periods can delay these checks. Older repairs, deletions and reused row numbers can wait until the next full scan. New arrivals, corrected photometry and changes to position, host redshift or scorer identity enter the queue. An update to a catalog label alone needs no model work. No external catalog request runs during backfill.

When every queue has work, the scheduler targets 25% of processing time for objects with up to three inputs or alerts, 10% for four through 120 and 65% for longer histories. Other queues can use idle time. The scheduler charges each queue for work before its rest period. The scorer uses the original valid measurements grouped by observation time. Every other turn in a group reserves the oldest due object. New and requested histories can take priority turns. Any remaining long-history priority turn favors the 200 highest alert counts. When a visitor finishes a replay, the server retires any partial job for exactly the same inputs. One scoring slot stays available for visitors. A curve interrupted during calculation resumes at a saved page boundary. Errors retry after 30 seconds with exponential backoff up to one hour. Below 2 GiB free, new disk writes and background scoring pause to protect ingestion.

The v2 worker can prepare a short curve directly when the existing detectability test returns Flat at every epoch and the rescue model cannot apply. For a longer history with appended observations, the worker computes a fresh preview. It can then reuse consecutive pages if the original input revision, metadata, epoch boundaries, scorer, batch sizes and sequence widths match. It recomputes the milestones and leading classes for the combined curve. Other cases follow the ordinary replay path. A changed input invalidates any unfinished result.

The scan and the scoring rest after each slice of work, targeting a tenth of one CPU on average. The process clock counts all threads, so it also slows down while visitors use the site. `BINML_REPLAY_CPU_SHARE` changes the share (0.01 to 1). This host earns burst credit only while it stays below about 20% of its two CPUs, and the ingestor needs most of that. Raise the share only on a larger host.

Inspect progress on the web host without opening a public diagnostics panel.

```sh
docker exec roman-binml python -m broker.replay_queue
```

`total` counts records in the scan. `ready` counts complete histories including those whose public display is deferred. `ready_epochs` counts their distinct times. `partial` is a subset of pending work. `empty` means no usable points and `retry` means another attempt is due later. States with zero records can be absent. Compare repeated samples and `last_scan_unix` with the latest ingestion cycle. A new or repaired object can take a scan to enter the queue. The API always checks current inputs before serving a saved result.

The derived SQLite file is `rubin-replay-v2/plots.sqlite` under the cache directory. Each record holds at most 1 MiB compressed and 4 MiB decoded. The archive has no count-based eviction or time limit. Each complete plot is independent of TNS reports. Set the prewarm flag to `0` to stop the consumer while retaining saved results. To verify a prepared plot, request `?progressive=true&defer_timeline=true` and confirm that the point count equals `total_epochs` and `next_page` is null.

### Layer 1 — Application Protections (Built into [`broker/api.py`](../broker/api.py), [`broker/lsst_api.py`](../broker/lsst_api.py), [`broker/lsst_db.py`](../broker/lsst_db.py))
- **Security HTTP Headers (every response) + CSP on HTML:**
  - `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`, plus `Content-Security-Policy` (`object-src 'none'; frame-ancestors 'none'; base-uri 'self'`) on HTML responses.
- **Bounded Per-IP Token-Bucket Rate Limiter (`BINML_RATE_LIMIT_RPM=30`):**
  - Enforced across ALL compute-, ingest-, export-, and external-TAP-expensive routes:
    - `POST /api/v1/classify/*` (full prefix covering `/upload`, `/roman`, `/alert`), `POST /api/v1/simulate/*`, `POST /api/v1/replay/*`, `POST /api/v1/lsst/classify/*`, `POST /api/v1/lsst/ingest/*`, `POST /*/xmatch`, `POST /*/vetting`
    - `GET /api/v1/alerts.csv`, `GET /api/v1/vetting/export.csv`, `GET /api/v1/lsst/alerts.csv`, `GET /*/periodogram`, `GET /*/prob-curve`
  - Returns HTTP `429` + `Retry-After`. Bounded to at most `4,096` tracked IPs (`OrderedDict` LRU) so spoofed-IP floods cannot exhaust 2 GB RAM.
  - Trusts `X-Real-IP` / rightmost untrusted `X-Forwarded-For` hop ONLY when the TCP peer matches `BINML_TRUSTED_PROXY_IPS` (production: `127.0.0.1,::1,172.16.0.0/12`, CIDR-aware) — preventing client header spoofing.
- **Hard Streaming Request Body Cap & Packet Bounds (Breaker #12):**
  - Rejects oversized `POST` payloads (including chunked `Transfer-Encoding` without `Content-Length`) above `BINML_MAX_REQUEST_BYTES=3145728` (`3 MB`) with HTTP `413 Payload Too Large`.
  - `_validate_packet_list_bounds` caps packet list fields (`sources`, `diaSources`, `forcedSources`, `photometry`, `prv_candidates`, `alerts`, `timeseries`, etc.) to `<= 5,000` rows; malformed non-list inputs and zero-observation packets return clean HTTP `422` (never `500`).
  - `_is_safe_oid` validates object and locus identifiers. Fink and ANTARES JSON readers enforce 10 MiB and 24 MiB limits respectively.
- **CSV Formula Injection & Atom XML Hardening:**
  - All string cells in `/api/v1/alerts.csv`, `/api/v1/vetting/export.csv`, and `/api/v1/lsst/alerts.csv` neutralize leading `=`, `+`, `-`, `@`, `\t`, `\r`, `\n` formula characters while preserving real numbers. Atom XML strips illegal control bytes and URL-encodes `oid`.
- **Isolated Compute Concurrency & Non-Blocking Background Polling:**
  - `asyncio.Semaphore(2)` caps concurrent CPU classification/simulation work so uploads never starve the 2-vCPU event loop.
  - The scheduled worker runs separately from the web app. A web-process lock coalesces interactive refresh requests. The lock applies within that process only.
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
5. **Monitor both services.** Probe [readiness](https://www.bramhaand.com/api/v1/ready) and track the most recent completed worker cycle through [Rubin status](https://www.bramhaand.com/api/v1/lsst/status).

---

## 3. 4-Tier Scaling Architecture & Co-Hosted Capacity Math

These scenarios preserve the original capacity estimates. Recheck throughput, storage per object and memory on the deployed release before sizing a larger host.

| Tier | Star / Alert Count & Traffic | Infrastructure scenario | Est. Monthly Cost | Key Architectural Pattern |
|---|---|---|---:|---|
| **Tier 1 (current host)** | Measure stored objects and completed cycles via Rubin status | Lightsail `small_3_0` | **\$12 / mo** | Separate web and ingestion containers with shared SQLite WAL stores |
| **Tier 2 (Public Launch / Season 1 Peak)** | `100k – 1M` tracked objects; Reddit/Slack spikes (`500+ req/s`) | Lightsail `medium_3_0` (2 vCPU, 4 GB RAM, 80 GB SSD, **\$24/mo**), `large_3_0` (2 vCPU, 8 GB RAM, 160 GB SSD, **\$44/mo**), or `xlarge_3_0` (4 vCPU, 16 GB RAM, 320 GB SSD, **\$84/mo**) + Cloudflare caching | **\$24 – \$84 / mo** | 2–4 Uvicorn read workers (read-only WAL pools) + `1` dedicated ingest worker (`BINML_BROKER_THREADS=1`) + Cloudflare 30–60 s caching on `/alerts`, `/lsst/alerts`, `/skymap`, `/feeds/alerts.atom` |
| **Tier 3 (1M – 10M Objects — Multi-Season Archive)** | `1M – 10M` stars/transients across Rubin Y1–Y10 & Roman S1–S6 | Decoupled **Ingest Worker** (AWS Spot `c7i-flex`, `~$2/mo`) + stateless Web API (Lightsail `medium_3_0`) + S3/R2 light-curve archive | **\$40 – \$75 / mo** | Batch ingest pulls ANTARES/Fink/MAST S3 in `us-east-1`, scores on Spot CPUs, writes compact Parquet/SQLite snapshot + sharded light-curve bundles to S3; web API serves metadata and streams light curves on demand |
| **Tier 4 (Full 200M-Star Roman GBTDS + Full Rubin Nightly Stream)** | All `~200M` bulge stars + `10M/night` Rubin stream | Upstream pre-filter (**ANTARES / Fink / RAPID** `→ ~200k–500k` active objects) → Spot ONNX pool | **\$60 – \$140 / mo** | Scoring `500k` active Roman stars takes `~1,350 CPU-s` = **< 3 min on 8 vCPUs** (`< $0.02`/run on Spot); quiet catalog stars remain in MAST S3 and are fetched lazily by coordinates |

### Earlier capacity measurements and planning assumptions
- **Measured `roman_broker.db` SQLite WAL storage per star (`lc_blob` + `bin_state` + `prob_history` + indexes):**
  - Day 24 mid-season: `bin_state ~4.7 KB` + `lc_blob ~6.9 KB` + metadata ≈ **`~12.5 KB / star`** (`100k` stars ≈ **`~1.25 GB`**).
  - Day 72 full season: `bin_state ~12.2 KB` + `lc_blob ~9.6 KB` + `prob_history`/indexes `~3–5 KB` ≈ **`~22–25 KB / star`** (`100k` stars ≈ **`~2.3–2.5 GB`**, `< 5%` of the 60 GB Lightsail SSD; skipping `lc_blobs` for `Flat` stars cuts this by `> 50%`).
- **Measured `lsst_broker.db` SQLite WAL storage per Rubin transient (`lsst_alerts` + zlib `lc_blob` + indexes):**
  - Metadata + 20-class sky/balanced JSON + 95% conformal sets ≈ `~2–3 KB/object`, plus zlib-compressed 6-band `lc_blob` (strictly capped at `<= 2,000` points) ≈ `~2–10 KB/object` → **`~5–13 KB / object`**.
  - `10,000` live Rubin objects (full `young_rubin_transients` backlog) ≈ **`~50–130 MB`**; `100,000` objects ≈ **`~0.5–1.3 GB`** (`~2%` of the 60 GB Lightsail SSD).
- **Original single-container ONNX measurements.** These figures predate the split worker, v9.1 enrichment and persistent retry queues.
  - In the original single-container benchmark, Roman `gapaware.onnx` and three `BinML-LSST v2` ONNX models used about 115 MiB RSS with one inference thread, dynamic sequence trimming and `max_batch_size=4`. Measure each current container separately.
  - Roman throughput: `~2.7 ms/star` single-threaded (`100k` stars in `~4.5 min`). LSST 3-seed throughput: `~5–7 ms/alert` (`150`-alert incremental ANTARES cycle scores in `~1 s` of CPU time).
- **AWS Cost & Burst Guardrails:** Lightsail `small_3_0` has burstable CPU (~20% baseline), so enable Cloudflare caching before major community announcements so burst credits do not drain; outbound transfer above `3 TB/mo` bills `$0.09/GB`; Lightsail automated snapshots bill `$0.05/GB-mo`.

---

## 4. Production Milestone Status & Launch Roadmap

### Completed Milestones (`[DONE]`)
- **`[DONE]` Stream recovery in v2.39, 25 December 2026.** The split deployment adds independent recent and historical scans, durable ANTARES recovery, per-catalog retries, verified Rubin cutouts and signed photometry. The [release record](../unified_streaming_plan.md) includes the image checks and known coverage limits.
- **`[DONE]` `BinML v2.2` 10-Class Roman Pipeline & 5-Dataset Validation:** Generated full `504`-shard (`5.04M` events) `v2.2` corpus, trained 3-seed `BinMLv6` post-calibrated ensemble (`T_ens = 0.8655`, `ECE = 0.00197`, `q95_ens`, continuous Mahalanobis OOD, epistemic JSD), stress-tested across `3.6M` unseen S3 shards (`0.9738` Macro-F1, `0.00130` ECE, `0 / 349,138` `Flat → NonPSPL` at `p >= 0.99`), and validated strictly zero-shot across **all 5 public Roman / WFIRST datasets (`149,997` star-seasons)** ([`docs/scientific_verification_v2.md`](scientific_verification_v2.md)).
- **`[DONE]` `BinML-LSST v1` (PLAsTiCC 14-Class) & `BinML-LSST v2` (ELAsTiCC v2 20-Class):** Built the continuous-time 6-band `ugrizy` Fourier Transformer, validated `v1` across PLAsTiCC + unseen Class-99 + ELAsTiCC v2 + `Zenodo-ML`, and trained the 3-seed **`BinML-LSST v2`** 20-class (`uLens-Single` + `uLens-Binary`, 15-D observation-time metadata) `H100:2` DDP ensemble on `1.545M` ELAsTiCC v2 objects (`87.77%` 20-class Acc / `0.8637` Macro-F1 / `0.00123` ECE; `88.08%` / `0.9007` official 19-class; `98.55%` 5-broad; `99.996%` 2-top; `21.43 MB` opset-17 ONNX; [`docs/lsst_architecture.md`](lsst_architecture.md)).
- **`[DONE]` Earlier dashboard launch.** The v4.1 dashboard combined live Rubin observations and Roman replay, direct ANTARES light curves, sky search, 15 Rubin and 14 Roman simulator presets, and universal alert classification. The original rollout recorded over 5,500 Rubin objects.
- **`[DONE]` `BinML-LSST v2` Full Benchmarks 1–5 & Publication Figures:** Completed all 5 benchmarks locally on MPS ([`results/lsst_v2/lsst_v2_ens3_eval.json`](../results/lsst_v2/lsst_v2_ens3_eval.json)) — Benchmark 1 (`154,936` test: `87.77%` 20-class / `88.08%` 19-official / `98.55%` 5-broad / `99.996%` 2-top / `0.00123` ECE), Benchmark 2 (`+1d` `64.65%` → `+60d` `84.99%` → `full` `87.77%`), Benchmark 3 (`86.97%` live parity, `86.87%` no-photo-z, `85.31%` pure photometry, Year-1 3-band `7d/14d` `54.21%/58.76%` with `maha95 92.0%/85.0%`, 1-band `r` `61.95%`), Benchmark 4 (unseen Mira OOD `AUROC = 0.9544`), Benchmark 5 (`Zenodo-ML` `>175×` uLens selectivity) — and generated both visually verified figures (`docs/figures/lsst_v2_ens3_overview.png`, `docs/figures/lsst_v2_external_transfer.png`).
- **`[DONE]` Breaker #6–#12 Scientific & Security Hardening:** Enforced Nginx + FastAPI `/api/v1/classify/` & `/api/v1/lsst/*` rate limits, packet list bounds, `422` validation, OID path-traversal blocks, `10–24 MB` upstream HTTP caps, `1 MB` zip-bomb caps, non-destructive DB merge, word-boundary TNS spectroscopic matching, `BINML_ADMIN_TOKEN` Bearer auth via `broker.env`, and `BINML_LSST_ONNX_DIR` auto-preference for `v2`.

### Active & Remaining Milestones (`[TODO]`)
- **`[TODO]` `BinML-LSST v2.1` Real-Rubin Domain-Adaptation & Early-Horizon Fine-Tuning:** Export live Rubin alerts from `bramhaand.com` (`5,500–10,000+` ANTARES loci, anchored on temporally split confirmed TNS & VSX Galactic objects), fine-tune the 3-seed ensemble at low LR with short-baseline (`+1d..+45d`) & live-ANTARES metadata-dropout replay, recalibrate 128-D Mahalanobis & Mondrian conformal quantiles on real Rubin embeddings, and hot-swap the ONNX bundle live.
- **`[TODO]` Validate and activate the ten-class Roman v2.2 scorer.** Verify the ONNX bundle, class order, preprocessing, calibration and conformal coverage on held-out events. The original 2018 WFIRST cadence experiment reduced off-peak OOD from 18.6% to 1.9% using `expected_per_bin = bin_width / nominal_cadence`.
- **`[TODO]` Edge/Host Hardening & Load Verification Before Wide Publicity:** Confirm Cloudflare orange-cloud proxy + origin firewall lockdown (`80/443` restricted to Cloudflare CIDRs), SSH IP lock + `fail2ban` + daily dual-DB backup cron (`roman_broker.db` + `lsst_broker.db`), UptimeRobot probe on `https://www.bramhaand.com/api/v1/ready`, and `k6`/`locust` load test at 10k–50k stored objects (`p95 < 150 ms`).
- **`[TODO]` PyPI Release (`binml==1.0.0`) & Public Community Announcement:** Publish frozen `binml==1.0.0` from `main` (exact [arXiv:2612.04300](https://arxiv.org/abs/2612.04300) release; [`docs/releasing.md`](releasing.md)), then announce `https://www.bramhaand.com` across Roman/RGES-PIT Slack, Rubin TVS, and Reddit.

---

## 5. Next-Phase Multi-Survey Expansion Roadmap (`[TODO]`)

The current deployment uses Rubin HTTP feeds and Roman replay. Additional sources need recorded-packet validation and source-specific configuration.

1. **Live Roman Operations Cutover (Jan–Feb 2027, `[TODO]`):** Connect `broker/ingest/roman_live.py` to live **RAPID Kafka** and **MAST S3 (`us-east-1`)** streams during commissioning/early science ops (Jan 1, 2027) and switch `BINML_BROKER_MODE=live` for GBTDS Season 1 (Feb 12, 2027).
2. **Joint Rubin/LSST + Roman Galactic Plane Cross-Match (`[TODO]`):** Automatically cross-match live Rubin Galactic Plane alerts in `lsst_broker.db` against Roman GBTDS footprints in `roman_broker.db` to surface joint optical (`ugrizy`) + NIR (`F087/F146/F213`) microlensing parallax targets.
3. **Zero-Shot Space Photometry Adapters (`[TODO]`):** Add thin adapters mapping **TESS** (1–3 stitched sectors), **Kepler/K2** (`30 min`, `70–90 d`), and **PLATO** single-band light curves into the `F146` slot (`F087`/`F213` masked) and benchmark on public MAST/Lightkurve catalogs.
4. **Targeted `BinML v2.3` Real-Data & Ground-Precursor Fine-Tune (`[TODO]`):** Close the two real-star domain gaps diagnosed on `RGES-PIT/FalsePositives` — long-period red-giant **ellipsoidal binaries (`P = 20–150 d`)** and slower/GP-smoothed **Dwarf Nova (`CV`)** rises — plus add ground-precursor diurnal/weather gap masks (**PRIME**, **KMTNet**, **MOA-II**, **OGLE-IV**).
