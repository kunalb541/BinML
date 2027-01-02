# Operations, Security, Cost Ledger & Scaling Guide (`Bramhaand` · Rubin/LSST + Roman)

The [Bramhaand dashboard](https://www.bramhaand.com) serves live Rubin alerts and a [Roman commissioning archive](roman_archive.md). The separate replay API serves 120 synthetic events. This runbook describes **broker v2.49.0 and dashboard v5.24.0, prepared on 31 December 2026**. See the [streaming plan](../unified_streaming_plan.md) for the incident record, image validation and release history.

## What the counters answer

| Question | Evidence |
| --- | --- |
| Did new data reach the worker? | Compare successive `alerts.last_sync_cycle` timestamps, feed results and errors. A recent health response alone cannot answer this. |
| Are older intervals still being scanned? | Check `alerts.backfill_audit`, outstanding recovery and the effective object limit. A poll can succeed while interval scans wait. |
| Did the current model refine this object? | Check score provenance and `alerts.enrichment`. A fallback score can exist while a refinement is deferred. |
| Is the full probability plot ready? | Check the [replay queue](#rubin-replay-backfill) or the returned epoch count for that object. Public status has no global count of completed plots. |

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
| Release | Compare `broker_version` in health, readiness and status responses with `info.version` in `/openapi.json`. Expect `2.49.0` and image `roman-binml:v2.49.0` on both containers. Until the rollout they report `2.48.0`. |
| `/ready` and `online` | Readiness covers the web app and Roman database. Rubin `online` indicates that the scorer loaded. Check `load_error` and the shared model mount if it is false. |
| `alerts.last_poll_utc` | The dashboard uses this timestamp for the last Rubin check. A recent poll can occur while a scheduled cycle is still running. |
| `alerts.last_sync_cycle` | Compare `finished_utc`, `elapsed_seconds` and `errors` across cycles. The worker touches `/tmp/binml-lsst-cycle` after a completed cycle, even if a source failed. The worker health check allows 10 minutes for startup and checks for a completion within 15 minutes. For stale cycles inspect `docker logs --since 15m --tail 100 roman-binml-ingestor`. |
| `alerts.enrichment` | `v91_current`, `fallback`, `pending` and `waiting_for_data` sum to `with_photometry`. Compare `pending_after` across cycles. Stage B refines batches of up to 20 eligible rows beside the scan, reserving five slots for older records when the batch is full. |
| `alerts.backfill_audit.recent_scan` | The scan of new alerts. `cursor` is its position between `floor_mjd` and `target_mjd`. `gaps` lists the parts below `through_mjd` that are still unread, repairs first and then the newest day. Those with a `night` are read again because the nightly check missed objects there. Those with `history` are slices of older history whose search kept failing. `by_kind` counts pages and new objects for new alerts (`recent`), gaps (`gap`) and older history (`backfill`). `progress_utc` is when each last got further. If it stands still while there is work, look at the log. `last_window` is the last completed interval. The scan covers tied timestamps, overlaps 15 minutes and runs again after an hour without new data. |
| `alerts.backfill_audit.progress` | How far the scan of new alerts is. It has left nothing unread before `complete_to_mjd`, which is `behind_days` older than `newest_mjd`, the newest alert that the worker has seen. `watermark_is_old` is true if the last fast poll had an error and so did not save that time as its own mark. `unread_days` is the length of all unread parts, and what lies in two of them counts once. Slices of older history count here but not in `behind_days`. Parts that are read again are not included. `repairs` counts them. |
| `alerts.backfill_audit.recovery` | Check `queued`, `next_due_utc` and `last_result`. `most_attempts` belongs to the entry that has failed most often, and `longest_wait_hours` estimates the scheduled backoff for that many attempts. A nightly check can bring a retry forward, so actual elapsed time may be shorter. Failed ANTARES IDs enter SQLite before the page advances. The worker can retry one due ANTARES locus after catalog work. New failures wait five minutes, then repeated failures back off from ten minutes to a day. The private queue survives rotation of the 128 historical page records. |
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

The scans read pages of up to 60 objects. Eight of ten pages go to the newest night, one to unread parts of the days before and one to older history. The place in this order is saved, so short cycles and restarts do not change it. A scan without work leaves its pages to the others: once the newest night is read, unread parts get nine of ten pages and history one. Every second page for unread parts goes to the oldest one, so that it is read even if new parts keep coming. Nothing waits for a search that keeps failing. After three failures while ANTARES answers others, the interval of new alerts or the slice of older history goes to `gaps` and the scan continues beside it. There it is halved after every three failures, and each half is a part of its own, up to 100 parts. Parts whose last page failed share every fourth page for unread parts. A page that raises or ends the process counts as a failure too. If a single place at a single time never answers, the scan goes on behind it. The nightly check then counts it as `unreadable` and has it read again. ANTARES counts as answering if at least one search of the fast poll did. During an outage nothing changes.

One interval of new alerts covers at most half a day, which holds one observing night. If the scan is further behind, or if the next night begins before the interval is read, the unread rest goes to `gaps` day by day. What is left of the interval that was being read starts again at its first row, because objects leave it while it waits. Saved objects cost no request. Nothing is skipped. As long as the scans read more than arrives, a new alert waits for hours and not for the whole backlog. A gap stays in the list until it is read. Version 2.48.0 and older ignore `gaps` but keep them. After a rollback those parts wait until a newer version runs again.

After the first page a cycle keeps reading for `BINML_LSST_SCAN_SECONDS` (default 180, 0 means one page per cycle). It stops early when a search fails or when more objects of a page fail than succeed. Up to five objects whose ANTARES history lags behind the search result do not count if the page also holds saved objects. They wait in the recovery queue. Timeouts and server errors always count. After HTTP 429 the worker starts no head poll, scan page, queue retry, night check or Solar System step until the time in `Retry-After` has passed (60 seconds to one hour), and the cycle reports `scan_paused`. If the limit was reached while the scan read a page, the scan waits five minutes longer, so that the smaller steps get their turn. A step that is already running starts no further request either. Pieces of a night that were put off keep their place and do not count as failed. Objects of an interrupted page that still need their history or a catalog that the site uses go to the recovery queue. The others are saved. After the scan, a cycle tries the due objects of the recovery queue again for up to 60 seconds. It stops after three failures in a row. The history audit has its own pause. Lower the setting if the host runs out of burst credit.

Refinement runs beside all of this in a thread of its own, from the first page of a cycle to its end. The first batch starts at once, each further one when 20 eligible records wait. After a batch that fails as a whole it rests 30 seconds. `stage_b` adds up `checked`, `upgraded` and `errors` of the cycle. Its other fields describe the last batch. A batch asks the star catalogs, ANTARES and Fink at the same time. With v9.1 enabled and at least 100 eligible records pending, a page is limited to 2–10 objects. Before each page after the first the scan waits up to 30 seconds for room, so most pages are full. After HTTP 429 from ANTARES, objects that need its catalogs stay pending until the time has passed. Until then a cycle refines only one batch, of objects that ANTARES has not reported.

Scans pause at `BINML_LSST_MAX_OBJECTS` stored objects (1,000,000 in the Lightsail manifest, 250,000 if unset, 0 means no limit) and when less than 5 GB of disk is free, while the fast polls continue. `last_sync_cycle.scan_paused` in `/api/v1/lsst/status` then names the reason. Check it before investigating a stalled scan. A completed interval can still have unresolved IDs. They stay in the recovery queue.

ANTARES lets a query page to its first 9,950 results. The scans halve a time interval until it fits. All alerts of one exposure share one time, so a crowded exposure is divided by right ascension instead. An object observed again leaves the interval, and the rows behind it move up past the saved position. An interval of several pages is therefore read again, up to three times, until nothing new turns up.

Four of five objects have at most three alerts. The scans read their points from Fink, up to 100 objects per request, and use a history only if it has as many alerts as ANTARES reports, with the same newest alert. All other objects, and all objects for ten minutes after a failed request to Fink, are read from ANTARES one by one. Up to ten objects from the recovery queue are tried again in each cycle.

After an interrupted page, a failed ANTARES fast poll leaves the scan position intact even if the saved attempt count has reached three. Once ANTARES responds, the worker can divide an interval that repeatedly fails.

During an upgrade from 2.48.0, a night with pending individual retries may wait for other retries too. The old queue kept deadlines without linking each ID to its night. The worker records the latest pending deadline once and waits until no entry remains due at or before that time. A partially completed reread starts over with fresh counts. Other eligible nights can proceed.

Each finished night is checked once both scans have passed it, at the earliest twelve hours after its end. A night that touches the interval being read or a gap has to wait. The other nights are checked meanwhile, also while the lost objects of one night are read again. The worker reads the Rubin ID of every object that ANTARES lists for the night, about 1,000 per request, and looks each one up in the database. Equal numbers are not enough: another object can take the place of a lost one. An ID that stands in several ANTARES records counts once a night. Up to 200 ANTARES records that need another look, because an object is lost or has a newer alert than the stored one, go to the recovery queue one by one. If there are more, that part of the night goes to the front of `gaps` and is read again, also while new alerts arrive. It is saved together with the result of the check. One record can hold several Rubin IDs, so the limit counts records and not objects. Then the night is checked again, at most twice. If its objects went to the recovery queue, it waits until each of them was asked for once more, also those that were in the queue before. Every request covers a part of the night with at most 1,000 records, so no record can move from one page to another. A part that is short or carries an error gives no result and is tried again after the others. After three failures it is read in halves, down to a single place at a single time, which then counts as `unreadable`. If no part can be read, the check goes on ten minutes later. It aims for at most a minute of a cycle, although a request that is under way can end later, and needs roughly 0.8 GB of downloads for a night of 290,000 objects.

Alerts can reach ANTARES after the scans have passed their night. Every night is therefore looked at again three days after its end. While something is missing or unreadable, further looks follow at growing distances of up to 30 days.

`alerts.backfill_audit.stream_check` in `/api/v1/lsst/status` holds `checking_since_utc`, the start of the check that is running, and the last seven checked nights: objects listed, stored and missing, `older` (ANTARES records whose newest alert is from Rubin and newer than the stored one, for example because it carries an artifact flag), `unreadable` (values in the ANTARES records that could not be read, such as an ID with decimals, and searches that always fail), and Fink's own totals. `missing` adds up all checked nights. `confirmed_missing` counts only nights whose lost objects have been read again since. `rereading` is true while one still waits for that. The dashboard shows the latest night and says that all objects are stored only if none is missing and nothing was unreadable. It also shows Fink's number if that is more than twice as high. ANTARES files an object under its newest alert, so its number for a night falls when objects are observed again, and is lower than Fink's.

A search that fails three times while ANTARES answers others is read in halves. Nothing is skipped. If the whole service fails, the scans wait at their positions.

Every edit of `broker/lsst_api.py` discards all prepared replays, because `replay_cache.scorer_key` includes the file. Put status and ingestion code elsewhere.

An object whose points all carry an artifact flag (saturated, trailed or off the image) is stored as `Flat` with `n_valid_obs` 0. Its points are kept under `flagged` in the light curve, apart from the usable ones, so no model reads them. The first usable point replaces the entry, and flagged points never replace usable ones. Light curves that the worker reads through Fink's tags follow the same rule. There a forced measurement at the time of a saturated point is left out as well, and flagged points are kept under `flagged` beside usable ones too. The step stands in `broker/ingest/fink_lsst.py`, because an edit of `pipeline/lsst/features_lsst_v2.py` would discard all prepared replays. The v9.1 refinement asks Fink for the detections again. There a saturated one is left out of the source features and of the choice of an image, for all objects.

Nothing stored is repaired by this rule. The archive does not accept a shorter light curve of the same time, and the poll of Fink's tags skips objects that it knows. An object stored earlier keeps its points and its score until a newer detection arrives. A repair of single objects is a step of its own that needs a review.

Solar System objects have a table of their own, `lsst_solar_system`, and are not classified. ANTARES files an alert by its position, so one asteroid is spread over many of its records. The worker therefore takes only the Solar System IDs of each night from ANTARES, newest night first, and reads the whole light curve of each object from Fink, up to 20 objects per request. A step aims for about 40 seconds of each cycle: the first half for ANTARES and the remaining time for Fink. Before each request the network timeouts are set from the time that is left. They apply to connecting and to waiting separately, so a request that is under way can end later. After a failure ANTARES or Fink is left alone for ten minutes, while the other one is still used. An object is read again when a later night lists it. An object that Fink does not return stays in the queue and is asked for again, at least weekly. These objects do not count towards `BINML_LSST_MAX_OBJECTS`, but the 5 GB disk limit applies. Points are merged by their detection ID, so an old or incomplete answer never removes a stored point. Fink refuses a whole request if it does not know one of the names. Such an object is found by halving and then asked for alone, in turn with the others, so neither kind waits for the other.

`alerts.backfill_audit.solar_system` in `/api/v1/lsst/status` holds the number of stored objects and alerts, the objects still waiting, `behind` (the newest listed detection is still missing after three tries, which can also be that of a star at the same position), `unreadable` (values in the lists that could not be read, and searches that always fail), the nights listed so far, and `fink_alerts`, Fink's own total. The stored number should reach Fink's once `waiting` is 0. `/api/v1/lsst/solar-system` lists the objects, and `/api/v1/lsst/solar-system/{ss_object_id}` with `/lightcurve`, `/photometry.csv` and `/cutout` returns one of them. In the dashboard they are the entry "Solar System" of the class menu.

The counts in `/api/v1/lsst/status` and the worker's own counts read indexes (`_COUNT_INDEXES` in `broker/lsst_db.py`) and not the whole `lsst_alerts` table. When the status counts take longer than half a second, visits within the next 30 seconds share the result.

The first start of a release with these indexes builds them. The table is read once for each of the eight, and other writers wait during that time, for at most 30 seconds before they fail. Do this while the table still fits in memory, before a higher object limit. An older release ignores the indexes and SQLite keeps them up to date, so a rollback needs no extra step.

A previous connection leak exhausted file descriptors and filled the disk with repeated errors. Current SQLite readers close with their threads. Each container rotates three 10 MB log files. If disk space falls, check Docker logs, database sizes and local backup retention before intervening. Preserve the databases, their WAL files and the saved scan positions.

### Recreate or roll back the split deployment

Version 2.43.2 adds a nullable `base_score_json` column to `lsst_alerts`. Start the web process first so it can complete this additive migration before the worker opens the database. Preserve the column and database when rolling back. Older software ignores this column and cannot keep the base scores current. Recheck any records written by an older worker before resuming refinement. Avoid bulk rescoring the live database from rounded curves. Keep the original scoring metadata and a verified backup.

The host runs Docker directly. [Lightsail Compose settings](../deploy/lightsail-streaming.yml) describe the deployed layout. Both containers use `roman-binml:v2.49.0` and the existing `/srv/roman-binml/data:/data` mount. The generic Compose file uses a different volume.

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

## 2. Application controls and deployment checks

The application enforces request and workload limits. Proxy settings, edge services
and host policies depend on the deployment. Verify them independently before
describing the running service.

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

Read `states.ready`, `states.pending`, `states.retry` and `states.empty` inside the
`states` object. A missing state has zero records. `states.ready` includes complete
histories whose public class is deferred. `states.empty` means no usable input.
`states.retry` means another attempt is scheduled.

At the top level, `total` counts jobs in this archive, `ready_epochs` counts the
distinct times in ready histories and `partial` counts jobs whose saved page is
greater than zero. A partial job is already included in the totals. Compare
`last_scan_unix` with the ingestion cycle time. A new or repaired object can take
a scan to enter the queue. The API checks current inputs before serving a saved result.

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
  - `asyncio.Semaphore(2)` caps concurrent CPU classification/simulation work to limit contention on the 2-vCPU event loop.
  - The scheduled worker runs separately from the web app. A web-process lock coalesces interactive refresh requests. The lock applies within that process only.
- **Admin Bearer Auth (`BINML_ADMIN_TOKEN`):**
  - Constant-time `hmac.compare_digest` guards `/api/v1/alerts/{oid}/vetting`, `/api/v1/replay/*`, `/api/v1/simulate/inject`, live-mode `/xmatch`, `?force=true` on `/xmatch`, `/api/v1/lsst/ingest/poll`, and `save=true` on `/api/v1/classify/roman`, `/api/v1/classify/alert`, `/api/v1/lsst/classify/fink-live/*`, and `/api/v1/lsst/classify/antares-live/*`.
  - Admin `save=true` on Roman alerts preserves the global replay `current_day` clock (`advance_clock=False`), and LSST `save=true` refuses empty IDs (`saved: false`).
  - Stored in `/srv/roman-binml/broker.env` (`chmod 600`, loaded via `--env-file`) so the secret never appears in `docker ps` argv or bootstrap logs.
- **CORS, CDN Cache Headers & Readiness Probe:**
  - `BINML_BROKER_CORS="https://www.bramhaand.com,https://bramhaand.com,https://roman.bramhaand.com,https://kunalb541.github.io"`.
  - Read-only aggregate feeds (`/api/v1/skymap`, `/api/v1/feeds/alerts.atom`, `/api/v1/snapshot/tonight-roman.json`, `/api/v1/simulate/presets`, `/api/v1/lsst/snapshot/tonight-lsst.json`) emit `Cache-Control: public, max-age=30`.
  - `GET /api/v1/ready` returns HTTP **`503`** when DB health fails or the rounded free space is at most `0.50 GiB`.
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

### Layer 3. Optional edge services

Edge caching is a deployment option. Check response headers and cache keys,
especially query parameters, before enabling it. Keep private, authenticated
and administrative responses out of shared caches. Verify freshness of public
status, variable object data and versioned assets separately.

### Layer 4. Host and backups

Check available storage on the persistent volume, log rotation, restart counts
and CPU burst capacity. Record the actual proxy and firewall configuration in
the private operations log. Preserve one scheduled ingestion worker.

Take consistent SQLite backups of both event stores with the SQLite backup
API or `.backup`. Record the snapshot time and software revision. Test restores
in isolation and verify the recovered counts, scan positions and latest timestamps.
Treat the Roman and Rubin databases, local catalog and derived replay archive
as separate stores. Preserve the replay archive across ordinary upgrades.
Before any retention change, check that a usable recovery point exists away
from the host.

---

## 3. Historical capacity scenarios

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

## 4. Release and research boundaries

- **Rubin.** The deployed pipeline already uses v2.1 for the initial classification
  and v9.1 for eligible refinements. [Historical evaluations](lsst_architecture.md)
  document different cohorts. Confirm the loaded version and the result stored for
  the object before comparing scores.
- **Roman.** [Program 1054](roman_archive.md) supplies a read-only archive. The
  replay API serves synthetic events. A live source needs independent validation
  of packets, identifiers, timing, baselines and recovery. The [Roman proposal](proposal.md)
  lists the remaining checks. The ten-class research model is separate.
- **Capacity.** Compare the arrival rate with completed scans and replay throughput
  over the same interval. Track CPU headroom, disk growth, retry age and visitor
  latency before changing worker limits. A larger object count alone says little
  about completeness.
- **Distribution.** The [release guide](releasing.md) distinguishes software
  versions from manuscript tags. A documentation update requires no service rollout,
  model replacement or package publication.
