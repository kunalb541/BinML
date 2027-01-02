# Bramhaand unified streaming

[Dashboard](https://www.bramhaand.com/) · [API explorer](https://www.bramhaand.com/docs) · [OpenAPI schema](https://www.bramhaand.com/openapi.json) · [Operations](docs/operations_security_scaling.md)

## Release 2.49.1, prepared on 2 January 2027

The deployed version is the one that `broker_version` reports. Broker v2.49.1 reports its version in the OpenAPI schema and as `broker_version` on the health, readiness and status endpoints. Dashboard v5.24.0 displays this separately from the classification model. The research package remains at 1.0.0.

See [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) for the last check and the number of objects with photometry. The TNS timestamp marks the end of uninterrupted catalog coverage. Missing hourly updates can persist even when later ones have arrived.

The public [Rubin status endpoint](https://www.bramhaand.com/api/v1/lsst/status) reports the model bundle, the counts of current v9.1 scores, fallbacks and pending objects, and the last completed worker cycle. The count of cataloged objects includes historical backfill. It cannot establish complete coverage of the Rubin stream. The [web readiness endpoint](https://www.bramhaand.com/api/v1/ready) covers the Roman application and its database.

| Component | Live behavior |
| --- | --- |
| Web | `roman-binml:v2.49.1`, container `roman-binml`, loopback port 8080 behind nginx. The web process prepares Rubin plots locally. The [Roman archive](docs/roman_archive.md) is independent of the 120 synthetic replay events. Interactive cross-match reads shared storage on every request and checks the observation date. |
| Worker | Worker image `roman-binml:v2.49.1`, container `roman-binml-ingestor`. Launches `binml-broker ingest-daemon --poll-seconds 25`. Up to half a CPU and 700 MiB. The delay starts after a cycle finishes. |
| Rubin | ANTARES and Fink HTTP polling, adaptive time slices, and Stage B in batches of 20 beside the scan. Solar System objects are read into a table of their own and are not classified. Known ANTARES loci skipped when unchanged. New observations invalidate stale enrichments. |
| Optional streams | Kafka requires a configured source, credentials where applicable, and the Kafka-capable worker image. The ten-class Roman v2.2 sidecar needs its own validated ONNX bundle and calibration metadata. Neither is active here. |

## Which backfill is running?

1. **Alert ingestion.** [The worker](broker/lsst_sync.py) runs fast ANTARES and
   Fink polls before checking capacity for the recent and historical scans.
   With the [manifest](deploy/lightsail-streaming.yml) limit of 1,000,000 stored
   objects, both scans and targeted recovery pause at capacity. The fast polls
   can still add new objects. Check the running configuration before diagnosing a stall.
2. **Catalog recovery and refinement.** External lookups can retry after ingestion.
   A resolved lookup can record the absence of a match. Use `alerts.enrichment`
   to assess score coverage independently of the catalog retry counts.
3. **Classification replay.** The web process prepares probability plots from
   stored photometry. New and corrected inputs can enter its queue automatically.
   Use the [queue report](docs/operations_security_scaling.md#rubin-replay-backfill)
   for ready, pending and retry counts. Compare its last completed scan with the
   last ingestion cycle. The public object total alone cannot establish completion.

The [Roman archive](docs/roman_archive.md) and the synthetic Roman replay API
are independent of those Rubin queues.

## Refinement beside the scan in v2.49.1

Version 2.49.0 stored about 79,000 new objects a day, while Fink counted about 139,000 (25 to 31 December 2026). About three quarters of the scan time went into refinement, which ran between two pages and mostly waited for other services. Now it runs beside the scan, and a batch asks the star catalogs, ANTARES and Fink at the same time. Objects whose first reading failed get up to 60 seconds per cycle instead of ten attempts.

In a simulation with the measured delays the scan stores about twice as many new objects per hour, with the same refined results. The speed on the production host has not been measured. After the upgrade compare whole days of new objects, the entries in `alerts.backfill_audit.recovery`, `scan_paused` and the CPU credit, which can fall slowly at the higher pace. The model, thresholds, labels, database tables and prepared replays stay unchanged.

## New alerts first in v2.49.0

After the upgrade to 2.48.0 the scan of new alerts was more than four days behind, because it shared its pages equally with older history and read one interval of any length. Now eight of ten pages go to the newest half day, one to unread parts of the days before and one to older history. What is still unread when the next night begins goes to a list, from which it leaves only when it has been read. Every second page for that list goes to the oldest part. A search that keeps failing does not hold up the others.

The nightly check runs while the scan is behind, for every night that both scans have passed and that holds no unread part. It had never run on the live site before. `alerts.backfill_audit.progress` shows how far the scan is. See the [operations guide](docs/operations_security_scaling.md#if-cpu-or-disk-usage-rises).

Indexes for the public counts keep the status fast with more objects. The first start builds them. Saturated points no longer reach the Rubin models when an object is stored or refined. Objects stored earlier are not changed. The optional second opinion can name RR Lyrae and eclipsing binaries from Gaia DR4 and stays off. The model, thresholds, labels and prepared replays stay unchanged.

Measured beforehand on a copy of the live database and on a made-up sky, not on the production host: the time to build the indexes, a whole nightly check and how fast the backlog shrinks.

The manifest raises the object limit to 1,000,000 as the second step of the catch-up. At the rates of 30 December 2026 that number is reached about three days later, with a Rubin database of 2.9 GB and 1.5 GB of prepared replays. Both are projections. The next step depends on the CPU credit, the free disk and the time of the status answer after this one.

## Every Rubin alert in v2.48.0

The scans stood still from 28 December at one exposure with 11,153 objects, because ANTARES shows only the first 10,000 results of a query, and both scans pause at the configured number of stored objects. The new version divides a crowded exposure by position and reads for up to 180 seconds per cycle instead of one page. Histories of one to three alerts come from Fink in groups of up to 100 and count only if they agree with ANTARES. The page size of 60 objects, and of 2 to 10 while 100 or more records wait for refinement, applies to each of these pages.

The worker looks up every Rubin ID that ANTARES lists for a finished night and shows the result in the dashboard and under `alerts.backfill_audit.stream_check`. It looks again three days later, because alerts can arrive late. Solar System objects and objects whose points all carry an artifact flag are now stored. See the [operations guide](docs/operations_security_scaling.md#if-cpu-or-disk-usage-rises).

The manifest sets the object limit to 500,000 as the first step of the catch-up. Later steps depend on the measured CPU credit, disk growth and errors. The speed on the production host and a whole night from start to end have not been measured. The model, thresholds, labels and prepared replays stay unchanged.

## Replay scheduling in v2.47.6

The background worker checks for new IDs and updates to recently observed objects between full scans. It divides processing time among three queues, giving most of the time to long histories when all three queues are busy. For an extended history, the worker checks the original measurements, metadata, scorer and batch dimensions before reusing any saved pages. The complete plot still has one point per distinct observing time.

## Historical release notes

The following entries describe the behavior and measurements of each release.
For current commands use the [operations guide](docs/operations_security_scaling.md).

## Faster inspection in v2.47.5

Rubin shows stored photometry during the ANTARES lookup and reuses verified image requests. Background replay targets a tenth of one CPU, measured across work and rest. It can take longer to complete during visits. Requested histories and fresh observations have priority. Otherwise the worker alternates older jobs with long histories from the top of the alert list. Existing replay files remain valid.

The independent [Roman field](docs/roman_archive.md) covers 9,839 sources and 424,340 measurements. Coordinates and source numbers are searchable without downloading every light curve. No live Roman feed or classifier is enabled by the archive.

## All Rubin histories in v2.47.4

Visitors can inspect one epoch during a replay. When a full plot is unavailable, the dashboard requests a short preview before filling the stored epochs across the whole timeline. Each model batch retains its original sequence width. The web process reuses cached pages for the same input revision and scorer, with a 30-minute lifetime. A separate 12-hour cache reuses unchanged observation prefixes as the history grows. Every object has a place in the [replay queue](docs/operations_security_scaling.md#rubin-replay-backfill). The web process uses one scoring slot, rotates among three history lengths and records unfinished pages on disk. Completed plots are returned only after validation against the current inputs and model.

## Rubin review in v2.47.0

The dashboard groups the winning supernova and microlensing subtypes and keeps each original class score available. It distinguishes plotted points from stored alerts and model inputs. The phone sky map offers a compact class picker and opens crowded positions by exact ID.

The [second opinion](docs/rubin_second_opinion.md) uses a separate table with invalidation on primary changes. It defaults to off. If enabled it runs in the existing worker’s spare time. The paper, primary weights and deployed classification thresholds remain unchanged. The [experimental lens protocol](experimental/rubin_dr4/lens_protocol.md) applies to offline studies only.

## Phone dashboard in v2.46.1

The phone queue waits for an explicit selection before loading a light curve and starting replay. The inspector verifies the requested object ID and preserves the mounted list for return navigation. Only the public interface and release metadata changed.

## Rubin sky map in v2.46.0

The [map](https://www.bramhaand.com/?view=skymap) uses a single [position snapshot](https://www.bramhaand.com/api/v1/lsst/skymap) per prior instead of paging through full alerts. It draws up to 5,000 valid positions with the same display rules as the queue. The selected class and viewport change locally. Stored coordinates, model inputs and class scores are unchanged.

The dashboard loads the selected object and queue alongside status checks. The queue requests compact rows. The inspector verifies the stored light curve by ID before plotting the full ANTARES series or its stored fallback. Switching views stops outstanding replay requests.

## Rubin replay in v2.45.0

Compare the gray intervals in Calendar with consecutive timestamps in the stored history. A sparse preview alone cannot establish an observing gap. Check that the progress bar disappears after completion, that observation numbers follow the cumulative valid count, and that a hidden tab pauses further work. Refresh a completed, unchanged paged replay and verify that only page zero is needed when browser storage is available. A new scorer or changed input revision must force new computation.

## Rubin replay in v2.44.0

Check that page zero includes every one of the first 64 epochs on a long stored curve and eight later points including the last. Follow each continuation with the same revision. Each adds up to 48 epochs. After sorting, every distinct valid time should appear once. A revision change should restart the replay. Confirm that gray ticks have no class score and that the early view keeps real dates while separating visits by epoch. Compare the number of stored measurements with the number read individually at the latest epoch.

## Probability charts in v2.43.6

Compare the two rows of time labels at the same observation. On live Rubin replays, check the UTC date against the server timestamp and MJD against the stored TAI value, especially near midnight. If UTC is unavailable, the calendar row uses TAI throughout. Verify both rows after zooming, including on the simulated Rubin and Roman charts.

## Signed photometry and catalog recovery in v2.43.5

Compare signed nJy with the AB magnitude of the absolute flux, including a negative detection, a limit and a change of time range. Difference images for close opposite signs load on request. Verify both observation IDs and times before using a comparison. A sign reversal has no effect on scoring.

A failed synchronous SIMBAD query can advance from Harvard to IDIA to CDS after a service failure and a shared pause. Keep the successful mirror. Return to asynchronous Harvard jobs when all three fail with service errors. Never change mirrors to bypass a rate limit.

## Rubin classification checks in v2.43.4

The domain checks are read-only. Confirm that a prior change filters before pagination and that the same sky and balanced labels appear on the object page. Verify that stale and sparse rows are excluded. Host sensitivity checks run only on interactive v2 simulations and uploads with host metadata. Preserve deferred cases, underlying scores and the worker cadence.

The worker reads the Gaia parallax field used by both catalog providers. Fink parent records must match the requested integer ID. Older single-object photometry responses that omit the ID column remain supported. At identical coordinates and epoch a shorter ANTARES history can add a missing host redshift or link while retaining the richer photometry and its score.

A leading class outside its nominal prediction set triggers review. The [retrospective model audit](experimental/rubin_audit/README.md) separates scores by reference cohort. The experimental fits remain offline. Check the deployed sky-prior agreement by family and model stage under `prospective_tns.named_agreement`. A saved TNS type alone cannot establish independent performance or prediction timing.

## Rubin classifications in v2.43.2

The Rubin stream displays Flat through three valid model inputs. This is a display rule. It leaves the stored scientific outputs available for analysis. A catalog entry, including a TNS name, remains visible on a deferred row.

For accepted light curves, SQLite stores the light-curve score separately from the published refinement. The worker and interactive cross-match both start from that original score. A new base deferral immediately clears the previous refinement. New active measurements can leave a prior result in storage while the worker catches up. The inspector withholds the earlier result. A richer curve at the same epoch invalidates an old refinement.

Legacy refined rows may lack an original score. An interactive refresh can still query catalogs. A new accepted observation set supplies a new base score. Replaying rounded stored photometry with incomplete metadata cannot recover the original model inputs exactly. Existing historical classifications have not been recomputed.

## Alert sorting in v2.43.1

The Rubin **Most alerts** sort ranks by the available detection count. Forced measurements are excluded. Dashboard v5.13.4 makes **Most alerts** the default. **Most model inputs** ranks by base model inputs. A refreshed external light curve may contain newer or additional measurements. Changing the display order leaves the stored predictions unchanged.

## Recovery changes in v2.43.0

The broker separates verified Solar System detections from stationary objects on a shared locus before scoring. It checks the full history including the latest alert, even if that alert belongs to the moving object. The saved epoch and position are specific to the stationary source. The worker retains the existing historical page cursor, retry ledger and scoring configuration.

Independent catalog and Fink object queries now overlap. Failed SIMBAD jobs can switch to one synchronous search after the pause. The VizieR VSX archive prefers Harvard and can use IDIA on a later pass after a service failure. The worker checks the date of each TNS archive even after requesting cache revalidation. See the [recovery guide](docs/operations_security_scaling.md#historical-alerts-and-catalog-availability).

## Rubin history checks in v2.42.0

In [Rubin status](https://www.bramhaand.com/api/v1/lsst/status), `alerts.history_audit` reports a preliminary i-band screen. Each eligible stored row has at least ten distinct valid i-band detection times spanning at least 30 days. Repeated times count once. Forced limits do not count. These thresholds describe sampling only. They do not certify a microlensing test set, unique astrophysical sources or negative labels.

The worker screens up to 500 unindexed rows during idle time after existing catalog and locus retries. For up to four eligible historical ANTARES rows per pass within a single 12-second deadline, it compares the complete upstream locus and alert history with every stored detection. It requires a one-to-one match by object, full observation time, band, signed flux and uncertainty at storage precision. The repair fills missing decimal object and source IDs in order. It preserves all measurements, catalog results, scores, models and history cursors. A changed row is checked again. The historical repair does not reset predictions or split mixed curves.

- `screened` counts indexed rows in the latest worker snapshot. `eligible` is the number passing the i-band screen.
- `verified` counts eligible rows with consistent object IDs and distinct source IDs across all detections. `recovered` is the subset whose current IDs came from the historical repair.
- `pending` and `deferred` distinguish first checks from temporary failures. Provider pauses persist across restarts. `review` includes conflicting, ambiguous and changed histories. `unsupported` includes independent or forced histories without suitable ANTARES evidence.

## Local TNS comparisons in v2.41.0

The [candidate list](https://www.bramhaand.com/api/v1/lsst/tns/candidates?limit=10&offset=0) includes Rubin positions with exactly one object in the local [Transient Name Server catalog](https://www.wis-tns.org/content/tns-getting-started#Daily%20CSV%20staging) within one arcsecond. It excludes ambiguous positions and withholds timing unless each detection carries the selected Rubin object ID. Many older histories lack that evidence. The worker records when it first verifies the stored history. Only that timestamp can establish local presence before receipt. Check the linked TNS record and its reporting and discovery groups before interpreting a match.

The earliest stored Rubin detection must precede TNS report receipt. Rubin records the [exposure midpoint in TAI](https://sdm-schemas.lsst.io/ppdb.html). The broker converts it to UTC for comparisons from 1 January 2017 up to, but excluding, 28 June 2027. The observation can reach Bramhaand later through backfill. Report receipt differs from the discovery observation and can precede public release. The interval establishes neither a prediction time nor discovery priority. These matches leave model scores unchanged.

## Rubin object identity in v2.40.0

An ANTARES locus is a position-based grouping. Several Rubin object IDs can occur together, even in the same band at the same time. Separate survey IDs do not establish that the underlying astronomical sources are distinct. Enter a locus in live lookup and choose an ID to see the associated detections.

The worker checks the complete history against the advertised count, newest alert, observation times and object list. Each Rubin point must have an exact object ID and a unique source ID matching its alert. The worker partitions before scoring, uses coordinates from each group and omits shared catalog metadata from the initial score. Each eligible object then goes through the existing Stage B process. A repair can move an object's latest observation earlier. An outstanding enrichment request can write only against the original observation and row.

- The worker revisits mixed groups during scheduled scans and individual retries. The checkpoint covers the sorted IDs, newest alert, observation time and count. A changed history that leaves all four unchanged can still escape detection.
- Legacy ANTARES records must match the complete upstream evidence in band, time, signed flux and uncertainty. Available point IDs must agree. Conflicting measurements or ambiguous identities remain unresolved. Independent histories are preserved. The sibling rows, cleanup of stale scores and catalog jobs, and the checkpoint commit together. No bulk rewrite occurs at startup.
- Each mixed group has a limit of 12 IDs. If a group would exceed the remaining page budget, scanning resumes before that group. If the group exceeds an entire page budget, the worker queues it for a separate retry. Groups larger than the verification limit need review.
- Page `scored` counts loci. `extra_objects` counts writes beyond the first object at each scored locus. Worker cycle totals count individual objects. A historical or recent scan does not establish full-stream completeness.

## Catalog progress in v2.40.0

See `alerts.catalog_retries.by_catalog` in [Rubin status](https://www.bramhaand.com/api/v1/lsst/status) for per-provider counts. Added and repaired counts start at `tracking_since_utc`. A completed negative search counts as a repair. Due jobs may be waiting for a provider cooldown. The net queue change includes stale jobs removed after changes to the observations. A duplicate error leaves its existing deadline intact. Failed Gaia batches move behind other due positions and reserve fewer older slots on the next attempt. VSX keeps completed direct results on timeout and discards expired fields when a refresh fails.

## Recent observations and missed objects in v2.39

The fast poll prioritizes new observations and can fill its batch before it reads a complete time interval. A second scan now saves the prior boundary and checks the interval independently with `rubin_all`. It includes objects sharing the same observation time, overlaps the previous boundary by 15 minutes and revisits that window after an hour when the head is quiet. Newer arrivals cannot move the end of an in-progress scan. Recent and historical pages take turns using the existing backfill budget. Each keeps its own offset across restarts. Dense intervals subdivide before reaching the upstream pagination limit.

In [Rubin status](https://www.bramhaand.com/api/v1/lsst/status), `alerts.backfill_audit.recent_scan` tracks recent scans and `alerts.backfill_audit.recovery` tracks the ANTARES locus retry queue. Counts describe repeated scan attempts and retries. Use `through_mjd` as the last completed upper boundary. A completed scan can have unresolved objects.

- Failed ANTARES locus IDs go into a private SQLite queue before the cursor advances. The upgrade imports failures still present in the rolling audit. Later audit rotation cannot drop these jobs. An invalid page keeps its previous offset.
- The worker retries at most one due locus in the idle interval after catalog repairs. New failures wait five minutes. Further failures back off from ten minutes to one day. The worker checks the locus, source IDs, observation times and history counts. Ambiguous multi-object histories remain unresolved. A newer or equally recent result already saved in the meantime wins.
- To compare two small public samples, run `python scripts/check_rubin_coverage.py --limit 3 --json` with the broker dependencies. This read-only check compares a curated Fink tag with ANTARES, a sample in the most recent historical ANTARES interval with Fink, and both with the deployed broker. Exit codes are 0 for every sampled object found, 1 for missing objects and 2 for incomplete or ambiguous checks. The worker may still be working toward the sampled dates.
- Older late arrivals, a history revision with an unchanged latest observation time, and changes in upstream page order can still escape detection. A sample cannot establish full-stream completeness.

### What the recent sample measured

On 25 December, 46 of 180 sampled ANTARES loci were excluded as solar-system observations. The broker had an observation at the expected time or later for all 134 eligible loci. Of those, 31 grouped several Rubin object IDs. In that sample, 33 secondary IDs lacked their own broker row. Earlier stored light curves do not consistently identify the object for each point. Splitting these histories requires the original associations from upstream.

## Catalog and stream recovery in v2.38

- **Fink tag requests** share a retry timer across worker restarts. When the service times out or returns a gateway error, the worker leaves the remaining tags for later and continues other work. It resumes at the next tag after a one-minute delay, doubling to a maximum of 15 minutes for repeated failures. A longer server-specified delay takes precedence up to one day. In Rubin status, `alerts.last_sync_cycle.fink_tags` distinguishes empty results, failures and deferred requests and shows the last success and next retry time.
- **SIMBAD** moves a failed batch behind other due objects. After a five-minute pause the worker tries a smaller batch, down to ten targets, and increases the limit again after success. Unresolved objects stay in the queue.
- **VSX** tracks the archive and direct service separately. An archive miss leaves a direct search eligible even when no new alerts arrive. A failed direct probe pauses direct requests for 15 minutes.
- **Saved predictions** keep their scores when two independent catalog repairs finish together. The worker merges only results for the same alert, observation and coordinates with unchanged prediction data. Malformed catalog responses remain unresolved. The upgrade adds an archive deadline to the retry table and leaves the alert table and model files intact.

## Reading Rubin images

Click a detection on the light curve to open **Science**, **Template** and **Difference** for one observation. Science shows the exposure and Template shows the reference. The Difference image is the signed residual after image matching and subtraction. The images use separate display stretches. Compare the signed flux rather than the apparent brightness of individual PNGs. A bright source in the template can be consistent with a negative detection. See [Rubin’s explanation of subtraction](https://www.rubin.community/t/cutout-types-in-alerts/10619) and [Fink photometry](https://doc.lsst.fink-broker.org/data/photometry/).

- Diamonds denote negative difference flux. Their plotted magnitude uses the absolute flux. Open triangles denote upper limits. The magnitude API returns `is_negative` alongside `is_upper_limit`. The stored photometry CSV retains the signed flux and leaves the ordinary AB magnitude blank for negative values.
- [Fink identifies each detection by diaSourceId](https://doc.lsst.fink-broker.org/services/api/imagesearch/). Keep these integers as strings in JavaScript. Each panel checks the ID, band, time and image kind. Older stored data can recover an ID only from a unique match in band and time with consistent signed flux. Missing data leaves the panel unavailable. Sky imagery is confined to Sky mode.
- The preview uses the latest verified observation. The model selects the detection with the largest absolute reported signal-to-noise ratio. New refinements store the selected band, time and signed PSF flux when image features are used. In Rubin status, `alerts.last_sync_cycle.stage_b.cutouts_used` reports how many upgraded predictions used cutouts. Classifications can use other inputs when images are missing.
- Verified PNGs can be reused for one hour by exact object, source and channel. The latest observation is resolved from an index cached for two minutes. The broker retries HTTP 502, 503 or 504 once on image or source lookups unless the provider specifies a retry delay. Background batches share a budget of three retries.
- The `alerts.catalog_review` field in Rubin status lists the ten newest qualifying disagreements between the sky-prior classifier and AAVSO VSX. These are suggestions for inspection. They leave the classifications intact.

### Live checks on 25 December 2026

Across 12 observations, all 36 PNGs matched their named array best by pixel rank correlation, including four observations where the original FITS primary planes also agreed with the arrays. An upstream gateway outage interrupted the initial check. After recovery, the public broker returned the same 36 grayscale pixel grids as Fink. Two examples illustrate the sign convention.

| Object | Detection | Band | Science flux (nJy) | Template flux (nJy) | Difference PSF flux (nJy) |
| --- | --- | --- | ---: | ---: | ---: |
| [171387543027712216](https://www.bramhaand.com/?view=lsst&oid=171387543027712216) | 171387543027712216 | z | 60,612 | 167,634 | −104,378 |
| [171387544719065196](https://www.bramhaand.com/?view=lsst&oid=171387544719065196) | 171387544719065196 | z | 18,735 | 4,876 | +13,687 |

Run `python -m pytest tests/test_rubin_stamps.py tests/test_lsst_signed_lightcurve.py tests/test_catalog_review.py` and `node --test tests/test_rubin_cutouts.cjs` for offline regression checks. Tests use simulated responses. A specific historical screenshot requires the source ID to reproduce exactly.

## Catalog routes introduced in v2.36

The live alert queue and pending catalog checks are different counts. An alert can already have a valid physics score while more than one external lookup is pending. In [Rubin status](https://www.bramhaand.com/api/v1/lsst/status), compare `alerts.catalog_retries` and `alerts.last_sync_cycle.stage_b.catalog_jobs` over several cycles. Repairs count successful checks, including a completed cone search with no counterpart. A successful lookup does not establish a scientific identification.

On December 25 the [CDS service notice](https://simbad.cds.unistra.fr/) reported degraded Strasbourg services. The main SIMBAD route returned 404, the Harvard service reported no available synchronous connection and IDIA timed out. The Gaia ESA response identified a full synchronous queue of 150 jobs. The VSX API returned a gateway timeout. The same direct failures were observed on the workstation and Lightsail. Retrying the same direct queries could not keep up with new alerts.

The scheduled worker now uses these routes. The interactive cross-match button still requests direct checks.

- **Gaia DR3** uses one temporary asynchronous ESA TAP job with up to 40 cones. Fresh observations take priority. Older direct checks can fill the rest. Results are validated before assigning the nearest source to each position and the worker requests job cleanup. Invalid or unavailable replies trigger backoff. One production-host test returned 33 positive results from 40 positions.
- **SIMBAD** uses a Harvard TAP job of up to 80 queued positions. The worker records a private job handle in SQLite, checks it on a subsequent pass and requests deletion after a terminal response or 30 minutes. Rubin status shows the job state without its handle. A mirror result represents the mirror's data. The CDS notice dates Harvard's snapshot to October 14, 2026.
- **VSX** retains direct checks with a 15-minute pause after an outage. One archived [VizieR VSX](https://vizier.idia.ac.za/viz-bin/VizieR-3?-source=B%2Fvsx%2Fvsx) field can be fetched per cycle. Each field covers a two-degree square with a search margin. Only positive counterparts within five arcseconds can repair a missing match. The page labels the archived source and date. Missing archival results leave the live check outstanding.
- **Review flags** compare a high-confidence sky-prior prediction (at least 90%) to a close VSX match within one arcsecond. The initial mappings cover unambiguous RR Lyrae types and eclipsing systems with measured periods of at most a day. A discrepancy is a review prompt. A nearby catalog entry may be a different source. No scores or training data are changed.

The settings below describe earlier releases where their routes differ. The current worker continues checking the ANTARES fallback during its idle interval. It does not send a second synchronous Gaia or SIMBAD request during that interval.

## Catalog repairs and backfill audit in v2.35

The worker uses up to 12 seconds of the existing 25-second idle interval for catalog repairs. Each idle pass allows up to two historical ANTARES loci and one direct catalog provider. The direct Gaia lookup can group ten positions into one request. After a failed group the next eligible probe uses one position. The v2.35.1 worker accounts for direct service availability separately from successful ANTARES recoveries. Incomplete replies remain retryable.

- The SQLite queue is keyed by object and catalog. A fresh failed match waits five minutes. Failed retries back off to one day. The worker indexes earlier records in 500-row transactions and resumes after restarts. Each record can have several missing catalogs. Successful queries with no counterpart count as resolved lookups.
- After two completely failed Stage B batches for a provider, its background calls pause for two minutes. Continued failures increase that pause to 15 minutes. The idle worker skips direct providers that were entirely unavailable in the last batch. Interactive requests are independent.
- On the initial scan the worker can revisit an ANTARES locus to verify a candidate from an older payload without measured separation. Recovered matches on the cross-match response have `post_score=true`. They can update the displayed counterpart and searchable metadata. They never rewrite an existing model prediction, its input history or observation date. Results from changed observations, coordinates or a concurrent replacement are discarded.
- The [Rubin status endpoint](https://www.bramhaand.com/api/v1/lsst/status) includes `alerts.catalog_retries` for queue counts by source and most recent attempt results. Check `indexing` before comparing queue sizes. `alerts.backfill_audit` covers up to 128 recent ANTARES historical page attempts. Filtered, duplicate, scored and failed rows sum to consumed rows. Fetch errors are separate, and an invalid page cannot move the cursor. Repeated page visits count again. Failed locus IDs stay in SQLite for targeted recovery and are excluded from public responses.

## Stage B scheduling in v2.34

Each full batch reserves five of twenty slots for the oldest eligible observation times. The remaining fifteen go to the newest eligible records, including stale scores. The eligibility check requires stored photometry, coordinates and an active class prediction. The Flat guard only returns Flat and Active probabilities, so those records stay searchable while awaiting additional data. New usable photometry can release a prior base-only attempt. A current physics score retains its existing protection.

The four mutually exclusive counters in `alerts.enrichment` add up to `with_photometry`. Current v9.1 scores and previous fallback attempts are counted first. Remaining records are split into `pending` and `waiting_for_data`. Use `pending_after` from successive completed cycles to measure actual queue change. The one-time change in the meaning of pending must be excluded from throughput comparisons.

At 100 or more eligible records, the worker reduces the historical ANTARES allowance from 60 to 2–10 records per pass, depending on the number already scored by live polling. The existing cursor records the actual consumed offset. This deliberately slows the historical survey during catch-up. Live traffic can still exceed the worker's capacity.

The three external catalogs share a connection pool and the existing concurrency ceiling. A failed round across all SIMBAD mirrors, two consecutive VSX failures or four consecutive Gaia failures pause further lookups of that catalog in the batch. v2.35 adds longer pauses during sustained failures. Check `last_sync_cycle.stage_b.catalog_unavailable` for affected objects per source. This includes `catalog_deferred`, the subset skipped after failures. `partial_catalog_rows` counts affected objects once. These are separate from job errors. Inference can still use available features. An unavailable catalog cannot establish the absence of a match. Already saved partial matches are retrievable and can be refreshed via the existing cross-match endpoint with `refresh=true`. v2.35 schedules incomplete catalogs individually.

## Catalog distances and recovery in v2.34.1

The ANTARES field `radius` describes the catalog search radius. Prior versions stored that value as the angular separation. New records use the angular distance between the alert and counterpart coordinates, with the ANTARES locus separation retained as a display fallback. Cached legacy distances are suppressed by the cross-match API. Previous scores are retained until a refresh or subsequent observation. Avoid combining old and corrected distance features in model evaluations.

After a failed direct lookup, a Gaia DR3 source within three arcseconds or a VSX record within five arcseconds can supply the match. Both require coordinates and identifying data. A completed direct query including a negative result wins. The broker records `provider=ANTARES` with `direct_status=error`. In `alerts.last_sync_cycle.stage_b`, subtract `catalog_recovered` from `catalog_unavailable` for each catalog to count lookups unresolved at scoring time. No additional network requests are made for this fallback.

In a production-side check for `ANT2020gkgyq` with direct errors simulated, ANTARES identified FASTT 451 at 0.196 arcseconds and Gaia DR3 3835945178796313728 at 0.032 arcseconds. The previous value of 1.008 arcseconds applied to both. This checks the field transformation on one real object. It cannot establish population-wide accuracy.

## Incident and recovery

A batch spawned temporary reader threads. Process-wide lists kept their SQLite connections alive after exit. At the 1,024 descriptor limit the server could no longer accept health checks. Repeated error logging filled the root filesystem. The 36.6 GB log was trimmed after preserving samples.

The new connection owner lasts only as long as its thread. An isolated comparison using three workers and both stores went from 7 to 128 descriptors in ten batches on v2.32. The repair finished 240 batches at 10, peaking at 11 between batches. The descriptor limit was the same in both runs. Each running container has three 10 MB rotating logs.

The old ANTARES cursor could move beyond the part of a page actually consumed. The old position is saved under `cursor_before_pagination_fix`. A new sweep began at the stored head plus 0.05 days. Rechecking previously scanned windows is intentional. Individual source failures and changing upstream catalogs can still cause gaps.

## Operation

The running host uses Docker directly. [Lightsail Compose settings](deploy/lightsail-streaming.yml) record the equivalent split layout for recreation with the existing image and bind mount. The generic Compose file uses a different volume. Only one scheduled ingestion process should write to the live feed. The web process needs its existing admin env file. The polling worker does not need that token.

- Inspect `alerts.last_sync_cycle` for finished time, source results, errors and Stage B counts. A process heartbeat means a loop completed, even if a source had errors. Check `alerts.enrichment` for score coverage. The worker health check allows 10 minutes for startup and checks for a completed cycle within 15 minutes.
- Image v2.49.1 retains the deployed ONNX bundles and the split worker configuration. To roll back, stop both containers and preserve their data mount. Restore the previous web and worker containers with their original environment. Keep the current database and scan positions. If only the object limit changed, restore the previous limit in both containers and keep every object already stored. Start the web container before the worker. Only one ingestion worker should run at a time.

## Next engineering priorities

1. **Compare catalog results over time.** Use the new per-provider counts to compare completed searches against new failures. Sample direct and fallback matches on the same coordinates before changing the model or the ordering of sources. Keep post-score repairs separate from the original inference.
2. **Measure coverage over several nights.** Compare distinct objects from the two brokers over completed intervals. Investigate late arrivals outside the overlap and cases where old photometry changes without a new observation time.
3. **Make return visits useful.** Let users save a filter, see what changed since their last visit, and export a feed restricted to fresh classifications. Label fallback predictions and show the observation time behind each score.
4. **Activate additional streams only with real inputs.** Validate Kafka schema and replay behavior against recorded packets before switching source. Check the Roman bundle's class order, preprocessing, calibration, and conformal coverage on held-out reference events. Preserve replay as a visibly distinct mode.
