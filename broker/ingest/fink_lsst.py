"""Live Vera C. Rubin Observatory / LSST alert ingester via the public Fink LSST REST API.

Streams REAL post-exposure Rubin Observatory (`lsst.v11_2`) alerts from
`https://api.lsst.fink-portal.org` with ZERO login or API key required:
  - Queries curated live science tags (`in_tns`, `extragalactic_lt20mag_candidate`,
    `extragalactic_new_candidate`, `most_likely_sn`, `hostless_candidate`, `mdwarf_flare`).
  - Fetches full 6-band `ugrizy` `diaSource` (`/api/v1/sources`) + signed forced-photometry
    `/api/v1/fp` + `/api/v1/objects` history for each `diaObjectId`.
  - Tokenizes via `pipeline.lsst.broker_adapter.from_fink_lsst_api`, scores with the zero-PyTorch
    3-seed `OnnxLSSTEnsembleScorer` (`~5 ms/alert` on CPU), and persists into `lsst_broker.db`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from pipeline.lsst.broker_adapter import from_fink_lsst_api
from pipeline.lsst.features_lsst import NJY_TO_FLUXCAL
from pipeline.lsst.features_lsst_v2 import _first, _is_true_flag, from_fink_lsst_api_v2
from ..db import utc_now_iso
from ..lsst_db import LSSTAlertStore
from ..lsst_scorer import OnnxLSSTEnsembleScorer
from .antares_lsst import _exact_rubin_id, _valid_float

log = logging.getLogger(__name__)

FINK_LSST_API_BASE = "https://api.lsst.fink-portal.org"
MAX_FINK_RESPONSE_BYTES = 10_485_760  # 10 MB safety cap against oversized upstream payloads

DEFAULT_FINK_LSST_TAGS: Tuple[str, ...] = (
    "in_tns",
    "extragalactic_lt20mag_candidate",
    "extragalactic_new_candidate",
    "most_likely_sn",
    "hostless_candidate",
    "mdwarf_flare",
)


def _safe_json_list(resp: httpx.Response, *, strict: bool = False) -> List[Dict[str, Any]]:
    """Decode a Fink JSON array once with response-size & non-dict entry guards."""
    if len(resp.content) > MAX_FINK_RESPONSE_BYTES:
        raise ValueError(f"Upstream Fink response exceeds {MAX_FINK_RESPONSE_BYTES} byte safety cap")
    try:
        parsed = resp.json()
    except ValueError as exc:
        raise ValueError(f"Invalid JSON from Fink LSST API: {exc}") from exc
    if strict and (not isinstance(parsed, list) or any(not isinstance(x, dict) for x in parsed)):
        raise ValueError("Malformed Fink tag response")
    if not isinstance(parsed, list):
        return []
    return [row for row in parsed if isinstance(row, dict)]


_OBJECT_KEYS = ("r:diaObjectId", "diaObjectId")


def _fink_object_id(row: Dict[str, Any]) -> Optional[str]:
    """Require all present object ID columns to agree without any float conversion."""
    ids = {_exact_rubin_id(row[key]) for key in _OBJECT_KEYS if key in row}
    return ids.pop() if len(ids) == 1 else None


def _fink_photometry(rows: Sequence[Dict[str, Any]], oid: str) -> List[Dict[str, Any]]:
    # Older single-object photometry projections can omit the entire ID column.
    # Once present, only rows carrying the requested exact ID can contribute.
    if all(not any(k in r for k in _OBJECT_KEYS) for r in rows):
        return list(rows)
    return [row for row in rows if _fink_object_id(row) == oid]


def is_saturated(row: Dict[str, Any]) -> bool:
    return _is_true_flag(_first(row, "r:pixelFlags_saturated", "pixelFlags_saturated"))


def _time(row: Dict[str, Any]) -> Optional[float]:
    # The names that the adapter reads, in the same order.
    return _valid_float(_first(row, "r:midpointMjdTai", "midpointMjdTai", "midPointMjdTai", "mjd"), 40000.0, 90000.0)


def _visit(row: Dict[str, Any]) -> Optional[Tuple[str, float]]:
    day, band = _time(row), _first(row, "r:band", "band", "filterName")
    return None if day is None or band is None else (str(band).strip().lower(), round(day, 4))


def _split_saturated(src_rows, fp_rows):
    """Keep saturated points away from the models, as the ANTARES reader does.

    The forced measurement of a saturated visit reads the same pixels, so it goes too. Returns the rows for the
    models, and every point that no model may read, for the archive. The adapter itself drops glints and off-image
    points. Its file is part of `replay_cache.scorer_key`, so this step stands here: prepared replays stay valid."""
    saturated = {_visit(r) for r in src_rows if is_saturated(r)} - {None}
    sources = [r for r in src_rows if not is_saturated(r)]
    forced = [r for r in fp_rows if _visit(r) not in saturated]
    apart = [(r, True) for r in src_rows if is_saturated(r) or any(
        _is_true_flag(r.get(name)) for name in ("r:pixelFlags_offimage", "r:glint_trail"))]
    apart += [(r, False) for r in fp_rows if _visit(r) in saturated]
    apart = sorted(((_visit(r), r, detected) for r, detected in apart if _visit(r)), key=lambda x: (x[0][1], x[0][0], not x[2]))

    def flux(row, name):
        value = _valid_float(_first(row, "r:" + name, name))
        return None if value is None else round(value * NJY_TO_FLUXCAL, 4)

    return sources, forced, {
        "mjd": [_time(r) for _, r, _ in apart],
        "band": [visit[0] for visit, _, _ in apart],
        "flux_fluxcal": [flux(r, "psfFlux") for _, r, _ in apart], "flux_err_fluxcal": [flux(r, "psfFluxErr") for _, r, _ in apart],
        "detected": [detected for _, _, detected in apart],
        "dia_source_id": [_exact_rubin_id(_first(r, "r:diaSourceId", "diaSourceId")) if detected else None for _, r, detected in apart],
    }


def _fink_object_row(rows: Sequence[Dict[str, Any]], oid: str) -> Optional[Dict[str, Any]]:
    """Omit optional context when the provider returns ambiguous parent rows."""
    matches = [row for row in rows if _fink_object_id(row) == oid]
    return matches[0] if len(matches) == 1 else None


def fetch_fink_tag_oids(
    tag: str,
    *,
    n: int = 12,
    api_base: str = FINK_LSST_API_BASE,
    client: Optional[httpx.Client] = None,
) -> List[str]:
    """Fetch latest unique Rubin `diaObjectId`s matching a live Fink LSST science tag."""
    own = client is None
    cli = client or httpx.Client(timeout=20.0, follow_redirects=True)
    try:
        r = cli.post(
            f"{api_base.rstrip('/')}/api/v1/tags",
            json={"tag": tag, "n": int(n), "output-format": "json"},
        )
        r.raise_for_status()
        rows = _safe_json_list(r, strict=True)
        seen = set()
        oids: List[str] = []
        for row in rows:
            oid = _fink_object_id(row)
            if oid and oid not in seen:
                seen.add(oid)
                oids.append(oid)
        if rows and not oids:
            raise ValueError("No object IDs in nonempty Fink tag response")
        return oids
    finally:
        if own:
            cli.close()


def fetch_fink_object_lightcurve(
    dia_object_id: str,
    *,
    include_fp: bool = True,
    api_base: str = FINK_LSST_API_BASE,
    client: Optional[httpx.Client] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Fetch full live `diaSource`, `diaForcedSource`, and `diaObject` JSON from Fink LSST."""
    oid = _exact_rubin_id(dia_object_id)
    if oid is None:
        raise ValueError("Expected an exact Rubin diaObjectId")
    own = client is None
    cli = client or httpx.Client(timeout=25.0, follow_redirects=True)
    base = api_base.rstrip("/")
    payload = {"diaObjectId": oid, "output-format": "json"}
    try:
        r_src = cli.post(f"{base}/api/v1/sources", json=payload)
        r_src.raise_for_status()
        src_rows = _fink_photometry(_safe_json_list(r_src), oid)

        fp_rows: List[Dict[str, Any]] = []
        if include_fp:
            try:
                r_fp = cli.post(f"{base}/api/v1/fp", json=payload)
                if r_fp.status_code == 200:
                    fp_rows = _fink_photometry(_safe_json_list(r_fp), oid)
            except Exception as exc:
                log.debug("Fink /fp fetch skipped for %s: %s", dia_object_id, exc)

        obj_row: Optional[Dict[str, Any]] = None
        try:
            r_obj = cli.post(f"{base}/api/v1/objects", json=payload)
            if r_obj.status_code == 200:
                obj_row = _fink_object_row(_safe_json_list(r_obj), oid)
        except Exception as exc:
            log.debug("Fink /objects fetch skipped for %s: %s", dia_object_id, exc)

        return src_rows, fp_rows, obj_row
    finally:
        if own:
            cli.close()


def fetch_fink_objects_batch(
    dia_object_ids: Sequence[str],
    *,
    api_base: str = FINK_LSST_API_BASE,
    client: Optional[httpx.Client] = None,
    chunk_size: int = 50,
) -> Dict[str, Dict[str, Any]]:
    """Batch-fetch `diaObject` rows from Fink LSST `/api/v1/objects` (up to 50 comma-joined IDs per call)."""
    clean_ids = list(dict.fromkeys(
        oid for o in dia_object_ids if (oid := _exact_rubin_id(o)) is not None
    ))
    if not clean_ids:
        return {}
    own = client is None
    cli = client or httpx.Client(timeout=20.0, follow_redirects=True)
    base = api_base.rstrip("/")
    out: Dict[str, Dict[str, Any]] = {}
    step = max(1, min(int(chunk_size), 50))
    try:
        for i in range(0, len(clean_ids), step):
            chunk = clean_ids[i : i + step]
            try:
                r = cli.post(
                    f"{base}/api/v1/objects",
                    json={"diaObjectId": ",".join(chunk), "output-format": "json"},
                )
                if r.status_code != 200:
                    continue
                groups: Dict[str, List[Dict[str, Any]]] = {}
                for row in _safe_json_list(r):
                    oid = _fink_object_id(row)
                    if oid in chunk:
                        groups.setdefault(oid, []).append(row)
                out.update({oid: group[0] for oid, group in groups.items() if len(group) == 1})
            except Exception as exc:
                log.debug("Fink batch /objects fetch skipped (%d ids): %s", len(chunk), exc)
        return out
    finally:
        if own:
            cli.close()


def score_fink_object_payload(
    dia_object_id: str,
    src_rows: Sequence[Dict[str, Any]],
    fp_rows: Sequence[Dict[str, Any]],
    obj_row: Optional[Dict[str, Any]],
    scorer: OnnxLSSTEnsembleScorer,
    *,
    horizon_days: Optional[float] = None,
) -> Dict[str, Any]:
    """Tokenize and CPU-score an already-fetched Fink LSST object payload (pure CPU, no network)."""
    oid = _exact_rubin_id(dia_object_id)
    if oid is None:
        raise ValueError("Expected an exact Rubin diaObjectId")
    src_rows = _fink_photometry(src_rows, oid)
    fp_rows = _fink_photometry(fp_rows, oid)
    if obj_row is not None and _fink_object_id(obj_row) != oid:
        obj_row = None
    if not src_rows and not fp_rows:
        raise ValueError(f"No Rubin photometry returned by Fink LSST for diaObjectId={dia_object_id}")
    all_rows = src_rows
    src_rows, fp_rows, flagged = _split_saturated(src_rows, fp_rows)
    if all_rows and not src_rows:
        # The position is good even if the brightness is not. Fink's object row can be missing.
        newest = max(all_rows, key=lambda r: _time(r) or 0.0)
        obj_row = {"r:diaObjectId": oid, **{k: newest.get(k) for k in ("r:ra", "r:dec", "ra", "dec")},
                   **{k: v for k, v in (obj_row or {}).items() if v is not None}}
    adapter = from_fink_lsst_api_v2 if getattr(scorer, "is_v2", False) else from_fink_lsst_api
    tok = adapter(
        src_rows,
        fp_rows=fp_rows,
        object_row=obj_row,
        horizon_days=horizon_days,
        include_metadata=True,
    )
    detected = [t for t, d in zip(flagged["mjd"], flagged["detected"]) if d]
    if detected:
        tok["raw_photometry"]["flagged"] = flagged
        tok["live_meta"]["n_filtered_artifacts"] = tok["live_meta"].get("n_filtered_artifacts", 0) + len(all_rows) - len(src_rows)
    if int(tok.get("n_valid", 0)) == 0:
        if not detected:
            raise ValueError(f"No valid finite Rubin photometry parsed for diaObjectId={dia_object_id}")
        # Every point carries an artifact flag. The scorer calls that Flat, and the object is kept.
        tok["live_meta"].update(first_mjd=min(detected), latest_mjd=max(detected), n_dia_sources=len(detected))
    score = scorer.score_one(tok)
    return {
        "dia_object_id": oid,
        "score": score,
        "live_meta": tok["live_meta"],
        "raw_photometry": tok["raw_photometry"],
    }


def fetch_and_score_live_fink_object(
    dia_object_id: str,
    scorer: OnnxLSSTEnsembleScorer,
    *,
    include_fp: bool = True,
    horizon_days: Optional[float] = None,
    api_base: str = FINK_LSST_API_BASE,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """Fetch one live Rubin `diaObjectId` from Fink LSST and classify it in real time."""
    src_rows, fp_rows, obj_row = fetch_fink_object_lightcurve(
        dia_object_id, include_fp=include_fp, api_base=api_base, client=client
    )
    return score_fink_object_payload(
        dia_object_id, src_rows, fp_rows, obj_row, scorer, horizon_days=horizon_days
    )


_TAG_STATE = "fink_tag_poll_v1"
_MAX_BACKOFF = 900
_MAX_RETRY_AFTER = 86400


def _retry_after(value: str, now: float) -> int:
    """Parse HTTP delta-seconds or date and bound implausible server clocks."""
    value = value.strip()
    if not value:
        return 0
    try:
        if value.isascii() and value.isdecimal():
            delay = int(value)
        else:
            timestamp = parsedate_to_datetime(value)
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            delay = math.ceil(timestamp.timestamp() - now)
    except (ValueError, TypeError, OverflowError, OSError):
        return 0
    return min(_MAX_RETRY_AFTER, max(0, delay))


def _tag_error(exc: Exception, now: float) -> Tuple[str, Optional[int], int]:
    """Only tag-specific rejections should advance through the rest of the list."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        after = _retry_after(exc.response.headers.get("Retry-After", ""), now)
        if status == 429:
            return "rate_limited", status, after
        if status in (502, 503, 504):
            return "gateway", status, after
        if status in (400, 404, 422) and not after:
            return "tag_rejected", status, 0
        return "upstream", status, after
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "timeout", None, 0
    if isinstance(exc, ValueError):
        return "invalid_response", 200, 0
    return "network", None, 0


def poll_live_fink_lsst(
    store: LSSTAlertStore,
    scorer: OnnxLSSTEnsembleScorer,
    *,
    tags: Sequence[str] = DEFAULT_FINK_LSST_TAGS,
    per_tag: int = 25,
    max_total: int = 80,
    include_fp: bool = True,
    api_base: str = FINK_LSST_API_BASE,
    stop_event: Optional[threading.Event] = None,
    skip_existing: bool = True,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Poll live public Rubin Observatory alerts from Fink LSST concurrently, skipping unchanged stored objects."""
    # All tags share /tags. A service outage gets one request per retry
    # window, even across restarts. No sleep here: other sources can proceed.
    tags = tuple(tags)
    saved = store.get_state(_TAG_STATE)
    if not isinstance(saved, dict):
        saved = {}
    start = saved.get("next_index", 0) % max(1, len(tags))
    retry_at = saved.get("retry_at", 0)
    failures = saved.get("failures", 0)
    success = saved.get("last_success_utc")
    status, reason = saved.get("status"), saved.get("reason")
    scored = errors = attempted = succeeded = empty = 0
    seen_oids = set()
    by_tag: Dict[str, int] = {}

    def result() -> Dict[str, Any]:
        failed = attempted - succeeded
        stopped = stop_event is not None and stop_event.is_set()
        remaining = max(0, math.ceil(retry_at - time.time()))
        stamp = utc_now_iso() if attempted else saved.get("polled_at")
        state = "partial" if errors else "ok"
        if stopped:
            state = "stopped"
        elif remaining:
            state = "cooldown"
        summary = dict(
            state=state,
            attempted=attempted, succeeded=succeeded, empty=empty, failed=failed,
            deferred=len(tags) - attempted, object_errors=errors - failed,
            consecutive_failures=failures, last_http_status=status, reason=reason,
            retry_at_utc=datetime.fromtimestamp(math.ceil(retry_at), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if remaining else None,
            retry_after_seconds=remaining, last_success_utc=success,
        )
        outcome = dict(scored=scored, errors=errors, by_tag=by_tag, tag_poll=summary)
        if attempted and (not stopped or remaining):
            store.set_state(_TAG_STATE, dict(
                next_index=(start + attempted) % len(tags), retry_at=retry_at, failures=failures,
                status=status, reason=reason, last_success_utc=success, polled_at=stamp,
            ))
        if attempted and not stopped:
            store.set_state("last_fink_poll_utc", stamp)
            store.set_state("last_poll_utc", stamp)
            store.set_state("last_fink_poll_summary", outcome)
        return dict(source="fink_lsst", polled_at=stamp, **outcome)

    if retry_at > time.time() or not tags or max_total <= 0 or (stop_event is not None and stop_event.is_set()):
        return result()

    known_oids = store.get_known_fink_objects() if skip_existing else set()
    n_workers = max(1, min(int(max_workers), 6))

    limits = httpx.Limits(max_connections=n_workers * 2, max_keepalive_connections=n_workers * 2)
    with httpx.Client(timeout=25.0, follow_redirects=True, limits=limits) as cli:
        for tag in tags[start:] + tags[:start]:
            if scored >= max_total or (stop_event is not None and stop_event.is_set()):
                break
            attempted += 1
            try:
                # Over-fetch tag list slightly so skipping already-stored objects still yields fresh alerts
                fetch_n = min(1000, max(int(per_tag), int(per_tag) * 3 if known_oids else int(per_tag)))
                oids = fetch_fink_tag_oids(tag, n=fetch_n, api_base=api_base, client=cli)
            except Exception as exc:
                errors += 1
                now = time.time()
                reason, status, after = _tag_error(exc, now)
                if reason == "tag_rejected":
                    failures = retry_at = 0
                    continue
                delay = max(after, min(_MAX_BACKOFF, 60 * 2 ** min(failures, 4)))
                failures += 1
                retry_at = now + delay
                log.warning("Fink /tags unavailable (%s, HTTP %s), retry in %ds", reason, status, delay)
                break
            succeeded += 1
            empty += int(not oids)
            failures = retry_at = 0
            status, reason, success = 200, None, utc_now_iso()
            by_tag[tag] = 0
            if stop_event is not None and stop_event.is_set():
                break
            rem = max_total - scored
            todo: List[str] = []
            for oid in oids:
                if oid in seen_oids or (skip_existing and oid in known_oids):
                    continue
                seen_oids.add(oid)
                todo.append(oid)
                if len(todo) >= min(int(per_tag), rem):
                    break

            if not todo:
                continue

            def _fetch_fink(oid_i: str):
                return oid_i, fetch_fink_object_lightcurve(
                    oid_i, include_fp=include_fp, api_base=api_base, client=cli
                )

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = {pool.submit(_fetch_fink, o): o for o in todo}
                for fut in as_completed(futs):
                    if scored >= max_total or (stop_event is not None and stop_event.is_set()):
                        break
                    oid_cur = futs[fut]
                    try:
                        oid_i, (src_rows, fp_rows, obj_row) = fut.result()
                        res = score_fink_object_payload(oid_i, src_rows, fp_rows, obj_row, scorer)
                        if stop_event is not None and stop_event.is_set():
                            break
                        store.upsert_alert(
                            dia_object_id=oid_i,
                            score=res["score"],
                            live_meta=res["live_meta"],
                            raw_photometry=res["raw_photometry"],
                            fink_tag=tag,
                            source_broker="fink",
                        )
                        scored += 1
                        by_tag[tag] += 1
                    except Exception as exc:
                        log.warning("Fink LSST object score failed for %s (%s): %s", oid_cur, tag, exc)
                        errors += 1

    return result()
