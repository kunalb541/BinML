"""Live Vera C. Rubin Observatory / LSST alert ingester via the public NOIRLab ANTARES v2 REST API.

Streams REAL Vera C. Rubin Observatory (`ant_survey == 4`, `lsst:*`) alerts from
`https://api.antares.noirlab.edu/v2` with ZERO login or API key required — unlocking 10,000+
live Rubin transients alongside Fink LSST:
  - Queries live Rubin/LSST Elasticsearch tags (`young_rubin_transients`, plus optional
    LSST-filtered science tags).
  - Extracts exact signed Rubin DIA fluxes (`lsst_diaSource_psfFlux` & `lsst_diaSource_psfFluxErr`
    in nJy, AB ZP = 31.4 -> FLUXCAL ZP = 27.5), filtering `lsst_diaSource_glint_trail`,
    `lsst_diaSource_pixelFlags_offimage`, and `lsst_diaSource_pixelFlags_saturated` artifacts.
  - Fetches `/v2/loci/{locus_id}/catalog-matches` (`sdss_gals`, `gaia_dr3_variability`, `vsx`,
    `tns`, `milliquas`) to populate ALL 15 observation-time `BinML-LSST v2` metadata features
    (photo-z, photo-z sigma, Milky Way E(B-V), exact sky offset `hostgal_snsep` in arcsec,
    and host `r`-band mag + `g - r` color!).
  - Uses official Rubin `lsst_diaSource_diaObjectId` when present so ANTARES and Fink alerts
    for the same Rubin transient merge cleanly in `lsst_broker.db`!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import httpx
import numpy as np

from pipeline.lsst.features_lsst import (
    MAX_SEQ_LEN_LSST,
    encode_lsst_metadata,
    NJY_TO_FLUXCAL,
    nJy_to_fluxcal,
    tokenize_lsst_lightcurve,
)
from pipeline.lsst.features_lsst_v2 import (
    _is_true_flag,
    _valid_float,
    encode_lsst_metadata_v2,
    tokenize_lsst_v2_lightcurve,
)
from ..db import angular_sep_deg, utc_now_iso
from ..lsst_db import LSSTAlertStore
from ..lsst_scorer import OnnxLSSTEnsembleScorer

log = logging.getLogger(__name__)

ANTARES_V2_API_BASE = "https://api.antares.noirlab.edu/v2"
MAX_ANTARES_RESPONSE_BYTES = 25_165_824  # 24 MB safety cap (accommodates rich multi-year Galactic VSX loci)
ANTARES_MAX_ES_OFFSET = 9950  # ANTARES Elasticsearch index.max_result_window is 10,000
DEFAULT_ANTARES_LSST_TAGS: Tuple[str, ...] = (
    "young_rubin_transients",
    "rubin_galactic_vsx",
    "rubin_dwarf_novae",
)
ALL_ANTARES_LSST_TAGS: Tuple[str, ...] = (
    "young_rubin_transients",
    "rubin_galactic_vsx",
    "rubin_dwarf_novae",
    "rubin_quality",
    "rubin_all",
)
_SAFE_LOCUS_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")

# Named Elasticsearch queries for Vera C. Rubin / LSST streams on NOIRLab ANTARES v2
_ANTARES_LSST_QUERY_SPECS: Dict[str, Dict[str, Any]] = {
    "young_rubin_transients": {"query": {"term": {"tags": "young_rubin_transients"}}},
    "rubin_galactic_vsx": {
        "query": {
            "bool": {
                "must": [
                    {"exists": {"field": "properties.survey.lsst"}},
                    {"term": {"catalogs": "vsx"}},
                ],
                "must_not": [{"term": {"tags": "extragalactic"}}],
            }
        }
    },
    "rubin_dwarf_novae": {
        "query": {
            "bool": {
                "must": [
                    {"exists": {"field": "properties.survey.lsst"}},
                    {"term": {"tags": "dwarf_nova_outburst"}},
                ]
            }
        }
    },
    "rubin_quality": {
        "query": {
            "bool": {
                "must": [
                    {"exists": {"field": "properties.survey.lsst"}},
                    {"term": {"tags": "lsst_scimma_quality_transient"}},
                ]
            }
        }
    },
    "rubin_all": {"query": {"exists": {"field": "properties.survey.lsst"}}},
}

# Schlafly & Finkbeiner (2011) A_r / E(B-V) conversion for SDSS extinction_r -> Milky Way E(B-V)
_SDSS_AR_PER_EBV = 2.285


def _safe_json_obj(resp: httpx.Response) -> Dict[str, Any]:
    if len(resp.content) > MAX_ANTARES_RESPONSE_BYTES:
        raise ValueError(f"Upstream ANTARES response exceeds {MAX_ANTARES_RESPONSE_BYTES} byte safety cap")
    parsed = resp.json()
    return parsed if isinstance(parsed, dict) else {}


def _is_rubin_locus(props: dict, *, skip_solar_system: bool) -> bool:
    """Include multi-survey loci even when the newest alert is not Rubin."""
    survey = props.get("survey")
    lsst = survey.get("lsst") if isinstance(survey, dict) else None
    if isinstance(lsst, dict):
        dia, ss = bool(lsst.get("dia_object_id")), bool(lsst.get("ss_object_id"))
        if skip_solar_system and ss and not dia:
            return False
        has_lsst = dia or (ss and not skip_solar_system)
    else:
        has_lsst = bool(lsst)
    return has_lsst or str(props.get("newest_alert_id") or "").startswith("lsst:")


def _build_antares_es_query(
    tag: str,
    *,
    mjd_lo: Optional[float] = None,
    mjd_hi: Optional[float] = None,
    mjd_lo_exclusive: bool = False,
    ra: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    base_spec = _ANTARES_LSST_QUERY_SPECS.get(tag) or {"query": {"term": {"tags": tag}}}
    if mjd_lo is None and mjd_hi is None:
        return base_spec
    range_cond: Dict[str, float] = {}
    if mjd_lo is not None:
        range_cond["gt" if mjd_lo_exclusive else "gte"] = float(mjd_lo)
    if mjd_hi is not None:
        range_cond["lt"] = float(mjd_hi)
    base_q = base_spec.get("query") or {"match_all": {}}
    # The outer edges stay open, so no position can fall outside every part.
    ra_cond = {k: float(v) for k, v, edge in zip(("gte", "lt"), ra or (), (0, 360)) if v != edge}
    return {
        "query": {
            "bool": {
                "must": [
                    base_q,
                    {"range": {"properties.newest_alert_observation_time": range_cond}},
                    *([{"range": {"ra": ra_cond}}] if ra_cond else []),
                ]
            }
        }
    }


def fetch_antares_lsst_loci(
    tag: str = "young_rubin_transients",
    *,
    limit: int = 100,
    api_base: str = ANTARES_V2_API_BASE,
    client: Optional[httpx.Client] = None,
    skip_known: Optional[Dict[str, float]] = None,
    mixed_complete: Optional[Callable[[str, dict], bool]] = None,
    object_budget: Optional[int] = None,
    start_offset: int = 0,
    max_scan: int = 9900,
    sort_field: str = "-properties.newest_alert_observation_time",
    mjd_lo: Optional[float] = None,
    mjd_hi: Optional[float] = None,
    mjd_lo_exclusive: bool = False,
    ra: Optional[Sequence[float]] = None,
    skip_solar_system: bool = True,
    stop_event: Optional[threading.Event] = None,
    out_meta: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Fetch live Rubin/LSST loci (`lsst:*`) matching an ANTARES v2 tag, supporting MJD slicing & skipping unchanged loci."""
    own = client is None
    cli = client or httpx.Client(timeout=20.0, follow_redirects=True)
    base = api_base.rstrip("/")
    es_q = _build_antares_es_query(tag, mjd_lo=mjd_lo, mjd_hi=mjd_hi, mjd_lo_exclusive=mjd_lo_exclusive, ra=ra)
    out: List[Dict[str, Any]] = []
    seen = set()
    duplicates = 0
    reached_end = False
    newest_mjd_seen: Optional[float] = None
    oldest_mjd_seen: Optional[float] = None
    es_total_hits: Optional[int] = None
    try:
        # ANTARES v2 paginates via `offset` & `limit` up to 100 loci/page (Elasticsearch max window 10,000)
        target = max(1, int(limit))
        remaining = object_budget
        offset = max(0, min(int(start_offset), ANTARES_MAX_ES_OFFSET))
        initial_offset = offset
        scan_end = min(ANTARES_MAX_ES_OFFSET, offset + max(target, int(max_scan)))
        while len(out) < target and offset < scan_end:
            if stop_event is not None and stop_event.is_set():
                break
            rem_window = scan_end - offset
            if rem_window <= 0:
                reached_end = True
                break
            page_lim = min(100, rem_window, max(25, (target - len(out)) + (100 if skip_known else 10)))
            if offset + page_lim > ANTARES_MAX_ES_OFFSET:
                page_lim = ANTARES_MAX_ES_OFFSET - offset
            if page_lim <= 0:
                reached_end = True
                break
            r = cli.get(
                f"{base}/loci",
                params={
                    "elasticsearch_query": json.dumps(es_q),
                    "sort": sort_field,
                    "offset": offset,
                    "limit": page_lim,
                },
            )
            r.raise_for_status()
            payload_obj = _safe_json_obj(r)
            if es_total_hits is None:
                meta_cnt = (payload_obj.get("meta") or {}).get("count") if isinstance(payload_obj.get("meta"), dict) else None
                if meta_cnt is not None:
                    try:
                        es_total_hits = int(meta_cnt)
                    except (TypeError, ValueError):
                        pass
            rows = payload_obj.get("data")
            if payload_obj.get("errors") or payload_obj.get("error") or not isinstance(rows, list):
                # An error envelope returned with HTTP 200 must not close a window.
                raise ValueError("Malformed ANTARES loci response")
            if not rows:
                if es_total_hits is not None and offset < es_total_hits:
                    raise ValueError("Empty ANTARES page before reported end")
                reached_end = True
                break
            consumed = 0
            for item in rows:
                # A full page can contain more eligible objects than this batch
                # can score. Resume at the first unexamined row, including on
                # a short final page.
                consumed += 1
                offset += 1
                loc = item.get("locus") if isinstance(item, dict) and isinstance(item.get("locus"), dict) else item
                if not isinstance(loc, dict):
                    continue
                lid = str(loc.get("locus_id") or loc.get("id") or "").strip()
                if not lid:
                    continue
                if lid in seen:
                    duplicates += 1
                    continue
                props = loc.get("properties") or {}
                if not isinstance(props, dict):
                    continue
                row_mjd = _valid_float(props.get("newest_alert_observation_time"), 40000.0, 90000.0)
                if row_mjd is not None and row_mjd < time.time() / 86400 + 40587 + 1:  # A wrong date must not move the scans.
                    newest_mjd_seen = row_mjd if newest_mjd_seen is None else max(newest_mjd_seen, row_mjd)
                    oldest_mjd_seen = row_mjd if oldest_mjd_seen is None else min(oldest_mjd_seen, row_mjd)
                if not _is_rubin_locus(props, skip_solar_system=skip_solar_system):
                    continue
                seen.add(lid)
                count = _object_count(props)
                if count > 1:
                    # Malformed histories go to the individual retry queue.
                    # Never pin an entire valid search page behind one bad ID.
                    try:
                        snapshot = _mixed_snapshot(props)
                    except ValueError:
                        snapshot = None
                    if snapshot and mixed_complete and mixed_complete(lid, snapshot):
                        duplicates += 1
                        continue
                elif skip_known and (saved_mjd := skip_known.get(lid)) is not None:
                    if row_mjd is None or row_mjd <= saved_mjd + 1e-4:
                        duplicates += 1
                        continue
                if remaining is not None:
                    # A locus is atomic. Resume before it if it does not fit.
                    # If even an empty batch is too small, hand it to recovery.
                    if count > remaining and out:
                        consumed -= 1
                        offset -= 1
                        break
                    remaining -= count
                out.append(loc)
                if len(out) >= target or (remaining is not None and remaining <= 0):
                    break
            if consumed < len(rows):
                break
            if len(rows) < page_lim or offset >= ANTARES_MAX_ES_OFFSET:
                reached_end = es_total_hits is None or offset >= es_total_hits
                break
            if remaining is not None and remaining <= 0:
                break
        if out_meta is not None:
            scanned = offset - initial_offset
            out_meta["scanned"] = scanned
            out_meta["duplicates"] = duplicates
            out_meta["filtered"] = scanned - duplicates - len(out)
            out_meta["next_offset"] = offset
            out_meta["reached_end"] = reached_end
            out_meta["newest_mjd_seen"] = newest_mjd_seen
            out_meta["oldest_mjd_seen"] = oldest_mjd_seen
            out_meta["es_total_hits"] = es_total_hits
        return out
    finally:
        if own:
            cli.close()


WAIT_KEY = "antares_wait_until"
_WAIT_LOCK = threading.Lock()


class HistoryMismatch(ValueError):
    """ANTARES answered in full, but the history does not match the search result yet. A later request does."""


class AntaresWait(httpx.RequestError):
    """ANTARES asked for a pause. This says nothing about the object or the interval of the request."""


def antares_waits(store: LSSTAlertStore) -> bool:
    """True after HTTP 429 until the time that ANTARES asked for, at most an hour."""
    return 0 < (store.get_state(WAIT_KEY) or 0) - time.time() <= 3600


def note_rate_limit(store: LSSTAlertStore) -> Dict[str, Any]:
    """Hooks for a client that asks ANTARES. They store the end of the wait after HTTP 429, also across a restart,
    and let no further request start before it. Both raise AntaresWait. Other hosts are not affected."""
    host = httpx.URL(ANTARES_V2_API_BASE).host

    def check(request):
        if request.url.host == host and antares_waits(store):
            raise AntaresWait("ANTARES asked for a pause", request=request)

    def note(response):
        if response.status_code == 429 and response.request.url.host == host:
            from .fink_lsst import _retry_after

            seconds = _retry_after(response.headers.get("Retry-After", ""), time.time())
            until = time.time() + min(3600, max(60, seconds))
            with _WAIT_LOCK:  # Several answers can arrive together. The longest wait counts.
                store.set_state(WAIT_KEY, max(until, store.get_state(WAIT_KEY)) if antares_waits(store) else until)
            raise AntaresWait("ANTARES asked for a pause", request=response.request)

    return {"request": [check], "response": [note]}


def fetch_antares_locus_alerts_and_cats(
    locus_id: str,
    *,
    api_base: str = ANTARES_V2_API_BASE,
    client: Optional[httpx.Client] = None,
    audit_properties: Optional[dict] = None,
    catalogs_needed: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch alert history and catalog cross-matches for one ANTARES v2 locus (skips redundant `/loci/{id}` GET)."""
    own = client is None
    cli = client or httpx.Client(timeout=25.0, follow_redirects=True)
    base = api_base.rstrip("/")
    lid = str(locus_id).strip()
    if not _SAFE_LOCUS_ID_RE.match(lid) or ".." in lid or lid.startswith("."):
        raise ValueError(f"Invalid ANTARES locus_id: {locus_id!r}")
    lid_q = quote(lid, safe="")
    try:
        r_al = cli.get(f"{base}/loci/{lid_q}/alerts")
        r_al.raise_for_status()
        if audit_properties is None:
            alerts = [a for a in (_safe_json_obj(r_al).get("data") or []) if isinstance(a, dict)]
        else:
            alerts = _checked_antares_data(r_al, lid, collection=True)
            expected = audit_properties.get("num_alerts", len(alerts))
            if type(expected) is not int or expected != len(alerts):
                raise HistoryMismatch("ANTARES history count differs from the search snapshot")

        cat_matches = fetch_antares_catalog_matches(lid, api_base=base, client=cli, needed=catalogs_needed)
        return alerts, cat_matches
    finally:
        if own:
            cli.close()


def fetch_antares_catalog_matches(
    locus_id: str, *, api_base: str, client: httpx.Client, needed: bool = True,
) -> List[Dict[str, Any]]:
    """Catalog cross-matches of one locus. They are optional: a failure leaves them out. If they are needed, a pause
    that ANTARES asked for does not: refinement skips objects with few points, so nothing would add them later."""
    if not _SAFE_LOCUS_ID_RE.match(locus_id) or ".." in locus_id or locus_id.startswith("."):
        raise ValueError(f"Invalid ANTARES locus_id: {locus_id!r}")
    try:
        reply = client.get(f"{api_base.rstrip('/')}/loci/{quote(locus_id, safe='')}/catalog-matches")
        if reply.status_code == 200:
            return [c for c in (_safe_json_obj(reply).get("data") or []) if isinstance(c, dict)]
    except Exception as exc:
        if needed and isinstance(exc, AntaresWait):
            raise
        log.debug("ANTARES catalog-matches skipped for %s: %s", locus_id, exc)
    return []


def fetch_antares_locus_bundle(
    locus_id: str,
    *,
    api_base: str = ANTARES_V2_API_BASE,
    client: Optional[httpx.Client] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch locus metadata, alert history, and catalog cross-matches for one ANTARES v2 locus."""
    own = client is None
    cli = client or httpx.Client(timeout=25.0, follow_redirects=True)
    base = api_base.rstrip("/")
    lid = str(locus_id).strip()
    if not _SAFE_LOCUS_ID_RE.match(lid) or ".." in lid or lid.startswith("."):
        raise ValueError(f"Invalid ANTARES locus_id: {locus_id!r}")
    lid_q = quote(lid, safe="")
    try:
        r_loc = cli.get(f"{base}/loci/{lid_q}")
        r_loc.raise_for_status()
        loc_data = _safe_json_obj(r_loc).get("data") or {}
        if isinstance(loc_data, dict) and isinstance(loc_data.get("locus"), dict):
            loc_data = loc_data["locus"]

        r_al = cli.get(f"{base}/loci/{lid_q}/alerts")
        r_al.raise_for_status()
        props = loc_data.get("internal_properties") or {}
        if _object_count(props) > 1 or _crossing(props):
            if loc_data.get("id") != lid:
                raise ValueError("Mismatched ANTARES locus")
            return loc_data, _checked_antares_data(r_al, lid, collection=True), []
        alerts = [a for a in (_safe_json_obj(r_al).get("data") or []) if isinstance(a, dict)]

        cat_matches: List[Dict[str, Any]] = []
        try:
            r_cat = cli.get(f"{base}/loci/{lid_q}/catalog-matches")
            if r_cat.status_code == 200:
                cat_matches = [c for c in (_safe_json_obj(r_cat).get("data") or []) if isinstance(c, dict)]
        except Exception as exc:
            log.debug("ANTARES catalog-matches skipped for %s: %s", lid, exc)

        return loc_data if isinstance(loc_data, dict) else {}, alerts, cat_matches
    finally:
        if own:
            cli.close()


def _exact_rubin_id(value: Any) -> Optional[str]:
    # Rubin IDs must never pass through binary64, including in browser JSON.
    if type(value) not in (str, int):
        return None
    ident = str(value).strip()
    return ident if re.fullmatch(r"[0-9]{1,30}", ident) and int(ident) else None


def _rubin_source_id(alert: dict, props: dict) -> Optional[str]:
    dsid = _exact_rubin_id(props.get("lsst_diaSource_diaSourceId"))
    alert_id = str(alert.get("alert_id") or alert.get("id") or "")
    if not dsid and alert_id.startswith("lsst:"):
        dsid = _exact_rubin_id(alert_id[5:])
    return dsid


def tokenize_antares_v2_lsst_locus(
    locus_data: Dict[str, Any],
    alerts: Sequence[Dict[str, Any]],
    catalog_matches: Sequence[Dict[str, Any]] = (),
    *,
    use_v2_meta: bool = True,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
    filter_artifacts: bool = True,
    require_complete: bool = False,
) -> Dict[str, Any]:
    """Convert an ANTARES v2 Rubin/LSST locus + alerts + catalog matches into `BinML-LSST` tensors."""
    # A moving object can pass through the same ANTARES locus. On the
    # ordinary (unsplit) path validate the full snapshot before excluding
    # those visits. Checked callers already supply a single verified group.
    props = locus_data.get("internal_properties") or locus_data.get("properties") or {}
    if not require_complete and _crossing(props) and _object_count(props) == 1:
        snapshot = _mixed_snapshot(props)
        oid = snapshot["ids"][0]
        alerts = _check_history(alerts, props, snapshot["latest"], {oid})[oid]
        require_complete = True
    if _crossing(props):
        # The locus centroid and catalog associations can include the mover.
        locus_data = _object_position(locus_data, alerts)
        catalog_matches = ()
    mjds: List[float] = []
    bands: List[str] = []
    fluxes_njy: List[float] = []
    errs_njy: List[float] = []
    dets: List[bool] = []
    source_ids: List[Optional[str]] = []
    object_ids: List[Optional[str]] = []
    seen_keys = set()

    dia_oid: str = ""
    ra_f = _valid_float(locus_data.get("ra"), -360.0, 360.0)
    dec_f = _valid_float(locus_data.get("dec"), -90.0, 90.0)
    best_rel: Optional[float] = None
    n_filtered = n_unread = 0
    flagged: List[Tuple[Optional[str], float, str, float, float, Optional[str]]] = []

    for al in alerts:
        p = al.get("properties") if isinstance(al.get("properties"), dict) else al
        # Filter strictly to Vera C. Rubin / LSST detections (`ant_survey == 4` or `lsst_diaSource_psfFlux` present)
        is_lsst_row = (p.get("ant_survey") == 4) or ("lsst_diaSource_psfFlux" in p)
        if not is_lsst_row:
            continue
        if filter_artifacts and (
            _is_true_flag(p.get("lsst_diaSource_glint_trail"))
            or _is_true_flag(p.get("lsst_diaSource_pixelFlags_offimage"))
            or _is_true_flag(p.get("lsst_diaSource_pixelFlags_saturated"))
        ):
            n_filtered += 1
            flagged.append((_exact_rubin_id(p.get("lsst_diaSource_diaObjectId")), *_measurement(al, p), _rubin_source_id(al, p)))
            continue

        t, b, fl, fe = _measurement(al, p)
        if t is None or fl is None or fe is None or b not in ("u", "g", "r", "i", "z", "y"):
            if require_complete:
                raise ValueError("Incomplete Rubin photometry")
            n_unread += 1
            continue
        raw_oid = p.get("lsst_diaSource_diaObjectId")
        if raw_oid is not None:
            oid = _exact_rubin_id(raw_oid)
            if not oid or (dia_oid and oid != dia_oid):
                raise ValueError("Invalid or mixed Rubin object IDs. Select one diaObjectId.")
            dia_oid = oid
        # The checked path has verified unique source IDs. Different
        # detections may share a band and the same rounded observation time.
        key = al["id"] if require_complete else (b, round(t, 4))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        mjds.append(t)
        bands.append(b)
        fluxes_njy.append(fl)
        errs_njy.append(fe)
        dets.append(True)
        source_ids.append(_rubin_source_id(al, p))
        object_ids.append(_exact_rubin_id(p.get("lsst_diaSource_diaObjectId")))

        if ra_f is None:
            ra_f = _valid_float(p.get("lsst_diaSource_ra") or p.get("ant_ra"), -360.0, 360.0)
        if dec_f is None:
            dec_f = _valid_float(p.get("lsst_diaSource_dec") or p.get("ant_dec"), -90.0, 90.0)
        rel_v = _valid_float(p.get("lsst_diaSource_reliability"), 0.0, 1.0)
        if rel_v is not None:
            best_rel = rel_v

    if dia_oid and None in object_ids:
        raise ValueError("Missing object ID in a Rubin history")
    fl_cal, fe_cal = nJy_to_fluxcal(
        np.asarray(fluxes_njy, dtype=np.float64),
        np.asarray(errs_njy, dtype=np.float64),
    )

    # Extract rich observation-time host & catalog context from ANTARES `/catalog-matches`
    host_pz: Optional[float] = None
    host_pze: Optional[float] = None
    host_sep_arcsec: Optional[float] = None
    host_mg: Optional[float] = None
    host_mr: Optional[float] = None
    mwebv: Optional[float] = None
    host_nm = 0
    tns_name: Optional[str] = None
    tns_type: Optional[str] = None
    nearest_tns = None
    vsx_type: Optional[str] = None
    gaia_name: Optional[str] = None
    simbad_otype: Optional[str] = None

    host_candidates: List[Tuple[float, int, Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]] = []
    for cm in catalog_matches:
        cname = str(cm.get("catalog_name") or "").strip().lower()
        cp = cm.get("properties") if isinstance(cm.get("properties"), dict) else {}
        cm_ra = _valid_float(cm.get("ra"), -360.0, 360.0)
        cm_dec = _valid_float(cm.get("dec"), -90.0, 90.0)
        sep_arcsec: Optional[float] = None
        if ra_f is not None and dec_f is not None and cm_ra is not None and cm_dec is not None:
            sep_arcsec = angular_sep_deg(ra_f, dec_f, cm_ra, cm_dec) * 3600.0

        if "tns" in cname:
            raw_n = str(cp.get("name") or cp.get("fullname") or cm.get("object_id") or "").strip()
            pref = str(cp.get("name_prefix") or "").strip()
            distance = sep_arcsec if sep_arcsec is not None else float("inf")
            if raw_n and (nearest_tns is None or distance < nearest_tns):
                nearest_tns = distance
                tns_name = (
                    f"{pref} {raw_n}".strip()
                    if (pref and not raw_n.upper().startswith(pref.upper()))
                    else raw_n
                )
                tns_type = str(cp.get("type") or cp.get("objtype") or "").strip() or None
        elif "vsx" in cname:
            vsx_type = str(cp.get("Type") or cp.get("type") or "").strip() or vsx_type
        elif "gaia" in cname:
            gaia_name = str(cm.get("object_id") or "").strip() or gaia_name
        elif "simbad" in cname:
            simbad_otype = str(cp.get("otype") or "").strip() or simbad_otype

        if any(tok in cname for tok in ("sdss_gals", "legacy", "glade", "ned", "milliquas")):
            ar_c = _valid_float(cp.get("extinction_r"), 0.0, 30.0)
            if ar_c is not None and mwebv is None:
                mwebv = ar_c / _SDSS_AR_PER_EBV
            if sep_arcsec is not None and sep_arcsec > 30.0:
                continue

            def _first_valid(keys: Sequence[str], lo: float, hi: float) -> Optional[float]:
                for k in keys:
                    val = _valid_float(cp.get(k), lo, hi)
                    if val is not None:
                        return val
                return None

            z_c = _first_valid(("z", "photoz", "z_phot", "redshift"), 1e-4, 10.0)
            ze_c = _first_valid(("zErr", "photoz_err", "z_phot_err"), 0.0, 5.0)
            mg_c = _first_valid(("petroMag_g", "modelMag_g", "mag_g", "gmag"), 10.0, 35.0)
            mr_c = _first_valid(("petroMag_r", "modelMag_r", "mag_r", "rmag"), 10.0, 35.0)
            sort_sep = sep_arcsec if sep_arcsec is not None else 999.0
            has_z_rank = 0 if z_c is not None else 1
            host_candidates.append((sort_sep, has_z_rank, z_c, ze_c, sep_arcsec, mg_c, mr_c))

    if host_candidates:
        host_candidates.sort(key=lambda row: (row[0], row[1]))
        host_nm = len(host_candidates)
        _, _, best_z, best_ze, best_sep, best_mg, best_mr = host_candidates[0]
        if best_z is not None:
            host_pz = best_z
            host_pze = best_ze if best_ze is not None else 0.08
        host_sep_arcsec = best_sep
        host_mg = best_mg
        host_mr = best_mr

    if use_v2_meta:
        mv = encode_lsst_metadata_v2(
            hostgal_photoz=host_pz,
            hostgal_photoz_err=host_pze,
            mwebv=mwebv,
            ra_deg=ra_f,
            dec_deg=dec_f,
            hostgal_nmatch=host_nm,
            hostgal_snsep=host_sep_arcsec,
            hostgal_mag_g=host_mg,
            hostgal_mag_r=host_mr,
        )
        tok = tokenize_lsst_v2_lightcurve(
            mjd=np.asarray(mjds, dtype=np.float64),
            bands=bands,
            flux=fl_cal,
            flux_err=fe_cal,
            detected=np.asarray(dets, dtype=np.bool_),
            meta_vec=mv,
            horizon_days=horizon_days,
            max_len=max_len,
        )
    else:
        mv8 = encode_lsst_metadata(
            hostgal_photoz=host_pz,
            hostgal_photoz_err=host_pze,
            mwebv=mwebv,
            ddf_bool=1 if "in_LSSTDDF" in (locus_data.get("tags") or []) else 0,
            ra_deg=ra_f,
            dec_deg=dec_f,
        )
        tok = tokenize_lsst_lightcurve(
            mjd=np.asarray(mjds, dtype=np.float64),
            bands=bands,
            flux=fl_cal,
            flux_err=fe_cal,
            detected=np.asarray(dets, dtype=np.bool_),
            meta_vec=mv8,
            horizon_days=horizon_days,
            max_len=max_len,
        )

    locus_id = str(locus_data.get("locus_id") or locus_data.get("id") or "").strip()
    canonical_oid = dia_oid or locus_id
    tok["live_meta"] = {
        "dia_object_id": canonical_oid,
        "antares_locus_id": locus_id,
        "ra": ra_f,
        "dec": dec_f,
        "latest_mjd": max(mjds) if mjds else None,
        "first_mjd": min(mjds) if mjds else None,
        "n_dia_sources": len(seen_keys),
        "n_forced_sources": 0,
        "n_filtered_artifacts": n_filtered,
        "hostgal_photoz": host_pz,
        "hostgal_photoz_err": host_pze,
        "tns_name": tns_name,
        "tns_type": tns_type,
        "simbad_otype": simbad_otype,
        "vsx_type": vsx_type,
        "gaia_name": gaia_name,
        "reliability": best_rel,
        "fink_snn_score": None,
        "fink_main_label": f"ANTARES:{locus_id}" if locus_id else "ANTARES",
    }
    tok["raw_photometry"] = {
        "mjd": mjds,
        "band": bands,
        "flux_fluxcal": [round(float(x), 4) for x in fl_cal.tolist()],
        "flux_err_fluxcal": [round(float(x), 4) for x in fe_cal.tolist()],
        "detected": dets,
        # Display provenance only. Leave model tokens and signed fluxes unchanged.
        "dia_source_id": source_ids,
        "point_dia_object_id": object_ids,
    }
    if not mjds and flagged and not n_unread:
        _keep_flagged(tok, flagged)
    return tok


def _measurement(al, p):
    """Time, band, flux and error of one Rubin alert. None marks what is missing."""
    return (_valid_float(p.get("lsst_diaSource_midpointMjdTai") or p.get("ant_mjd") or al.get("mjd"), 40000.0, 90000.0),
            str(p.get("lsst_diaSource_band") or p.get("ant_passband")).strip().lower(),
            _valid_float(p.get("lsst_diaSource_psfFlux")), _valid_float(p.get("lsst_diaSource_psfFluxErr"), 1e-9, 1e15))


def _keep_flagged(tok, flagged):
    """Describe an object whose points all carry an artifact flag.

    It has no usable point, so the scorer calls it Flat. The flagged points are stored next to the empty light
    curve and never reach a model."""
    ids, times = {oid for oid, *_ in flagged}, [t for _, t, *_ in flagged if t is not None]
    if len(ids) != 1 or None in ids or not times:
        return
    # A point without a flux or an error is kept as well. The missing value stays empty.
    rows = sorted((row[1:] for row in flagged if row[1] is not None), key=lambda row: (row[0], row[1], row[4] or ""))
    flux, err = ([None if r[n] is None else round(float(r[n]) * NJY_TO_FLUXCAL, 4) for r in rows] for n in (2, 3))
    tok["live_meta"].update(dia_object_id=ids.pop(), first_mjd=min(times), latest_mjd=max(times), n_dia_sources=len(flagged))
    tok["raw_photometry"]["flagged"] = {
        "mjd": [r[0] for r in rows], "band": [r[1] for r in rows],
        "flux_fluxcal": flux, "flux_err_fluxcal": err,
        "detected": [True] * len(rows), "dia_source_id": [r[4] for r in rows],
    }


def _only_flagged(tok) -> bool:
    return not tok.get("n_valid") and "flagged" in tok["raw_photometry"]


def fetch_and_score_live_antares_locus(
    locus_id: str,
    scorer: OnnxLSSTEnsembleScorer,
    *,
    horizon_days: Optional[float] = None,
    api_base: str = ANTARES_V2_API_BASE,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """Fetch one live ANTARES v2 Rubin/LSST locus and classify it in real time."""
    loc, alerts, cats = fetch_antares_locus_bundle(locus_id, api_base=api_base, client=client)
    tok = tokenize_antares_v2_lsst_locus(
        loc, alerts, cats, use_v2_meta=bool(getattr(scorer, "is_v2", False)), horizon_days=horizon_days
    )
    if int(tok.get("n_valid", 0)) == 0:
        raise ValueError(f"No valid Rubin/LSST (ant_survey=4) photometry found for ANTARES locus {locus_id}")
    score = scorer.score_one(tok)
    return {
        "dia_object_id": tok["live_meta"]["dia_object_id"],
        "antares_locus_id": locus_id,
        "score": score,
        "live_meta": tok["live_meta"],
        "raw_photometry": tok["raw_photometry"],
    }


def find_antares_locus_by_coords(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_deg: float = 0.0015,
    api_base: str = ANTARES_V2_API_BASE,
    client: Optional[httpx.Client] = None,
) -> Optional[str]:
    """Resolve the nearest NOIRLab ANTARES v2 locus ID at `(ra_deg, dec_deg)` within `radius_deg`."""
    if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        return None
    own = client is None
    cli = client or httpx.Client(timeout=12.0, follow_redirects=True)
    base = api_base.rstrip("/")
    cos_dec = max(0.05, math.cos(math.radians(dec_deg)))
    d_ra = radius_deg / cos_dec
    cone_q = {
        "query": {
            "bool": {
                "filter": [
                    {"range": {"ra": {"gte": ra_deg - d_ra, "lte": ra_deg + d_ra}}},
                    {"range": {"dec": {"gte": dec_deg - radius_deg, "lte": dec_deg + radius_deg}}},
                ]
            }
        }
    }
    try:
        r = cli.get(
            f"{base}/loci",
            params={"elasticsearch_query": json.dumps(cone_q), "limit": 5},
        )
        if r.status_code != 200:
            return None
        rows = _safe_json_obj(r).get("data") or []
        best_lid: Optional[str] = None
        best_key: Tuple[int, float] = (2, 1e9)
        for item in rows:
            loc = item.get("locus") if isinstance(item, dict) and isinstance(item.get("locus"), dict) else item
            if not isinstance(loc, dict):
                continue
            lid = str(loc.get("locus_id") or loc.get("id") or "").strip()
            l_ra = _valid_float(loc.get("ra"), -360.0, 360.0)
            l_dec = _valid_float(loc.get("dec"), -90.0, 90.0)
            if not lid or l_ra is None or l_dec is None:
                continue
            sep = angular_sep_deg(ra_deg, dec_deg, l_ra, l_dec)
            if sep > radius_deg:
                continue
            newest = str((loc.get("properties") or {}).get("newest_alert_id") or "")
            # Prefer Rubin/LSST loci (`lsst:*`), then smallest angular separation
            rank = (0 if newest.startswith("lsst:") else 1, sep)
            if rank < best_key:
                best_key = rank
                best_lid = lid
        return best_lid
    except Exception as exc:
        log.debug("ANTARES cone lookup failed at (%.4f, %.4f): %s", ra_deg, dec_deg, exc)
        return None
    finally:
        if own:
            cli.close()


def fetch_antares_magnitude_lightcurve(
    locus_id: str,
    *,
    dia_object_id: Optional[str] = None,
    api_base: str = ANTARES_V2_API_BASE,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """Rubin DIA magnitudes encode absolute flux. is_negative marks fading relative to the template."""
    lid = str(locus_id).strip()
    if not _SAFE_LOCUS_ID_RE.match(lid) or ".." in lid or lid.startswith("."):
        raise ValueError(f"Invalid ANTARES locus_id: {locus_id!r}")
    own = client is None
    cli = client or httpx.Client(timeout=18.0, follow_redirects=True)
    base = api_base.rstrip("/")
    lid_q = quote(lid, safe="")
    try:
        r = cli.get(f"{base}/loci/{lid_q}/alerts")
        r.raise_for_status()
        alerts = [a for a in (_safe_json_obj(r).get("data") or []) if isinstance(a, dict)]
        rows = []
        object_ids = set()
        for al in alerts:
            props = al.get("properties")
            if not isinstance(props, dict):
                continue
            alert_id = str(al.get("alert_id") or al.get("id") or "")
            if not (str(props.get("ant_survey")) == "4" or alert_id.startswith("lsst:")
                    or "lsst_diaSource_psfFlux" in props):
                continue
            oid = _exact_rubin_id(props.get("lsst_diaSource_diaObjectId"))
            if dia_object_id is not None and oid != str(dia_object_id):
                continue
            mjd = _valid_float(props.get("lsst_diaSource_midpointMjdTai") or props.get("ant_mjd")
                               or al.get("mjd"), 40000.0, 90000.0)
            band = str(props.get("lsst_diaSource_band") or props.get("ant_passband") or "").strip().lower()
            if mjd is None or band not in ("u", "g", "r", "i", "z", "y"):
                continue
            dsid = _rubin_source_id(al, props)
            flux = _valid_float(props.get("lsst_diaSource_psfFlux"))
            err = _valid_float(props.get("lsst_diaSource_psfFluxErr"), 1e-6, 1e12)
            mag = _valid_float(props.get("ant_mag"), 5.0, 35.0)
            mag_err = _valid_float(props.get("ant_magerr"), 0.0, 10.0)
            mag_lim = _valid_float(props.get("ant_maglim"), 5.0, 35.0)
            # ant_mag and SNR can both be positive for a negative DIA detection.
            # The sign comes from the signed PSF flux, measured in nJy.
            negative = flux is not None and flux < 0
            if flux is not None and flux != 0:
                mag = 31.4 - 2.5 * math.log10(abs(flux))
                if err is not None:
                    mag_err = min(5.0, 1.0857362047581294 * err / abs(flux))
            if mag is None:
                if mag_lim is None and err is not None:
                    mag_lim = 31.4 - 2.5 * math.log10(5.0 * err)
                if mag_lim is None:
                    continue
            object_ids.add(oid)
            # Preserve the measured PSF flux. ant_mag alone loses the residual sign.
            rows.append((mjd, band, mag, mag_err, mag_lim, mag is None, negative, dsid,
                         flux if mag is not None else None, err if flux is not None and mag is not None else None))
        if len(object_ids) > 1:
            raise ValueError("Select a specific Rubin diaObjectId for this mixed ANTARES locus")
        rows.sort(key=lambda x: x[0])
        return {
            "source": "antares_v2",
            "dia_object_id": next(iter(object_ids), None),
            "antares_locus_id": lid,
            "portal_url": f"https://antares.noirlab.edu/loci/{lid_q}",
            "n_points": len(rows),
            "mjd": [r[0] for r in rows],
            "band": [r[1] for r in rows],
            "mag": [round(r[2], 4) if r[2] is not None else None for r in rows],
            "mag_err": [round(r[3], 4) if r[3] is not None else None for r in rows],
            "mag_lim": [round(r[4], 4) if r[4] is not None else None for r in rows],
            "is_upper_limit": [r[5] for r in rows],
            "is_negative": [r[6] for r in rows],
            "flux_njy": [r[8] for r in rows],
            "flux_err_njy": [r[9] for r in rows],
            "survey": ["LSST"] * len(rows),
            "dia_source_id": [r[7] for r in rows],
        }
    finally:
        if own:
            cli.close()


def _checked_antares_data(response: httpx.Response, lid: str, *, collection: bool):
    """A partial v2 page or an HTTP 200 error envelope cannot close a retry."""
    if response.status_code != 200 or "content-range" in response.headers:
        raise ValueError("Incomplete ANTARES response")
    packet = _safe_json_obj(response)
    data = packet.get("data")
    if packet.get("error") or packet.get("errors") or (packet.get("links") or {}).get("next"):
        raise ValueError("ANTARES error or incomplete page")
    if not collection:
        if not isinstance(data, dict) or data.get("id") != lid or data.get("locus_id", lid) != lid:
            raise ValueError("Mismatched ANTARES locus")
        return data
    count = (packet.get("meta") or {}).get("count")
    if (not isinstance(data, list) or type(count) is not int or count != len(data)
            or any(not isinstance(row, dict) or row.get("locus_id", lid) != lid
                   or not isinstance(row.get("properties"), dict) for row in data)):
        raise ValueError("Incomplete ANTARES collection")
    return data


def _object_count(props):
    survey = props.get("survey") or {}
    lsst = survey.get("lsst") if isinstance(survey, dict) else None
    ids = lsst.get("dia_object_id") if isinstance(lsst, dict) else None
    return max(1, len(ids)) if isinstance(ids, list) else 1


def _mixed_snapshot(props):
    ids = [_exact_rubin_id(x) for x in props["survey"]["lsst"]["dia_object_id"]]
    latest = _valid_float(props.get("newest_alert_observation_time"), 40000, 90000)
    if (not all(ids) or len(set(ids)) != len(ids) or latest is None
            or type(props.get("num_alerts")) is not int or props["num_alerts"] < len(ids)
            or not isinstance(props.get("newest_alert_id"), str)):
        raise ValueError("Incomplete mixed ANTARES identity")
    return dict(ids=sorted(ids), latest=latest, newest=props["newest_alert_id"], count=props["num_alerts"])


def _crossing(props):
    survey = props.get("survey")
    lsst = survey.get("lsst") if isinstance(survey, dict) else None
    return bool(isinstance(lsst, dict) and lsst.get("ss_object_id") and lsst.get("dia_object_id"))


def _solar_detection(p, advertised, source_id):
    """Require independent, consistent ownership before omitting a moving source."""
    raw = p.get("lsst_diaSource_diaObjectId")
    owner = p.get("lsst_diaSource_ssObjectId", 0)
    if (type(owner) in (int, str) and str(owner) == "0"
            and "lsst_ssSource_diaSourceId" not in p and "lsst_ssSource_ssObjectId" not in p):
        return None
    ssid = _exact_rubin_id(owner)
    if (type(raw) not in (int, str) or str(raw) != "0"
            or p.get("lsst_diaObject_diaObjectId") is not None
            or not ssid or ssid not in advertised
            or _exact_rubin_id(p.get("lsst_ssSource_ssObjectId")) != ssid
            or _exact_rubin_id(p.get("lsst_ssSource_diaSourceId")) != source_id
            or _exact_rubin_id(p.get("lsst_diaSource_diaSourceId")) != source_id
            or "lsst_diaSource_midpointMjdTai" not in p):
        raise ValueError("Ambiguous Solar System detection")
    return ssid


def _check_history(alerts: Sequence[dict], props: dict, latest: float, ids: set) -> dict:
    """Verify the latest alert, all identities and the count against the locus snapshot."""
    if len(alerts) != props["num_alerts"]:
        raise HistoryMismatch("ANTARES history changed or truncated")
    seen = set()
    moving = props["survey"]["lsst"].get("ss_object_id", [])
    if not isinstance(moving, list):
        raise ValueError("Malformed Solar System snapshot")
    advertised = {_exact_rubin_id(x) for x in moving}
    if None in advertised or len(advertised) != len(moving):
        raise ValueError("Invalid Solar System identifiers")
    seen_moving = set()
    groups = {oid: [] for oid in ids}
    newest = props["newest_alert_id"]
    for alert in alerts:
        aid = alert.get("id")
        epoch = _valid_float(alert.get("mjd"), 40000, 90000)
        if (not isinstance(aid, str) or not aid or aid in seen or epoch is None
                or epoch > latest + 1e-4 or (aid == newest and abs(epoch - latest) > 1e-4)):
            raise ValueError("Inconsistent ANTARES alert")
        seen.add(aid)
        p = alert["properties"]
        is_rubin = p.get("ant_survey") == 4 or "lsst_diaSource_psfFlux" in p
        if is_rubin != aid.startswith("lsst:"):
            raise ValueError("Inconsistent ANTARES survey")
        if not is_rubin:
            continue
        oid = _exact_rubin_id(p.get("lsst_diaSource_diaObjectId"))
        if (len(ids) > 1 or advertised) and ("lsst_diaSource_diaSourceId" not in p
                             or "lsst_diaSource_midpointMjdTai" not in p):
            raise ValueError("Missing Rubin source ID or time")
        source_id = _exact_rubin_id(p.get("lsst_diaSource_diaSourceId", aid[5:]))
        mjd = _valid_float(p.get("lsst_diaSource_midpointMjdTai", p.get("ant_mjd", epoch)), 40000, 90000)
        if (p.get("ant_survey", 4) != 4 or not source_id or aid != f"lsst:{source_id}"
                or mjd is None or abs(mjd - epoch) > 1e-4):
            raise ValueError("Inconsistent Rubin identity or epoch")
        solar = _solar_detection(p, advertised, source_id)
        if solar:
            seen_moving.add(solar)
            continue
        if oid not in groups or _exact_rubin_id(p.get("lsst_diaObject_diaObjectId", oid)) != oid:
            raise ValueError("Inconsistent Rubin identity or epoch")
        groups[oid].append(alert)
    if newest not in seen or not all(groups.values()) or seen_moving != advertised:
        raise ValueError("Missing expected ANTARES alert")
    return groups


def _object_position(loc, rows):
    p = max(rows, key=lambda a: a["mjd"])["properties"]
    for prefix in ("lsst_diaObject_", "lsst_diaSource_"):
        ra = _valid_float(p.get(prefix + "ra"), 0, 360)
        dec = _valid_float(p.get(prefix + "dec"), -90, 90)
        if ra is not None and dec is not None:
            return dict(loc, ra=ra, dec=dec)
    raise ValueError("Missing object coordinates")


def split_antares_tokens(loc, props, alerts, *, use_v2_meta, horizon_days=None):
    """Partition before deduplication. Locus-level catalog matches may belong to a sibling."""
    snapshot = _mixed_snapshot(props)
    if len(snapshot["ids"]) > 12:
        raise ValueError("Too many Rubin object IDs to verify in one pass")
    groups = _check_history(alerts, props, snapshot["latest"], set(snapshot["ids"]))
    tokens = {}
    for oid, rows in groups.items():
        tok = tokenize_antares_v2_lsst_locus(
            _object_position(loc, rows), rows, use_v2_meta=use_v2_meta, require_complete=True,
            horizon_days=horizon_days,
        )
        if not (tok.get("n_valid") or _only_flagged(tok)) or tok["live_meta"]["dia_object_id"] != oid:
            raise ValueError("No usable detections for a Rubin object")
        tokens[oid] = tok
    return snapshot, tokens


def _score_split(store, scorer, loc, props, alerts, tag, stop_event, budget):
    if _object_count(props) > min(budget, 12):
        raise ValueError("Mixed locus exceeds current scoring budget")
    lid = str(loc.get("locus_id") or loc["id"])
    snapshot, tokens = split_antares_tokens(loc, props, alerts, use_v2_meta=bool(getattr(scorer, "is_v2", False)))
    objects = {}
    for oid, tok in tokens.items():
        if stop_event is not None and stop_event.is_set():
            return 0
        objects[oid] = (tok, scorer.score_one(tok))
    if stop_event is not None and stop_event.is_set():
        return 0
    return store.save_antares_split(lid, snapshot, objects, tag)


def retry_antares_locus(
    store: LSSTAlertStore,
    scorer: OnnxLSSTEnsembleScorer,
    locus_id: str,
    *,
    client: httpx.Client,
    stop_event: Optional[threading.Event] = None,
    budget: int = 12,
) -> str:
    """Retry one historical locus without moving the page cursor or writing poll timestamps."""
    def stopped():
        return stop_event is not None and stop_event.is_set()

    if stopped():
        return "stopped"
    if (not isinstance(locus_id, str) or not _SAFE_LOCUS_ID_RE.fullmatch(locus_id)
            or ".." in locus_id or locus_id.startswith(".")):
        return "failed"
    try:
        # The direct v2 endpoint uses id/internal_properties, unlike the search index.
        url = f"{ANTARES_V2_API_BASE}/loci/{quote(locus_id, safe='')}"
        loc = _checked_antares_data(client.get(url), locus_id, collection=False)
        if stopped():
            return "stopped"
        props = loc["internal_properties"]
        latest = _valid_float(props.get("newest_alert_observation_time"), 40000, 90000)
        newest = props.get("newest_alert_id")
        if (latest is None or not isinstance(newest, str) or ":" not in newest
                or type(props.get("num_alerts")) is not int or props["num_alerts"] < 1
                or not isinstance(props.get("survey"), dict) or not props["survey"]
                or _valid_float(loc.get("ra"), 0, 360) is None
                or _valid_float(loc.get("dec"), -90, 90) is None):
            return "failed"
        if not _is_rubin_locus(props, skip_solar_system=True):
            return "filtered"
        # Never merge multiple distinct DIA objects into one recovered light curve.
        ids = props["survey"]["lsst"]["dia_object_id"]
        if _object_count(props) > 1:
            if _object_count(props) > min(12, budget):
                return "failed"
            if store.mixed_antares_complete(locus_id, _mixed_snapshot(props)):
                return "unchanged"
            alerts = _checked_antares_data(client.get(url + "/alerts"), locus_id, collection=True)
            wrote = _score_split(store, scorer, loc, props, alerts, "antares:rubin_all", stop_event, budget)
            return "stopped" if stopped() else ("scored" if wrote else "unchanged")
        oid = _exact_rubin_id(ids[0]) if isinstance(ids, list) and len(ids) == 1 else None
        if not oid:
            return "failed"

        def saved(epoch, usable):
            """Stored flagged points do not stand for usable ones, which can be older or in another record."""
            return store._exec_read(lambda con: con.execute(
                """SELECT 1 FROM lsst_alerts WHERE (fink_main_label=? OR dia_object_id IN (?,?))
                   AND latest_mjd >= ? AND (n_valid_obs > 0 OR NOT ?) LIMIT 1""",
                (f"ANTARES:{locus_id}", locus_id, oid, epoch - 1e-4, usable),
            ).fetchone()) is not None

        if saved(latest, True):
            return "unchanged"
        alerts = _checked_antares_data(client.get(url + "/alerts"), locus_id, collection=True)
        if stopped():
            return "stopped"
        alerts = _check_history(alerts, props, latest, {oid})[oid]
        rubin = len(alerts)
        cats = [] if _crossing(props) else _checked_antares_data(
            client.get(url + "/catalog-matches"), locus_id, collection=True)
        if stopped():
            return "stopped"
        if any(not c.get("catalog_name") for c in cats):
            return "failed"
        tok = tokenize_antares_v2_lsst_locus(
            loc, alerts, cats, use_v2_meta=bool(getattr(scorer, "is_v2", False)), require_complete=True,
        )
        meta = tok["live_meta"]
        if not tok.get("n_valid") and not (_only_flagged(tok) and meta["n_filtered_artifacts"] == rubin):
            return "failed"
        if meta["dia_object_id"] != oid or meta["antares_locus_id"] != locus_id:
            return "failed"
        # The newest usable Rubin point can predate a ZTF alert or a rejected artifact.
        if saved(meta["latest_mjd"], bool(tok.get("n_valid"))):
            return "unchanged"
        score = scorer.score_one(tok)
        if stopped():
            return "stopped"
        written = store.upsert_alert(
            dia_object_id=oid, score=score, live_meta=meta, raw_photometry=tok["raw_photometry"],
            fink_tag="antares:rubin_all", source_broker="antares", only_if_newer=True,
        )
        return "scored" if written else "unchanged"
    except Exception as exc:
        log.debug("ANTARES recovery failed (%s)", type(exc).__name__)
        return "stopped" if stopped() else "failed"


def poll_live_antares_lsst(
    store: LSSTAlertStore,
    scorer: OnnxLSSTEnsembleScorer,
    *,
    tags: Sequence[str] = DEFAULT_ANTARES_LSST_TAGS,
    per_tag: int = 150,
    max_total: int = 200,
    api_base: str = ANTARES_V2_API_BASE,
    stop_event: Optional[threading.Event] = None,
    skip_existing: bool = True,
    max_workers: int = 6,
    start_offset: int = 0,
    max_scan: int = 9900,
    sort_field: str = "-properties.newest_alert_observation_time",
    mjd_lo: Optional[float] = None,
    mjd_hi: Optional[float] = None,
    mjd_lo_exclusive: bool = False,
    ra: Optional[Sequence[float]] = None,
    skip_solar_system: bool = True,
    audit_backfill: bool = False,
) -> Dict[str, Any]:
    """Poll live public Rubin/LSST alerts from NOIRLab ANTARES v2 concurrently, skipping unchanged stored loci."""
    scored = 0
    errors = 0
    # Operational details are opt-in for a single historical window only.
    if audit_backfill and tuple(tags) != ("rubin_all",):
        raise ValueError("Backfill auditing requires a single rubin_all page")
    failed_loci: List[str] = []
    extra_objects = already_saved = mismatched = failed_searches = 0
    seen_lids = set()
    by_tag: Dict[str, int] = {}
    known_loci = store.get_known_antares_loci() if skip_existing else {}
    use_v2_meta = bool(getattr(scorer, "is_v2", False))
    n_workers = max(1, min(int(max_workers), 8))
    last_next_offset = int(start_offset)
    meta_out: Dict[str, Any] = {}
    any_reached_end = False
    newest_mjd_seen: Optional[float] = None
    oldest_mjd_seen: Optional[float] = None
    es_total_hits: Optional[int] = None

    limits = httpx.Limits(max_connections=n_workers * 2, max_keepalive_connections=n_workers * 2)
    with httpx.Client(timeout=25.0, follow_redirects=True, limits=limits, event_hooks=note_rate_limit(store)) as cli:
        for tag in tags:
            if scored >= max_total or (stop_event is not None and stop_event.is_set()) or antares_waits(store):
                break
            rem = max_total - scored
            want = min(int(per_tag), rem)
            meta_out = {}
            try:
                loci = fetch_antares_lsst_loci(
                    tag,
                    limit=want,
                    api_base=api_base,
                    client=cli,
                    skip_known=known_loci,
                    mixed_complete=store.mixed_antares_complete if skip_existing else None,
                    object_budget=rem,
                    start_offset=start_offset,
                    max_scan=max_scan,
                    sort_field=sort_field,
                    mjd_lo=mjd_lo,
                    mjd_hi=mjd_hi,
                    mjd_lo_exclusive=mjd_lo_exclusive,
                    ra=ra,
                    skip_solar_system=skip_solar_system,
                    stop_event=stop_event,
                    out_meta=meta_out,
                )
                last_next_offset = int(meta_out.get("next_offset", start_offset))
                any_reached_end = any_reached_end or bool(meta_out.get("reached_end", False))
                if meta_out.get("newest_mjd_seen") is not None:
                    nm = float(meta_out["newest_mjd_seen"])
                    newest_mjd_seen = nm if newest_mjd_seen is None else max(newest_mjd_seen, nm)
                if meta_out.get("oldest_mjd_seen") is not None:
                    om = float(meta_out["oldest_mjd_seen"])
                    oldest_mjd_seen = om if oldest_mjd_seen is None else min(oldest_mjd_seen, om)
                if meta_out.get("es_total_hits") is not None:
                    es_total_hits = int(meta_out["es_total_hits"])
            except Exception as exc:
                log.warning("ANTARES LSST tag poll failed for %s: %s", tag, exc)
                errors += 1
                failed_searches += 1
                continue

            todo: List[Tuple[str, Dict[str, Any]]] = []
            for loc in loci:
                lid = str(loc.get("locus_id") or loc.get("id") or "").strip()
                if not lid or lid in seen_lids:
                    continue
                seen_lids.add(lid)
                todo.append((lid, loc))
                if len(todo) >= rem:
                    break

            tag_cnt = 0
            # Scan pages hold many objects with few alerts. One request to Fink covers them.
            ready: Dict[str, List[Dict[str, Any]]] = {}
            if audit_backfill and todo and not (stop_event is not None and stop_event.is_set()):
                from .sparse_lsst import fetch_sparse_histories, has_used_catalog
                ready = fetch_sparse_histories([loc for _, loc in todo], cli)

            def _fetch_one(pair: Tuple[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
                lid_i, loc_i = pair
                props = loc_i.get("properties", {})
                if _object_count(props) > 1 or _crossing(props):
                    if not _SAFE_LOCUS_ID_RE.fullmatch(lid_i) or ".." in lid_i or lid_i.startswith("."):
                        raise ValueError("Invalid ANTARES locus ID")
                    if _object_count(props) > min(12, rem):
                        raise ValueError("Mixed locus exceeds current scoring budget")
                    _mixed_snapshot(props)
                    url = f"{api_base.rstrip('/')}/loci/{quote(lid_i, safe='')}/alerts"
                    al_i = _checked_antares_data(cli.get(url), lid_i, collection=True)
                    return lid_i, loc_i, al_i, []
                if lid_i in ready:
                    if not has_used_catalog(loc_i):
                        return lid_i, loc_i, ready[lid_i], []
                    return lid_i, loc_i, ready[lid_i], fetch_antares_catalog_matches(lid_i, api_base=api_base, client=cli)
                al_i, cats_i = fetch_antares_locus_alerts_and_cats(
                    lid_i, api_base=api_base, client=cli,
                    audit_properties=loc_i.get("properties", {}) if audit_backfill else None,
                    catalogs_needed=not audit_backfill or has_used_catalog(loc_i),
                )
                return lid_i, loc_i, al_i, cats_i

            # Large histories expand on JSON decode. Keep only one wave in memory.
            chunk_sz = n_workers
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for c_start in range(0, len(todo), chunk_sz):
                    if scored >= max_total or (stop_event is not None and stop_event.is_set()):
                        break
                    batch = todo[c_start : c_start + chunk_sz]
                    futs = {pool.submit(_fetch_one, item): item[0] for item in batch}
                    for fut in as_completed(futs):
                        if scored >= max_total or (stop_event is not None and stop_event.is_set()):
                            break
                        lid_cur = futs.pop(fut)
                        try:
                            lid_i, loc_i, al_i, cats_i = fut.result()
                            props = loc_i.get("properties", {})
                            if _object_count(props) > 1:
                                written = _score_split(store, scorer, loc_i, props, al_i, f"antares:{tag}",
                                                       stop_event, max_total - scored)
                                extra_objects += max(0, written - 1)
                                already_saved += int(written == 0)
                                scored += written
                                tag_cnt += written
                                continue
                            tok = tokenize_antares_v2_lsst_locus(loc_i, al_i, cats_i, use_v2_meta=use_v2_meta)
                            if int(tok.get("n_valid", 0)) == 0 and not _only_flagged(tok):
                                if audit_backfill:
                                    failed_loci.append(lid_cur)
                                errors += 1
                                continue
                            if skip_existing and _crossing(props):
                                meta = tok["live_meta"]
                                saved = store.get_alert(meta["dia_object_id"])
                                if saved and (saved.get("latest_mjd") or 0) >= meta["latest_mjd"] - 1e-4:
                                    already_saved += 1
                                    continue
                            score = scorer.score_one(tok)
                            if stop_event is not None and stop_event.is_set():
                                break
                            known = known_loci.get(lid_cur) if skip_existing else None
                            store.upsert_alert(
                                dia_object_id=tok["live_meta"]["dia_object_id"],
                                score=score,
                                live_meta=tok["live_meta"],
                                raw_photometry=tok["raw_photometry"],
                                fink_tag=f"antares:{tag}",
                                source_broker="antares",
                            )
                            if known is not None and known >= tok["live_meta"]["latest_mjd"] - 1e-4:
                                # The newest alert is from ZTF or carries an artifact flag. Nothing new was found,
                                # so the interval need not be read again.
                                already_saved += 1
                                continue
                            scored += 1
                            tag_cnt += 1
                        except Exception as exc:
                            log.warning("ANTARES LSST locus score failed for %s (%s): %s", lid_cur, tag, exc)
                            if audit_backfill:
                                failed_loci.append(lid_cur)
                            errors += 1
                            mismatched += isinstance(exc, HistoryMismatch)
            by_tag[tag] = tag_cnt

    now = utc_now_iso()
    if (stop_event is None or not stop_event.is_set()) and (by_tag or errors or not antares_waits(store)):
        store.set_state("last_antares_poll_utc", now)
        store.set_state("last_poll_utc", now)
        store.set_state("last_antares_poll_summary", {"scored": scored, "errors": errors, "by_tag": by_tag})
    result = {
        "source": "antares_v2",
        "scored": scored,
        "errors": errors,
        "failed_searches": failed_searches,
        "by_tag": by_tag,
        "next_offset": last_next_offset,
        "reached_end": any_reached_end,
        "newest_mjd_seen": newest_mjd_seen,
        "oldest_mjd_seen": oldest_mjd_seen,
        "es_total_hits": es_total_hits,
        "polled_at": now,
    }
    if audit_backfill:
        result["audit"] = {
            "scanned": meta_out.get("scanned", 0),
            "filtered": meta_out.get("filtered", 0),
            "duplicates": meta_out.get("duplicates", 0) + already_saved,
            **({"extra_objects": extra_objects} if extra_objects else {}),
            "failed": len(failed_loci),
            **({"mismatched": mismatched} if mismatched else {}),
            "fetch_errors": errors - len(failed_loci),
            "failed_locus_ids": sorted(lid for lid in failed_loci
                                       if _SAFE_LOCUS_ID_RE.fullmatch(lid)
                                       and not lid.startswith(".") and ".." not in lid),
        }
    return result
