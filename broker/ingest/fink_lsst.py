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
import logging
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from pipeline.lsst.broker_adapter import from_fink_lsst_api
from pipeline.lsst.features_lsst_v2 import from_fink_lsst_api_v2
from ..db import utc_now_iso
from ..lsst_db import LSSTAlertStore
from ..lsst_scorer import OnnxLSSTEnsembleScorer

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


def _safe_json_list(resp: httpx.Response) -> List[Dict[str, Any]]:
    """Decode a Fink JSON array once with response-size & non-dict entry guards."""
    if len(resp.content) > MAX_FINK_RESPONSE_BYTES:
        raise ValueError(f"Upstream Fink response exceeds {MAX_FINK_RESPONSE_BYTES} byte safety cap")
    try:
        parsed = resp.json()
    except ValueError as exc:
        raise ValueError(f"Invalid JSON from Fink LSST API: {exc}") from exc
    if not isinstance(parsed, list):
        return []
    return [row for row in parsed if isinstance(row, dict)]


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
        rows = _safe_json_list(r)
        seen = set()
        oids: List[str] = []
        for row in rows:
            oid = row.get("r:diaObjectId") or row.get("diaObjectId")
            if oid is None:
                continue
            s = str(oid).strip()
            if s and s not in seen:
                seen.add(s)
                oids.append(s)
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
    own = client is None
    cli = client or httpx.Client(timeout=25.0, follow_redirects=True)
    base = api_base.rstrip("/")
    payload = {"diaObjectId": str(dia_object_id), "output-format": "json"}
    try:
        r_src = cli.post(f"{base}/api/v1/sources", json=payload)
        r_src.raise_for_status()
        src_rows = _safe_json_list(r_src)

        fp_rows: List[Dict[str, Any]] = []
        if include_fp:
            try:
                r_fp = cli.post(f"{base}/api/v1/fp", json=payload)
                if r_fp.status_code == 200:
                    fp_rows = _safe_json_list(r_fp)
            except Exception as exc:
                log.debug("Fink /fp fetch skipped for %s: %s", dia_object_id, exc)

        obj_row: Optional[Dict[str, Any]] = None
        try:
            r_obj = cli.post(f"{base}/api/v1/objects", json=payload)
            if r_obj.status_code == 200:
                od = _safe_json_list(r_obj)
                if od:
                    obj_row = od[0]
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
    clean_ids = [str(o).strip() for o in dia_object_ids if o is not None and str(o).strip()]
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
                for row in _safe_json_list(r):
                    oid = row.get("r:diaObjectId") or row.get("diaObjectId")
                    if oid is not None:
                        s_oid = str(oid).strip()
                        if s_oid:
                            out[s_oid] = row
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
    if not src_rows and not fp_rows:
        raise ValueError(f"No Rubin photometry returned by Fink LSST for diaObjectId={dia_object_id}")
    adapter = from_fink_lsst_api_v2 if getattr(scorer, "is_v2", False) else from_fink_lsst_api
    tok = adapter(
        src_rows,
        fp_rows=fp_rows,
        object_row=obj_row,
        horizon_days=horizon_days,
        include_metadata=True,
    )
    if int(tok.get("n_valid", 0)) == 0:
        raise ValueError(f"No valid finite Rubin photometry parsed for diaObjectId={dia_object_id}")
    score = scorer.score_one(tok)
    return {
        "dia_object_id": str(dia_object_id),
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
    scored = 0
    errors = 0
    seen_oids = set()
    by_tag: Dict[str, int] = {}
    known_oids = store.get_known_fink_objects() if skip_existing else set()
    n_workers = max(1, min(int(max_workers), 6))

    limits = httpx.Limits(max_connections=n_workers * 2, max_keepalive_connections=n_workers * 2)
    with httpx.Client(timeout=25.0, follow_redirects=True, limits=limits) as cli:
        for tag in tags:
            if scored >= max_total or (stop_event is not None and stop_event.is_set()):
                break
            try:
                # Over-fetch tag list slightly so skipping already-stored objects still yields fresh alerts
                fetch_n = min(1000, max(int(per_tag), int(per_tag) * 3 if known_oids else int(per_tag)))
                oids = fetch_fink_tag_oids(tag, n=fetch_n, api_base=api_base, client=cli)
            except Exception as exc:
                log.warning("Fink LSST tag poll failed for %s: %s", tag, exc)
                errors += 1
                continue
            rem = max_total - scored
            todo: List[str] = []
            for oid in oids:
                if oid in seen_oids or (skip_existing and oid in known_oids):
                    continue
                seen_oids.add(oid)
                todo.append(oid)
                if len(todo) >= min(int(per_tag), rem):
                    break

            tag_cnt = 0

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
                        tag_cnt += 1
                    except Exception as exc:
                        log.warning("Fink LSST object score failed for %s (%s): %s", oid_cur, tag, exc)
                        errors += 1
            by_tag[tag] = tag_cnt

    now = utc_now_iso()
    if stop_event is None or not stop_event.is_set():
        store.set_state("last_fink_poll_utc", now)
        store.set_state("last_poll_utc", now)
        store.set_state("last_fink_poll_summary", {"scored": scored, "errors": errors, "by_tag": by_tag})
    return {"source": "fink_lsst", "scored": scored, "errors": errors, "by_tag": by_tag, "polled_at": now}
