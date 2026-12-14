"""FastAPI router for Live Vera C. Rubin Observatory / LSST (`BinML-LSST` 3-seed ONNX) endpoints.

Mounted under `/api/v1/lsst/*` inside `broker/api.py`, co-hosted seamlessly alongside Roman GBTDS
within the same 2 GB RAM AWS Lightsail container (~21 MB static RSS delta, zero PyTorch!).

Endpoints:
  - `GET  /api/v1/lsst/status` — ONNX ensemble provenance, benchmark metrics, live alert counts
  - `GET  /api/v1/lsst/alerts` — Filterable live Rubin/LSST alert stream (`sky` or `plasticc` mode)
  - `GET  /api/v1/lsst/alerts/{dia_object_id}` & `/lightcurve` — Full alert detail & 6-band DIA flux
  - `GET  /api/v1/lsst/snapshot/tonight-lsst.json` — Exact `Brahmaand` live sky-map feed schema
  - `POST /api/v1/lsst/classify/fink` — Score raw Fink LSST AVRO or `/sources`+`/fp` JSON packet
  - `POST /api/v1/lsst/classify/antares` — Score NOIRLab ANTARES locus JSON packet
  - `POST /api/v1/lsst/classify/dia` — Score Rubin DP1 / Alert Packet v7+ DIA JSON (`nJy`)
  - `POST /api/v1/lsst/classify/upload` — Score user-uploaded 6-band CSV/TSV light curve
  - `POST /api/v1/lsst/classify/fink-live/{dia_object_id}` — Fetch & classify ANY live Rubin object!
  - `POST /api/v1/lsst/ingest/poll` — Admin-guarded live poll of `https://api.lsst.fink-portal.org`
"""
from __future__ import annotations

from collections import OrderedDict
import asyncio
import csv
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import quote

import httpx
import numpy as np
from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from pipeline.lsst.broker_adapter import (
    from_antares_locus,
    from_fink_alert,
    from_fink_lsst_api,
    from_lsst_dia_packet,
)
from pipeline.lsst.classes_lsst import CLASS_NAMES_LSST
from pipeline.lsst.features_lsst import (
    causal_mag_to_lsst_relative_flux,
    encode_lsst_metadata,
    tokenize_lsst_lightcurve,
)
from pipeline.lsst.features_lsst_v2 import (
    encode_lsst_metadata_v2,
    from_fink_lsst_api_v2,
    map_plasticc_v1_meta8_to_v2_meta15,
    tokenize_lsst_v2_lightcurve,
)
from .lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
from .ingest.antares_lsst import (
    ANTARES_V2_API_BASE,
    DEFAULT_ANTARES_LSST_TAGS,
    fetch_antares_locus_bundle,
    fetch_antares_magnitude_lightcurve,
    find_antares_locus_by_coords,
    poll_live_antares_lsst,
    tokenize_antares_v2_lsst_locus,
)
from .ingest.fink_lsst import (
    DEFAULT_FINK_LSST_TAGS,
    FINK_LSST_API_BASE,
    fetch_fink_object_lightcurve,
    poll_live_fink_lsst,
    score_fink_object_payload,
)
from .catalogs import CatalogMatcher
from .lsst_db import LSSTAlertStore
from .lsst_scorer import OnnxLSSTEnsembleScorer

log = logging.getLogger(__name__)
LSST_BAND_TO_FID = {"u": 1, "g": 2, "r": 3, "i": 4, "z": 5, "y": 6}
LSST_FID_TO_BAND = {v: k for k, v in LSST_BAND_TO_FID.items()}


class LSSTPacketRequest(BaseModel):
    packet: Dict[str, Any] = Field(..., description="Fink AVRO/API dict, ANTARES locus, or Rubin DIA packet")
    horizon_days: Optional[float] = Field(default=None, ge=0.0, le=2000.0)


class LSSTFinkApiRequest(BaseModel):
    sources: List[Dict[str, Any]] = Field(default_factory=list, max_length=5000)
    forced_sources: List[Dict[str, Any]] = Field(default_factory=list, max_length=5000)
    dia_object: Optional[Dict[str, Any]] = Field(default=None)
    horizon_days: Optional[float] = Field(default=None, ge=0.0, le=2000.0)


class LSSTUploadCsvRequest(BaseModel):
    text: str = Field(..., max_length=2_500_000, description="CSV/TSV with columns mjd, band/passband, flux, flux_err[, detected_bool]")
    ra_deg: Optional[float] = Field(default=None, ge=0.0, le=360.0)
    dec_deg: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    hostgal_photoz: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    hostgal_photoz_err: Optional[float] = Field(default=None, ge=0.0, le=5.0)
    mwebv: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    hostgal_snsep: Optional[float] = Field(default=None, ge=0.0, le=600.0)
    hostgal_ddlr: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    hostgal_mag_g: Optional[float] = Field(default=None, ge=10.0, le=35.0)
    hostgal_mag_r: Optional[float] = Field(default=None, ge=10.0, le=35.0)
    ddf_bool: int = Field(default=0, ge=0, le=1)
    horizon_days: Optional[float] = Field(default=None, ge=0.0, le=2000.0)


class LSSTSimulateRequest(BaseModel):
    event_type: str = Field(..., description="One of LSST_SIM_PRESETS keys (multi-season & single-season Rubin/LSST presets)")
    params: Dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(default=20261210)
    n_steps: int = Field(default=14, ge=4, le=24)


class LSSTPollRequest(BaseModel):
    source: str = Field(default="antares", pattern="^(antares|fink|both)$")
    tags: Optional[List[str]] = Field(default=None, max_length=16)
    per_tag: int = Field(default=150, ge=1, le=1000)
    max_total: int = Field(default=200, ge=1, le=1000)
    include_fp: bool = Field(default=True)
    skip_existing: bool = Field(default=True)


_SAFE_OID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_NUMERIC_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _is_safe_oid(val: str) -> bool:
    """Validate Rubin diaObjectId or ANTARES locus_id without path-traversal segments (`..` or leading `.`)."""
    return bool(val) and bool(_SAFE_OID_RE.match(val)) and (".." not in val) and (not val.startswith("."))


def _sanitize_csv_cell(val: Any) -> Any:
    if not isinstance(val, str):
        return val
    if val and val[0] in ("\t", "\r", "\n"):
        return "'" + val
    s = val.lstrip(" \t\r\n")
    if s and s[0] in ("=", "+", "-", "@") and not _NUMERIC_STR_RE.match(s):
        return "'" + val
    return val


def _parse_lsst_csv(text: str) -> Dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 2:
        raise ValueError("CSV must contain a header row and at least 1 data row")
    header_line = lines[0]
    if "," in header_line:
        rows_iter: Iterator[Dict[str, Any]] = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=",")
        fieldnames = list(rows_iter.fieldnames or [])
    elif "\t" in header_line:
        rows_iter = csv.DictReader(io.StringIO("\n".join(lines)), delimiter="\t")
        fieldnames = list(rows_iter.fieldnames or [])
    elif ";" in header_line:
        rows_iter = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=";")
        fieldnames = list(rows_iter.fieldnames or [])
    else:
        # Multi-whitespace astronomy ASCII tables
        fieldnames = header_line.split()
        def _ws_gen() -> Iterator[Dict[str, Any]]:
            for ln in lines[1:]:
                parts = ln.split()
                yield {fieldnames[i]: parts[i] for i in range(min(len(fieldnames), len(parts)))}
        rows_iter = _ws_gen()

    if not fieldnames:
        raise ValueError("Missing CSV header columns")
    norm_cols = {c.strip().lower(): c for c in fieldnames if c}

    def _pick(*names: str) -> Optional[str]:
        for nm in names:
            if nm in norm_cols:
                return norm_cols[nm]
        return None

    c_t = _pick("mjd", "time", "day", "t", "midpointmjdtai", "ant_mjd")
    c_b = _pick("band", "passband", "filter", "filtername", "fid")
    c_f = _pick("flux", "fluxcal", "psfflux", "ant_flux")
    c_e = _pick("flux_err", "fluxcalerr", "psffluxerr", "fluxerr", "err", "ant_flux_err")
    c_m = _pick("mag", "magnitude", "mag_ab", "magpsf", "ant_mag")
    c_me = _pick("mag_err", "magerr", "sigmapsf", "ant_magerr", "err", "sigma")
    c_d = _pick("detected_bool", "detected", "det")
    use_mag = (c_f is None) and (c_m is not None)
    if not (c_t and c_b and ((c_f and c_e) or use_mag)):
        raise ValueError("CSV must contain columns for mjd/day, band/passband, and flux+flux_err (or mag[, mag_err])")

    is_njy = (c_f is not None) and (c_f.strip().lower() == "psfflux")
    is_fid_col = c_b.strip().lower() == "fid"
    mjds, bands, fls, fes, dets = [], [], [], [], []
    for row in rows_iter:
        try:
            tv = float(row[c_t])
            bv: Any = row[c_b]
            if use_mag:
                assert c_m is not None
                fv = float(row[c_m])
                ev = float(row[c_me]) if (c_me and row.get(c_me) not in (None, "")) else 0.02
            else:
                assert c_f is not None and c_e is not None
                fv = float(row[c_f])
                ev = float(row[c_e])
        except (TypeError, ValueError, KeyError):
            continue
        if not (math.isfinite(tv) and math.isfinite(fv) and math.isfinite(ev) and ev > 0.0):
            continue
        if is_fid_col:
            # 1-indexed LSST fid (1..6 -> u..y) mapped explicitly before 0-indexed parse_band_array!
            try:
                fid_int = int(float(str(bv).strip()))
                bv = LSST_FID_TO_BAND.get(fid_int, str(bv))
            except (TypeError, ValueError):
                pass
        mjds.append(tv)
        bands.append(str(bv).strip().lower())
        fls.append(fv)
        fes.append(ev)
        if c_d and row.get(c_d) not in (None, ""):
            dets.append(str(row[c_d]).strip().lower() in ("1", "true", "yes", "t"))
        else:
            dets.append(True if use_mag else (abs(fv) >= 5.0 * ev))
        if len(mjds) >= 5000:
            break
    if not mjds:
        raise ValueError("No valid finite photometry rows parsed from CSV")
    mjd_arr = np.asarray(mjds, dtype=np.float64)
    if np.max(mjd_arr) < 10000.0:
        mjd_arr = mjd_arr + 60973.0
    fl_arr = np.asarray(fls, dtype=np.float64)
    fe_arr = np.asarray(fes, dtype=np.float64)
    det_arr = np.asarray(dets, dtype=np.bool_)
    if use_mag:
        # Convert AB magnitudes per band causally into signed relative FLUXCAL (ZP=27.5)
        out_t_list: List[np.ndarray] = []
        out_b_list: List[str] = []
        out_f_list: List[np.ndarray] = []
        out_fe_list: List[np.ndarray] = []
        out_d_list: List[np.ndarray] = []
        for b_uniq in sorted(set(bands)):
            idx_b = np.asarray([i for i, bb in enumerate(bands) if bb == b_uniq], dtype=np.int64)
            t_b, f_b, fe_b, d_b = causal_mag_to_lsst_relative_flux(mjd_arr[idx_b], fl_arr[idx_b], fe_arr[idx_b])
            if t_b.size > 0:
                out_t_list.append(t_b)
                out_b_list.extend([b_uniq] * int(t_b.size))
                out_f_list.append(f_b)
                out_fe_list.append(fe_b)
                out_d_list.append(d_b)
        if not out_t_list:
            raise ValueError("No valid finite AB magnitude rows remained after per-band conversion")
        mjd_arr = np.concatenate(out_t_list)
        fl_arr = np.concatenate(out_f_list)
        fe_arr = np.concatenate(out_fe_list)
        det_arr = np.concatenate(out_d_list)
        order = np.argsort(mjd_arr, kind="mergesort")
        mjd_arr = mjd_arr[order]
        fl_arr = fl_arr[order]
        fe_arr = fe_arr[order]
        det_arr = det_arr[order]
        bands = [out_b_list[int(i)] for i in order]
    elif is_njy:
        from pipeline.lsst.features_lsst import nJy_to_fluxcal
        fl_arr, fe_arr = nJy_to_fluxcal(fl_arr, fe_arr)
    return {
        "mjd": mjd_arr,
        "bands": bands,
        "flux": fl_arr,
        "flux_err": fe_arr,
        "detected": det_arr,
    }


def resolve_default_lsst_bundle_dir() -> Optional[Path]:
    """Locate the exported 3-seed LSST ONNX bundle (preferring v2 ELAsTiCC2 over v1 PLAsTiCC)."""
    env_dir = os.environ.get("BINML_LSST_ONNX_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path("/data/lsst_v2_onnx"),
        Path("/data/lsst_v2_onnx/lsst_v2_ens3_onnx"),
        Path("/app/models/lsst_v2_onnx"),
        Path("/app/models/lsst_v2_onnx/lsst_v2_ens3_onnx"),
        Path("models/lsst_v2_onnx/lsst_v2_ens3_onnx"),
        Path("models/lsst_v2_onnx"),
        Path("/data/lsst_v1_onnx"),
        Path("/data/lsst_v1_onnx/lsst_v1_ens3_onnx"),
        Path("/app/models/lsst_v1_onnx"),
        Path("/app/models/lsst_v1_onnx/lsst_v1_ens3_onnx"),
        Path("models/lsst_v1_onnx/lsst_v1_ens3_onnx"),
        Path("models/lsst_v1_onnx"),
    ])
    for c in candidates:
        if (c / "lsst_v2_ens3_bundle.json").is_file() or (c / "lsst_ens3_bundle.json").is_file():
            return c
    return None


def _adapt_tok_meta_for_scorer(tok: Dict[str, Any], sc: OnnxLSSTEnsembleScorer) -> Dict[str, Any]:
    """Ensure tokenized `meta` matches active scorer (`8-D` v1 vs `15-D` v2) seamlessly."""
    if not sc.is_v2:
        return tok
    mt = np.asarray(tok["meta"], dtype=np.float32)
    if mt.shape == (sc.meta_dim,):
        return tok
    if mt.shape == (8,):
        out = dict(tok)
        out["meta"] = map_plasticc_v1_meta8_to_v2_meta15(mt[None, :])[0]
        return out
    return tok


def build_lsst_router(
    *,
    db_path: str | Path,
    bundle_dir: Optional[str | Path],
    intra_op_threads: int = 1,
    require_admin: Callable[[Optional[str]], None],
    compute_sem_getter: Callable[[], asyncio.Semaphore],
    poll_lock_getter: Optional[Callable[[], asyncio.Lock]] = None,
    stop_event: Optional[threading.Event] = None,
    public_url: str = "https://www.bramhaand.com",
) -> Tuple[APIRouter, Optional[OnnxLSSTEnsembleScorer], LSSTAlertStore]:
    """Create and return the `/api/v1/lsst` APIRouter, lazily loading the ONNX scorer if bundled."""
    router = APIRouter(prefix="/api/v1/lsst", tags=["Rubin/LSST Live Broker"])
    store = LSSTAlertStore(db_path)
    _fallback_poll_lock: Dict[str, Any] = {"loop": None, "lock": None}

    def _get_poll_lock() -> asyncio.Lock:
        if poll_lock_getter is not None:
            return poll_lock_getter()
        loop = asyncio.get_running_loop()
        if _fallback_poll_lock["lock"] is None or _fallback_poll_lock["loop"] is not loop:
            _fallback_poll_lock["lock"] = asyncio.Lock()
            _fallback_poll_lock["loop"] = loop
        return _fallback_poll_lock["lock"]

    scorer: Optional[OnnxLSSTEnsembleScorer] = None
    load_error: Optional[str] = None
    resolved_dir = Path(bundle_dir) if bundle_dir else resolve_default_lsst_bundle_dir()
    if resolved_dir is not None:
        try:
            scorer = OnnxLSSTEnsembleScorer(resolved_dir, intra_op_threads=intra_op_threads, max_batch_size=4)
        except Exception as exc:
            log.warning("Failed to load BinML-LSST ONNX bundle: %s: %s", type(exc).__name__, exc)
            load_error = "ONNX bundle unavailable"

    def _need_scorer() -> OnnxLSSTEnsembleScorer:
        if scorer is None:
            raise HTTPException(
                status_code=503,
                detail="BinML-LSST ONNX bundle not loaded",
            )
        return scorer

    @router.get("/status")
    def lsst_status():
        stats = store.summary_stats()
        return {
            "survey": "Vera C. Rubin Observatory / LSST (6-band ugrizy)",
            "online": scorer is not None,
            "load_error": load_error,
            "model": scorer.info() if scorer is not None else None,
            "classes": list(scorer.class_names) if scorer is not None else list(CLASS_NAMES_LSST),
            "live_feed_source": f"{ANTARES_V2_API_BASE} (+ {FINK_LSST_API_BASE})",
            "available_antares_tags": list(DEFAULT_ANTARES_LSST_TAGS),
            "available_fink_tags": list(DEFAULT_FINK_LSST_TAGS),
            "public_url": public_url,
            "alerts": stats,
            "prospective_tns": store.prospective_tns_summary(),
        }

    @router.get("/alerts")
    def lsst_list_alerts(
        prior_mode: str = Query("sky", pattern="^(sky|plasticc|balanced)$"),
        top_class: Optional[str] = Query(None),
        domain: Optional[str] = Query(None, pattern="^(galactic|extragalactic)$"),
        ood_only: bool = Query(False),
        tns_only: bool = Query(False),
        sn_only: bool = Query(False),
        uncatalogued_only: bool = Query(False),
        min_prob: Optional[float] = Query(None, ge=0.0, le=1.0),
        tag: Optional[str] = Query(None),
        search: Optional[str] = Query(None, max_length=64),
        ra: Optional[float] = Query(None, ge=-360.0, le=360.0),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0),
        radius: Optional[float] = Query(None, gt=0.0, le=45.0),
        sort: str = Query("latest_mjd", pattern="^(latest_mjd|n_obs|top_prob|ood|jsd)$"),
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        clean_search = search.strip(" \t\r\n()[].,;:") if isinstance(search, str) else None
        clean_search = clean_search or None
        items = store.list_alerts(
            prior_mode=prior_mode,
            top_class=top_class,
            domain=domain,
            ood_only=ood_only,
            tns_only=tns_only,
            sn_only=sn_only,
            uncatalogued_only=uncatalogued_only,
            min_prob=min_prob,
            tag=tag,
            search=clean_search,
            ra=ra,
            dec=dec,
            radius=radius,
            sort=sort,
            limit=limit,
            offset=offset,
        )
        total = store.count_alerts(
            prior_mode=prior_mode,
            top_class=top_class,
            domain=domain,
            ood_only=ood_only,
            tns_only=tns_only,
            sn_only=sn_only,
            uncatalogued_only=uncatalogued_only,
            min_prob=min_prob,
            tag=tag,
            search=clean_search,
            ra=ra,
            dec=dec,
            radius=radius,
        )
        return {"total": total, "count": len(items), "prior_mode": prior_mode, "alerts": items}

    @router.get("/alerts.csv")
    def lsst_export_alerts_csv(
        prior_mode: str = Query("sky", pattern="^(sky|plasticc|balanced)$"),
        top_class: Optional[str] = Query(None),
        domain: Optional[str] = Query(None, pattern="^(galactic|extragalactic)$"),
        ood_only: bool = Query(False),
        tns_only: bool = Query(False),
        sn_only: bool = Query(False),
        uncatalogued_only: bool = Query(False),
        min_prob: Optional[float] = Query(None, ge=0.0, le=1.0),
        tag: Optional[str] = Query(None),
        search: Optional[str] = Query(None, max_length=64),
        ra: Optional[float] = Query(None, ge=-360.0, le=360.0),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0),
        radius: Optional[float] = Query(None, gt=0.0, le=45.0),
        sort: str = Query("latest_mjd", pattern="^(latest_mjd|n_obs|top_prob|ood|jsd)$"),
        limit: int = Query(500, ge=1, le=500),
    ):
        clean_search = search.strip(" \t\r\n()[].,;:") if isinstance(search, str) else None
        clean_search = clean_search or None
        items = store.list_alerts(
            prior_mode=prior_mode,
            top_class=top_class,
            domain=domain,
            ood_only=ood_only,
            tns_only=tns_only,
            sn_only=sn_only,
            uncatalogued_only=uncatalogued_only,
            min_prob=min_prob,
            tag=tag,
            search=clean_search,
            ra=ra,
            dec=dec,
            radius=radius,
            sort=sort,
            limit=limit,
        )
        cols = [
            "dia_object_id", "ra_deg", "dec_deg", "latest_mjd", "n_dia_sources", "n_forced_sources",
            "fink_tag", "tns_name", "tns_type", "simbad_otype", "vsx_type", "hostgal_photoz",
            "top_class", "top_prob", "top_class_plasticc", "top_prob_plasticc",
            "conformal_set_size", "mahalanobis_norm_score", "epistemic_jsd", "is_class99_anomaly_candidate",
        ]

        def _gen() -> Iterator[str]:
            yield "# BinML-LSST Live Rubin Observatory Alert Export (3-seed ONNX Ensemble)\n"
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            yield buf.getvalue()
            for r in items:
                buf.seek(0); buf.truncate(0)
                w.writerow({k: _sanitize_csv_cell(r.get(k)) for k in cols})
                yield buf.getvalue()

        return StreamingResponse(
            _gen(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=binml_lsst_alerts.csv"},
        )

    @router.get("/feeds/alerts.atom")
    def lsst_atom_feed(
        prior_mode: str = Query("sky", pattern="^(sky|plasticc|balanced)$"),
        top_class: Optional[str] = Query(None),
        domain: Optional[str] = Query(None, pattern="^(galactic|extragalactic)$"),
        ood_only: bool = Query(False),
        tns_only: bool = Query(False),
        sn_only: bool = Query(False),
        uncatalogued_only: bool = Query(False),
        min_prob: Optional[float] = Query(None, ge=0.0, le=1.0),
        limit: int = Query(50, ge=1, le=100),
    ):
        """RFC 4287 Atom watchlist feed for live Vera C. Rubin Observatory (LSST) alerts."""
        from datetime import datetime, timezone
        from xml.sax.saxutils import escape as xml_esc
        from fastapi.responses import Response

        items = store.list_alerts(
            prior_mode=prior_mode, top_class=top_class, domain=domain,
            ood_only=ood_only, tns_only=tns_only, sn_only=sn_only,
            uncatalogued_only=uncatalogued_only, min_prob=min_prob,
            sort="latest_mjd", limit=limit,
        )
        base_u = public_url.rstrip("/")
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        flt_bits = []
        if sn_only: flt_bits.append("Supernovae")
        if uncatalogued_only: flt_bits.append("Uncatalogued")
        if top_class: flt_bits.append(top_class)
        if min_prob is not None: flt_bits.append(f"P≥{int(round(min_prob * 100))}%")
        if ood_only: flt_bits.append("Class-99 OOD")
        feed_title = "Bramhaand Rubin/LSST Alerts" + (f" ({', '.join(flt_bits)})" if flt_bits else "")
        updated = (items[0].get("updated_at") or now_iso) if items else now_iso
        entries = []
        for ev in items:
            oid = str(ev["dia_object_id"])
            cls_v = ev["top_class_plasticc"] if prior_mode in ("plasticc", "balanced") else ev["top_class"]
            prob_v = float(ev["top_prob_plasticc"] if prior_mode in ("plasticc", "balanced") else ev["top_prob"]) * 100.0
            cset = ev.get("conformal_set_95") or []
            ra_s = f"{float(ev['ra_deg']):.5f}" if ev.get("ra_deg") is not None else "—"
            dec_s = f"{float(ev['dec_deg']):+.5f}" if ev.get("dec_deg") is not None else "—"
            tns_tag = f" · TNS {ev['tns_name']}" + (f" ({ev['tns_type']})" if ev.get("tns_type") else "") if ev.get("tns_name") else " · Uncatalogued"
            link_u = f"{base_u}/?view=lsst&oid={quote(oid, safe='')}"
            title = f"[{cls_v} {prob_v:.1f}%] LSST {oid}{tns_tag}"
            summary = (
                f"RA={ra_s}, Dec={dec_s} · MJD {float(ev.get('latest_mjd') or 0):.2f} · "
                f"{int(ev.get('n_valid_obs') or 0)} obs · 95% Conformal Set: {{{', '.join(cset[:5])}}}"
            )
            ev_upd = str(ev.get("updated_at") or now_iso)
            entries.append(
                f"  <entry>\n"
                f"    <id>urn:bramhaand:lsst:{xml_esc(oid)}</id>\n"
                f"    <title>{xml_esc(title)}</title>\n"
                f"    <link href=\"{xml_esc(link_u)}\"/>\n"
                f"    <updated>{xml_esc(ev_upd)}</updated>\n"
                f"    <summary>{xml_esc(summary)}</summary>\n"
                f"  </entry>"
            )
        xml_body = (
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
            "<feed xmlns=\"http://www.w3.org/2005/Atom\">\n"
            f"  <id>{xml_esc(base_u)}/api/v1/lsst/feeds/alerts.atom</id>\n"
            f"  <title>{xml_esc(feed_title)}</title>\n"
            f"  <link href=\"{xml_esc(base_u)}/?view=lsst\"/>\n"
            f"  <updated>{xml_esc(str(updated))}</updated>\n"
            + "\n".join(entries)
            + "\n</feed>\n"
        )
        return Response(content=xml_body, media_type="application/atom+xml; charset=utf-8")

    @router.get("/alerts/{dia_object_id}")
    def lsst_get_alert(dia_object_id: str):
        ev = store.get_alert(dia_object_id)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"LSST diaObjectId {dia_object_id!r} not found")
        return ev

    @router.get("/alerts/{dia_object_id}/lightcurve")
    def lsst_get_lightcurve(dia_object_id: str):
        try:
            lc = store.get_lightcurve(dia_object_id)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=f"Stored light curve failed safety check: {exc}")
        if lc is None:
            raise HTTPException(status_code=404, detail=f"Light curve for {dia_object_id!r} not found")
        return {"dia_object_id": dia_object_id, "photometry": lc}

    @router.get("/alerts/{dia_object_id}/photometry.csv")
    def lsst_export_photometry_csv(dia_object_id: str):
        """Download full Rubin/LSST multi-band photometry as CSV for follow-up & analysis."""
        from datetime import datetime, timedelta, timezone

        ev = store.get_alert(dia_object_id)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"LSST diaObjectId {dia_object_id!r} not found")
        try:
            lc = store.get_lightcurve(dia_object_id) or {}
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=f"Stored light curve failed safety check: {exc}")
        mjds = lc.get("mjd") or []
        bands = lc.get("band") or []
        fluxes = lc.get("flux_fluxcal") or lc.get("flux") or []
        errs = lc.get("flux_err_fluxcal") or lc.get("flux_err") or []
        dets = lc.get("detected") or []
        mjd_ep = datetime(1858, 11, 17, 0, 0, 0, tzinfo=timezone.utc)
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(dia_object_id))[:64]

        def _mjd_sort_key(idx: int) -> float:
            try:
                v = float(mjds[idx])
                return v if math.isfinite(v) else 0.0
            except (TypeError, ValueError):
                return 0.0

        def _gen() -> Iterator[str]:
            yield f"# Bramhaand / BinML-LSST Photometry for diaObjectId={safe_id} RA={ev.get('ra_deg')} Dec={ev.get('dec_deg')} Class={ev.get('top_class')} ({ev.get('top_prob')})\n"
            yield "mjd,utc,band,flux_fluxcal,flux_err_fluxcal,ab_mag,ab_mag_err,detected\n"
            n_rows = min(len(mjds), len(bands), len(fluxes))
            order = sorted(range(n_rows), key=_mjd_sort_key)
            for k in order:
                try:
                    m = float(mjds[k])
                    fl = float(fluxes[k])
                    fe = float(errs[k]) if k < len(errs) and errs[k] is not None else 0.0
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(m) and math.isfinite(fl)):
                    continue
                utc_s = (mjd_ep + timedelta(days=m)).strftime("%Y-%m-%dT%H:%M:%SZ")
                b = _sanitize_csv_cell(str(bands[k]).strip().lower())
                det = bool(dets[k]) if k < len(dets) else (fe > 0 and fl >= 3.0 * fe)
                if fl > 0.0 and det:
                    mag_s = f"{27.5 - 2.5 * math.log10(fl):.4f}"
                    merr_s = f"{min(5.0, 1.0857362047581294 * fe / fl):.4f}" if fe > 0 else ""
                else:
                    mag_s, merr_s = "", ""
                yield f"{m:.5f},{utc_s},{b},{fl:.4f},{fe:.4f},{mag_s},{merr_s},{1 if det else 0}\n"

        return StreamingResponse(
            _gen(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=lsst_{safe_id}_photometry.csv"},
        )

    # Bounded in-memory LRU caches (OOM-safe on 2 GB Lightsail) for ANTARES curves & Rubin cutout stamps
    _aux_cache_lock = threading.Lock()
    _antares_lc_cache: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
    _cutout_cache: "OrderedDict[Tuple[str, str], Tuple[float, bytes]]" = OrderedDict()
    _prob_curve_cache: "OrderedDict[Tuple[str, int], Tuple[float, Dict[str, Any]]]" = OrderedDict()
    _AUX_CACHE_MAX = 96
    _AUX_CACHE_TTL_S = 1800.0
    _refresh_cooldown_state: Dict[str, float] = {"last_ts": 0.0}

    @router.get("/alerts/{dia_object_id}/prob-curve")
    async def lsst_get_prob_curve(
        dia_object_id: str,
        max_points: int = Query(default=12, ge=3, le=20),
    ):
        """Compute strictly causal probability evolution P(class | t <= t_k) across observing epochs."""
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid dia_object_id format")
        cache_key = (dia_object_id, int(max_points))
        now_m = time.monotonic()
        with _aux_cache_lock:
            hit = _prob_curve_cache.get(cache_key)
            if hit is not None and (now_m - hit[0]) < _AUX_CACHE_TTL_S:
                _prob_curve_cache.move_to_end(cache_key)
                return hit[1]

        ev = store.get_alert(dia_object_id)
        try:
            lc = store.get_lightcurve(dia_object_id)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=f"Stored light curve failed safety check: {exc}")
        if ev is None or not isinstance(lc, dict):
            raise HTTPException(status_code=404, detail=f"Alert or light curve for {dia_object_id!r} not found")
        sc = _need_scorer()

        mjds = lc.get("mjd") or []
        bands = lc.get("band") or []
        fluxes = lc.get("flux_fluxcal") or lc.get("flux") or []
        errs = lc.get("flux_err_fluxcal") or lc.get("flux_err") or []
        dets = lc.get("detected") or []
        n_raw = min(len(mjds), len(bands), len(fluxes), len(errs))
        if n_raw == 0:
            return {"dia_object_id": dia_object_id, "tracked_classes": [], "points": []}

        # Sort strictly chronologically by MJD
        rows_lc = []
        for i in range(n_raw):
            try:
                m_f = float(mjds[i])
                f_f = float(fluxes[i])
                e_f = float(errs[i])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(m_f) and math.isfinite(f_f) and math.isfinite(e_f) and e_f > 0.0):
                continue
            d_b = bool(dets[i]) if i < len(dets) else (abs(f_f) >= 3.0 * e_f)
            rows_lc.append((m_f, str(bands[i]), f_f, e_f, d_b))
        rows_lc.sort(key=lambda x: x[0])
        if not rows_lc:
            return {"dia_object_id": dia_object_id, "tracked_classes": [], "points": []}

        mjd_a = np.asarray([r[0] for r in rows_lc], dtype=np.float64)
        band_a = [r[1] for r in rows_lc]
        flux_a = np.asarray([r[2] for r in rows_lc], dtype=np.float64)
        err_a = np.asarray([r[3] for r in rows_lc], dtype=np.float64)
        det_a = np.asarray([r[4] for r in rows_lc], dtype=bool)
        t0 = float(mjd_a[0])

        # Select up to max_points strictly increasing causal prefix cutoffs (always including first and last)
        uniq_t = np.unique(np.round(mjd_a, 4))
        if len(uniq_t) <= max_points:
            cut_ts = [float(x) for x in uniq_t]
        else:
            idxs = np.unique(np.linspace(0, len(uniq_t) - 1, max_points, dtype=int))
            cut_ts = [float(uniq_t[k]) for k in idxs]

        def _opt_finite(v: Any) -> Optional[float]:
            if v is None:
                return None
            try:
                fv = float(v)
                return fv if math.isfinite(fv) else None
            except (TypeError, ValueError):
                return None

        ra_f = _opt_finite(ev.get("ra_deg"))
        dec_f = _opt_finite(ev.get("dec_deg"))
        mwebv_f = _opt_finite(ev.get("mwebv"))
        pz_f = _opt_finite(ev.get("hostgal_photoz"))
        pze_f = _opt_finite(ev.get("hostgal_photoz_err"))

        if sc.is_v2:
            meta_vec = encode_lsst_metadata_v2(
                hostgal_photoz=pz_f,
                hostgal_photoz_err=pze_f,
                mwebv=mwebv_f,
                ra_deg=ra_f,
                dec_deg=dec_f,
            )
        else:
            meta_vec = encode_lsst_metadata(
                hostgal_photoz=pz_f,
                hostgal_photoz_err=pze_f,
                mwebv=mwebv_f,
                ra_deg=ra_f,
                dec_deg=dec_f,
            )

        def _compute_curve() -> Dict[str, Any]:
            toks = []
            meta_pts = []
            for tc in cut_ts:
                mask = mjd_a <= tc + 1e-3
                if not np.any(mask):
                    continue
                if sc.is_v2:
                    tok = tokenize_lsst_v2_lightcurve(
                        mjd=mjd_a[mask],
                        bands=[band_a[j] for j in range(len(band_a)) if mask[j]],
                        flux=flux_a[mask],
                        flux_err=err_a[mask],
                        detected=det_a[mask],
                        meta_vec=meta_vec,
                    )
                else:
                    tok = tokenize_lsst_lightcurve(
                        mjd=mjd_a[mask],
                        bands=[band_a[j] for j in range(len(band_a)) if mask[j]],
                        flux=flux_a[mask],
                        flux_err=err_a[mask],
                        detected=det_a[mask],
                        meta_vec=meta_vec,
                    )
                if int(tok.get("n_valid", 0)) == 0:
                    continue
                tok = _adapt_tok_meta_for_scorer(tok, sc)
                toks.append(tok)
                meta_pts.append((float(mjd_a[mask][-1]), int(np.sum(mask))))

            if not toks:
                return {"dia_object_id": dia_object_id, "tracked_classes": [], "points": []}
            scored = sc.score_batch(toks)
            # Pick top 3 active classes by max probability across the causal trajectory (always including final top class)
            max_p: Dict[str, float] = {}
            for s in scored:
                pm = s.get("probs_sky_prior") or s.get("probabilities") or {}
                for c, v in pm.items():
                    if c in ("Flat", "Active"):
                        continue
                    fv = float(v)
                    if math.isfinite(fv) and fv > max_p.get(c, 0.0):
                        max_p[c] = fv
            final_top = str(scored[-1].get("top_class_sky") or scored[-1].get("top_class") or "")
            ranked = [c for c, _ in sorted(max_p.items(), key=lambda kv: kv[1], reverse=True)]
            tracked: List[str] = []
            if final_top and final_top not in ("Flat", "Active") and final_top in max_p:
                tracked.append(final_top)
            for c in ranked:
                if c not in tracked:
                    tracked.append(c)
                if len(tracked) >= 3:
                    break
            if not tracked:
                # All prefixes were Stage-0 Flat -> track Flat vs Active cleanly
                tracked = ["Flat", "Active"]

            pts = []
            for (m_end, n_o), s in zip(meta_pts, scored):
                pm = s.get("probs_sky_prior") or s.get("probabilities") or {}
                top_c = str(s.get("top_class_sky") or s.get("top_class") or "")
                top_p = float(s.get("top_prob_sky") if s.get("top_prob_sky") is not None else (s.get("top_prob") or 0.0))
                pts.append({
                    "mjd": round(m_end, 5),
                    "dt_days": round(m_end - t0, 2),
                    "n_obs": n_o,
                    "top_class": top_c,
                    "top_prob": round(top_p, 4),
                    "is_flat": bool(s.get("suppress_probabilities", False) or s.get("is_flat", False) or top_c == "Flat"),
                    "probs": {c: round(float(pm.get(c, 0.0)), 4) for c in tracked},
                })
            return {
                "dia_object_id": dia_object_id,
                "tracked_classes": tracked,
                "points": pts,
            }

        def _mjd_to_iso(mjd_val: Optional[float]) -> Optional[str]:
            if mjd_val is None or not math.isfinite(float(mjd_val)):
                return None
            from datetime import datetime, timedelta, timezone
            try:
                dt = datetime(1858, 11, 17, 0, 0, 0, tzinfo=timezone.utc) + timedelta(days=float(mjd_val))
                return dt.strftime("%Y-%m-%dT%H:%M:%S")
            except Exception:
                return None

        def _iso_to_mjd(ts_str: Any) -> Optional[float]:
            if not ts_str or not isinstance(ts_str, str):
                return None
            from datetime import datetime, timezone
            s = ts_str.strip().replace("Z", "+00:00").replace(" ", "T")
            try:
                dt = datetime.fromisoformat(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                mjd_epoch = datetime(1858, 11, 17, 0, 0, 0, tzinfo=timezone.utc)
                return round((dt - mjd_epoch).total_seconds() / 86400.0, 5)
            except Exception:
                return None

        async def _fetch_tns_timeline() -> Optional[Dict[str, Any]]:
            fink_lbl = str(ev.get("fink_main_label") or "")
            locus_id = fink_lbl.split("ANTARES:", 1)[1].strip() if fink_lbl.startswith("ANTARES:") else None
            if not locus_id and not ev.get("tns_name"):
                return None
            if not locus_id:
                return None
            try:
                async with httpx.AsyncClient(timeout=3.5, follow_redirects=False) as cli:
                    r = await cli.get(f"{ANTARES_V2_API_BASE}/loci/{quote(locus_id, safe='')}/catalog-matches")
                    if r.status_code != 200:
                        return None
                    items = r.json().get("data") or []
            except Exception:
                return None
            for it in items:
                cn = str(it.get("catalog_name") or (it.get("attributes") or {}).get("catalog_name") or "").strip()
                if cn != "tns_public_objects":
                    continue
                props = it.get("properties") or (it.get("attributes") or {}).get("properties") or {}
                added_str = props.get("time_received") or props.get("creationdate") or props.get("discoverydate")
                disc_str = props.get("discoverydate")
                mod_str = props.get("lastmodified")
                added_mjd = _iso_to_mjd(added_str)
                disc_mjd = _iso_to_mjd(disc_str)
                mod_mjd = _iso_to_mjd(mod_str)
                if added_mjd is None and disc_mjd is None:
                    return None
                prefix = str(props.get("name_prefix") or "").strip()
                raw_name = str(props.get("name") or ev.get("tns_name") or "").strip()
                full_name = f"{prefix} {raw_name}".strip() if (prefix and raw_name and not raw_name.startswith(prefix)) else raw_name
                z_val = props.get("redshift")
                try:
                    z_clean = round(float(z_val), 4) if z_val not in (None, "", -999, -9999) and math.isfinite(float(z_val)) else None
                except (TypeError, ValueError):
                    z_clean = None
                return {
                    "name": full_name or None,
                    "type": str(props.get("type") or ev.get("tns_type") or "").strip() or None,
                    "redshift": z_clean,
                    "reporting_group": str(props.get("reporting_group") or "").strip() or None,
                    "added_utc": str(added_str)[:19] if added_str else None,
                    "added_mjd": added_mjd if added_mjd is not None else disc_mjd,
                    "discovery_utc": str(disc_str)[:19] if disc_str else None,
                    "discovery_mjd": disc_mjd,
                    "lastmodified_utc": str(mod_str)[:19] if mod_str else None,
                    "lastmodified_mjd": mod_mjd,
                }
            return None

        async def _run_curve_guarded() -> Dict[str, Any]:
            async with compute_sem_getter():
                return await asyncio.to_thread(_compute_curve)

        res, tns_report = await asyncio.gather(_run_curve_guarded(), _fetch_tns_timeline())
        pts_list = res.get("points") or []
        first_call = next(
            (p for p in pts_list if (not p.get("is_flat")) and float(p.get("top_prob") or 0.0) >= 0.50),
            None,
        )
        high_conf = next(
            (p for p in pts_list if (not p.get("is_flat")) and float(p.get("top_prob") or 0.0) >= 0.85),
            None,
        )
        res["milestones"] = {
            "first_obs_mjd": pts_list[0]["mjd"] if pts_list else None,
            "first_obs_utc": _mjd_to_iso(pts_list[0]["mjd"]) if pts_list else None,
            "latest_obs_mjd": pts_list[-1]["mjd"] if pts_list else None,
            "latest_obs_utc": _mjd_to_iso(pts_list[-1]["mjd"]) if pts_list else None,
            "first_call_mjd": first_call["mjd"] if first_call else None,
            "first_call_utc": _mjd_to_iso(first_call["mjd"]) if first_call else None,
            "first_call_class": first_call.get("top_class") if first_call else None,
            "first_call_prob": first_call.get("top_prob") if first_call else None,
            "high_conf_mjd": high_conf["mjd"] if high_conf else None,
            "high_conf_utc": _mjd_to_iso(high_conf["mjd"]) if high_conf else None,
            "high_conf_class": high_conf.get("top_class") if high_conf else None,
            "high_conf_prob": high_conf.get("top_prob") if high_conf else None,
        }
        if isinstance(tns_report, dict) and tns_report.get("added_mjd") is not None:
            added_mjd = float(tns_report["added_mjd"])
            if first_call is not None:
                tns_report["lead_days"] = round(added_mjd - float(first_call["mjd"]), 2)
                tns_report["first_call_class"] = first_call.get("top_class")
                if tns_report.get("lastmodified_mjd") is not None and tns_report.get("type"):
                    tns_report["typed_lead_days"] = round(float(tns_report["lastmodified_mjd"]) - float(first_call["mjd"]), 2)
        res["tns_report"] = tns_report
        with _aux_cache_lock:
            _prob_curve_cache[cache_key] = (time.monotonic(), res)
            _prob_curve_cache.move_to_end(cache_key)
            while len(_prob_curve_cache) > _AUX_CACHE_MAX:
                _prob_curve_cache.popitem(last=False)
        return res

    def _fluxcal_to_ab_mag_lc(dia_object_id: str, phot: Dict[str, Any]) -> Dict[str, Any]:
        """Convert stored Rubin FLUXCAL (ZP=27.5) photometry into ANTARES-compatible AB magnitude & 5σ upper limits."""
        mjds = phot.get("mjd") or []
        bands = phot.get("band") or []
        fluxes = phot.get("flux_fluxcal") or phot.get("flux") or []
        errs = phot.get("flux_err_fluxcal") or phot.get("flux_err") or []
        dets = phot.get("detected") or []
        rows: List[Tuple[float, str, Optional[float], Optional[float], Optional[float], bool]] = []
        for i in range(min(len(mjds), len(bands), len(fluxes))):
            try:
                mjd = float(mjds[i])
                fl = float(fluxes[i])
                fe = float(errs[i]) if i < len(errs) and errs[i] is not None else 0.0
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(mjd) and math.isfinite(fl)):
                continue
            b = str(bands[i]).strip().lower()
            is_det = bool(dets[i]) if i < len(dets) else (fe > 0 and fl >= 3.0 * fe)
            if fl > 0.0 and (is_det or (fe > 0.0 and fl >= 3.0 * fe)):
                mag = 27.5 - 2.5 * math.log10(fl)
                m_err = min(5.0, 1.0857362047581294 * fe / fl) if fe > 0.0 else None
                rows.append((mjd, b, mag, m_err, None, False))
            elif fe > 0.0 and math.isfinite(fe):
                m_lim = 27.5 - 2.5 * math.log10(5.0 * fe)
                rows.append((mjd, b, None, None, m_lim, True))
        rows.sort(key=lambda x: x[0])
        return {
            "source": "rubin_converted",
            "antares_locus_id": None,
            "portal_url": f"https://lsst.fink-portal.org/{quote(str(dia_object_id), safe='')}",
            "n_points": len(rows),
            "mjd": [round(r[0], 6) for r in rows],
            "band": [r[1] for r in rows],
            "mag": [round(r[2], 4) if r[2] is not None else None for r in rows],
            "mag_err": [round(r[3], 4) if r[3] is not None else None for r in rows],
            "mag_lim": [round(r[4], 4) if r[4] is not None else None for r in rows],
            "is_upper_limit": [r[5] for r in rows],
            "survey": ["LSST"] * len(rows),
            "dia_source_id": [None] * len(rows),
        }

    @router.get("/alerts/{dia_object_id}/antares-lightcurve")
    async def lsst_get_antares_lightcurve(
        dia_object_id: str,
        refresh: bool = Query(default=False, description="Bypass server cache and re-fetch live photometry from ANTARES v2"),
    ):
        """Return live NOIRLab ANTARES v2 apparent-magnitude light curve (+ 5σ upper limits)."""
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid dia_object_id format")
        now_m = time.monotonic()
        if not refresh:
            with _aux_cache_lock:
                hit = _antares_lc_cache.get(dia_object_id)
                if hit is not None and (now_m - hit[0]) < _AUX_CACHE_TTL_S:
                    _antares_lc_cache.move_to_end(dia_object_id)
                    return hit[1]

        ev = store.get_alert(dia_object_id)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"LSST diaObjectId {dia_object_id!r} not found")

        def _fetch_antares() -> Dict[str, Any]:
            lbl = str(ev.get("fink_main_label") or "")
            lid = lbl[8:].strip() if lbl.startswith("ANTARES:") else ""
            if not lid and ev.get("ra_deg") is not None and ev.get("dec_deg") is not None:
                found = find_antares_locus_by_coords(float(ev["ra_deg"]), float(ev["dec_deg"]))
                if found:
                    lid = found
                    try:
                        store.link_antares_locus(dia_object_id, lid)
                    except Exception:
                        pass
            if lid:
                try:
                    data = fetch_antares_magnitude_lightcurve(lid)
                    if data.get("n_points", 0) > 0:
                        data["dia_object_id"] = dia_object_id
                        return data
                except Exception as exc:
                    log.debug("ANTARES magnitude fetch fallback for %s (%s): %s", dia_object_id, lid, exc)
            # Clean AB-mag + 5σ upper-limit conversion from stored Rubin photometry if not yet in ANTARES
            lc = store.get_lightcurve(dia_object_id) or {}
            fallback = _fluxcal_to_ab_mag_lc(dia_object_id, lc)
            fallback["dia_object_id"] = dia_object_id
            if lid:
                fallback["antares_locus_id"] = lid
                fallback["portal_url"] = f"https://antares.noirlab.edu/loci/{quote(lid, safe='')}"
            elif ev.get("ra_deg") is not None and ev.get("dec_deg") is not None:
                fallback["portal_url"] = f"https://antares.noirlab.edu/loci?cone={float(ev['ra_deg']):.5f},{float(ev['dec_deg']):.5f},5"
            else:
                fallback["portal_url"] = "https://antares.noirlab.edu/loci"
            return fallback

        payload = await asyncio.to_thread(_fetch_antares)
        with _aux_cache_lock:
            _antares_lc_cache[dia_object_id] = (time.monotonic(), payload)
            _antares_lc_cache.move_to_end(dia_object_id)
            while len(_antares_lc_cache) > _AUX_CACHE_MAX:
                _antares_lc_cache.popitem(last=False)
        return payload

    @router.get("/alerts/{dia_object_id}/cutout")
    async def lsst_get_rubin_cutout(
        dia_object_id: str,
        kind: str = Query("science", pattern="^(science|template|difference)$"),
        dia_source_id: Optional[str] = Query(
            default=None,
            description="Optional specific Rubin diaSourceId to fetch the exact per-epoch PNG stamp",
        ),
    ):
        """Fetch and cache a Vera C. Rubin Observatory PNG stamp (Science / Template / Difference) via Fink."""
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid dia_object_id format")
        dsid_clean: Optional[str] = None
        if dia_source_id is not None and str(dia_source_id).strip() != "":
            cand = str(dia_source_id).strip()
            if not (cand.isdigit() and 1 <= len(cand) <= 30):
                raise HTTPException(status_code=400, detail="Invalid dia_source_id format (expected numeric ID)")
            dsid_clean = cand

        cache_key = (dia_object_id, kind, dsid_clean or "latest")
        now_m = time.monotonic()
        with _aux_cache_lock:
            hit = _cutout_cache.get(cache_key)
            if hit is not None and (now_m - hit[0]) < 3600.0:
                _cutout_cache.move_to_end(cache_key)
                return Response(
                    content=hit[1],
                    media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600"},
                )

        if dsid_clean is None and not dia_object_id.isdigit():
            raise HTTPException(status_code=404, detail="Rubin FITS/PNG stamps require numeric diaObjectId or diaSourceId")

        fink_kind = {"science": "Science", "template": "Template", "difference": "Difference"}[kind]

        def _fetch_stamp() -> Optional[bytes]:
            with httpx.Client(timeout=10.0, follow_redirects=True) as cli:
                dsid = dsid_clean
                if dsid is None:
                    rs = cli.post(
                        f"{FINK_LSST_API_BASE}/api/v1/sources",
                        json={"diaObjectId": dia_object_id, "columns": "r:diaSourceId,r:midpointMjdTai"},
                    )
                    if rs.status_code != 200:
                        return None
                    rows = rs.json()
                    if not isinstance(rows, list) or not rows:
                        return None
                    rows.sort(key=lambda x: float(x.get("r:midpointMjdTai") or 0.0), reverse=True)
                    dsid = rows[0].get("r:diaSourceId")
                    if not dsid:
                        return None
                rc = cli.post(
                    f"{FINK_LSST_API_BASE}/api/v1/cutouts",
                    json={"diaSourceId": str(dsid), "kind": fink_kind, "output-format": "PNG"},
                )
                if rc.status_code == 200 and rc.content.startswith(b"\x89PNG") and len(rc.content) <= 524_288:
                    return rc.content
            return None

        png = await asyncio.to_thread(_fetch_stamp)
        if not png:
            raise HTTPException(status_code=404, detail=f"Rubin {fink_kind} stamp unavailable for {dia_object_id}")

        with _aux_cache_lock:
            _cutout_cache[cache_key] = (time.monotonic(), png)
            _cutout_cache.move_to_end(cache_key)
            while len(_cutout_cache) > _AUX_CACHE_MAX:
                _cutout_cache.popitem(last=False)
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @router.post("/refresh")
    async def lsst_public_refresh():
        """Public, coalesced live-head sync endpoint for the UI Sync button (no admin token required; 45s cooldown)."""
        sc = _need_scorer()
        poll_lock = _get_poll_lock()
        now_m = time.monotonic()
        if poll_lock.locked():
            return {
                "status": "polling_in_progress",
                "scored": 0,
                "total_objects": store.count_alerts(),
            }
        if (now_m - _refresh_cooldown_state["last_ts"]) < 45.0:
            return {
                "status": "fresh",
                "scored": 0,
                "total_objects": store.count_alerts(),
            }
        async with poll_lock:
            _refresh_cooldown_state["last_ts"] = time.monotonic()

            def _run_quick():
                res_a = poll_live_antares_lsst(
                    store,
                    sc,
                    tags=("young_rubin_transients", "rubin_galactic_vsx", "rubin_dwarf_novae"),
                    per_tag=15,
                    max_total=35,
                    max_scan=250,
                    stop_event=stop_event,
                    skip_existing=True,
                    max_workers=4,
                )
                return int(res_a.get("scored", 0))

            scored_now = await asyncio.to_thread(_run_quick)
        return {
            "status": "synced",
            "scored": scored_now,
            "total_objects": store.count_alerts(),
        }

    _xmatch_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    _cat_matcher = CatalogMatcher(timeout_s=8.0, max_concurrent=3)

    @router.post("/alerts/{dia_object_id}/xmatch")
    async def lsst_alert_xmatch(dia_object_id: str, refresh: bool = Query(False)):
        """Cross-match a Rubin/LSST alert live against SIMBAD, AAVSO VSX, ESA Gaia DR3, and ANTARES catalogs."""
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid diaObjectId format")
        row = store.get_alert(dia_object_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"Unknown diaObjectId: {dia_object_id}")

        cache_key = str(dia_object_id)
        if not refresh and cache_key in _xmatch_cache:
            _xmatch_cache.move_to_end(cache_key)
            return _xmatch_cache[cache_key]

        ra = row.get("ra_deg")
        dec = row.get("dec_deg")
        if ra is None or dec is None:
            raise HTTPException(status_code=400, detail="Alert coordinates unavailable for cross-match")
        ra_f, dec_f = float(ra), float(dec)

        # Resolve ANTARES locus ID if already recorded
        fink_lbl = str(row.get("fink_main_label") or "")
        locus_id = fink_lbl.split("ANTARES:", 1)[1].strip() if fink_lbl.startswith("ANTARES:") else None

        async def _fetch_antares_cats() -> List[Dict[str, Any]]:
            if not locus_id:
                return []
            try:
                async with httpx.AsyncClient(timeout=6.0, follow_redirects=False) as cli:
                    r = await cli.get(f"{ANTARES_V2_API_BASE}/loci/{quote(locus_id, safe='')}/catalog-matches")
                    if r.status_code != 200:
                        return []
                    items = r.json().get("data") or []
            except Exception:
                return []
            out_cats: List[Dict[str, Any]] = []
            seen: set[str] = set()
            for it in items:
                cn = str(it.get("catalog_name") or (it.get("attributes") or {}).get("catalog_name") or "").strip()
                if not cn or cn in seen:
                    continue
                props = it.get("properties") or (it.get("attributes") or {}).get("properties") or {}
                rad = it.get("radius")
                name_val = (
                    props.get("name") or props.get("main_id") or props.get("Name")
                    or props.get("Object Name") or props.get("objid") or it.get("object_id") or cn
                )
                otype_val = (
                    props.get("type") or props.get("Type") or props.get("otype")
                    or props.get("broad_type") or props.get("best_class_name") or ""
                )
                extra: Dict[str, Any] = {}
                if cn == "tns_public_objects":
                    if props.get("discoverydate"):
                        extra["discovery_date"] = str(props["discoverydate"])[:10]
                    if props.get("redshift") not in (None, "", -999, -9999):
                        extra["redshift"] = props["redshift"]
                elif cn == "allwise":
                    for wk, dstk in (("w1mpro", "w1"), ("w2mpro", "w2"), ("w3mpro", "w3"), ("ext_flg", "ext_flg")):
                        if props.get(wk) not in (None, "", -999, -9999):
                            try:
                                extra[dstk] = float(props[wk])
                            except Exception:
                                pass
                elif props.get("z") not in (None, "", -999, -9999):
                    extra["redshift"] = props["z"]
                elif props.get("z_phot_median") not in (None, "", -999, -9999):
                    extra["photo_z"] = props["z_phot_median"]
                out_cats.append({
                    "catalog": cn,
                    "match_name": str(name_val),
                    "otype": str(otype_val) if otype_val else None,
                    "sep_arcsec": round(float(rad), 2) if rad is not None else None,
                    "extra": extra,
                })
                seen.add(cn)
                if len(out_cats) >= 10:
                    break
            return out_cats

        async def _fetch_fink_cutout_arrays() -> Optional[Dict[str, Any]]:
            if scorer is None or not (getattr(scorer, "v5_cutout_fusion", None) or getattr(scorer, "v91_physics_fusion", None)):
                return None
            oid_str = str(dia_object_id)
            if not oid_str.isdigit():
                return None
            try:
                src_cols = (
                    "r:diaSourceId,r:snr,r:midpointMjdTai,"
                    "r:extendedness,r:reliability,r:apFlux,r:psfFlux,r:psfFluxErr,"
                    "r:templateFlux,r:templateFluxErr,r:scienceFlux,r:scienceFluxErr,"
                    "r:ixx,r:iyy,r:ixxPSF,r:iyyPSF,r:psfChi2,r:psfNdata,r:isDipole,"
                    "f:xm_legacydr8_zphot,f:xm_legacydr8_e_zphot,f:xm_legacydr8_pstar,f:xm_mangrove_lum_dist"
                )
                async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as cli:
                    rs = await cli.post(
                        f"{FINK_LSST_API_BASE}/api/v1/sources",
                        json={"diaObjectId": oid_str, "columns": src_cols},
                    )
                    if rs.status_code != 200:
                        return None
                    srows = rs.json()
                    if not isinstance(srows, list) or not srows:
                        return None
                    valid_s = [x for x in srows if x.get("r:diaSourceId") is not None]
                    if not valid_s:
                        return {"dia_sources": srows}
                    best_s = max(valid_s, key=lambda x: abs(float(x.get("r:snr") or 0.0)))
                    dsid = str(best_s["r:diaSourceId"])
                    out_d: Dict[str, Any] = {"dia_source_id": dsid, "dia_sources": srows}
                    rc = await cli.post(
                        f"{FINK_LSST_API_BASE}/api/v1/cutouts",
                        json={"diaSourceId": dsid, "kind": "All", "output-format": "array"},
                    )
                    if rc.status_code == 200:
                        cj = rc.json()
                        if (
                            isinstance(cj, dict)
                            and cj.get("b:cutoutScience") is not None
                            and cj.get("b:cutoutTemplate") is not None
                            and cj.get("b:cutoutDifference") is not None
                        ):
                            out_d["science"] = cj["b:cutoutScience"]
                            out_d["template"] = cj["b:cutoutTemplate"]
                            out_d["difference"] = cj["b:cutoutDifference"]
                    return out_d
            except Exception:
                return None

        async def _fetch_fink_diaobject() -> Optional[Dict[str, Any]]:
            if scorer is None or not getattr(scorer, "v91_physics_fusion", None):
                return None
            oid_str = str(dia_object_id)
            if not oid_str.isdigit():
                return None
            try:
                sufs = ("psfFluxMean", "psfFluxSigma", "psfFluxMax", "psfFluxMin", "psfFluxMaxSlope", "psfFluxErrMean", "psfFluxNdata", "scienceFluxMean")
                cols = "r:diaObjectId," + ",".join(f"r:{b}_{s}" for b in ("u", "g", "r", "i", "z", "y") for s in sufs)
                async with httpx.AsyncClient(timeout=4.5, follow_redirects=True) as cli:
                    ro = await cli.post(
                        f"{FINK_LSST_API_BASE}/api/v1/objects",
                        json={"diaObjectId": oid_str, "columns": cols, "output-format": "json"},
                    )
                    if ro.status_code != 200:
                        return None
                    rows_o = ro.json()
                    if isinstance(rows_o, list) and rows_o and isinstance(rows_o[0], dict):
                        return rows_o[0]
            except Exception:
                return None
            return None

        (matches, summary), antares_cats, cutout_arrs, fink_diaobj = await asyncio.gather(
            _cat_matcher.crossmatch_all(ra_f, dec_f),
            _fetch_antares_cats(),
            _fetch_fink_cutout_arrays(),
            _fetch_fink_diaobject(),
        )
        known_stored = {
            "tns_name": row.get("tns_name"),
            "tns_type": row.get("tns_type"),
            "vsx_type": row.get("vsx_type"),
            "simbad_otype": row.get("simbad_otype"),
            "gaia_name": row.get("gaia_name"),
            "hostgal_photoz": row.get("hostgal_photoz"),
        }
        # Optional v3.2 Factored Gaia DR3 + AllWISE residual refinement (pure NumPy, < 0.5 ms)
        probs_raw = row.get("probabilities_json") or row.get("probabilities")
        if isinstance(probs_raw, str):
            try:
                probs_raw = json.loads(probs_raw)
            except Exception:
                probs_raw = None
        gaia_m = next((m for m in matches if m.get("catalog") == "GAIA_DR3" and m.get("matched")), None)
        wise_c = next((c for c in antares_cats if c.get("catalog") == "allwise"), None)
        wise_m = None
        if wise_c and isinstance(wise_c.get("extra"), dict) and wise_c.get("sep_arcsec") is not None:
            wise_m = {"sep_arcsec": wise_c["sep_arcsec"], **wise_c["extra"]}
        v32_refined = None
        if scorer is not None and hasattr(scorer, "refine_with_catalogs"):
            try:
                if isinstance(probs_raw, dict) and "Flat" not in probs_raw:
                    # Approximate |sin(gal_b)| from (ra, dec)
                    ra_r, dec_r = math.radians(ra_f), math.radians(dec_f)
                    sin_b = math.sin(math.radians(27.12825)) * math.sin(dec_r) + math.cos(math.radians(27.12825)) * math.cos(dec_r) * math.cos(ra_r - math.radians(192.85948))
                    v32_refined = scorer.refine_with_catalogs(
                        probs_raw,
                        gaia=gaia_m,
                        wise=wise_m,
                        n_obs=int(row.get("n_valid_obs") or 10),
                        jsd=float(row.get("epistemic_jsd") or 0.0),
                        maha_norm=float(row.get("mahalanobis_norm_score") or 0.6),
                        abs_sin_b=abs(sin_b),
                    )
            except Exception:
                v32_refined = None

        base_probs = (
            v32_refined["probabilities"]
            if isinstance(v32_refined, dict) and isinstance(v32_refined.get("probabilities"), dict)
            else probs_raw
        )

        # Optional v5 Cutout Morphology residual fusion stacked on v3.2 (or v2.1) (pure NumPy, < 0.5 ms)
        v5_cutout_refined = None
        has_stamps = isinstance(cutout_arrs, dict) and cutout_arrs.get("science") is not None
        if scorer is not None and hasattr(scorer, "refine_with_cutout") and has_stamps:
            try:
                if isinstance(base_probs, dict) and "Flat" not in base_probs:
                    v5_cutout_refined = scorer.refine_with_cutout(
                        base_probs,
                        science=cutout_arrs["science"],
                        template=cutout_arrs["template"],
                        difference=cutout_arrs["difference"],
                    )
                    if isinstance(v5_cutout_refined, dict):
                        v5_cutout_refined["dia_source_id"] = cutout_arrs["dia_source_id"]
                        v5_cutout_refined["catalogs_used"] = list((v32_refined or {}).get("catalogs_used") or [])
            except Exception:
                v5_cutout_refined = None

        # Optional v9.1 Sky-Invariant, Zero-Leakage Pure-Physics Residual LightGBM fusion (pure NumPy, ~3.5 ms)
        v91_physics_refined = None
        if scorer is not None and hasattr(scorer, "refine_with_physics_v91") and getattr(scorer, "v91_physics_fusion", None):
            try:
                if isinstance(base_probs, dict) and "Flat" not in base_probs and (has_stamps or fink_diaobj or (cutout_arrs and cutout_arrs.get("dia_sources"))):
                    phot_raw = row.get("photometry_json") or row.get("photometry")
                    if isinstance(phot_raw, str):
                        try:
                            phot_raw = json.loads(phot_raw)
                        except Exception:
                            phot_raw = None
                    v91_physics_refined = scorer.refine_with_physics_v91(
                        base_probs,
                        science=cutout_arrs.get("science") if has_stamps else None,
                        template=cutout_arrs.get("template") if has_stamps else None,
                        difference=cutout_arrs.get("difference") if has_stamps else None,
                        photometry=phot_raw if isinstance(phot_raw, dict) else None,
                        dia_sources=(cutout_arrs or {}).get("dia_sources"),
                        dia_object=fink_diaobj,
                        gaia=gaia_m,
                        wise=wise_m,
                        ra_deg=ra_f,
                        dec_deg=dec_f,
                    )
                    if isinstance(v91_physics_refined, dict):
                        v91_physics_refined["dia_source_id"] = (cutout_arrs or {}).get("dia_source_id")
                        v91_physics_refined["catalogs_used"] = list((v32_refined or {}).get("catalogs_used") or [])
            except Exception:
                v91_physics_refined = None

        payload = {
            "dia_object_id": str(dia_object_id),
            "ra_deg": ra_f,
            "dec_deg": dec_f,
            "summary": summary,
            "matches": matches,
            "antares_catalogs": antares_cats,
            "known_stored": known_stored,
            "v32_refined": v32_refined,
            "v5_cutout_refined": v5_cutout_refined,
            "v91_physics_refined": v91_physics_refined,
        }
        _xmatch_cache[cache_key] = payload
        while len(_xmatch_cache) > 128:
            _xmatch_cache.popitem(last=False)
        return payload

    @router.get("/snapshot/tonight-lsst.json")
    def lsst_brahmaand_snapshot(limit: int = Query(200, ge=1, le=500)):
        """Brahmaand-compatible JSON snapshot of live scored Rubin/LSST alerts."""
        items = store.list_alerts(limit=limit, sort="latest_mjd")
        transients = []
        for ev in items:
            transients.append({
                "id": ev["dia_object_id"],
                "name": ev["tns_name"] or f"LSST {ev['dia_object_id']}",
                "survey": "lsst",
                "broker": "binml-lsst",
                "ra": ev["ra_deg"],
                "dec": ev["dec_deg"],
                "mjd": ev["latest_mjd"],
                "cls": "CLASS99_OOD" if ev["is_class99_anomaly_candidate"] else ev["top_class"],
                "top_class": ev["top_class"],
                "top_prob": ev["top_prob"],
                "top_class_plasticc": ev["top_class_plasticc"],
                "conformal_set_95": ev["conformal_set_95"],
                "mahalanobis_norm_score": ev["mahalanobis_norm_score"],
                "epistemic_jsd": ev["epistemic_jsd"],
                "is_class99_anomaly_candidate": ev["is_class99_anomaly_candidate"],
                "tns_type": ev["tns_type"],
                "simbad_otype": ev["simbad_otype"],
                "fink_tag": ev["fink_tag"],
                "url": f"{public_url.rstrip('/')}/?view=lsst&oid={quote(str(ev['dia_object_id']), safe='')}",
            })
        return {
            "schema": "brahmaand-lsst-v1",
            "survey": "lsst",
            "model": scorer.info() if scorer is not None else None,
            "count": len(transients),
            "transients": transients,
        }

    @router.post("/classify/fink")
    async def lsst_classify_fink(req: LSSTPacketRequest):
        sc = _need_scorer()
        async with compute_sem_getter():
            def _run():
                try:
                    tok = from_fink_alert(req.packet, horizon_days=req.horizon_days)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid Fink packet: {exc}")
                if int(tok.get("n_valid", 0)) == 0:
                    raise HTTPException(status_code=422, detail="No valid finite Rubin/LSST ugrizy photometry rows found in Fink packet")
                return sc.score_one(_adapt_tok_meta_for_scorer(tok, sc))
            return await asyncio.to_thread(_run)

    @router.post("/classify/fink-api")
    async def lsst_classify_fink_api(req: LSSTFinkApiRequest):
        sc = _need_scorer()
        async with compute_sem_getter():
            def _run():
                adapter = from_fink_lsst_api_v2 if sc.is_v2 else from_fink_lsst_api
                try:
                    tok = adapter(
                        req.sources,
                        fp_rows=req.forced_sources,
                        object_row=req.dia_object,
                        horizon_days=req.horizon_days,
                        include_metadata=True,
                    )
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid Fink API payload: {exc}")
                if int(tok.get("n_valid", 0)) == 0:
                    raise HTTPException(status_code=422, detail="No valid finite Rubin/LSST ugrizy photometry rows found in Fink API payload")
                return {"score": sc.score_one(tok), "live_meta": tok["live_meta"]}
            return await asyncio.to_thread(_run)

    @router.post("/classify/antares")
    async def lsst_classify_antares(req: LSSTPacketRequest):
        sc = _need_scorer()
        async with compute_sem_getter():
            def _run():
                try:
                    tok = from_antares_locus(req.packet, horizon_days=req.horizon_days)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid ANTARES locus: {exc}")
                if int(tok.get("n_valid", 0)) == 0:
                    raise HTTPException(status_code=422, detail="No valid finite Rubin/LSST ugrizy photometry rows found in ANTARES locus")
                return sc.score_one(_adapt_tok_meta_for_scorer(tok, sc))
            return await asyncio.to_thread(_run)

    @router.post("/classify/dia")
    async def lsst_classify_dia(req: LSSTPacketRequest):
        sc = _need_scorer()
        async with compute_sem_getter():
            def _run():
                pkt = req.packet
                dia_sources = pkt.get("diaSources")
                if dia_sources is None:
                    dia_sources = pkt.get("dia_sources")
                if dia_sources is None and isinstance(pkt.get("diaSource"), dict):
                    dia_sources = [pkt["diaSource"]]
                if not isinstance(dia_sources, list):
                    raise HTTPException(
                        status_code=422,
                        detail="DIA packet must include a 'diaSources' (or 'dia_sources') list",
                    )
                forced = pkt.get("forcedSources")
                if forced is None:
                    forced = pkt.get("forced_sources") or pkt.get("prvDiaForcedSources")
                if forced is not None and not isinstance(forced, list):
                    raise HTTPException(status_code=422, detail="'forcedSources' must be a list when provided")
                dia_obj = pkt.get("diaObject")
                if dia_obj is None:
                    dia_obj = pkt.get("dia_object")
                if dia_obj is not None and not isinstance(dia_obj, dict):
                    raise HTTPException(status_code=422, detail="'diaObject' must be an object when provided")
                flux_in_njy = bool(pkt.get("flux_in_nJy", True))
                try:
                    tok = from_lsst_dia_packet(
                        dia_sources,
                        forced_sources=forced,
                        dia_object=dia_obj,
                        flux_in_nJy=flux_in_njy,
                        horizon_days=req.horizon_days,
                    )
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid Rubin DIA packet: {exc}")
                if int(tok.get("n_valid", 0)) == 0:
                    raise HTTPException(status_code=422, detail="No valid finite Rubin/LSST ugrizy photometry rows found in DIA packet")
                return sc.score_one(_adapt_tok_meta_for_scorer(tok, sc))
            return await asyncio.to_thread(_run)

    @router.get("/simulate/presets")
    def lsst_simulate_presets():
        """Return interactive 6-band ugrizy Rubin/LSST event simulator presets."""
        return {"survey": "lsst", "presets": LSST_SIM_PRESETS}

    @router.post("/simulate/preview")
    async def lsst_simulate_preview(req: LSSTSimulateRequest):
        """Simulate a 6-band ugrizy Rubin/LSST event and score it live with BinML-LSST v2 (20-class ONNX)."""
        sc = _need_scorer()
        if req.event_type not in LSST_SIM_PRESETS:
            raise HTTPException(status_code=400, detail=f"Unknown LSST preset {req.event_type!r}")
        async with compute_sem_getter():
            def _run():
                sim = simulate_lsst_event(req.event_type, params=req.params, seed=req.seed)
                mt = sim["meta"]
                if sc.is_v2:
                    mag_r = mt["hostgal_mag_r"]
                    mag_g = (mag_r + mt["hostgal_gr"]) if (mag_r is not None and mt["hostgal_gr"] is not None) else None
                    meta_vec = encode_lsst_metadata_v2(
                        hostgal_photoz=mt["hostgal_photoz"],
                        hostgal_photoz_err=mt["hostgal_photoz_err"],
                        mwebv=mt["mwebv"],
                        ra_deg=mt["ra"],
                        dec_deg=mt["dec"],
                        hostgal_snsep=mt["hostgal_snsep"],
                        hostgal_mag_g=mag_g,
                        hostgal_mag_r=mag_r,
                    )
                    tok_fn = tokenize_lsst_v2_lightcurve
                else:
                    meta_vec = encode_lsst_metadata(
                        hostgal_photoz=mt["hostgal_photoz"],
                        hostgal_photoz_err=mt["hostgal_photoz_err"],
                        mwebv=mt["mwebv"],
                        ddf_bool=mt["ddf_bool"],
                        ra_deg=mt["ra"],
                        dec_deg=mt["dec"],
                    )
                    tok_fn = tokenize_lsst_lightcurve

                tok_full = tok_fn(
                    mjd=sim["mjd"],
                    bands=sim["bands"],
                    flux=sim["flux"],
                    flux_err=sim["flux_err"],
                    detected=sim["detected"],
                    meta_vec=meta_vec,
                )
                score_full = sc.score_one(tok_full)

                # Causal probability evolution across observed post-trigger epochs (quantile-spaced so multi-season curves skip empty solar gaps)
                top4 = [k for k, _ in sorted(score_full["probabilities"].items(), key=lambda kv: -kv[1])[:4]]
                det_mjds = sim["mjd"][sim["detected"]]
                t0 = float(det_mjds[0]) if det_mjds.size > 0 else float(sim["mjd"][0])
                post_mjds = sim["mjd"][sim["mjd"] >= t0]
                if post_mjds.size >= 2:
                    q_idx = np.unique(np.linspace(0, post_mjds.size - 1, int(req.n_steps)).round().astype(int))
                    horizons = [max(0.5, float(post_mjds[i] - t0)) for i in q_idx]
                else:
                    max_h = max(6.0, float(sim["mjd"][-1] - t0))
                    horizons = np.linspace(1.0, max_h, int(req.n_steps)).tolist()
                evolution: List[Dict[str, Any]] = []
                for h_d in horizons:
                    tok_h = tok_fn(
                        mjd=sim["mjd"],
                        bands=sim["bands"],
                        flux=sim["flux"],
                        flux_err=sim["flux_err"],
                        detected=sim["detected"],
                        meta_vec=meta_vec,
                        horizon_days=float(h_d),
                    )
                    if int(tok_h.get("n_valid", 0)) == 0:
                        continue
                    sc_h = sc.score_one(tok_h)
                    evolution.append({
                        "mjd": round(t0 + float(h_d), 4),
                        "horizon_d": round(float(h_d), 2),
                        "top_class": sc_h["top_class"],
                        "probs": {c: round(float(sc_h["probabilities"].get(c, 0.0)), 4) for c in top4},
                    })

                phot = {
                    "mjd": [round(float(x), 5) for x in sim["mjd"].tolist()],
                    "band": list(sim["bands"]),
                    "flux_fluxcal": [round(float(x), 4) for x in sim["flux"].tolist()],
                    "flux_err_fluxcal": [round(float(x), 4) for x in sim["flux_err"].tolist()],
                    "detected": [bool(x) for x in sim["detected"].tolist()],
                }
                return {
                    "survey": "lsst",
                    "event_type": sim["event_type"],
                    "title": sim["title"],
                    "multi_season": bool(sim.get("multi_season", False)),
                    "seasons": sim.get("seasons"),
                    "label_hint": f"Simulated Rubin/LSST {sim['expected_class']}",
                    "expected_class": sim["expected_class"],
                    "params": sim["params"],
                    "meta": mt,
                    "score": score_full,
                    "top_classes_tracked": top4,
                    "evolution": evolution,
                    "photometry": phot,
                }
            return await asyncio.to_thread(_run)

    @router.post("/classify/upload")
    async def lsst_classify_upload(req: LSSTUploadCsvRequest):
        sc = _need_scorer()
        async with compute_sem_getter():
            def _run():
                try:
                    parsed = _parse_lsst_csv(req.text)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc))
                if sc.is_v2:
                    meta_vec = encode_lsst_metadata_v2(
                        hostgal_photoz=req.hostgal_photoz,
                        hostgal_photoz_err=req.hostgal_photoz_err,
                        mwebv=req.mwebv,
                        ra_deg=req.ra_deg,
                        dec_deg=req.dec_deg,
                        hostgal_snsep=req.hostgal_snsep,
                        hostgal_ddlr=req.hostgal_ddlr,
                        hostgal_mag_g=req.hostgal_mag_g,
                        hostgal_mag_r=req.hostgal_mag_r,
                    )
                    tok = tokenize_lsst_v2_lightcurve(
                        mjd=parsed["mjd"],
                        bands=parsed["bands"],
                        flux=parsed["flux"],
                        flux_err=parsed["flux_err"],
                        detected=parsed["detected"],
                        meta_vec=meta_vec,
                        horizon_days=req.horizon_days,
                    )
                else:
                    meta_vec = encode_lsst_metadata(
                        hostgal_photoz=req.hostgal_photoz,
                        hostgal_photoz_err=req.hostgal_photoz_err,
                        mwebv=req.mwebv,
                        ddf_bool=req.ddf_bool,
                        ra_deg=req.ra_deg,
                        dec_deg=req.dec_deg,
                    )
                    tok = tokenize_lsst_lightcurve(
                        mjd=parsed["mjd"],
                        bands=parsed["bands"],
                        flux=parsed["flux"],
                        flux_err=parsed["flux_err"],
                        detected=parsed["detected"],
                        meta_vec=meta_vec,
                        horizon_days=req.horizon_days,
                    )
                if int(tok.get("n_valid", 0)) == 0:
                    raise HTTPException(
                        status_code=400,
                        detail="No valid ugrizy photometry rows remained after band/finite validation",
                    )
                score = sc.score_one(tok)
                n_pts = min(len(parsed["mjd"]), 2000)
                phot = {
                    "mjd": [round(float(x), 5) for x in parsed["mjd"][:n_pts].tolist()],
                    "band": [str(b).strip().lower() for b in parsed["bands"][:n_pts]],
                    "flux_fluxcal": [round(float(x), 4) for x in parsed["flux"][:n_pts].tolist()],
                    "flux_err_fluxcal": [round(float(x), 4) for x in parsed["flux_err"][:n_pts].tolist()],
                    "detected": [bool(x) for x in parsed["detected"][:n_pts].tolist()],
                }
                return {**score, "photometry": phot}
            return await asyncio.to_thread(_run)

    @router.post("/classify/fink-live/{dia_object_id}")
    async def lsst_classify_fink_live(
        dia_object_id: str,
        save: bool = Query(False),
        horizon_days: Optional[float] = Query(None, ge=0.0, le=2000.0),
        authorization: Optional[str] = Header(default=None),
    ):
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid diaObjectId format")
        if save:
            require_admin(authorization)
        sc = _need_scorer()
        # Perform external Fink HTTP I/O OUTSIDE `_compute_sem()` so slow network never starves CPU routes!
        try:
            src_rows, fp_rows, obj_row = await asyncio.to_thread(fetch_fink_object_lightcurve, dia_object_id, include_fp=True)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Fink LSST API fetch failed ({type(exc).__name__})")

        async with compute_sem_getter():
            def _score_and_store():
                try:
                    res = score_fink_object_payload(
                        dia_object_id, src_rows, fp_rows, obj_row, sc, horizon_days=horizon_days
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=404, detail=str(exc))
                if save:
                    store.upsert_alert(
                        dia_object_id=dia_object_id,
                        score=res["score"],
                        live_meta=res["live_meta"],
                        raw_photometry=res["raw_photometry"],
                        fink_tag="live_lookup",
                    )
                rp = res["raw_photometry"]
                n_pts = min(len(rp.get("mjd", [])), 2000)
                phot = {k: v[:n_pts] for k, v in rp.items() if isinstance(v, list)}
                return {
                    "dia_object_id": dia_object_id,
                    "score": res["score"],
                    "live_meta": res["live_meta"],
                    "n_photometry_points": len(rp.get("mjd", [])),
                    "photometry": phot,
                }
            return await asyncio.to_thread(_score_and_store)

    @router.post("/classify/antares-live/{locus_id}")
    async def lsst_classify_antares_live(
        locus_id: str,
        save: bool = Query(False),
        horizon_days: Optional[float] = Query(None, ge=0.0, le=2000.0),
        authorization: Optional[str] = Header(default=None),
    ):
        if not _is_safe_oid(locus_id):
            raise HTTPException(status_code=400, detail="Invalid ANTARES locus_id format")
        if save:
            require_admin(authorization)
        sc = _need_scorer()
        try:
            loc_data, alerts, cats = await asyncio.to_thread(fetch_antares_locus_bundle, locus_id)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"ANTARES v2 API fetch failed ({type(exc).__name__})")

        async with compute_sem_getter():
            def _score_and_store():
                tok = tokenize_antares_v2_lsst_locus(
                    loc_data, alerts, cats, use_v2_meta=bool(sc.is_v2), horizon_days=horizon_days
                )
                if int(tok.get("n_valid", 0)) == 0:
                    raise HTTPException(status_code=404, detail=f"No Rubin/LSST photometry found for ANTARES locus {locus_id}")
                score = sc.score_one(tok)
                oid = tok["live_meta"]["dia_object_id"] or locus_id
                if save:
                    store.upsert_alert(
                        dia_object_id=oid,
                        score=score,
                        live_meta=tok["live_meta"],
                        raw_photometry=tok["raw_photometry"],
                        fink_tag="antares:live_lookup",
                    )
                rp = tok["raw_photometry"]
                n_pts = min(len(rp.get("mjd", [])), 2000)
                phot = {k: v[:n_pts] for k, v in rp.items() if isinstance(v, list)}
                return {
                    "dia_object_id": oid,
                    "antares_locus_id": locus_id,
                    "score": score,
                    "live_meta": tok["live_meta"],
                    "n_photometry_points": len(rp.get("mjd", [])),
                    "photometry": phot,
                }
            return await asyncio.to_thread(_score_and_store)

    @router.post("/ingest/poll")
    async def lsst_ingest_poll(
        req: Optional[LSSTPollRequest] = None,
        authorization: Optional[str] = Header(default=None),
    ):
        require_admin(authorization)
        sc = _need_scorer()
        cfg_req = req or LSSTPollRequest()
        if cfg_req.tags:
            for t in cfg_req.tags:
                if not _SAFE_TAG_RE.match(t):
                    raise HTTPException(status_code=400, detail=f"Invalid broker tag {t!r}")
        poll_lock = _get_poll_lock()
        if poll_lock.locked():
            raise HTTPException(status_code=409, detail="An LSST live broker poll is already in progress")
        async with poll_lock:
            def _run():
                if cfg_req.source == "fink":
                    return poll_live_fink_lsst(
                        store,
                        sc,
                        tags=tuple(cfg_req.tags) if cfg_req.tags else DEFAULT_FINK_LSST_TAGS,
                        per_tag=cfg_req.per_tag,
                        max_total=cfg_req.max_total,
                        include_fp=cfg_req.include_fp,
                        stop_event=stop_event,
                        skip_existing=cfg_req.skip_existing,
                    )
                if cfg_req.source == "antares":
                    return poll_live_antares_lsst(
                        store,
                        sc,
                        tags=tuple(cfg_req.tags) if cfg_req.tags else DEFAULT_ANTARES_LSST_TAGS,
                        per_tag=cfg_req.per_tag,
                        max_total=cfg_req.max_total,
                        stop_event=stop_event,
                        skip_existing=cfg_req.skip_existing,
                    )
                res_a = poll_live_antares_lsst(
                    store,
                    sc,
                    tags=tuple(cfg_req.tags) if cfg_req.tags else DEFAULT_ANTARES_LSST_TAGS,
                    per_tag=cfg_req.per_tag,
                    max_total=cfg_req.max_total,
                    stop_event=stop_event,
                    skip_existing=cfg_req.skip_existing,
                )
                res_f = poll_live_fink_lsst(
                    store,
                    sc,
                    tags=DEFAULT_FINK_LSST_TAGS,
                    per_tag=min(40, cfg_req.per_tag),
                    max_total=min(80, cfg_req.max_total),
                    include_fp=cfg_req.include_fp,
                    stop_event=stop_event,
                    skip_existing=cfg_req.skip_existing,
                )
                return {
                    "source": "antares+fink",
                    "scored": int(res_a["scored"]) + int(res_f["scored"]),
                    "errors": int(res_a["errors"]) + int(res_f["errors"]),
                    "antares": res_a,
                    "fink": res_f,
                    "polled_at": res_a["polled_at"],
                }
            return await asyncio.to_thread(_run)

    return router, scorer, store
