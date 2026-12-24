"""FastAPI REST API & Observatory Dashboard server for the BinML Roman Broker.

Endpoints:
  - ``/``: Standalone Galactic Bulge Observatory Dashboard
  - ``/api/v1/health`` & ``/api/v1/ready``: Liveness & deep readiness probes (DB, WAL, disk)
  - ``/api/v1/status``: Live telemetry, 6-class counts, SHA-256 provenance, verified Roman timeline
  - ``/api/v1/alerts`` & ``/api/v1/alerts.csv``: Full filterable/cone-searchable stream + streaming CSV
  - ``/api/v1/feeds/alerts.atom``: Native Atom/RSS subscription feed honoring all alert filters
  - ``/api/v1/alerts/{oid}``, ``/lightcurve``, ``/probabilities``, ``/periodogram``, ``/catalogs``, ``/xmatch``
  - ``/api/v1/alerts/{oid}/vetting`` & ``/api/v1/vetting/export.csv``: Collaborator vetting log
  - ``/api/v1/snapshot/tonight-roman.json``: Exact ``kunalb541/Brahmaand`` schema
  - ``/api/v1/skymap``: Bounded alerted stars + 2D background density grid
  - ``/api/v1/simulate/*`` & ``/api/v1/classify/upload``: 10-family Event Simulator + custom CSV classifier
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
import csv
import hmac
import io
import ipaddress
import logging
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import quote
import xml.etree.ElementTree as ET

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import binml
from . import __version__ as BROKER_VERSION
from .config import BrokerConfig
from .catalogs import CatalogMatcher
from .db import utc_now_iso
from .engine import BrokerEngine
from .ingest.antares_lsst import ALL_ANTARES_LSST_TAGS, poll_live_antares_lsst
from .ingest.fink_lsst import DEFAULT_FINK_LSST_TAGS, poll_live_fink_lsst
from .ingest.roman_live import normalize_roman_band, parse_rapid_alert_packet
from .lsst_api import _adapt_tok_meta_for_scorer, build_lsst_router
from .lsst_enrichment import enrich_batch_sync
from .periodogram import generalized_lomb_scargle
from .roman_v2_scorer import OnnxRomanV2Scorer
from .simulator import EVENT_PRESETS, simulate_event

WEB_DIR = Path(__file__).resolve().parent / "web"
BAND_TO_FID = {"F146": 7, "F087": 8, "F213": 9}

VALID_DISPOSITIONS = {
    "FOLLOW_UP",
    "CONFIRMED_PLANET",
    "BINARY_LENS",
    "CONFIRMED_PSPL",
    "TRANSIT_CAND",
    "KNOWN_VARIABLE",
    "ARTIFACT",
}

ROMAN_TIMELINE = {
    "launch_date": "2026-08-30",
    "commissioning_first_images": "2026-12-07",
    "science_operations_start": "2027-01-01",
    "gbtds_season1_start": "2027-02-12",
    "gbtds_season1_end": "2027-04-24",
    "gbtds_season1_live_alerts_est": "2027-02-15 to 2027-02-20 (after early-season L3 reference templates)",
    "gbtds_season2_start": "2027-08-16",
    "gbtds_season2_end": "2027-10-27",
    "l2_prompt_latency_hours": "hours to ~48 h",
    "rapid_kafka_latency_after_l2": "< 1 h",
}


class SimulateRequest(BaseModel):
    event_type: str = Field(..., description="One of EVENT_PRESETS keys (e.g. 'transit', 'binary_microlens', 'stellar_flare')")
    params: Dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(default=20261210)
    n_steps: int = Field(default=18, ge=4, le=24)
    oid: Optional[str] = Field(default=None)
    ra_deg: float = Field(default=267.82, ge=0.0, le=360.0)
    dec_deg: float = Field(default=-29.22, ge=-90.0, le=90.0)
    field: str = Field(default="GBTDS-SIM")


class PeriodogramRequest(BaseModel):
    time_days: List[float] = Field(..., max_length=10_000)
    mag: List[float] = Field(..., max_length=10_000)
    mag_err: Optional[List[Optional[float]]] = Field(default=None, max_length=10_000)
    p_min: float = Field(default=0.08, gt=0.02, le=30.0)
    p_max: float = Field(default=36.0, gt=0.1, le=72.0)


class UploadLightcurveRequest(BaseModel):
    text: str = Field(..., max_length=2_500_000, description="CSV, TSV, or whitespace-delimited light-curve table")
    filename: str = Field(default="uploaded_lc.csv", max_length=120)
    m_base_ref: Optional[float] = Field(default=None)
    t_start: Optional[float] = Field(default=None)
    n_steps: int = Field(default=18, ge=4, le=24)


class RomanAlertRequest(BaseModel):
    packet: Dict[str, Any] = Field(..., description="Roman alert JSON (GBTDS, HLTDS, HLWAS, GAS, Commissioning; RAPID Kafka or DIA)")
    season_start_mjd: Optional[float] = Field(default=None, description="Optional fixed 72d anchor MJD; auto-anchored if omitted or out of window")
    save: bool = Field(default=False, description="Persist scored Roman alert into roman_broker.db (admin-guarded)")


class UniversalAlertRequest(BaseModel):
    packet: Dict[str, Any] = Field(..., description="Any Rubin/LSST (Fink, ANTARES, DIA) or Roman (GBTDS, HLTDS, HLWAS, GAS, RAPID) alert packet")
    survey: Optional[str] = Field(default=None, description="Optional explicit 'lsst' | 'rubin' | 'roman'; auto-detected if omitted")
    horizon_days: Optional[float] = Field(default=None, ge=0.0, le=2000.0)
    save: bool = Field(default=False, description="Persist scored alert into the matching survey DB (admin-guarded)")


class VettingRequest(BaseModel):
    reviewer: str = Field(default="observer", min_length=1, max_length=64)
    disposition: str = Field(..., description="FOLLOW_UP | CONFIRMED_PLANET | BINARY_LENS | CONFIRMED_PSPL | TRANSIT_CAND | KNOWN_VARIABLE | ARTIFACT")
    note: str = Field(default="", max_length=500)


def _to_brahmaand_cls(ev: Dict[str, Any]) -> str:
    if ev.get("alert_tier") == "OOD_NOVELTY":
        return "TRANSIENT_OOD"
    lbl = ev["latest_label"]
    if lbl == "NonPSPL":
        return "MICROLENSING_ANOMALY"
    if lbl == "PSPL":
        return "MICROLENSING_PSPL"
    if lbl == "LongPeriodVar":
        return "LPV"
    if lbl == "PeriodicVar":
        return "PERIODIC"
    if lbl == "Eruptive":
        return "CV/NOVA"
    return "FLAT"


_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NUMERIC_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _clean_comment(val: Any) -> str:
    return str(val or "").replace("\r", " ").replace("\n", " ").strip()


def _clean_xml_text(val: Any) -> str:
    return _XML_CTRL_RE.sub("", str(val or ""))


def _sanitize_csv_cell(val: Any) -> Any:
    """Prevent CSV formula/DDE injection (`=`, `+`, `-`, `@`, `\\t`, `\\r`, `\\n`) while preserving real numbers."""
    if not isinstance(val, str):
        return val
    if val and val[0] in ("\t", "\r", "\n"):
        return "'" + val
    s = val.lstrip(" \t\r\n")
    if not s:
        return val
    if s[0] in ("=", "+", "-", "@") and not _NUMERIC_STR_RE.match(s):
        return "'" + val
    return val


def _sanitize_csv_row(row: Dict[str, Any], cols: List[str]) -> Dict[str, Any]:
    return {k: _sanitize_csv_cell(row.get(k)) for k in cols}


def _classifier_version(cfg: BrokerConfig) -> str:
    w_name = os.path.basename(str(cfg.weights or "gapaware"))
    return f"binml-{binml.__version__}-{w_name}"


def _decorate_alert(ev: Dict[str, Any], cfg: BrokerConfig, include_truth: bool = False) -> Dict[str, Any]:
    out = dict(ev)
    if not include_truth:
        out.pop("sim_truth", None)
    top_prob = max(
        ev["p_flat"], ev["p_pspl"], ev["p_nonpspl"],
        ev["p_periodic"], ev["p_lpv"], ev["p_eruptive"],
    )
    out.update({
        "ra": ev["ra_deg"],
        "dec": ev["dec_deg"],
        "firstmjd": ev["first_mjd"],
        "lastmjd": ev["last_mjd"],
        "cls": _to_brahmaand_cls(ev),
        "probability": round(float(top_prob), 6),
        "classifier": "lc_classifier",
        "classifierVersion": _classifier_version(cfg),
        "survey": "roman",
    })
    return out


def _class_probs_list(ev: Dict[str, Any], cfg: BrokerConfig) -> List[Dict[str, Any]]:
    pairs = [
        ("Flat", float(ev["p_flat"])),
        ("PSPL", float(ev["p_pspl"])),
        ("NonPSPL", float(ev["p_nonpspl"])),
        ("PeriodicVar", float(ev["p_periodic"])),
        ("LongPeriodVar", float(ev["p_lpv"])),
        ("Eruptive", float(ev["p_eruptive"])),
    ]
    pairs.sort(key=lambda kv: kv[1], reverse=True)
    ver = _classifier_version(cfg)
    return [
        {
            "classifier": "lc_classifier",
            "version": ver,
            "cls": cls_name,
            "prob": round(prob, 6),
            "ranking": idx + 1,
        }
        for idx, (cls_name, prob) in enumerate(pairs)
    ]


def _parse_uploaded_lightcurve(text: str) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Parse CSV / TSV / whitespace-delimited ASCII (OGLE, KMTNet, Roman, BinML export.csv)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError("Uploaded file contains no data rows")
    if len(lines) > 40_000:
        raise ValueError("Uploaded file exceeds 40,000 rows limit")

    # Detect delimiter
    sample = lines[0]
    delim = "," if "," in sample else ("\t" if "\t" in sample else None)

    def _split(ln: str) -> List[str]:
        return [c.strip() for c in (ln.split(delim) if delim else ln.split())]

    first_cols = _split(lines[0])
    has_header = False
    try:
        float(first_cols[0])
    except ValueError:
        has_header = True

    idx_t, idx_m, idx_e, idx_b = 0, 1, None, None
    data_lines = lines[1:] if has_header else lines
    if has_header:
        lower = [c.lower() for c in first_cols]
        # Prefer day_since_season_start if present, else mjd/bjd/hjd/jd/time
        for cand in ("day_since_season_start", "day", "time", "mjd", "bjd", "hjd", "jd", "t"):
            if cand in lower:
                idx_t = lower.index(cand)
                break
        for cand in ("mag", "magnitude", "mag_ab", "magpsf", "m"):
            if cand in lower:
                idx_m = lower.index(cand)
                break
        for cand in ("mag_err", "err", "magerr", "sigma", "sigmapsf", "e"):
            if cand in lower:
                idx_e = lower.index(cand)
                break
        for cand in ("band", "filter", "filt", "fid"):
            if cand in lower:
                idx_b = lower.index(cand)
                break
    else:
        if len(first_cols) >= 3:
            idx_e = 2

    per_band: Dict[str, Tuple[List[float], List[float], List[float]]] = {}
    for ln in data_lines:
        cols = _split(ln)
        if len(cols) <= max(idx_t, idx_m):
            continue
        try:
            tv = float(cols[idx_t])
            mv = float(cols[idx_m])
        except ValueError:
            continue
        if not (math.isfinite(tv) and math.isfinite(mv)):
            continue
        ev = float("nan")
        if idx_e is not None and idx_e < len(cols) and cols[idx_e] != "":
            try:
                v = float(cols[idx_e])
                if math.isfinite(v) and v >= 0.0:
                    ev = v
            except ValueError:
                pass
        band = "F146"
        if idx_b is not None and idx_b < len(cols):
            nb = normalize_roman_band(cols[idx_b])
            if nb is not None:
                band = nb
        tl, ml, el = per_band.setdefault(band, ([], [], []))
        tl.append(tv)
        ml.append(mv)
        el.append(ev)

    if not per_band:
        raise ValueError("Need at least 1 finite observation in a valid band")
    if "F146" not in per_band:
        densest = max(per_band.keys(), key=lambda b: len(per_band[b][0]))
        per_band["F146"] = per_band.pop(densest)
    if len(per_band["F146"][0]) < 1:
        raise ValueError("Need at least 1 finite F146 (or primary-band) observation")

    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for b, (tl, ml, el) in per_band.items():
        ta = np.asarray(tl, dtype=np.float64)
        ma = np.asarray(ml, dtype=np.float64)
        ea = np.asarray(el, dtype=np.float64)
        order = np.argsort(ta)
        out[b] = (ta[order], ma[order], ea[order])
    return out


def _score_and_pack_preview(
    engine: BrokerEngine,
    bands_full: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    m_base_ref: float,
    t_start: float,
    n_steps: int,
    event_type: str,
    label_hint: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Shared stateless scoring + evolution + dip/spike-preserving packing for simulator & upload."""
    cfg = engine.config
    bands_2tuple = {b: (t - t_start, m) for b, (t, m, _e) in bands_full.items()}
    days, probs_mat = engine.clf.predict_evolution(
        bands_2tuple, m_base_ref=m_base_ref, t_start=0.0, n_steps=n_steps
    )
    cls_names = engine.clf.class_names
    evolution = []
    for d_val, row in zip(days.tolist(), probs_mat.tolist()):
        if not all(math.isfinite(x) for x in row):
            continue
        p_map = {c: round(float(v), 5) for c, v in zip(cls_names, row)}
        evolution.append({
            "day": round(float(d_val), 2),
            "label": max(p_map.items(), key=lambda kv: kv[1])[0],
            "p_flat": p_map["Flat"],
            "p_pspl": p_map["PSPL"],
            "p_nonpspl": p_map["NonPSPL"],
            "p_periodic": p_map["PeriodicVar"],
            "p_lpv": p_map["LongPeriodVar"],
            "p_eruptive": p_map["Eruptive"],
            "p_micro": round(min(1.0, p_map["PSPL"] + p_map["NonPSPL"]), 5),
        })

    final_pred = engine.clf.predict(bands_2tuple, m_base_ref=m_base_ref, t_start=0.0)
    ood_flag = (
        final_pred.energy is not None
        and final_pred.energy > cfg.ood_energy_threshold
        and final_pred.probabilities.get("Flat", 0.0) < 0.65
    )

    out_bands: Dict[str, List[Dict[str, Any]]] = {}
    for b, (t, m, e) in bands_full.items():
        rel = t - t_start
        inw = (rel >= 0.0) & (rel <= 72.0)
        rel, m_w, e_w = rel[inw], m[inw], e[inw]
        if rel.size == 0:
            continue
        cap = 900 if b == "F146" else 300
        stride = max(1, math.ceil(rel.size / cap)) if rel.size > cap else 1
        idx_keep = set(range(0, rel.size, stride))
        idx_keep.add(rel.size - 1)
        if b == "F146" and rel.size > 30:
            order_m = np.argsort(m_w)
            idx_keep.update(int(i) for i in order_m[:20])
            idx_keep.update(int(i) for i in order_m[-20:])
        out_bands[b] = [
            {
                "day": round(float(rel[i]), 4),
                "mag": round(float(m_w[i]), 4),
                "mag_err": None if not np.isfinite(e_w[i]) else round(float(e_w[i]), 4),
            }
            for i in sorted(idx_keep)
        ]

    return {
        "event_type": event_type,
        "label_hint": label_hint,
        "m_base_ref": round(float(m_base_ref), 4),
        "t_start": round(float(t_start), 4),
        "params": params,
        "threshold": cfg.anomaly_threshold,
        "ood_energy_threshold": cfg.ood_energy_threshold,
        "final_label": final_pred.label,
        "final_probabilities": {k: round(v, 5) for k, v in final_pred.probabilities.items()},
        "energy_score": None if final_pred.energy is None else round(final_pred.energy, 4),
        "entropy_score": None if final_pred.entropy is None else round(final_pred.entropy, 4),
        "epistemic_std": None if final_pred.epistemic_std is None else round(final_pred.epistemic_std, 4),
        "ood_flag": bool(ood_flag),
        "evolution": evolution,
        "bands": out_bands,
    }


def create_app(engine: BrokerEngine) -> FastAPI:
    """Create the configured FastAPI application wrapping ``engine``."""
    cfg = engine.config
    compute_sem_holder: Dict[str, Any] = {"loop": None, "sem": None}

    def _compute_sem() -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if compute_sem_holder["sem"] is None or compute_sem_holder["loop"] is not loop:
            compute_sem_holder["sem"] = asyncio.Semaphore(2)
            compute_sem_holder["loop"] = loop
        return compute_sem_holder["sem"]

    def _require_admin(authorization: Optional[str]) -> None:
        if not cfg.admin_token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Admin bearer token required")
        provided = authorization[7:].strip()
        if not hmac.compare_digest(provided, cfg.admin_token):
            raise HTTPException(status_code=403, detail="Invalid admin bearer token")

    # Resolve co-hosted Rubin/LSST SQLite store beside Roman DB when using temp/in-memory DBs
    if cfg.lsst_db_path == BrokerConfig.lsst_db_path and cfg.db_path != BrokerConfig.db_path:
        resolved_lsst_db = ":memory:" if cfg.db_path == ":memory:" else str(Path(cfg.db_path).parent / "lsst_broker.db")
    else:
        resolved_lsst_db = cfg.lsst_db_path

    lsst_poll_lock_holder: Dict[str, Any] = {"loop": None, "lock": None}
    lsst_stop_event = threading.Event()

    def _lsst_poll_lock() -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if lsst_poll_lock_holder["lock"] is None or lsst_poll_lock_holder["loop"] is not loop:
            lsst_poll_lock_holder["lock"] = asyncio.Lock()
            lsst_poll_lock_holder["loop"] = loop
        return lsst_poll_lock_holder["lock"]

    lsst_router, lsst_scorer, lsst_store = build_lsst_router(
        db_path=resolved_lsst_db,
        bundle_dir=cfg.lsst_onnx_dir,
        intra_op_threads=int(cfg.intra_op_threads or 1),
        require_admin=_require_admin,
        compute_sem_getter=_compute_sem,
        poll_lock_getter=_lsst_poll_lock,
        stop_event=lsst_stop_event,
        public_url=cfg.public_url,
    )
    roman_v2_scorer = OnnxRomanV2Scorer(intra_op_threads=int(cfg.intra_op_threads or 1))

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        lsst_stop_event.clear()
        poll_task: Optional[asyncio.Task] = None
        roman_poll_task: Optional[asyncio.Task] = None
        if int(cfg.lsst_auto_poll_minutes or 0) > 0 and lsst_scorer is not None:
            live_interval_s = max(60, min(int(cfg.lsst_auto_poll_minutes) * 60, 180))
            raw_max_obj = int(os.environ.get("BINML_LSST_MAX_OBJECTS", "250000"))
            max_stored_objects = 0 if raw_max_obj <= 0 else max(500, raw_max_obj)
            bg_cat_matcher = CatalogMatcher(timeout_s=7.0, max_concurrent=3)

            async def _lsst_poll_loop() -> None:
                log = logging.getLogger("binml.lsst_poller")
                await asyncio.sleep(5.0)
                min_lsst_mjd = 60500.0
                while not lsst_stop_event.is_set():
                    next_sleep_s = live_interval_s
                    try:
                        # Runs under dedicated poll lock (NEVER holds `_compute_sem()` across network I/O!)
                        async with _lsst_poll_lock():
                            # 1. Incremental high-watermark live head check across ALL ANTARES Rubin streams
                            head_wm = await asyncio.to_thread(lsst_store.get_state, "antares_head_mjd_watermark", None)
                            res_head_a = await asyncio.to_thread(
                                poll_live_antares_lsst,
                                lsst_store,
                                lsst_scorer,
                                tags=ALL_ANTARES_LSST_TAGS,
                                per_tag=30,
                                max_total=90,
                                start_offset=0,
                                max_scan=1000,
                                sort_field="-properties.newest_alert_observation_time",
                                mjd_lo=float(head_wm) if head_wm is not None else None,
                                mjd_lo_exclusive=head_wm is not None,
                                skip_solar_system=True,
                                stop_event=lsst_stop_event,
                                skip_existing=True,
                                max_workers=4,
                            )
                            if not lsst_stop_event.is_set() and res_head_a.get("newest_mjd_seen") is not None:
                                new_wm = float(res_head_a["newest_mjd_seen"])
                                if head_wm is None or new_wm > float(head_wm):
                                    await asyncio.to_thread(lsst_store.set_state, "antares_head_mjd_watermark", new_wm)

                            # 2. Automatic Fink LSST tag stream polling (all science tags)
                            fink_scored = 0
                            if not lsst_stop_event.is_set():
                                try:
                                    res_fink = await asyncio.to_thread(
                                        poll_live_fink_lsst,
                                        lsst_store,
                                        lsst_scorer,
                                        tags=DEFAULT_FINK_LSST_TAGS,
                                        per_tag=15,
                                        max_total=30,
                                        include_fp=True,
                                        stop_event=lsst_stop_event,
                                        skip_existing=True,
                                        max_workers=3,
                                    )
                                    fink_scored = int(res_fink.get("scored", 0))
                                except Exception as exc:
                                    log.debug("Fink LSST background poll skipped: %s", exc)

                            # 3. Adaptive MJD-windowed ANTARES v2 full-stream backfill (breaks 10,000-row ES cap)
                            bf_scored = 0
                            n_stored_now = await asyncio.to_thread(lsst_store.count_alerts)
                            below_cap = (max_stored_objects == 0) or (n_stored_now < max_stored_objects)
                            if below_cap and not lsst_stop_event.is_set():
                                slice_cur = await asyncio.to_thread(lsst_store.get_state, "antares_mjd_slice_cursor", None)
                                if not isinstance(slice_cur, dict) or slice_cur.get("done"):
                                    anchor_mjd = float(res_head_a.get("newest_mjd_seen") or head_wm or 61400.0) + 0.05
                                    slice_cur = {
                                        "mjd_hi": anchor_mjd,
                                        "mjd_lo": max(min_lsst_mjd, anchor_mjd - 14.0),
                                        "offset": 0,
                                        "done": False,
                                    }
                                w_lo = float(slice_cur["mjd_lo"])
                                w_hi = float(slice_cur["mjd_hi"])
                                w_off = int(slice_cur.get("offset", 0))
                                res_bf = await asyncio.to_thread(
                                    poll_live_antares_lsst,
                                    lsst_store,
                                    lsst_scorer,
                                    tags=("rubin_all",),
                                    per_tag=60,
                                    max_total=60,
                                    start_offset=w_off,
                                    max_scan=600,
                                    sort_field="-properties.newest_alert_observation_time",
                                    mjd_lo=w_lo,
                                    mjd_hi=w_hi,
                                    skip_solar_system=True,
                                    stop_event=lsst_stop_event,
                                    skip_existing=True,
                                    max_workers=5,
                                )
                                bf_scored = int(res_bf.get("scored", 0))
                                next_off = int(res_bf.get("next_offset", w_off))
                                es_hits = res_bf.get("es_total_hits")
                                reached_end = bool(res_bf.get("reached_end", False)) or next_off >= 9800
                                if not lsst_stop_event.is_set():
                                    if es_hits is not None and int(es_hits) >= 9500 and (w_hi - w_lo) > 0.25:
                                        # Subdivide dense MJD window so Elasticsearch never truncates at 10,000
                                        new_lo = w_hi - (w_hi - w_lo) * 0.5
                                        await asyncio.to_thread(
                                            lsst_store.set_state,
                                            "antares_mjd_slice_cursor",
                                            {"mjd_hi": w_hi, "mjd_lo": new_lo, "offset": 0, "done": False},
                                        )
                                        next_sleep_s = 20
                                    elif reached_end:
                                        new_hi = w_lo
                                        if new_hi <= min_lsst_mjd + 0.01:
                                            await asyncio.to_thread(
                                                lsst_store.set_state,
                                                "antares_mjd_slice_cursor",
                                                {"mjd_hi": new_hi, "mjd_lo": min_lsst_mjd, "offset": 0, "done": True},
                                            )
                                            await asyncio.to_thread(lsst_store.set_state, "antares_backfill_phase", "live")
                                        else:
                                            win_span = max(7.0, min(14.0, w_hi - w_lo))
                                            new_lo = max(min_lsst_mjd, new_hi - win_span)
                                            await asyncio.to_thread(
                                                lsst_store.set_state,
                                                "antares_mjd_slice_cursor",
                                                {"mjd_hi": new_hi, "mjd_lo": new_lo, "offset": 0, "done": False},
                                            )
                                            await asyncio.to_thread(lsst_store.set_state, "antares_backfill_phase", "mjd_sweep")
                                            next_sleep_s = 25
                                    else:
                                        await asyncio.to_thread(
                                            lsst_store.set_state,
                                            "antares_mjd_slice_cursor",
                                            {"mjd_hi": w_hi, "mjd_lo": w_lo, "offset": next_off, "done": False},
                                        )
                                        await asyncio.to_thread(lsst_store.set_state, "antares_backfill_phase", "mjd_sweep")
                                        await asyncio.to_thread(lsst_store.set_state, "antares_backfill_offset", next_off)
                                        if bf_scored > 0 or next_off > w_off:
                                            next_sleep_s = 25

                            # 4. Stage-B background v9.1 multimodal enrichment
                            enr_upgraded = 0
                            enr_checked = 0
                            if not lsst_stop_event.is_set():
                                try:
                                    res_enr = await asyncio.to_thread(
                                        enrich_batch_sync,
                                        lsst_store,
                                        lsst_scorer,
                                        bg_cat_matcher,
                                        batch_size=20,
                                        stop_event=lsst_stop_event,
                                        max_workers=3,
                                    )
                                    enr_upgraded = int(res_enr.get("upgraded", 0))
                                    enr_checked = int(res_enr.get("checked", 0))
                                except Exception as exc:
                                    log.debug("Stage-B enrichment batch failed: %s", exc)

                        log.info(
                            "LSST sync finished: antares_head=%s fink=%s mjd_backfill=%s v91_upgraded=%s/%s total=%s (next=%ss)",
                            res_head_a.get("scored"), fink_scored, bf_scored, enr_upgraded, enr_checked,
                            await asyncio.to_thread(lsst_store.count_alerts), next_sleep_s,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        log.warning("LSST live background poll failed: %s", exc)
                    finally:
                        # Reclaim freed Python/ONNX heap pages back to Linux glibc after each poll cycle
                        try:
                            import ctypes, gc
                            gc.collect()
                            if hasattr(ctypes, "CDLL"):
                                try:
                                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                                except OSError:
                                    pass
                        except Exception:
                            pass
                    await asyncio.sleep(next_sleep_s)

            poll_task = asyncio.create_task(_lsst_poll_loop())

        if cfg.mode == "live" and cfg.live_source in ("rapid_kafka", "mast_s3") and engine.ingestor is not None:
            roman_interval_s = max(15, int(os.environ.get("BINML_ROMAN_POLL_SECONDS", "60")))

            async def _roman_poll_loop() -> None:
                log_r = logging.getLogger("binml.roman_poller")
                await asyncio.sleep(3.0)
                while not lsst_stop_event.is_set():
                    try:
                        res = await asyncio.to_thread(engine.step_live)
                        n_upd = int(res.get("n_events_updated", 0))
                        if n_upd > 0 and roman_v2_scorer.available:
                            def _score_v2_recent() -> int:
                                upgraded = 0
                                try:
                                    recent_evs, _ = engine.db.query_alerts(sort="latest", limit=min(n_upd + 10, 50))
                                    for ev in recent_evs:
                                        lc = engine.db.get_lightcurve(ev["oid"])
                                        if not lc or not lc.get("bands"):
                                            continue
                                        bands_np = {}
                                        for b_name, pts in lc["bands"].items():
                                            if isinstance(pts, dict) and pts.get("t"):
                                                bands_np[b_name] = (
                                                    np.asarray(pts["t"], dtype=np.float64),
                                                    np.asarray(pts["mag"], dtype=np.float64),
                                                    np.asarray(pts.get("err") or [0.02] * len(pts["t"]), dtype=np.float64),
                                                )
                                        if bands_np:
                                            v2_res = roman_v2_scorer.score_one(bands_np)
                                            if v2_res is not None:
                                                engine.db.upsert_roman_v2_score(ev["oid"], v2_res)
                                                upgraded += 1
                                except Exception as exc:
                                    log_r.debug("Roman v2.2 sidecar batch skipped: %s", exc)
                                return upgraded
                            await asyncio.to_thread(_score_v2_recent)
                        log_r.info(
                            "Roman live poll (%s): updated=%s points=%s",
                            cfg.live_source, res.get("n_events_updated"), res.get("n_new_points"),
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        log_r.warning("Roman live background poll failed: %s", exc)
                    finally:
                        try:
                            import ctypes, gc
                            gc.collect()
                            if hasattr(ctypes, "CDLL"):
                                try:
                                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                                except OSError:
                                    pass
                        except Exception:
                            pass
                    await asyncio.sleep(roman_interval_s)

            roman_poll_task = asyncio.create_task(_roman_poll_loop())

        try:
            yield
        finally:
            lsst_stop_event.set()
            for tsk in (poll_task, roman_poll_task):
                if tsk is not None:
                    tsk.cancel()
                    try:
                        await tsk
                    except asyncio.CancelledError:
                        pass
            # Wait briefly if a poll thread was wrapping up before closing SQLite handles
            async with _lsst_poll_lock():
                pass
            try:
                lsst_store.close()
            except Exception:
                pass
            try:
                engine.db.close()
            except Exception:
                pass

    app = FastAPI(
        title="BinML Multi-Survey Time-Domain Broker (Roman GBTDS + Vera C. Rubin / LSST)",
        description=(
            "Low-cost, zero-PyTorch ONNX multi-survey stellar & extragalactic time-domain broker "
            "co-hosting Nancy Grace Roman (GBTDS/HLTDS/HLWAS/GAS) and live Vera C. Rubin Observatory / LSST "
            "(20-class ELAsTiCC v2 + Class-99 OOD 6-band ugrizy via NOIRLab ANTARES v2 & Fink). Powered by BinML."
        ),
        version=BROKER_VERSION,
        lifespan=lifespan,
    )

    app.include_router(lsst_router)

    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # Bounded per-IP token-bucket rate limiter (max 4,096 IPs in memory -> OOM-safe on 2 GB Lightsail)
    _rate_buckets: "OrderedDict[str, List[float]]" = OrderedDict()
    _RATE_MAX_IPS = 4096
    _trusted_proxy_exact: set[str] = set()
    _trusted_proxy_nets: List[Any] = []
    for entry in str(cfg.trusted_proxy_ips or "").split(","):
        tok = entry.strip()
        if not tok:
            continue
        if "/" in tok:
            try:
                _trusted_proxy_nets.append(ipaddress.ip_network(tok, strict=False))
                continue
            except ValueError:
                pass
        _trusted_proxy_exact.add(tok)

    def _is_trusted_proxy(addr: str) -> bool:
        if addr in _trusted_proxy_exact:
            return True
        if _trusted_proxy_nets:
            try:
                ip_obj = ipaddress.ip_address(addr)
                return any(ip_obj in net for net in _trusted_proxy_nets)
            except ValueError:
                return False
        return False

    _EXPENSIVE_POST_PREFIXES = (
        "/api/v1/classify/",
        "/api/v1/simulate/",
        "/api/v1/replay/",
        "/api/v1/lsst/classify/",
        "/api/v1/lsst/simulate/",
        "/api/v1/lsst/ingest/",
        "/api/v1/lsst/refresh",
    )
    _EXPENSIVE_POST_SUFFIXES = ("/xmatch", "/vetting")
    _EXPENSIVE_GET_EXACT = {"/api/v1/alerts.csv", "/api/v1/vetting/export.csv", "/api/v1/lsst/alerts.csv"}
    _EXPENSIVE_GET_SUFFIXES = ("/periodogram",)
    _CACHEABLE_READ_PATHS = {
        "/api/v1/skymap",
        "/api/v1/feeds/alerts.atom",
        "/api/v1/snapshot/tonight-roman.json",
        "/api/v1/simulate/presets",
        "/api/v1/lsst/snapshot/tonight-lsst.json",
    }
    _CSP_HTML = (
        "default-src 'self'; "
        "script-src 'self' https://cdn.plot.ly https://aladin.cds.unistra.fr 'unsafe-eval'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://aladin.cds.unistra.fr; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data: blob: https:; "
        "connect-src 'self' https://aladin.cds.unistra.fr https://alasky.cds.unistra.fr https://alaskybis.cds.unistra.fr https:; "
        "frame-src 'self' https://antares.noirlab.edu; "
        "worker-src 'self' blob:; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'self'"
    )

    def _client_ip(request: Request) -> str:
        peer = request.client.host if request.client else "unknown"
        if cfg.trust_proxy_headers and _is_trusted_proxy(peer):
            x_real = request.headers.get("x-real-ip")
            if x_real and x_real.strip():
                return x_real.strip()
            xff = request.headers.get("x-forwarded-for")
            if xff:
                # Take rightmost hop not in trusted proxies (prevents client-controlled leftmost spoofing)
                hops = [h.strip() for h in xff.split(",") if h.strip()]
                for hop in reversed(hops):
                    if not _is_trusted_proxy(hop):
                        return hop
                if hops:
                    return hops[-1]
        return peer

    def _is_rate_limited(ip: str) -> Optional[int]:
        rpm = int(cfg.rate_limit_rpm or 0)
        if rpm <= 0:
            return None
        now = time.monotonic()
        rate = rpm / 60.0
        burst = float(max(6, min(rpm, 20)))
        entry = _rate_buckets.get(ip)
        if entry is None:
            tokens, last = burst, now
        else:
            tokens = min(burst, entry[0] + (now - entry[1]) * rate)
            last = now
            _rate_buckets.move_to_end(ip)
        if tokens < 1.0:
            _rate_buckets[ip] = [tokens, last]
            return max(1, int(math.ceil((1.0 - tokens) / max(rate, 1e-6))))
        _rate_buckets[ip] = [tokens - 1.0, last]
        while len(_rate_buckets) > _RATE_MAX_IPS:
            _rate_buckets.popitem(last=False)
        return None

    @app.middleware("http")
    async def security_and_rate_limit_middleware(request: Request, call_next):
        path = request.url.path
        if request.method == "POST":
            limit_bytes = int(cfg.max_request_bytes or 0)
            if limit_bytes > 0:
                cl = request.headers.get("content-length")
                if cl is not None:
                    try:
                        if int(cl) > limit_bytes:
                            return JSONResponse(
                                status_code=413,
                                content={"detail": f"Request payload exceeds {limit_bytes} byte limit"},
                            )
                    except ValueError:
                        return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
                else:
                    # Streaming guard for chunked Transfer-Encoding (no Content-Length)
                    raw_body = await request.body()
                    if len(raw_body) > limit_bytes:
                        return JSONResponse(
                            status_code=413,
                            content={"detail": f"Request payload exceeds {limit_bytes} byte limit"},
                        )
            if path.startswith(_EXPENSIVE_POST_PREFIXES) or path.endswith(_EXPENSIVE_POST_SUFFIXES):
                retry_after = _is_rate_limited(_client_ip(request))
                if retry_after is not None:
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Rate limit exceeded; please retry shortly."},
                        headers={"Retry-After": str(retry_after)},
                    )
        elif request.method == "GET" and (path in _EXPENSIVE_GET_EXACT or path.endswith(_EXPENSIVE_GET_SUFFIXES)):
            retry_after = _is_rate_limited(_client_ip(request))
            if retry_after is not None:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded; please retry shortly."},
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        ctype = response.headers.get("content-type", "")
        if "text/html" in ctype:
            response.headers.setdefault("Content-Security-Policy", _CSP_HTML)
        if request.method == "GET" and path in _CACHEABLE_READ_PATHS and response.status_code == 200:
            response.headers.setdefault("Cache-Control", "public, max-age=30")
        return response

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_dashboard():
        index = WEB_DIR / "index.html"
        if not index.is_file():
            return PlainTextResponse("Roman·BinML Broker API is running. Visit /docs for OpenAPI.")
        return FileResponse(str(index))

    @app.get("/api/v1/health")
    def health():
        return {"status": "ok", "utc": utc_now_iso(), "mode": cfg.mode}

    @app.get("/api/v1/ready")
    def readiness():
        db_info = engine.db.check_health()
        check_path = os.path.dirname(os.path.abspath(cfg.db_path)) if cfg.db_path != ":memory:" else "."
        disk = shutil.disk_usage(check_path)
        free_gb = round(disk.free / (1024 ** 3), 2)
        healthy = bool(db_info["db_ok"] and free_gb > 0.5)
        payload = {
            "status": "ok" if healthy else "degraded",
            "utc": utc_now_iso(),
            "mode": cfg.mode,
            "season_id": cfg.season_id,
            "db": db_info,
            "disk_free_gb": free_gb,
            "last_ingest_utc": engine.db.get_meta("last_ingest_utc") if db_info["db_ok"] else None,
        }
        return JSONResponse(content=payload, status_code=200 if healthy else 503)

    @app.get("/api/v1/status")
    def status():
        meta = engine.db.get_all_meta()
        summary = engine.db.get_summary_counts()
        return {
            "status": "ok",
            "utc": utc_now_iso(),
            "mode": cfg.mode,
            "season_id": cfg.season_id,
            "replay_enabled": cfg.mode == "replay" and engine.ingestor is not None,
            "admin_protected": bool(cfg.admin_token),
            "lsst_online": lsst_scorer is not None,
            "current_day": float(meta.get("current_day", 0.0)),
            "window_days": 72.0,
            "step_days": cfg.step_days,
            "provenance": {
                "binml_version": meta.get("binml_version"),
                "weights_name": cfg.weights,
                "weights_sha256": cfg.weights_sha256,
                "n_ensemble": getattr(engine.clf, "n_ensemble", 1),
                "backend": engine.clf.backend,
                "anomaly_threshold": cfg.anomaly_threshold,
                "microlensing_threshold": cfg.microlensing_threshold,
                "ood_energy_threshold": cfg.ood_energy_threshold,
                "faint_mag_guard": cfg.faint_mag_guard,
                "persistence_required": cfg.persistence_required,
                "min_persistence_gap_days": cfg.min_persistence_gap_days,
                "calibration_temperature": cfg.calibration_temperature,
                "replay_source": cfg.replay_source if cfg.mode == "replay" else None,
                "replay_seed": cfg.replay_seed if cfg.mode == "replay" else None,
                "last_ingest_utc": meta.get("last_ingest_utc"),
                "last_inference_ms": meta.get("last_inference_ms"),
                "last_ms_per_event": meta.get("last_ms_per_event"),
                "public_url": cfg.public_url,
                "brahmaand_url": cfg.brahmaand_url,
                "scientific_notice": (
                    "BinML provides research triage and 6-class stellar monitoring for partial Roman-like "
                    "seasons (90% purity threshold = 0.9563 + time-gated 2-update persistence + Logit Energy OOD guard). "
                    "Use to prioritise modelling and human vetting, not autonomous follow-up triggering."
                ),
            },
            "roman_timeline": ROMAN_TIMELINE,
            "counts": summary["counts"],
            "recent_runs": summary["recent_runs"],
        }

    def _validate_cone(ra: Optional[float], dec: Optional[float], radius: Optional[float]) -> None:
        cone_vals = (ra, dec, radius)
        if any(v is not None for v in cone_vals) and not all(v is not None for v in cone_vals):
            raise HTTPException(status_code=422, detail="Cone search requires all three of ra, dec, and radius")
        if all(v is not None for v in cone_vals) and not all(math.isfinite(float(v)) for v in cone_vals):
            raise HTTPException(status_code=422, detail="ra, dec, and radius must be finite")

    @app.get("/api/v1/alerts")
    def list_alerts(
        tier: Optional[str] = Query(None),
        label: Optional[str] = Query(None),
        vetting: Optional[str] = Query(None, description="ALL | UNVETTED | VETTED | FOLLOW_UP | ..."),
        min_p_nonpspl: float = Query(0.0, ge=0.0, le=1.0),
        min_p_micro: float = Query(0.0, ge=0.0, le=1.0),
        min_persistence: int = Query(0, ge=0),
        search: Optional[str] = Query(None),
        ra: Optional[float] = Query(None, ge=0.0, le=360.0),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0),
        radius: Optional[float] = Query(None, gt=0.0, le=180.0),
        sort: str = Query("priority"),
        limit: int = Query(200, ge=1, le=2000),
        offset: int = Query(0, ge=0),
        include_truth: bool = Query(False),
    ):
        _validate_cone(ra, dec, radius)
        rows, total = engine.db.query_alerts(
            tier=tier, label=label, vetting=vetting,
            min_p_nonpspl=min_p_nonpspl, min_p_micro=min_p_micro,
            min_persistence=min_persistence, search=search,
            ra_deg=ra, dec_deg=dec, radius_deg=radius,
            sort=sort, limit=limit, offset=offset,
        )
        allow_truth = include_truth and cfg.mode == "replay"
        items = [_decorate_alert(r, cfg, include_truth=allow_truth) for r in rows]
        return {
            "generated": utc_now_iso(),
            "source": "BinML Roman Broker · Galactic Bulge 6-Class Monitor",
            "survey": "Roman-GBTDS",
            "current_day": float(engine.db.get_meta("current_day", 0.0)),
            "threshold": cfg.anomaly_threshold,
            "persistence_required": cfg.persistence_required,
            "total": total,
            "count": len(items),
            "alerts": items,
            "transients": items,
        }

    @app.get("/api/v1/alerts.csv")
    def export_alerts_csv(
        tier: Optional[str] = Query("ALERTS"),
        label: Optional[str] = Query(None),
        vetting: Optional[str] = Query(None),
        min_p_nonpspl: float = Query(0.0, ge=0.0, le=1.0),
        min_p_micro: float = Query(0.0, ge=0.0, le=1.0),
        search: Optional[str] = Query(None),
        ra: Optional[float] = Query(None, ge=0.0, le=360.0),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0),
        radius: Optional[float] = Query(None, gt=0.0, le=180.0),
        sort: str = Query("priority"),
        limit: int = Query(5000, ge=1, le=20000),
    ):
        _validate_cone(ra, dec, radius)
        rows, _ = engine.db.query_alerts(
            tier=tier, label=label, vetting=vetting,
            min_p_nonpspl=min_p_nonpspl, min_p_micro=min_p_micro,
            search=search, ra_deg=ra, dec_deg=dec, radius_deg=radius,
            sort=sort, limit=limit,
        )
        cols = [
            "oid", "ra_deg", "dec_deg", "galactic_l", "galactic_b", "field",
            "m_base_ref", "baseline_source", "ndet", "latest_label", "alert_tier",
            "p_nonpspl", "p_pspl", "p_micro", "delta_p_nonpspl", "persistence_nonpspl",
            "p_flat", "p_periodic", "p_lpv", "p_eruptive",
            "energy_score", "ood_flag", "xmatch_summary", "human_disposition",
        ]

        def _stream_csv() -> Iterator[str]:
            yield f"# Roman-BinML Alert Export ({utc_now_iso()})\n"
            yield f"# weights={_clean_comment(cfg.weights)} sha256={cfg.weights_sha256} threshold={cfg.anomaly_threshold:.6f} persistence={cfg.persistence_required}\n"
            yield f"# season_day={float(engine.db.get_meta('current_day', 0.0)):.2f}\n"
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            yield buf.getvalue()
            for r in rows:
                buf.seek(0); buf.truncate(0)
                w.writerow(_sanitize_csv_row(r, cols))
                yield buf.getvalue()

        return StreamingResponse(
            _stream_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=roman_binml_alerts.csv"},
        )

    @app.get("/api/v1/feeds/alerts.atom")
    def alerts_atom_feed(
        tier: Optional[str] = Query("ALERTS"),
        min_p_nonpspl: float = Query(0.0, ge=0.0, le=1.0),
        ra: Optional[float] = Query(None, ge=0.0, le=360.0),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0),
        radius: Optional[float] = Query(None, gt=0.0, le=30.0),
        limit: int = Query(50, ge=1, le=200),
    ):
        """Native Atom/RSS subscription feed honoring active broker filters."""
        _validate_cone(ra, dec, radius)
        rows, _ = engine.db.query_alerts(
            tier=tier, min_p_nonpspl=min_p_nonpspl,
            ra_deg=ra, dec_deg=dec, radius_deg=radius,
            sort="priority", limit=limit,
        )
        base_url = cfg.public_url.rstrip("/")
        feed = ET.Element("feed", xmlns="http://www.w3.org/2005/Atom")
        safe_tier = _clean_xml_text((tier or "ALL")[:32])
        ET.SubElement(feed, "title").text = f"Roman·BinML Galactic Bulge Alerts ({safe_tier})"
        ET.SubElement(feed, "id").text = f"{base_url}/api/v1/feeds/alerts.atom"
        ET.SubElement(feed, "updated").text = utc_now_iso()
        ET.SubElement(feed, "link", href=f"{base_url}/", rel="alternate")
        for r in rows:
            entry = ET.SubElement(feed, "entry")
            q_oid = quote(str(r["oid"]), safe="")
            ET.SubElement(entry, "id").text = f"{base_url}/?oid={q_oid}"
            ET.SubElement(entry, "title").text = _clean_xml_text(
                f"[{r['alert_tier']}] {r['oid']} — {r['latest_label']} "
                f"(P_anom={r['p_nonpspl']:.3f}, P_micro={r['p_micro']:.3f})"
            )
            ET.SubElement(entry, "link", href=f"{base_url}/?oid={q_oid}")
            ET.SubElement(entry, "updated").text = _clean_xml_text(r["updated_utc"])
            ET.SubElement(entry, "summary").text = _clean_xml_text(
                f"Field {r['field']} | RA={r['ra_deg']:.5f}, Dec={r['dec_deg']:.5f} "
                f"(l={r['galactic_l']:.2f}, b={r['galactic_b']:.2f}) | "
                f"m_base={r['m_base_ref']:.2f} ({r['baseline_source']}) | "
                f"ΔP={r['delta_p_nonpspl']:+.3f} | Persist={r['persistence_nonpspl']} | "
                f"XMatch={r['xmatch_summary']}"
            )
        xml_bytes = ET.tostring(feed, encoding="utf-8", xml_declaration=True)
        return Response(content=xml_bytes, media_type="application/atom+xml; charset=utf-8")

    @app.get("/api/v1/snapshot/tonight-roman.json")
    def brahmaand_snapshot(limit: int = Query(500, ge=1, le=2000)):
        rows, total = engine.db.query_alerts(tier="ALERTS", sort="priority", limit=limit)
        if not rows:
            rows, total = engine.db.query_alerts(tier="ALL", sort="priority", limit=min(limit, 100))
        transients = []
        for r in rows:
            d = _decorate_alert(r, cfg, include_truth=False)
            transients.append({
                "oid": d["oid"], "ra": d["ra"], "dec": d["dec"],
                "firstmjd": d["firstmjd"], "lastmjd": d["lastmjd"], "ndet": d["ndet"],
                "cls": d["cls"], "probability": d["probability"],
                "classifier": d["classifier"], "classifierVersion": d["classifierVersion"],
                "survey": "roman", "tags": d["tags"],
                "p_nonpspl": round(float(d["p_nonpspl"]), 6),
                "p_micro": round(float(d["p_micro"]), 6),
                "alert_tier": d["alert_tier"],
            })
        return {
            "generated": utc_now_iso(),
            "source": "BinML Roman Broker · Roman GBTDS 6-Class Stellar Monitor",
            "survey": "Roman-GBTDS",
            "romanCount": len(transients),
            "note": (
                f"BinML {cfg.weights} (threshold={cfg.anomaly_threshold:.4f}, "
                f"persistence={cfg.persistence_required}x{cfg.min_persistence_gap_days}d). "
                f"Season day {float(engine.db.get_meta('current_day', 0.0)):.1f}/72.0."
            ),
            "count": len(transients),
            "total": total,
            "transients": transients,
        }

    @app.get("/api/v1/skymap")
    def skymap(max_stars: int = Query(3000, ge=100, le=5000)):
        data = engine.db.get_skymap(max_stars=max_stars)
        return {
            "current_day": float(engine.db.get_meta("current_day", 0.0)),
            "threshold": cfg.anomaly_threshold,
            "total": data["total"],
            "stars": data["stars"],
            "background_grid": data["background_grid"],
        }

    @app.get("/api/v1/alerts/{oid}")
    def get_alert_detail(oid: str, include_truth: bool = Query(False)):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        allow_truth = include_truth and cfg.mode == "replay"
        return {
            "event": _decorate_alert(ev, cfg, include_truth=allow_truth),
            "probabilities": _class_probs_list(ev, cfg),
            "v2_score": engine.db.get_roman_v2_score(oid),
            "evolution": engine.db.get_prob_history(oid),
            "catalogs": engine.db.get_catalog_matches(oid),
            "vetting": engine.db.get_vetting_records(oid, limit=25),
            "brahmaand_deep_link": (
                f"{cfg.brahmaand_url.rstrip('/')}/?ra={ev['ra_deg']:.6f}&dec={ev['dec_deg']:.6f}&fov=0.12&mode=pro"
            ),
        }

    @app.get("/api/v1/alerts/{oid}/lightcurve")
    def get_lightcurve(oid: str, max_points: int = Query(1200, ge=50, le=5000)):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        bands = engine.db.get_lightcurve(oid, max_points_per_band=max_points)
        t_start_mjd = float(ev["t_start_bjd"]) - 2400000.5
        points = []
        for band, pts in bands.items():
            fid = BAND_TO_FID.get(band, 7)
            for p in pts:
                pt: Dict[str, Any] = {
                    "mjd": p["mjd"],
                    "day": round(p["mjd"] - t_start_mjd, 4),
                    "mag": p["mag"],
                    "fid": fid,
                    "band": band,
                }
                if p["mag_err"] is not None:
                    pt["magErr"] = p["mag_err"]
                points.append(pt)
        points.sort(key=lambda x: x["mjd"])
        return {
            "oid": oid,
            "m_base_ref": ev["m_base_ref"],
            "baseline_source": ev["baseline_source"],
            "t_start_mjd": round(t_start_mjd, 6),
            "points": points,
            "limits": [],
            "drb": 1.0,
            "rb": 1.0,
            "bands": bands,
        }

    @app.get("/api/v1/alerts/{oid}/periodogram")
    async def get_event_periodogram(
        oid: str,
        band: str = Query("F146"),
        p_min: float = Query(0.08, gt=0.02, le=30.0),
        p_max: float = Query(36.0, gt=0.1, le=72.0),
    ):
        if p_min >= p_max:
            raise HTTPException(status_code=422, detail="p_min must be strictly less than p_max")
        ev = await asyncio.to_thread(engine.db.get_event, oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        bands = await asyncio.to_thread(engine.db.get_lightcurve, oid, 2500)
        pts = bands.get(band) or bands.get("F146") or []
        if len(pts) < 12:
            return {"oid": oid, "band": band, "n_points": len(pts), "periods": [], "powers": [], "peaks": [], "best_period": None}
        t_start_mjd = float(ev["t_start_bjd"]) - 2400000.5
        t_arr = np.array([p["mjd"] - t_start_mjd for p in pts], dtype=np.float64)
        m_arr = np.array([p["mag"] for p in pts], dtype=np.float64)
        e_arr = np.array([np.nan if p["mag_err"] is None else p["mag_err"] for p in pts], dtype=np.float64)
        async with _compute_sem():
            res = await asyncio.to_thread(generalized_lomb_scargle, t_arr, m_arr, e_arr, p_min, p_max)
        res["oid"] = oid
        res["band"] = band
        return res

    @app.post("/api/v1/simulate/periodogram")
    async def run_custom_periodogram(req: PeriodogramRequest):
        if req.p_min >= req.p_max:
            raise HTTPException(status_code=422, detail="p_min must be strictly less than p_max")
        if len(req.time_days) != len(req.mag) or len(req.time_days) > 10_000:
            raise HTTPException(status_code=422, detail="time_days and mag must have equal length (<= 10000)")
        if req.mag_err is not None and len(req.mag_err) != len(req.time_days):
            raise HTTPException(status_code=422, detail="mag_err must have the same length as time_days")
        async with _compute_sem():
            def _run():
                t_arr = np.asarray(req.time_days, dtype=np.float64)
                m_arr = np.asarray(req.mag, dtype=np.float64)
                e_arr = None if req.mag_err is None else np.array([np.nan if x is None else float(x) for x in req.mag_err], dtype=np.float64)
                return generalized_lomb_scargle(t_arr, m_arr, e_arr, req.p_min, req.p_max)
            return await asyncio.to_thread(_run)

    @app.get("/api/v1/alerts/{oid}/probabilities")
    def get_probabilities(oid: str, format: str = Query("full")):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        classes = _class_probs_list(ev, cfg)
        if format == "brahmaand":
            return classes
        return {
            "oid": oid,
            "threshold": cfg.anomaly_threshold,
            "energy_score": ev.get("energy_score"),
            "entropy_score": ev.get("entropy_score"),
            "ood_flag": ev.get("ood_flag", False),
            "classes": classes,
            "evolution": engine.db.get_prob_history(oid),
        }

    @app.get("/api/v1/alerts/{oid}/catalogs")
    def get_catalogs(oid: str):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        return {
            "oid": oid,
            "ra_deg": ev["ra_deg"],
            "dec_deg": ev["dec_deg"],
            "summary": ev["xmatch_summary"],
            "matches": engine.db.get_catalog_matches(oid),
        }

    @app.post("/api/v1/alerts/{oid}/xmatch")
    async def run_catalog_xmatch(
        oid: str,
        force: bool = Query(False),
        authorization: Optional[str] = Header(default=None),
    ):
        # Always require admin token for ?force=true (prevents unauthenticated TAP flooding in replay mode)
        if cfg.mode == "live" or force:
            _require_admin(authorization)
        ev = await asyncio.to_thread(engine.db.get_event, oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        cached = await asyncio.to_thread(engine.db.get_catalog_matches, oid)
        has_error = any(m.get("status") == "error" for m in cached)
        allow_refetch = (not cached) or has_error or force
        if cached and not allow_refetch:
            return {"oid": oid, "cached": True, "summary": ev["xmatch_summary"], "matches": cached}
        matches, summary = await engine.matcher.crossmatch_all(ev["ra_deg"], ev["dec_deg"])
        await asyncio.to_thread(engine.db.save_catalog_matches, oid, matches, summary)
        stored = await asyncio.to_thread(engine.db.get_catalog_matches, oid)
        return {"oid": oid, "cached": False, "summary": summary, "matches": stored}

    # -- Collaborator Vetting Log ---------------------------------------------------------
    @app.get("/api/v1/alerts/{oid}/vetting")
    def get_event_vetting(oid: str):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        return {"oid": oid, "human_disposition": ev.get("human_disposition", ""), "records": engine.db.get_vetting_records(oid)}

    @app.post("/api/v1/alerts/{oid}/vetting")
    def submit_vetting(
        oid: str,
        req: VettingRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        _require_admin(authorization)
        disp = req.disposition.strip().upper()
        if disp not in VALID_DISPOSITIONS:
            raise HTTPException(status_code=422, detail=f"Invalid disposition {disp!r}; choose from {sorted(VALID_DISPOSITIONS)}")
        try:
            rec = engine.db.add_vetting_record(
                oid=oid,
                reviewer=req.reviewer.strip() or "observer",
                disposition=disp,
                note=req.note.strip(),
                weights_sha256=cfg.weights_sha256,
            )
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        return {"saved": True, "record": rec, "records": engine.db.get_vetting_records(oid, limit=25)}

    @app.get("/api/v1/vetting/export.csv")
    def export_vetting_csv():
        records = engine.db.get_vetting_records(oid=None, limit=10_000)
        cols = [
            "vet_id", "created_utc", "oid", "reviewer", "disposition", "note",
            "ra_deg", "dec_deg", "field", "m_base_ref", "alert_tier",
            "label_at_vet", "p_nonpspl_at_vet", "p_micro_at_vet", "weights_sha256",
        ]

        def _gen() -> Iterator[str]:
            yield f"# Roman-BinML Collaborator Vetting Log ({utc_now_iso()})\n"
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            yield buf.getvalue()
            for r in records:
                buf.seek(0); buf.truncate(0)
                w.writerow(_sanitize_csv_row(r, cols))
                yield buf.getvalue()

        return StreamingResponse(
            _gen(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=roman_binml_vetting_log.csv"},
        )

    @app.get("/api/v1/alerts/{oid}/export.csv")
    def export_event_csv(oid: str):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        bands = engine.db.get_lightcurve(oid)
        t_start_mjd = float(ev["t_start_bjd"]) - 2400000.5
        safe_oid = "".join(c for c in oid if c.isalnum() or c in ("-", "_")) or "event"

        def _gen() -> Iterator[str]:
            yield f"# Roman-BinML Event Photometry Export ({utc_now_iso()})\n"
            yield f"# oid={_clean_comment(oid)} ra_deg={ev['ra_deg']:.6f} dec_deg={ev['dec_deg']:.6f} field={_clean_comment(ev['field'])}\n"
            yield f"# m_base_ref={ev['m_base_ref']:.4f} baseline_source={_clean_comment(ev['baseline_source'])} t_start_mjd={t_start_mjd:.6f}\n"
            yield f"# label={_clean_comment(ev['latest_label'])} alert_tier={_clean_comment(ev['alert_tier'])} p_nonpspl={ev['p_nonpspl']:.5f} p_micro={ev['p_micro']:.5f}\n"
            yield f"# weights={_clean_comment(cfg.weights)} sha256={cfg.weights_sha256}\n"
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["band", "mjd", "day_since_season_start", "mag", "mag_err"])
            yield buf.getvalue()
            for band, pts in bands.items():
                for p in pts:
                    buf.seek(0); buf.truncate(0)
                    w.writerow([band, p["mjd"], round(p["mjd"] - t_start_mjd, 5), p["mag"], p["mag_err"]])
                    yield buf.getvalue()

        return StreamingResponse(
            _gen(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={safe_oid}_lightcurve.csv"},
        )

    # -- Replay Controls (Admin-token guarded if BINML_ADMIN_TOKEN set) -------------------
    @app.post("/api/v1/replay/step")
    def replay_step(
        step_days: Optional[float] = Query(None, gt=0.0, le=36.0),
        authorization: Optional[str] = Header(default=None),
    ):
        _require_admin(authorization)
        if cfg.mode != "replay" or engine.ingestor is None:
            raise HTTPException(status_code=403, detail="Replay controls are disabled in live mode")
        return engine.step_replay(step_days=step_days)

    @app.post("/api/v1/replay/reset")
    def replay_reset(
        bootstrap_days: float = Query(16.0, ge=0.0, le=72.0),
        authorization: Optional[str] = Header(default=None),
    ):
        _require_admin(authorization)
        if cfg.mode != "replay" or engine.ingestor is None:
            raise HTTPException(status_code=403, detail="Replay controls are disabled in live mode")
        return engine.reset_replay(bootstrap_days=bootstrap_days)

    # -- Event Simulator Lab & Custom CSV Classifier --------------------------------------
    @app.get("/api/v1/simulate/presets")
    def list_simulation_presets():
        return {"presets": EVENT_PRESETS}

    @app.post("/api/v1/simulate/preview")
    async def simulate_preview(req: SimulateRequest):
        if req.event_type not in EVENT_PRESETS:
            raise HTTPException(status_code=422, detail=f"Unknown event_type {req.event_type!r}")
        async with _compute_sem():
            try:
                sim_ev = await asyncio.to_thread(simulate_event, req.event_type, req.params, req.seed)
                return await asyncio.to_thread(
                    _score_and_pack_preview,
                    engine, sim_ev.bands, sim_ev.m_base_ref, 0.0,
                    req.n_steps, sim_ev.event_type, sim_ev.label_hint, sim_ev.params,
                )
            except (ValueError, TypeError) as exc:
                raise HTTPException(status_code=422, detail=f"Invalid simulation parameters: {exc}")

    @app.post("/api/v1/classify/upload")
    async def classify_uploaded_lightcurve(req: UploadLightcurveRequest):
        """Stateless drag-and-drop CSV/TSV/ASCII light-curve classification + 72d evolution."""
        async with _compute_sem():
            def _parse_and_score():
                bands_full = _parse_uploaded_lightcurve(req.text)
                t146, m146, _ = bands_full["F146"]
                t_start = float(req.t_start) if (req.t_start is not None and math.isfinite(req.t_start)) else float(t146.min())
                if req.m_base_ref is not None and math.isfinite(req.m_base_ref):
                    m_base = float(req.m_base_ref)
                else:
                    m_base = float(np.percentile(m146, 65))
                return _score_and_pack_preview(
                    engine, bands_full, m_base, t_start,
                    req.n_steps, "uploaded_csv", f"Uploaded ({_clean_comment(req.filename)})",
                    {"filename": req.filename, "m_base_ref": round(m_base, 4), "t_start": round(t_start, 4)},
                )

            try:
                return await asyncio.to_thread(_parse_and_score)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc))

    # -- Universal Survey-Agnostic Roman & Multi-Survey Alert Classifiers ----------------
    def _validate_packet_list_bounds(packet: Dict[str, Any], max_rows: int = 5000) -> None:
        for k in ("sources", "forced_sources", "diaSources", "dia_sources", "forcedSources", "prvDiaSources", "prv_candidates", "photometry", "alerts", "timeseries"):
            v = packet.get(k)
            if isinstance(v, list) and len(v) > max_rows:
                raise HTTPException(status_code=422, detail=f"Packet list {k!r} exceeds {max_rows} row safety limit")

    def _classify_roman_packet_sync(
        packet: Dict[str, Any],
        season_start_mjd: Optional[float] = None,
        save: bool = False,
    ) -> Dict[str, Any]:
        _validate_packet_list_bounds(packet)
        try:
            chunk = parse_rapid_alert_packet(packet, season_start_mjd=season_start_mjd)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid Roman alert packet: {exc}")
        if chunk is None:
            raise HTTPException(
                status_code=422,
                detail="Invalid Roman alert packet: need objectId, ra/dec, and >=1 finite Roman WFI photometry row (F062..F213)",
            )
        try:
            bands_2tuple = {b: (t - chunk.t_start_mjd, m) for b, (t, m, _e) in chunk.bands.items()}
            pred = engine.clf.predict(bands_2tuple, m_base_ref=chunk.m_base_ref, t_start=0.0)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=f"Roman alert scoring failed: {exc}")
        p_flat = float(pred.probabilities.get("Flat", 0.0))
        p_nonpspl = float(pred.probabilities.get("NonPSPL", 0.0))
        p_pspl = float(pred.probabilities.get("PSPL", 0.0))
        ood_flag = bool(
            pred.energy is not None
            and pred.energy > cfg.ood_energy_threshold
            and p_flat < 0.65
        )
        if save:
            all_t = np.concatenate([t for t, _m, _e in chunk.bands.values()])
            d_lo = max(0.0, float(all_t.min() - chunk.t_start_mjd))
            d_hi = max(d_lo + 0.01, float(all_t.max() - chunk.t_start_mjd))
            engine.ingest_chunks([chunk], day_lo=d_lo, day_hi=d_hi, source_name="roman_live_api", advance_clock=False)
        return {
            "survey": "roman",
            "oid": chunk.oid,
            "field": chunk.field,
            "ra_deg": round(chunk.ra_deg, 6),
            "dec_deg": round(chunk.dec_deg, 6),
            "t_start_mjd": round(chunk.t_start_mjd, 5),
            "m_base_ref": round(chunk.m_base_ref, 4),
            "baseline_source": chunk.baseline_source,
            "bands_used": sorted(chunk.bands.keys()),
            "n_obs": int(sum(t.size for t, _m, _e in chunk.bands.values())),
            "label": pred.label,
            "probabilities": {k: round(float(v), 5) for k, v in pred.probabilities.items()},
            "p_nonpspl": round(p_nonpspl, 5),
            "p_micro": round(min(1.0, p_pspl + p_nonpspl), 5),
            "energy_score": None if pred.energy is None else round(float(pred.energy), 4),
            "entropy_score": None if pred.entropy is None else round(float(pred.entropy), 4),
            "ood_flag": ood_flag,
            "saved": bool(save),
        }

    def _detect_alert_survey(packet: Dict[str, Any], explicit_survey: Optional[str]) -> str:
        if explicit_survey is not None and str(explicit_survey).strip() != "":
            s = str(explicit_survey).strip().lower()
            if s in ("lsst", "rubin", "rubin/lsst", "vera-rubin") or s.startswith(("lsst", "rubin")):
                return "lsst"
            if s in ("roman", "wfi", "gbtds", "hltds", "hlwas", "gas", "rapid") or s.startswith("roman"):
                return "roman"
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported survey {explicit_survey!r}; expected 'lsst'/'rubin' or 'roman'/'gbtds'/'hltds'/'hlwas'/'gas'",
            )
        # Check explicit survey key inside packet
        pk_s = str(packet.get("survey") or "").strip().lower()
        if pk_s in ("lsst", "rubin") or pk_s.startswith(("lsst", "rubin")):
            return "lsst"
        if pk_s in ("roman", "wfi", "gbtds", "hltds", "hlwas", "gas", "rapid") or pk_s.startswith("roman"):
            return "roman"

        # Inspect filter names across any photometry container (prefer unambiguous Roman WFI vs LSST bands first!)
        unambig_lsst = {"u", "g", "i", "lsstu", "lsstg", "lsstr", "lssti", "lsstz", "lssty"}
        ambig_lsst = {"r", "z", "y"}
        unambig_roman = {
            "F062", "R062", "062", "F087", "Z087", "087", "F106", "Y106", "106",
            "F129", "J129", "J", "129", "F146", "W146", "W", "146",
            "F158", "H158", "H", "158", "F184", "184", "F213", "K213", "K", "213",
        }
        rows: List[Tuple[str, Dict[str, Any]]] = []
        for k in ("sources", "diaSources", "dia_sources", "prvDiaSources", "photometry", "prv_candidates", "alerts", "timeseries"):
            v = packet.get(k)
            if isinstance(v, list):
                rows.extend((k, x) for x in v[:50] if isinstance(x, dict))
        for k in ("diaSource", "candidate"):
            v = packet.get(k)
            if isinstance(v, dict):
                rows.append((k, v))

        saw_lsst_unambig = False
        saw_lsst_ambig = False
        saw_roman_upper_ambig = False
        for src_k, row in rows:
            p = row.get("properties") if isinstance(row.get("properties"), dict) else row
            raw_b = (
                p.get("r:band") or p.get("lsst_diaSource_band") or p.get("band")
                or p.get("filter") or p.get("filterName") or p.get("ant_passband")
                or p.get("passband") or p.get("fid")
            )
            if raw_b is None:
                continue
            raw_s = str(raw_b).strip()
            up_s = raw_s.upper()
            up_clean = up_s[5:].lstrip("_- ") if up_s.startswith("ROMAN") else up_s
            if up_clean in unambig_roman or up_s.startswith("ROMAN"):
                return "roman"
            lo_s = raw_s.lower()
            if lo_s in unambig_lsst:
                saw_lsst_unambig = True
            elif lo_s in ambig_lsst:
                if raw_s in ("R", "Z", "Y") and src_k in ("photometry", "candidate", "prv_candidates"):
                    saw_roman_upper_ambig = True
                else:
                    saw_lsst_ambig = True

        if saw_lsst_unambig:
            return "lsst"
        if saw_roman_upper_ambig and not saw_lsst_ambig:
            return "roman"
        if saw_lsst_ambig:
            return "lsst"
        if any(k in packet for k in ("sources", "diaSources", "dia_sources", "alerts", "timeseries", "locus_id")):
            return "lsst"
        return "roman"

    @app.post("/api/v1/classify/roman")
    async def classify_roman_alert(
        req: RomanAlertRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        """Classify ANY Roman Space Telescope alert packet (GBTDS, HLTDS, HLWAS, GAS, Commissioning)."""
        if req.save:
            _require_admin(authorization)
        async with _compute_sem():
            return await asyncio.to_thread(_classify_roman_packet_sync, req.packet, req.season_start_mjd, req.save)

    @app.post("/api/v1/classify/alert")
    async def classify_universal_alert(
        req: UniversalAlertRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        """Universal survey-agnostic alert endpoint: auto-routes ANY Rubin/LSST OR Roman alert packet."""
        if req.save:
            _require_admin(authorization)
        survey = _detect_alert_survey(req.packet, req.survey)
        if survey == "roman":
            async with _compute_sem():
                return await asyncio.to_thread(_classify_roman_packet_sync, req.packet, None, req.save)

        if lsst_scorer is None:
            raise HTTPException(status_code=503, detail="BinML-LSST ONNX bundle not loaded")
        async with _compute_sem():
            def _run_lsst():
                from pipeline.lsst.broker_adapter import from_antares_locus, from_fink_alert, from_fink_lsst_api, from_lsst_dia_packet
                from pipeline.lsst.features_lsst_v2 import from_fink_lsst_api_v2

                pkt = req.packet
                _validate_packet_list_bounds(pkt)
                live_meta: Optional[Dict[str, Any]] = None
                raw_phot: Optional[Dict[str, Any]] = None
                try:
                    if isinstance(pkt.get("sources"), list):
                        adapter = from_fink_lsst_api_v2 if lsst_scorer.is_v2 else from_fink_lsst_api
                        tok = adapter(
                            pkt["sources"],
                            fp_rows=pkt.get("forced_sources") or [],
                            object_row=pkt.get("dia_object"),
                            horizon_days=req.horizon_days,
                            include_metadata=True,
                        )
                        live_meta = tok.get("live_meta")
                        raw_phot = tok.get("raw_photometry")
                    elif isinstance(pkt.get("alerts"), list) or isinstance(pkt.get("timeseries"), list):
                        tok = None
                        if isinstance(pkt.get("alerts"), list):
                            from .ingest.antares_lsst import tokenize_antares_v2_lsst_locus
                            cand_tok = tokenize_antares_v2_lsst_locus(
                                pkt,
                                pkt["alerts"],
                                pkt.get("catalog_matches") or (),
                                use_v2_meta=bool(lsst_scorer.is_v2),
                                horizon_days=req.horizon_days,
                            )
                            if int(cand_tok.get("n_valid", 0)) > 0:
                                tok = cand_tok
                                live_meta = cand_tok.get("live_meta")
                                raw_phot = cand_tok.get("raw_photometry")
                        if tok is None:
                            tok = _adapt_tok_meta_for_scorer(from_antares_locus(pkt, horizon_days=req.horizon_days), lsst_scorer)
                    elif isinstance(pkt.get("diaSources"), list) or isinstance(pkt.get("dia_sources"), list):
                        ds = pkt.get("diaSources") if isinstance(pkt.get("diaSources"), list) else pkt.get("dia_sources")
                        tok = _adapt_tok_meta_for_scorer(
                            from_lsst_dia_packet(
                                ds,
                                forced_sources=pkt.get("forcedSources") or pkt.get("forced_sources") or pkt.get("prvDiaForcedSources"),
                                dia_object=pkt.get("diaObject") or pkt.get("dia_object"),
                                flux_in_nJy=bool(pkt.get("flux_in_nJy", True)),
                                horizon_days=req.horizon_days,
                            ),
                            lsst_scorer,
                        )
                    else:
                        tok = _adapt_tok_meta_for_scorer(from_fink_alert(pkt, horizon_days=req.horizon_days), lsst_scorer)
                except (ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid Rubin/LSST alert packet: {exc}")
                if int(tok.get("n_valid", 0)) == 0:
                    raise HTTPException(status_code=422, detail="No valid Rubin/LSST ugrizy photometry rows found in packet")
                score = lsst_scorer.score_one(tok)
                did_save = False
                if req.save and live_meta is not None:
                    oid = str(live_meta.get("dia_object_id") or pkt.get("diaObjectId") or "").strip()
                    if oid:
                        lsst_store.upsert_alert(oid, score, live_meta, raw_phot, fink_tag="live_api")
                        did_save = True
                return {"survey": "lsst", "score": score, "live_meta": live_meta, "saved": did_save}

            return await asyncio.to_thread(_run_lsst)

    @app.post("/api/v1/simulate/inject")
    def simulate_inject(
        req: SimulateRequest,
        authorization: Optional[str] = Header(default=None),
    ):
        _require_admin(authorization)
        if cfg.mode != "replay" or engine.ingestor is None or not hasattr(engine.ingestor, "add_simulated_event"):
            raise HTTPException(status_code=403, detail="Live injection is only available in replay mode")
        if req.event_type not in EVENT_PRESETS:
            raise HTTPException(status_code=422, detail=f"Unknown event_type {req.event_type!r}")

        tag = req.event_type.upper()[:6]
        oid = (req.oid or f"SIM-{tag}-{abs(int(req.seed)) % 10000:04d}").strip()
        oid = "".join(c for c in oid if c.isalnum() or c in ("-", "_"))[:32] or "SIM-CUSTOM"
        safe_field = "".join(c for c in str(req.field or "GBTDS-SIM") if c.isalnum() or c in ("-", "_"))[:24] or "GBTDS-SIM"

        try:
            engine.ingestor.add_simulated_event(
                oid=oid, event_type=req.event_type,
                ra_deg=req.ra_deg, dec_deg=req.dec_deg,
                field=safe_field, params=req.params, seed=req.seed,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid simulation parameters: {exc}")
        cur_day = max(float(engine.db.get_meta("current_day", 0.0)), cfg.step_days)
        dt = cfg.step_days
        d = 0.0
        while d < cur_day - 1e-6:
            nxt = min(cur_day, d + dt)
            all_chunks = engine.ingestor.fetch_window(d, nxt)
            mine = [c for c in all_chunks if c.oid == oid]
            if mine:
                engine.ingest_chunks(mine, day_lo=d, day_hi=nxt, source_name=f"sim_lab_{req.event_type}")
            d = nxt
        ev = engine.db.get_event(oid)
        return {"injected": True, "oid": oid, "current_day": cur_day, "event": ev}

    return app
