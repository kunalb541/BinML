"""FastAPI router for Live Vera C. Rubin Observatory / LSST (`BinML-LSST` 3-seed ONNX) endpoints.

Mounted under `/api/v1/lsst/*` inside `broker/api.py`, co-hosted seamlessly alongside Roman GBTDS
in the web process. The scheduled Rubin ingestion worker shares its SQLite database.

Endpoints:
  - `GET  /api/v1/lsst/status` — ONNX ensemble provenance, benchmark metrics, live alert counts
  - `GET  /api/v1/lsst/skymap` — Compact positions and public display labels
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
from contextlib import asynccontextmanager, suppress
import asyncio
import csv
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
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
    MAX_SEQ_LEN_LSST,
    causal_mag_to_lsst_relative_flux,
    encode_lsst_metadata,
    parse_band_array,
    tokenize_lsst_lightcurve,
)
from pipeline.lsst.features_lsst_v2 import (
    encode_lsst_metadata_v2,
    from_fink_lsst_api_v2,
    map_plasticc_v1_meta8_to_v2_meta15,
    tokenize_lsst_v2_lightcurve,
)
from . import lsst_history, replay_cache, replay_queue, tns_catalog
from .lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
from .ingest.antares_lsst import (
    ANTARES_V2_API_BASE,
    DEFAULT_ANTARES_LSST_TAGS,
    fetch_antares_locus_bundle,
    fetch_antares_magnitude_lightcurve,
    find_antares_locus_by_coords,
    poll_live_antares_lsst,
    split_antares_tokens,
    tokenize_antares_v2_lsst_locus,
)
from .ingest.fink_lsst import (
    DEFAULT_FINK_LSST_TAGS,
    FINK_LSST_API_BASE,
    fetch_fink_object_lightcurve,
    poll_live_fink_lsst,
    score_fink_object_payload,
)
from . import __version__ as BROKER_VERSION
from .lsst_coverage import backfill_summary
from .stream_check import stream_summary
from .catalog_review import catalog_review, catalog_review_summary
from .rubin_stamps import RubinStamps
from .catalogs import CatalogMatcher
from .lsst_db import LSSTAlertStore
from .lsst_domain import domain_evidence
from .lsst_enrichment import enrich_single_alert_async
from .lsst_scorer import OnnxLSSTEnsembleScorer

log = logging.getLogger(__name__)
LSST_BAND_TO_FID = {"u": 1, "g": 2, "r": 3, "i": 4, "z": 5, "y": 6}
LSST_FID_TO_BAND = {v: k for k, v in LSST_BAND_TO_FID.items()}
_ALERT_SORT_PATTERN = "^(latest_mjd|n_obs|n_alerts|top_prob|ood|jsd)$"
_DASHBOARD_DESCRIPTION = (
    "Use dashboard labels and filters. Flat includes up to three valid model inputs. "
    "Stale refinements are marked Earlier score. The list and CSV add display_class and retain raw scores."
)
_ALERT_SORT_DESCRIPTION = (
    "n_alerts ranks by reported DIA detections in the available history, excluding forced photometry. "
    "n_obs ranks by valid observations in the base model sequence."
)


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


def _preview_score(scorer, token):
    """Compare an interactive v2 prediction to the same inputs without host context."""
    score = scorer.score_one(token)
    evidence = domain_evidence(score)
    result = {**score, "domain_evidence": evidence}
    if not scorer.is_v2 or not evidence["sky"]:
        return result
    # encode_lsst_metadata_v2 stores host z in 0..2 and association/photometry
    # in 8..14. Preserve dust and position (3..7) and the entire light curve.
    meta = token["meta"]
    if meta.shape != (15,) or not (meta[:3].any() or meta[8:].any()):
        return result
    clean = np.zeros_like(meta)
    clean[3:8] = meta[3:8]
    other = scorer.score_one({**token, "meta": clean})
    grouped = domain_evidence(other)["sky"]
    if not grouped:
        result["without_host"] = {"deferred": True}
    else:
        result["without_host"] = dict(
            deferred=False, top_class=other["top_class"], top_prob=other["top_prob"],
            domain=grouped["leader"], domain_changed=grouped["leader"] != evidence["sky"]["leader"],
        )
    return result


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
    # The LC CSV includes a derived magnitude only for positive detections.
    # Reuse the signed measurements and their own uncertainties, including limits.
    c_f = _pick("flux_fluxcal", "flux", "fluxcal", "psfflux", "ant_flux")
    if c_f and c_f.strip().lower() == "flux_fluxcal":
        c_e = _pick("flux_err_fluxcal")
    else:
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


def _replay_page(count: int, page: int, *, progressive: bool = False) -> Tuple[np.ndarray, Optional[int]]:
    """Show the onset and a preview through the last epoch, then fill every gap once."""
    epochs = np.arange(count)
    if count <= 72:
        first, rest = epochs, epochs[:0]
    else:
        preview = np.linspace(64, count - 1, 9, dtype=int)[1:]
        first = np.r_[epochs[:64], preview]
        rest = np.setdiff1d(epochs[64:], preview, assume_unique=True)
    if progressive and count > 120:
        # Keep the scorer's four-row batches intact, including their padding lengths.
        # Once both preview batches reach the sequence cap, either can supply a
        # quarter-history landmark without changing the effective sequence width.
        quick = preview[1::2] if preview[3] >= 383 else preview
        if page == 0:
            return np.r_[epochs[:20], quick], 1
        if page == 1:
            return np.r_[epochs[20:64], preview[::2] if len(quick) == 4 else epochs[:0]], 2
        # Twelve strips of consecutive four-epoch batches. Each round expands
        # every strip so the late season is visible without waiting for the middle.
        # The last, possibly incomplete, batch is always last.
        offset = (page - 2) * 48
        if offset >= len(rest):
            raise HTTPException(status_code=422, detail="Replay page outside history")
        rounds, tail = divmod(len(rest), 48)
        if page - 2 < rounds:
            starts = (np.arange(12) * rounds + page - 2) * 4
            chunk = rest[(starts[:, None] + np.arange(4)).ravel()]
        else:
            chunk = rest[offset:offset + tail]
        return chunk, page + 1 if offset + 48 < len(rest) else None
    if page == 0:
        return first, 1 if len(rest) else None
    start = (page - 1) * 48
    if start >= len(rest):
        raise HTTPException(status_code=422, detail="Replay page outside history")
    return rest[start:start + 48], page + 1 if start + 48 < len(rest) else None


def _replay_batch_for_epoch(count: int, epoch: int) -> np.ndarray:
    """Return the same model micro-batch that includes this epoch in the full replay."""
    for page in (0, 1):
        selected, _ = _replay_page(count, page, progressive=True)
        found = np.flatnonzero(selected == epoch)
        if found.size:
            start = int(found[0]) // 4 * 4
            return selected[start:start + 4]
    # The progressive schedule distributes whole groups of four without
    # changing the order within each group, including the final short group.
    preview, _ = _replay_page(count, 0)
    rest = np.setdiff1d(np.arange(count), preview, assume_unique=True)
    start = int(np.searchsorted(rest, epoch)) // 4 * 4
    return rest[start:start + 4]


def _prefix_keys(oid, meta, columns, ends):
    """Hash exactly the normalized measurements available at each tied epoch."""
    packed = memoryview(np.rec.fromarrays(columns)).cast("B")
    stride = len(packed) // len(columns[0])
    digest = hashlib.sha256(oid.encode() + b"\0" + meta.tobytes())
    previous = 0
    keys = []
    for end in ends:
        offset = int(end) * stride
        digest.update(packed[previous:offset])
        keys.append(digest.digest())
        previous = offset
    return keys


class _ReplayScores:
    """Bounded cache of per-prefix model outputs, private to one loaded scorer."""

    def __init__(self):
        self.rows = OrderedDict()
        self.size = 0
        self.lock = threading.Lock()

    def read(self, keys):
        now = time.monotonic()
        with self.lock:
            encoded = []
            for key in keys:
                hit = self.rows.get(key)
                if hit is None or now - hit[0] >= 12 * 3600:
                    return None
                self.rows.move_to_end(key)
                encoded.append(hit[1])
        return [json.loads(item) for item in encoded]

    def save(self, keys, rows):
        # Keep the original scores (before display rounding), no embeddings,
        # catalog reports, or measurements from later in the history.
        encoded = []
        for meta, score in rows:
            subset = {k: score[k] for k in ("top_class_sky", "top_class", "top_prob_sky",
                      "top_prob", "suppress_probabilities", "is_flat", "probs_sky_prior",
                      "probabilities") if k in score}
            if subset.get("probs_sky_prior"):
                subset.pop("probabilities", None)
            encoded.append(json.dumps([meta, subset], separators=(",", ":"), allow_nan=False).encode())
        now = time.monotonic()
        with self.lock:
            for key, entry in zip(keys, encoded):
                old = self.rows.pop(key, None)
                self.size += len(entry) - (len(old[1]) if old else 0)
                self.rows[key] = (now, entry)
            while len(self.rows) > 24000 or self.size > 16 * 1024 * 1024:
                _, (_, evicted) = self.rows.popitem(last=False)
                self.size -= len(evicted)


def _replay_milestones(points, start_mjd, end_mjd, *, sampled=False):
    from .tns_match import rubin_mjd_to_utc

    result = {
        "mode": "replay", "mjd_scale": "TAI",
        "first_obs_mjd": start_mjd, "first_obs_utc": rubin_mjd_to_utc(start_mjd),
        "latest_obs_mjd": end_mjd, "latest_obs_utc": rubin_mjd_to_utc(end_mjd),
    }
    # Only a contiguous prefix can establish the first crossing. Legacy
    # max_points requests explicitly ask for crossings on a sampled curve.
    for name, threshold in (("first_call", .50), ("high_conf", .85)):
        found = {}
        for i, point in enumerate(points):
            if not sampled and point["epoch"] != i:
                break
            if not point["is_flat"] and point["top_prob"] >= threshold:
                found = point
                break
        for suffix, field in (("mjd", "mjd"), ("utc", "utc"), ("class", "top_class"), ("prob", "top_prob")):
            result[f"{name}_{suffix}"] = found.get(field)
    return result


def _join_replay_pages(cached: List[bytes]) -> Response:
    """Combine already-computed pages without changing their scores or the cache."""
    first, *more = map(json.loads, cached)
    points = first["points"]
    for part in more:
        points.extend(part["points"])
    points.sort(key=lambda p: p["epoch"])
    first["through_page"] = more[-1]["page"]
    first["next_page"] = more[-1]["next_page"]
    ms = first["milestones"]
    first["milestones"] = _replay_milestones(points, ms["first_obs_mjd"], ms["latest_obs_mjd"])
    maxima = {}
    for point in points:
        for name, score in point["probs"].items():
            if name not in ("Flat", "Active") and score > maxima.get(name, 0):
                maxima[name] = score
    leader = points[-1]["top_class"]
    ranked = sorted(maxima, key=lambda name: (name == leader, maxima[name]), reverse=True)
    first["tracked_classes"] = ranked[:3] or ["Flat", "Active"]
    return Response(content=json.dumps(first, separators=(",", ":"), allow_nan=False),
                    media_type="application/json")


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
    @asynccontextmanager
    async def replay_lifespan(_app):
        worker = None
        if archive is not None and os.getenv("BINML_REPLAY_PREWARM") == "1":
            async def prepare_all():
                replay_cache.warming.set(True)
                await replay_queue.backfill(archive, store, _prepare_page, _join_replay_pages)

            worker = asyncio.create_task(prepare_all())
        try:
            yield
        finally:
            if worker is not None:
                worker.cancel()
                with suppress(asyncio.CancelledError):
                    await worker
            if archive is not None:
                await asyncio.to_thread(archive.close)

    router = APIRouter(prefix="/api/v1/lsst", tags=["Rubin/LSST Live Broker"], lifespan=replay_lifespan)
    store = LSSTAlertStore(db_path)
    # Enable publication separately from the writer so its shadow run stays private.
    opinion_enabled = os.getenv("BINML_LSST_SECOND_OPINION") == "1"

    def validate_agreement(requested: bool, prior: str) -> None:
        if requested and (not opinion_enabled or prior != "sky"):
            raise HTTPException(status_code=422, detail="Supernova agreement requires active second opinions and the sky prior")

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

    # The counts read every stored object. Concurrent visits share one result.
    stats_cache: List[Any] = [0., None]
    stats_lock = threading.Lock()

    def shared_stats() -> Dict[str, Any]:
        with stats_lock:
            if stats_cache[0] <= time.monotonic():
                started = time.monotonic()
                stats_cache[1] = store.summary_stats()
                took = time.monotonic() - started
                # A quick count stays live. A slow one is kept for up to 30 seconds.
                stats_cache[0] = time.monotonic() + (30 if took > .5 else 0)
            return dict(stats_cache[1])

    @router.get("/status")
    def lsst_status():
        stats = shared_stats()
        stats["backfill_audit"] = backfill_summary(store)
        stats["stream_check"] = stream_summary(store)
        stats["catalog_review"] = catalog_review_summary(store)
        stats["catalog_retries"] = store.get_state("catalog_retries", {})
        stats["tns_catalog"] = tns_catalog.catalog_status(store.db_path)
        stats["history_audit"] = store.get_state(lsst_history.SUMMARY)
        return {
            "survey": "Vera C. Rubin Observatory / LSST (6-band ugrizy)",
            "broker_version": BROKER_VERSION,
            "online": scorer is not None,
            "second_opinion_enabled": opinion_enabled,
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

    # Keep one serialized public snapshot per prior. Concurrent visits share
    # the same read, and a slow map request never locks the rest of the API.
    sky_cache: Dict[str, Tuple[float, bytes]] = {}
    sky_lock = threading.Lock()

    @router.get("/skymap")
    def lsst_skymap(prior_mode: str = Query("sky", pattern="^(sky|plasticc|balanced)$")):
        """Latest 5,000 mappable Rubin objects. IDs are strings, deferred scores are null."""
        prior = "sky" if prior_mode == "sky" else "plasticc"
        with sky_lock:
            expires, body = sky_cache.get(prior, (0., b""))
            if expires <= time.monotonic():
                body = json.dumps(
                    {"prior_mode": prior, "points": store.sky_points(prior)},
                    separators=(",", ":"), allow_nan=False,
                ).encode()
                expires = time.monotonic() + 20
                sky_cache[prior] = expires, body
        ttl = max(0, int(expires - time.monotonic()))
        return Response(body, media_type="application/json", headers={"Cache-Control": f"public, max-age={ttl}"})

    @router.get("/alerts")
    def lsst_list_alerts(
        prior_mode: str = Query("sky", pattern="^(sky|plasticc|balanced)$"),
        dashboard: bool = Query(False, description=_DASHBOARD_DESCRIPTION),
        compact: bool = Query(False, description="Only return fields used by the object queue."),
        top_class: Optional[str] = Query(None),
        domain: Optional[str] = Query(None, pattern="^(galactic|extragalactic)$"),
        prior_flip: bool = Query(False, description="Current leading class changes between Galactic and extragalactic when switching priors."),
        ood_only: bool = Query(False),
        tns_only: bool = Query(False),
        sn_only: bool = Query(False),
        sn_agreement: bool = Query(False, description="Current v9.1 sky score and second opinion both indicate a supernova."),
        uncatalogued_only: bool = Query(False),
        min_prob: Optional[float] = Query(None, ge=0.0, le=1.0),
        tag: Optional[str] = Query(None),
        search: Optional[str] = Query(None, max_length=64),
        ra: Optional[float] = Query(None, ge=-360.0, le=360.0),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0),
        radius: Optional[float] = Query(None, gt=0.0, le=45.0),
        sort: str = Query("latest_mjd", pattern=_ALERT_SORT_PATTERN, description=_ALERT_SORT_DESCRIPTION),
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        clean_search = search.strip(" \t\r\n()[].,;:") if isinstance(search, str) else None
        clean_search = clean_search or None
        validate_agreement(sn_agreement, prior_mode)
        items = store.list_alerts(
            prior_mode=prior_mode, with_opinion=opinion_enabled,
            dashboard=dashboard, compact=compact,
            top_class=top_class,
            domain=domain, prior_flip=prior_flip,
            ood_only=ood_only,
            tns_only=tns_only,
            sn_only=sn_only, sn_agreement=sn_agreement,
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
            dashboard=dashboard,
            top_class=top_class,
            domain=domain, prior_flip=prior_flip,
            ood_only=ood_only,
            tns_only=tns_only,
            sn_only=sn_only, sn_agreement=sn_agreement,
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
        dashboard: bool = Query(False, description=_DASHBOARD_DESCRIPTION),
        top_class: Optional[str] = Query(None),
        domain: Optional[str] = Query(None, pattern="^(galactic|extragalactic)$"),
        prior_flip: bool = Query(False, description="Current leading class changes between Galactic and extragalactic when switching priors."),
        ood_only: bool = Query(False),
        tns_only: bool = Query(False),
        sn_only: bool = Query(False),
        sn_agreement: bool = Query(False, description="Current v9.1 sky score and second opinion both indicate a supernova."),
        uncatalogued_only: bool = Query(False),
        min_prob: Optional[float] = Query(None, ge=0.0, le=1.0),
        tag: Optional[str] = Query(None),
        search: Optional[str] = Query(None, max_length=64),
        ra: Optional[float] = Query(None, ge=-360.0, le=360.0),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0),
        radius: Optional[float] = Query(None, gt=0.0, le=45.0),
        sort: str = Query("latest_mjd", pattern=_ALERT_SORT_PATTERN, description=_ALERT_SORT_DESCRIPTION),
        limit: int = Query(500, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        clean_search = search.strip(" \t\r\n()[].,;:") if isinstance(search, str) else None
        clean_search = clean_search or None
        validate_agreement(sn_agreement, prior_mode)
        items = store.list_alerts(
            prior_mode=prior_mode, with_opinion=opinion_enabled,
            dashboard=dashboard,
            top_class=top_class,
            domain=domain, prior_flip=prior_flip,
            ood_only=ood_only,
            tns_only=tns_only,
            sn_only=sn_only, sn_agreement=sn_agreement,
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
        cols = [
            "dia_object_id", "ra_deg", "dec_deg", "latest_mjd", "n_dia_sources", "n_forced_sources",
            "fink_tag", "tns_name", "tns_type", "simbad_otype", "vsx_type", "hostgal_photoz",
            "top_class", "top_prob", "top_class_plasticc", "top_prob_plasticc",
            "conformal_set_size", "mahalanobis_norm_score", "epistemic_jsd", "is_class99_anomaly_candidate",
        ]
        if dashboard:
            cols.extend(("n_valid_obs", "display_class", "prior_mode", "galactic_score",
                         "extragalactic_score", "domain_split", "prior_flip",
                         "display_category_prob"))
            if opinion_enabled and prior_mode == "sky":
                cols.append("second_opinion_category")

        def _gen() -> Iterator[str]:
            yield "# BinML-LSST Live Rubin Observatory Alert Export (3-seed ONNX Ensemble)\n"
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            yield buf.getvalue()
            for r in items:
                buf.seek(0); buf.truncate(0)
                if dashboard:
                    evidence = domain_evidence(r)
                    selected = evidence["sky" if prior_mode == "sky" else "balanced"]
                    r["prior_mode"] = prior_mode
                    if selected:
                        r.update(galactic_score=selected["galactic"], extragalactic_score=selected["extragalactic"],
                                 domain_split=selected["split"], prior_flip=evidence["prior_flip"])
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
        dashboard: bool = Query(False, description=_DASHBOARD_DESCRIPTION),
        top_class: Optional[str] = Query(None),
        domain: Optional[str] = Query(None, pattern="^(galactic|extragalactic)$"),
        prior_flip: bool = Query(False, description="Current leading class changes between Galactic and extragalactic when switching priors."),
        ood_only: bool = Query(False),
        tns_only: bool = Query(False),
        sn_only: bool = Query(False),
        sn_agreement: bool = Query(False, description="Current v9.1 sky score and second opinion both indicate a supernova."),
        uncatalogued_only: bool = Query(False),
        min_prob: Optional[float] = Query(None, ge=0.0, le=1.0),
        limit: int = Query(50, ge=1, le=100),
    ):
        """RFC 4287 Atom watchlist feed for live Vera C. Rubin Observatory (LSST) alerts."""
        from datetime import datetime, timezone
        from xml.sax.saxutils import escape as xml_esc
        from fastapi.responses import Response

        validate_agreement(sn_agreement, prior_mode)
        items = store.list_alerts(
            prior_mode=prior_mode, top_class=top_class, domain=domain, dashboard=dashboard, prior_flip=prior_flip,
            ood_only=ood_only, tns_only=tns_only, sn_only=sn_only, sn_agreement=sn_agreement,
            uncatalogued_only=uncatalogued_only, min_prob=min_prob,
            sort="latest_mjd", limit=limit,
        )
        base_u = public_url.rstrip("/")
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        flt_bits = []
        if sn_only: flt_bits.append("Supernovae")
        if sn_agreement: flt_bits.append("Both indicate supernova")
        if uncatalogued_only: flt_bits.append("No upstream match")
        if top_class: flt_bits.append(top_class)
        if min_prob is not None: flt_bits.append(f"P≥{int(round(min_prob * 100))}%")
        if ood_only: flt_bits.append("Class-99 OOD")
        if prior_flip: flt_bits.append("Domain changes with prior")
        feed_title = "Bramhaand Rubin/LSST Alerts" + (f" ({', '.join(flt_bits)})" if flt_bits else "")
        updated = (items[0].get("updated_at") or now_iso) if items else now_iso
        entries = []
        for ev in items:
            oid = str(ev["dia_object_id"])
            cls_v = ev["top_class_plasticc"] if prior_mode in ("plasticc", "balanced") else ev["top_class"]
            prob_v = float(ev["top_prob_plasticc"] if prior_mode in ("plasticc", "balanced") else ev["top_prob"]) * 100.0
            cset = ev.get("conformal_set_95_plasticc" if prior_mode in ("plasticc", "balanced") else "conformal_set_95") or []
            ra_s = f"{float(ev['ra_deg']):.5f}" if ev.get("ra_deg") is not None else "—"
            dec_s = f"{float(ev['dec_deg']):+.5f}" if ev.get("dec_deg") is not None else "—"
            tns_tag = f" · TNS {ev['tns_name']}" + (f" ({ev['tns_type']})" if ev.get("tns_type") else "") if ev.get("tns_name") else ""
            link_u = f"{base_u}/?view=lsst&oid={quote(oid, safe='')}"
            percent = ">99.9%" if prob_v > 99.9 else f"{prob_v:.1f}%"
            title = f"[{cls_v} {percent}] LSST {oid}{tns_tag}"
            summary = (
                f"RA={ra_s}, Dec={dec_s} · MJD {float(ev.get('latest_mjd') or 0):.2f} · "
                f"{int(ev.get('n_valid_obs') or 0)} model inputs · Nominal 95% set {{{', '.join(cset)}}}"
            )
            if cls_v != "Flat" and cls_v not in cset:
                summary += " · Top class outside the set" if cset else " · Empty prediction set"
            if ev.get("display_class") == "Flat":
                title = f"[Flat] LSST {oid}{tns_tag}"
                summary = f"RA={ra_s}, Dec={dec_s} · {ev['n_valid_obs']} model inputs · Awaiting more data"
            elif ev.get("display_class") == "Earlier score":
                title = f"[Earlier score] LSST {oid}{tns_tag}"
                summary = f"RA={ra_s}, Dec={dec_s} · New observations received since the last classification"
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

    @router.get("/tns/candidates")
    def lsst_tns_candidates(limit: int = Query(10, ge=1, le=100), offset: int = Query(0, ge=0, le=250000)):
        """Positional candidates with a stored Rubin detection before TNS receipt, newest reports first."""
        return tns_catalog.catalog_status(store.db_path, limit=limit, offset=offset)

    @router.get("/alerts/{dia_object_id}")
    def lsst_get_alert(dia_object_id: str):
        """Stored class and, only for eligible v9.1 sky scores, a separate second_opinion.

        States are waiting, not_possible (with reason), or ready with the grouped category,
        score, optional best guess and newest Fink MJD. The advisory never replaces BinML.
        """
        ev = store.get_alert(dia_object_id, with_domain=True, with_opinion=opinion_enabled)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"LSST diaObjectId {dia_object_id!r} not found")
        ev["tns_local"] = tns_catalog.local_match(store.db_path, ev)
        return ev

    @router.get("/alerts/{dia_object_id}/lightcurve")
    def lsst_get_lightcurve(dia_object_id: str, summary: bool = False):
        """Validate the stored curve. The inspector only needs the ID before loading its plot."""
        try:
            lc = store.get_lightcurve(dia_object_id)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=f"Stored light curve failed safety check: {exc}")
        if lc is None:
            raise HTTPException(status_code=404, detail=f"Light curve for {dia_object_id!r} not found")
        if summary:
            return {"dia_object_id": dia_object_id}
        return {"dia_object_id": dia_object_id, "photometry": lc}

    @router.get("/alerts/{dia_object_id}/photometry.csv")
    def lsst_export_photometry_csv(dia_object_id: str):
        """Download stored Rubin photometry with UTC in the verified conversion range."""
        from .tns_match import rubin_mjd_to_utc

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
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(dia_object_id))[:64]
        if ev["n_valid_obs"] <= 3 or ev["top_class"] == "Flat":
            label = "Flat"
        elif (ev.get("enriched_mjd") is not None and ev.get("latest_mjd") is not None
              and ev["enriched_mjd"] < ev["latest_mjd"]):
            label = "Earlier score"
        else:
            label = f"{ev['top_class']} ({ev['top_prob']})"

        def _mjd_sort_key(idx: int) -> float:
            try:
                v = float(mjds[idx])
                return v if math.isfinite(v) else 0.0
            except (TypeError, ValueError):
                return 0.0

        def _gen() -> Iterator[str]:
            yield f"# Bramhaand / BinML-LSST Photometry for diaObjectId={safe_id} RA={ev.get('ra_deg')} Dec={ev.get('dec_deg')} Class={label}\n"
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
                utc_s = rubin_mjd_to_utc(m) or ""
                b = _sanitize_csv_cell(str(bands[k]).strip().lower())
                det = bool(dets[k]) if k < len(dets) else (fe > 0 and fl >= 3.0 * fe)
                if fl > 0.0 and det:
                    mag_s = f"{27.5 - 2.5 * math.log10(fl):.4f}"
                    merr_s = f"{min(5.0, 1.0857362047581294 * fe / fl):.4f}" if fe > 0 else ""
                else:
                    mag_s, merr_s = "", ""
                yield f"{m},{utc_s},{b},{fl},{fe},{mag_s},{merr_s},{1 if det else 0}\n"

        return StreamingResponse(
            _gen(),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=lsst_{safe_id}_photometry.csv"},
        )

    # Bounded in-memory LRU caches (OOM-safe on 2 GB Lightsail) for ANTARES curves & Rubin cutout stamps
    _aux_cache_lock = threading.Lock()
    _antares_lc_cache: "OrderedDict[str, Tuple[float, Dict[str, Any]]]" = OrderedDict()
    stamps = RubinStamps()
    # Compact pages keep several long histories warm without retaining thousands
    # of nested Python probability dictionaries. Bound both bytes and page count.
    _prob_curve_cache: "OrderedDict[tuple, Tuple[float, bytes]]" = OrderedDict()
    scores = _ReplayScores()
    archive = None
    cache_dir = os.environ.get("BINML_REPLAY_CACHE_DIR")
    if cache_dir and scorer is not None:
        try:
            archive = replay_cache.ReplayArchive(cache_dir, replay_cache.scorer_key(scorer, intra_op_threads))
        except (OSError, ValueError, ImportError, TypeError, AttributeError, sqlite3.Error):
            log.warning("Persistent Rubin replay cache unavailable", exc_info=True)

    async def _prepare_page(oid, page, revision):
        response = await lsst_get_prob_curve(
            oid, page=page, revision=revision, progressive=True, max_points=None,
            focus_epoch=None, defer_timeline=not page, timeline_only=False,
        )
        return json.loads(response.body) if isinstance(response, Response) else response

    timeline_cache = OrderedDict()
    timeline_jobs = {}
    replay_bytes = 0
    replay_limit = 12 * 1024 * 1024
    _replay_jobs: Dict[tuple, asyncio.Task] = {}
    _AUX_CACHE_MAX = 96
    # A replay revision describes inputs. Cache reuse must also require the same
    # loaded scorer, even if a deployment replaces weights without changing inputs.
    replay_scope = os.urandom(16).hex()
    _AUX_CACHE_TTL_S = 1800.0
    _refresh_cooldown_state: Dict[str, float] = {"last_ts": 0.0}

    @router.get("/alerts/{dia_object_id}/prob-curve")
    async def lsst_get_prob_curve(
        dia_object_id: str,
        max_points: Optional[int] = Query(default=None, ge=3, le=20, description="Optional legacy sample size"),
        page: int = Query(default=0, ge=0),
        revision: Optional[str] = Query(default=None, max_length=64),
        focus_epoch: Optional[int] = Query(None, ge=0, description="Inspect one zero-based epoch of a progressive replay using its revision."),
        defer_timeline: bool = Query(False, description="Request the first page without waiting on ANTARES."),
        timeline_only: bool = Query(False, description="Fetch the optional TNS context for a known revision without scoring."),
        progressive: bool = Query(False, description="Fast onset and overview, then fill every epoch. Keep enabled on continuations."),
    ):
        """Replay stored epochs. Follow next_page with revision. Thresholds are retrospective."""
        from .db import angular_sep_deg
        from .ingest.antares_lsst import _exact_rubin_id
        from .tns_match import rubin_mjd_to_utc, tns_timestamp
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid dia_object_id format")
        row = None
        if archive is not None:
            row = await asyncio.to_thread(replay_queue.snapshot, store, dia_object_id)
        ev = dict(row) if row is not None else store.get_alert(dia_object_id)
        if ev is None:
            raise HTTPException(status_code=404, detail="Alert not found")
        if page and (max_points is not None or not revision):
            raise HTTPException(status_code=422, detail="Continuation requires revision and no max_points")

        if sum((focus_epoch is not None, defer_timeline, timeline_only)) > 1 or (
            (focus_epoch is not None or timeline_only) and not revision
        ) or ((focus_epoch is not None or defer_timeline or timeline_only) and (page or max_points is not None)):
            raise HTTPException(status_code=422, detail="Invalid replay context or epoch request")

        try:
            from .lsst_db import _decompress_json
            lc = _decompress_json(row["lc_blob"]) if row is not None else store.get_lightcurve(dia_object_id)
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
        point_oids = lc.get("point_dia_object_id")
        rows_lc = []
        band_ids = parse_band_array([str(b) for b in bands[:n_raw]])
        for i in range(n_raw):
            if point_oids is not None and dia_object_id.isdigit():
                if (not isinstance(point_oids, list) or i >= len(point_oids)
                        or _exact_rubin_id(point_oids[i]) != dia_object_id):
                    continue
            try:
                m_f = float(mjds[i])
                f_f = float(fluxes[i])
                e_f = float(errs[i])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(m_f) and math.isfinite(f_f) and math.isfinite(e_f)
                    and e_f > 1e-6 and band_ids[i] >= 0):
                continue
            d_b = bool(dets[i]) if i < len(dets) else (abs(f_f) >= 3.0 * e_f)
            rows_lc.append((m_f, int(band_ids[i]), f_f, e_f, d_b))
        rows_lc.sort(key=lambda x: x[0])
        if not rows_lc:
            return {"dia_object_id": dia_object_id, "tracked_classes": [], "points": []}

        mjd_a = np.asarray([r[0] for r in rows_lc], dtype=np.float64)
        band_a = np.asarray([r[1] for r in rows_lc], dtype=np.int8)
        flux_a = np.asarray([r[2] for r in rows_lc], dtype=np.float64)
        err_a = np.asarray([r[3] for r in rows_lc], dtype=np.float64)
        det_a = np.asarray([r[4] for r in rows_lc], dtype=bool)
        t0 = float(mjd_a[0])

        # A simultaneous group has one prediction. Splitting ties invents an arrival order.
        uniq_t, counts = np.unique(mjd_a, return_counts=True)
        ends = counts.cumsum()

        def _opt_finite(v: Any) -> Optional[float]:
            if v is None or isinstance(v, bool):
                return None
            try:
                fv = float(v)
                return fv if math.isfinite(fv) else None
            except (TypeError, ValueError, OverflowError):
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

        # Counts and end dates can stay constant through an upstream photometry repair.
        fingerprint = hashlib.sha256(meta_vec.tobytes())
        for column in (mjd_a, band_a, flux_a, err_a, det_a):
            fingerprint.update(column.tobytes())
        # A different ordering cannot resume a chronological cursor.
        progressive = progressive and max_points is None and len(uniq_t) > 120
        if progressive:
            fingerprint.update(b"rubin-progressive-v1")
        stamp = fingerprint.hexdigest()
        if revision is not None and revision != stamp:
            raise HTTPException(status_code=409, detail="Photometry or replay order changed. Restart the replay.")
        if focus_epoch is not None and (not progressive or focus_epoch >= len(uniq_t)):
            raise HTTPException(status_code=422, detail="Epoch outside progressive history")
        key_prefix = (dia_object_id, stamp, max_points, ev.get("fink_main_label"))
        cache_key = (*key_prefix, page, defer_timeline)
        prepared = None
        if (archive is not None and (progressive or len(uniq_t) <= 120) and max_points is None
                and not page and focus_epoch is None and not timeline_only):
            prepared = await asyncio.to_thread(archive.load, dia_object_id, stamp, uniq_t, replay_scope,
                                               defer_timeline)
            if prepared is None and not replay_cache.warming.get():
                await asyncio.to_thread(archive.promote, dia_object_id)
            if prepared is not None and (defer_timeline or
                    not str(ev.get("fink_main_label") or "").startswith("ANTARES:")):
                return Response(content=prepared, media_type="application/json")
        # Coalesce only contiguous warm pages. Never kick off speculative
        # inference, or cache an aggregate as an individual page.
        cached = []
        cursor = page
        now = time.monotonic()
        with _aux_cache_lock:
            for _ in range(40 if progressive else 1):
                if focus_epoch is not None or timeline_only or prepared is not None:
                    break
                key = (*key_prefix, cursor, defer_timeline and cursor == 0)
                hit = _prob_curve_cache.get(key)
                if hit is None or now - hit[0] >= _AUX_CACHE_TTL_S:
                    break
                _prob_curve_cache.move_to_end(key)
                cached.append(hit[1])
                cursor += 1
        if cached:
            if len(cached) == 1:
                return Response(content=cached[0], media_type="application/json")
            return await asyncio.to_thread(_join_replay_pages, cached)

        if focus_epoch is not None:
            indices = _replay_batch_for_epoch(len(uniq_t), focus_epoch)
            next_page = None
        elif max_points is None:
            indices, next_page = _replay_page(len(uniq_t), page, progressive=progressive)
        else:
            indices = np.linspace(0, len(uniq_t) - 1, min(len(uniq_t), max_points), dtype=int)
            next_page = None

        def _score_epochs(selection):
            toks = []
            meta_pts = []
            tokenize = tokenize_lsst_v2_lightcurve if sc.is_v2 else tokenize_lsst_lightcurve
            for idx in selection:
                end = int(ends[idx])
                tok = tokenize(mjd=mjd_a[:end], bands=band_a[:end], flux=flux_a[:end],
                               flux_err=err_a[:end], detected=det_a[:end], meta_vec=meta_vec)
                tok = _adapt_tok_meta_for_scorer(tok, sc)
                toks.append(tok)
                meta_pts.append((int(idx), float(uniq_t[idx]), end, int(tok["n_valid"])))

            return list(zip(meta_pts, sc.score_batch(toks)))

        def _curve_result(rows):
            meta_pts, scored = zip(*rows)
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
            for (epoch, m_end, n_o, n_model), s in zip(meta_pts, scored):
                pm = s.get("probs_sky_prior") or s.get("probabilities") or {}
                top_c = str(s.get("top_class_sky") or s.get("top_class") or "")
                top_p = float(s.get("top_prob_sky") if s.get("top_prob_sky") is not None else (s.get("top_prob") or 0.0))
                pts.append({
                    "epoch": epoch,
                    "n_model": n_model,
                    "mjd": m_end,
                    "utc": rubin_mjd_to_utc(m_end),
                    "dt_days": round(m_end - t0, 2),
                    "n_obs": n_o,
                    "top_class": top_c,
                    "top_prob": top_p,
                    "is_flat": bool(s.get("suppress_probabilities", False) or s.get("is_flat", False) or top_c == "Flat"),
                    # Carry every class on paged replays. Later leaders need earlier scores too.
                    "probs": {c: round(float(pm.get(c, 0.0)), 4)
                              for c in (pm if max_points is None else tracked)},
                })
            return {
                "dia_object_id": dia_object_id,
                "tracked_classes": tracked,
                "points": pts,
                "total_epochs": len(uniq_t),
                "revision": stamp,
                "page": page,
                "next_page": next_page,
            }

        async def _fetch_tns_timeline() -> Optional[Dict[str, Any]]:
            fink_lbl = str(ev.get("fink_main_label") or "")
            locus_id = fink_lbl[8:].strip() if fink_lbl.startswith("ANTARES:") else ""
            if not _is_safe_oid(locus_id) or ra_f is None or dec_f is None:
                return None
            try:
                async with httpx.AsyncClient(timeout=3.5, follow_redirects=False) as cli:
                    r = await cli.get(f"{ANTARES_V2_API_BASE}/loci/{quote(locus_id, safe='')}/catalog-matches")
                    if r.status_code != 200:
                        return None
                    items = r.json().get("data")
            except (httpx.HTTPError, ValueError, AttributeError):
                return None
            if not isinstance(items, list):
                return None

            # A locus can group distinct Rubin objects. Do not transfer the
            # timeline of a neighboring object or pick the first of several.
            candidate = None
            for item in items:
                if not isinstance(item, dict):
                    return None
                attrs = item.get("attributes") or {}
                if not isinstance(attrs, dict):
                    return None
                if (item.get("catalog_name") or attrs.get("catalog_name")) != "tns_public_objects":
                    continue
                if candidate is not None:
                    return None
                candidate = {**attrs, **item}
            if not candidate:
                return None
            props = candidate.get("properties")
            x, y = _opt_finite(candidate.get("ra")), _opt_finite(candidate.get("dec"))
            if (not isinstance(props, dict) or x is None or y is None
                    or not (0 <= x <= 360 and -90 <= y <= 90 and 0 <= ra_f <= 360 and -90 <= dec_f <= 90)
                    or angular_sep_deg(ra_f, dec_f, x, y) * 3600 > 1.0 + 1e-9):
                return None

            # Only time_received dates a report. Record edits have no known
            # relationship to when a spectrum or a classification arrived.
            receipt, receipt_mjd = tns_timestamp(props.get("time_received"))
            discovery, discovery_mjd = tns_timestamp(props.get("discoverydate"))
            modified, modified_mjd = tns_timestamp(props.get("lastmodified"))
            if not (receipt or discovery or modified):
                return None
            prefix = str(props.get("name_prefix") or "").strip()
            name = str(props.get("name") or "").strip()
            if prefix and name and not name.upper().startswith(prefix.upper()):
                name = f"{prefix} {name}"
            redshift = _opt_finite(props.get("redshift"))
            return {
                "name": name or None,
                "type": str(props.get("type") or "").strip() or None,
                "redshift": round(redshift, 4) if redshift not in (None, -999, -9999) else None,
                "reporting_group": str(props.get("reporting_group") or "").strip() or None,
                "added_utc": receipt, "added_mjd": receipt_mjd,
                "discovery_utc": discovery, "discovery_mjd": discovery_mjd,
                "lastmodified_utc": modified, "lastmodified_mjd": modified_mjd,
            }

        async def _timeline():
            # The optional catalog request can outlast the first model batch.
            # Share it across visitors and keep negative results briefly.
            key = (*key_prefix, ra_f, dec_f)
            with _aux_cache_lock:
                entry = timeline_cache.get(key)
                if entry and time.monotonic() < entry[0]:
                    timeline_cache.move_to_end(key)
                    return entry[1]
            job_key = (asyncio.get_running_loop(), key)
            job = timeline_jobs.get(job_key)
            if job is None:
                job = asyncio.create_task(_fetch_tns_timeline())
                timeline_jobs[job_key] = job
                job.add_done_callback(lambda _: timeline_jobs.pop(job_key, None))
            report = await asyncio.shield(job)
            with _aux_cache_lock:
                timeline_cache[key] = (time.monotonic() + (1800 if report else 60), report)
                while len(timeline_cache) > _AUX_CACHE_MAX:
                    timeline_cache.popitem(last=False)
            return report

        if prepared is not None:
            # Catalog dates are current context, never part of archived scientific points.
            response = json.loads(prepared)
            response["tns_report"] = await _timeline()
            return Response(content=json.dumps(response, separators=(",", ":"), allow_nan=False),
                            media_type="application/json")
        if timeline_only:
            return {"dia_object_id": dia_object_id, "revision": stamp, "replay_scope": replay_scope,
                    "tns_report": await _timeline()}

        # Each ONNX member scores examples independently, but sequence trimming
        # and kernel selection depend on the batch dimensions. Reuse only
        # complete groups with identical prefix inputs, batch length and width.
        keys = None
        if progressive and getattr(sc, "max_batch_size", 4) == 4:
            keys = _prefix_keys(dia_object_id, meta_vec, (mjd_a, band_a, flux_a, err_a, det_a), ends)

        def _batch_keys(batch):
            width = min(int(ends[batch[-1]]), MAX_SEQ_LEN_LSST)
            return [(keys[i], len(batch), width) for i in batch]

        def _score_missing(selection):
            if keys is None:
                return _score_epochs(selection)
            fresh, ready = [], []
            for start in range(0, len(selection), 4):
                batch = selection[start:start+4]
                hit = scores.read(_batch_keys(batch))
                if hit is None:
                    fresh.extend(batch)
                else:
                    ready.extend(hit)
            if fresh:
                new = _score_epochs(fresh)
                for start in range(0, len(fresh), 4):
                    scores.save(_batch_keys(fresh[start:start+4]), new[start:start+4])
                ready.extend(new)
            return sorted(ready, key=lambda pair: pair[0][0])

        async def _score_chunk(chunk):
            sem = compute_sem_getter()
            background = replay_cache.warming.get()
            while background and sem.locked():
                await asyncio.sleep(0.25)
            async with sem:
                if background or not progressive or len(chunk) < 8 or sem.locked():
                    return await asyncio.to_thread(_score_missing, chunk)
                # Only borrow an immediately available slot. Return it between
                # groups so foreground queries do not wait for an entire page.
                async with sem:
                    left = (np.arange(len(chunk)) // 4) % 2 == 0
                    parts = await asyncio.gather(
                        asyncio.to_thread(_score_missing, chunk[left]),
                        asyncio.to_thread(_score_missing, chunk[~left]),
                        return_exceptions=True,
                    )
                    for part in parts:
                        if isinstance(part, BaseException):
                            raise part
                    return sorted(parts[0] + parts[1], key=lambda pair: pair[0][0])

        async def _run_curve_guarded() -> Dict[str, Any]:
            rows = []
            step = 8 if progressive and page >= 2 else len(indices)
            for start in range(0, len(indices), step):
                rows.extend(await _score_chunk(indices[start:start+step]))
            return _curve_result(rows)

        # Concurrent visitors share one batch. Stop at a page boundary if the client leaves.
        job_key = (asyncio.get_running_loop(), *key_prefix, page, int(indices[0]) if focus_epoch is not None else None)
        job = _replay_jobs.get(job_key)
        if job is None:
            job = asyncio.create_task(_run_curve_guarded())
            _replay_jobs[job_key] = job
            job.add_done_callback(lambda _: _replay_jobs.pop(job_key, None))
        if focus_epoch is not None:
            batch = await asyncio.shield(job)
            return {"dia_object_id": dia_object_id, "revision": stamp, "replay_scope": replay_scope,
                    "point": next(p for p in batch["points"] if p["epoch"] == focus_epoch)}
        if page or defer_timeline:
            res, tns_report = await asyncio.shield(job), None
        else:
            res, tns_report = await asyncio.gather(asyncio.shield(job), _timeline())
        res = dict(res)
        pts_list = res.get("points") or []
        res["milestones"] = _replay_milestones(
            pts_list, t0, float(mjd_a[-1]), sampled=max_points is not None
        )
        res["tns_report"] = tns_report
        if defer_timeline:
            res["timeline_deferred"] = True
        if max_points is None:
            res["replay_scope"] = replay_scope
            if not page:
                # Find real intervals before preview sampling. A missing page
                # of scores says nothing about the timing of stored observations.
                res["time_gaps"] = [
                    {
                        "after_epoch": int(i),
                        "start_mjd": float(uniq_t[i]),
                        "end_mjd": float(uniq_t[i + 1]),
                        "start_utc": rubin_mjd_to_utc(float(uniq_t[i])),
                        "end_utc": rubin_mjd_to_utc(float(uniq_t[i + 1])),
                    }
                    for i in np.flatnonzero(np.diff(uniq_t) >= 60.0)
                ]
        def _save_page(content, key):
            nonlocal replay_bytes
            payload = json.dumps(content, separators=(",", ":"), allow_nan=False).encode()
            with _aux_cache_lock:
                previous = _prob_curve_cache.pop(key, None)
                if previous:
                    replay_bytes -= len(previous[1])
                _prob_curve_cache[key] = (time.monotonic(), payload)
                replay_bytes += len(payload)
                while replay_bytes > replay_limit or len(_prob_curve_cache) > 512:
                    _, (_, removed) = _prob_curve_cache.popitem(last=False)
                    replay_bytes -= len(removed)
            return payload

        def _cached_continuations():
            # A new visit invalidates the old page layout. Rebuild consecutive
            # fully cached pages for this revision without scoring ahead.
            parts = [payload]
            cursor = next_page
            while cursor is not None and len(parts) < 40:
                key = (*key_prefix, cursor, False)
                with _aux_cache_lock:
                    if key in _prob_curve_cache:
                        break
                selected, following = _replay_page(len(uniq_t), cursor, progressive=True)
                groups = [_batch_keys(selected[i:i+4]) for i in range(0, len(selected), 4)]
                rows = scores.read([k for group in groups for k in group])
                if rows is None:
                    break
                extra = _curve_result(rows)
                extra.update(page=cursor, next_page=following, replay_scope=replay_scope,
                             tns_report=None, milestones=_replay_milestones(
                                 extra["points"], t0, float(mjd_a[-1])))
                parts.append(_save_page(extra, key))
                cursor = following
            if len(parts) > 1:
                if archive is not None and cursor is None and not replay_cache.warming.get():
                    _persist(page + len(parts) - 1)
                return _join_replay_pages(parts)
            return Response(content=payload, media_type="application/json")

        def _persist(last):
            # Snapshot references under the lock. Compression and I/O must not hold it.
            with _aux_cache_lock:
                initial = _prob_curve_cache.get((*key_prefix, 0, True))
                if initial is None and not str(ev.get("fink_main_label") or "").startswith("ANTARES:"):
                    initial = _prob_curve_cache.get((*key_prefix, 0, False))
                parts = [initial] + [_prob_curve_cache.get((*key_prefix, i, False)) for i in range(1, last + 1)]
            if all(parts):
                joined = json.loads(_join_replay_pages([part[1] for part in parts]).body)
                joined["timeline_deferred"] = True
                archive.publish(store, row, joined, uniq_t)

        payload = _save_page(res, cache_key)
        if page and keys is not None and next_page is not None:
            return await asyncio.to_thread(_cached_continuations)
        if archive is not None and page and progressive and next_page is None and not replay_cache.warming.get():
            await asyncio.to_thread(_persist, page)
        return Response(content=payload, media_type="application/json")

    def _fluxcal_to_ab_mag_lc(dia_object_id: str, phot: Dict[str, Any]) -> Dict[str, Any]:
        """Display |difference flux| at ZP 27.5 with separate sign and 5σ limit flags."""
        from .ingest.antares_lsst import _exact_rubin_id
        from pipeline.lsst.features_lsst import NJY_TO_FLUXCAL
        mjds = phot.get("mjd") or []
        bands = phot.get("band") or []
        fluxes = phot.get("flux_fluxcal") or phot.get("flux") or []
        errs = phot.get("flux_err_fluxcal") or phot.get("flux_err") or []
        dets = phot.get("detected") or []
        source_ids = phot.get("dia_source_id") or []
        point_oids = phot.get("point_dia_object_id")
        rows = []
        for i in range(min(len(mjds), len(bands), len(fluxes))):
            if point_oids is not None and dia_object_id.isdigit():
                if i >= len(point_oids) or _exact_rubin_id(point_oids[i]) != dia_object_id:
                    continue
            dsid = _exact_rubin_id(source_ids[i]) if i < len(source_ids) else None
            try:
                mjd = float(mjds[i])
                fl = float(fluxes[i])
                fe = float(errs[i]) if i < len(errs) and errs[i] is not None else 0.0
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(mjd) and math.isfinite(fl)):
                continue
            b = str(bands[i]).strip().lower()
            if not math.isfinite(fe):
                fe = 0.0
            # A forced measurement explicitly flagged as a non-detection remains a limit.
            is_det = bool(dets[i]) if i < len(dets) else (fe > 0 and abs(fl) >= 3.0 * fe)
            if fl != 0.0 and is_det:
                mag = 27.5 - 2.5 * math.log10(abs(fl))
                m_err = min(5.0, 1.0857362047581294 * fe / abs(fl)) if fe > 0.0 else None
                flux_njy = fl / NJY_TO_FLUXCAL
                error_njy = fe / NJY_TO_FLUXCAL
                rows.append((mjd, b, mag, m_err, None, False, fl < 0.0, dsid,
                             flux_njy if math.isfinite(flux_njy) else None,
                             error_njy if 0 < error_njy < math.inf else None))
            elif fe > 0.0:
                m_lim = 27.5 - 2.5 * math.log10(5.0 * fe)
                rows.append((mjd, b, None, None, m_lim, True, False, dsid, None, None))
        rows.sort(key=lambda x: x[0])
        return {
            "source": "rubin_converted",
            "antares_locus_id": None,
            "portal_url": f"https://lsst.fink-portal.org/{quote(str(dia_object_id), safe='')}",
            "n_points": len(rows),
            "mjd": [r[0] for r in rows],
            "band": [r[1] for r in rows],
            "mag": [round(r[2], 4) if r[2] is not None else None for r in rows],
            "mag_err": [round(r[3], 4) if r[3] is not None else None for r in rows],
            "mag_lim": [round(r[4], 4) if r[4] is not None else None for r in rows],
            "is_upper_limit": [r[5] for r in rows],
            "survey": ["LSST"] * len(rows),
            "is_negative": [r[6] for r in rows],
            "flux_njy": [r[8] for r in rows],
            "flux_err_njy": [r[9] for r in rows],
            "dia_source_id": [r[7] for r in rows],
        }

    @router.get("/alerts/{dia_object_id}/antares-lightcurve")
    async def lsst_get_antares_lightcurve(
        dia_object_id: str,
        refresh: bool = Query(default=False, description="Bypass server cache and re-fetch live photometry from ANTARES v2"),
    ):
        """Rubin DIA photometry. flux_njy is signed, with nulls for limits and unavailable measurements."""
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid dia_object_id format")
        ev = store.get_alert(dia_object_id)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"LSST diaObjectId {dia_object_id!r} not found")
        cache_key = repr((dia_object_id, ev.get("latest_mjd"), ev.get("n_valid_obs"), ev.get("updated_at")))
        now_m = time.monotonic()
        if not refresh:
            with _aux_cache_lock:
                hit = _antares_lc_cache.get(cache_key)
                if hit is not None and (now_m - hit[0]) < _AUX_CACHE_TTL_S:
                    _antares_lc_cache.move_to_end(cache_key)
                    return hit[1]

        def _fetch_antares() -> Dict[str, Any]:
            lbl = str(ev.get("fink_main_label") or "")
            known_lid = lbl[8:].strip() if lbl.startswith("ANTARES:") else ""
            lid = known_lid
            has_coords = ev.get("ra_deg") is not None and ev.get("dec_deg") is not None
            try:
                if not lid and has_coords and dia_object_id.isdigit():
                    lid = find_antares_locus_by_coords(float(ev["ra_deg"]), float(ev["dec_deg"]))
                if lid and (dia_object_id.isdigit() or lid == dia_object_id):
                    data = fetch_antares_magnitude_lightcurve(
                        lid, dia_object_id=dia_object_id if dia_object_id.isdigit() else None,
                    )
                    if data.get("n_points", 0) > 0 and (lid == dia_object_id or data.get("dia_object_id") == dia_object_id):
                        # A coordinate match alone cannot establish Rubin object identity.
                        if not known_lid:
                            try:
                                store.link_antares_locus(dia_object_id, lid)
                            except Exception:
                                log.debug("Could not persist verified ANTARES link for %s", dia_object_id)
                        data["dia_object_id"] = dia_object_id
                        return data
            except Exception as exc:
                log.debug("ANTARES magnitude fetch fallback for %s (%s): %s", dia_object_id, lid, exc)
            lc = store.get_lightcurve(dia_object_id) or {}
            fallback = _fluxcal_to_ab_mag_lc(dia_object_id, lc)
            fallback["dia_object_id"] = dia_object_id
            try:
                stamps.recover_ids(dia_object_id, fallback)
            except (httpx.HTTPError, ValueError):
                log.debug("Could not verify missing stamp IDs for %s", dia_object_id)
            if has_coords:
                fallback["portal_url"] = f"https://antares.noirlab.edu/loci?cone={float(ev['ra_deg']):.5f},{float(ev['dec_deg']):.5f},5"
            else:
                fallback["portal_url"] = "https://antares.noirlab.edu/loci"
            return fallback

        payload = await asyncio.to_thread(_fetch_antares)
        with _aux_cache_lock:
            _antares_lc_cache[cache_key] = (time.monotonic(), payload)
            _antares_lc_cache.move_to_end(cache_key)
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
        if not re.fullmatch("[1-9][0-9]{0,29}", dia_object_id):
            raise HTTPException(status_code=404, detail="Rubin stamps require a numeric diaObjectId")
        if dia_source_id is not None and not re.fullmatch("[1-9][0-9]{0,29}", dia_source_id):
            raise HTTPException(status_code=400, detail="Invalid dia_source_id")
        try:
            result = await asyncio.to_thread(stamps.get, dia_object_id, dia_source_id, kind)
        except (httpx.HTTPError, ValueError) as exc:
            log.debug("Rubin stamp unavailable for %s (%s)", dia_object_id, type(exc).__name__)
            raise HTTPException(status_code=502, detail="Rubin stamp provider unavailable") from exc
        if result is None:
            raise HTTPException(status_code=404, detail="No verified stamp for this object and observation")
        point, png = result
        return Response(content=png, media_type="image/png", headers={
            "Cache-Control": "public, max-age=3600" if dia_source_id else "no-store",
            "X-DiaSourceId": point.source, "X-Band": point.band,
            "X-Mjd-Tai": str(point.mjd), "X-Cutout-Kind": kind,
        })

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
                    tags=("young_rubin_transients", "rubin_galactic_vsx", "rubin_dwarf_novae", "rubin_quality"),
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

    _cat_matcher = CatalogMatcher(timeout_s=8.0, max_concurrent=3)

    @router.post("/alerts/{dia_object_id}/xmatch")
    async def lsst_alert_xmatch(dia_object_id: str, refresh: bool = Query(False)):
        """Cross-match a Rubin/LSST alert live against SIMBAD, AAVSO VSX, ESA Gaia DR3, and ANTARES catalogs."""
        if not _is_safe_oid(dia_object_id):
            raise HTTPException(status_code=400, detail="Invalid diaObjectId format")
        row = store.get_alert(dia_object_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"Unknown diaObjectId: {dia_object_id}")

        # SQLite is shared with the ingestion worker. An ID-only in-process
        # cache can outlive the photometry or a more recent background score.
        if not refresh:
            persisted = store.get_enrich_payload(dia_object_id)
            if isinstance(persisted, dict) and persisted.get("matches") is not None:
                e_mjd, cur_mjd = persisted.get("enriched_mjd"), row.get("latest_mjd")
                if e_mjd == cur_mjd:
                    # Legacy records stored the catalog search radius as separation.
                    for item in persisted.get("antares_catalogs") or []:
                        if not item.get("separation_source"):
                            item["sep_arcsec"] = None
                    if (cur_mjd is not None and e_mjd == cur_mjd
                            and persisted.get("ra_deg") == row.get("ra_deg")
                            and persisted.get("dec_deg") == row.get("dec_deg")):
                        persisted["catalog_review"] = catalog_review(row, persisted["matches"])
                    return persisted

        ra = row.get("ra_deg")
        dec = row.get("dec_deg")
        if ra is None or dec is None:
            raise HTTPException(status_code=400, detail="Alert coordinates unavailable for cross-match")

        # The public row may still show a previous refinement. Only the
        # original base distribution for this curve may be used as input.
        base = store.get_base_alert(row)
        catalog_only = base is None or base.get("top_class") == "Flat"
        phot = None if catalog_only else store.get_lightcurve(dia_object_id)
        enriched = await enrich_single_alert_async(
            base or row, None if catalog_only else scorer, _cat_matcher, photometry=phot,
        )
        payload = enriched["payload"]
        payload["enriched_mjd"] = row.get("latest_mjd")
        if catalog_only:
            payload["catalog_only"] = True
        elif enriched.get("score_update") is not None:
            try:
                saved = store.update_enrichment(
                    dia_object_id,
                    expected_alert=base,
                    score=enriched["score_update"],
                    model_stage=enriched["best_stage"],
                    enriched_mjd=row.get("latest_mjd"),
                    enrich_payload=payload,
                    catalog_meta=enriched.get("catalog_meta"),
                )
            except Exception as exc:
                log.debug("Persist Stage-B xmatch update skipped for %s: %s", dia_object_id, exc)
            else:
                if not saved:
                    raise HTTPException(status_code=409, detail="The stored score changed. Reload this object.")
        payload["catalog_review"] = catalog_review(enriched.get("score_update") or row, payload["matches"])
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
                "model_stage": ev.get("model_stage", "v2.1"),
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
                score_full = _preview_score(sc, tok_full)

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
                        "n_valid_obs": int(tok_h["n_valid"]),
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
                score = _preview_score(sc, tok)
                n_pts = min(len(parsed["mjd"]), 2000)
                phot = {
                    "mjd": parsed["mjd"][:n_pts].tolist(),
                    "band": [str(b).strip().lower() for b in parsed["bands"][:n_pts]],
                    "flux_fluxcal": parsed["flux"][:n_pts].tolist(),
                    "flux_err_fluxcal": parsed["flux_err"][:n_pts].tolist(),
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
                    "score": {**res["score"], "domain_evidence": domain_evidence(res["score"])},
                    "live_meta": res["live_meta"],
                    "n_photometry_points": len(rp.get("mjd", [])),
                    "photometry": phot,
                }
            return await asyncio.to_thread(_score_and_store)

    @router.post("/classify/antares-live/{locus_id}")
    async def lsst_classify_antares_live(
        locus_id: str,
        dia_object_id: Optional[str] = Query(None, pattern=r"^[0-9]{1,30}$"),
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
                try:
                    props = loc_data.get("internal_properties") or {}
                    ids = ((props.get("survey") or {}).get("lsst") or {}).get("dia_object_id", [])
                    if isinstance(ids, list) and len(ids) > 1:
                        if save:
                            raise HTTPException(status_code=422, detail="The worker saves verified groups together")
                        snapshot, tokens = split_antares_tokens(
                            loc_data, props, alerts, use_v2_meta=bool(sc.is_v2), horizon_days=horizon_days)
                        if dia_object_id is None:
                            return {"antares_locus_id": locus_id, "dia_object_ids": snapshot["ids"]}
                        if dia_object_id not in tokens:
                            raise HTTPException(status_code=404, detail="Object not found in this locus")
                        tok = tokens[dia_object_id]
                    else:
                        tok = tokenize_antares_v2_lsst_locus(
                            loc_data, alerts, cats, use_v2_meta=bool(sc.is_v2), horizon_days=horizon_days
                        )
                        if dia_object_id and tok["live_meta"]["dia_object_id"] != dia_object_id:
                            raise HTTPException(status_code=404, detail="Object not found in this locus")
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise HTTPException(status_code=422, detail="Could not verify Rubin object identities")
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
                    "score": {**score, "domain_evidence": domain_evidence(score)},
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
