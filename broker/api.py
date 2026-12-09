"""FastAPI REST API & Observatory Dashboard server for the BinML Roman Broker.

Exposes:
  - Standalone Observatory Web UI at ``/`` (``broker/web/index.html``)
  - Full Roman microlensing broker API at ``/api/v1/*``
  - Direct ``kunalb541/Brahmaand`` compatibility (``/api/v1/alerts?ra=&dec=&radius=``,
    ``/api/v1/alerts/{oid}/lightcurve``, ``/api/v1/alerts/{oid}/probabilities``,
    ``/api/v1/snapshot/tonight-roman.json``) with CORS enabled
  - Scientific provenance & reproducible CSV/JSON export for collaborators
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import csv
import io
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import binml
from .config import BrokerConfig
from .db import utc_now_iso
from .engine import BrokerEngine
from .simulator import EVENT_PRESETS, simulate_event

WEB_DIR = Path(__file__).resolve().parent / "web"

# Roman WFI band -> Brahmaand fid integer extension (after 1..6 = g,r,i,z,y,u)
BAND_TO_FID = {"F146": 7, "F087": 8, "F213": 9}

# Verified Roman Space Telescope operational timeline (STScI / IPAC / ROTAC)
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


def _to_brahmaand_cls(ev: Dict[str, Any]) -> str:
    """Map BinML 6-class labels cleanly to Brahmaand-friendly class strings."""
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


def _clean_comment(val: Any) -> str:
    """Strip CR/LF from metadata interpolated into CSV `#` comment headers."""
    return str(val or "").replace("\r", " ").replace("\n", " ").strip()


def _classifier_version(cfg: BrokerConfig) -> str:
    w_name = os.path.basename(str(cfg.weights or "gapaware"))
    return f"binml-{binml.__version__}-{w_name}"


def _decorate_alert(ev: Dict[str, Any], cfg: BrokerConfig, include_truth: bool = False) -> Dict[str, Any]:
    """Attach Brahmaand-compatible aliases alongside rich BinML broker fields."""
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


class SimulateRequest(BaseModel):
    event_type: str = Field(..., description="One of EVENT_PRESETS keys (e.g. 'transit', 'binary_microlens', 'stellar_flare')")
    params: Dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(default=20261210)
    n_steps: int = Field(default=18, ge=4, le=36)
    oid: Optional[str] = Field(default=None)
    ra_deg: float = Field(default=267.82, ge=0.0, le=360.0)
    dec_deg: float = Field(default=-29.22, ge=-90.0, le=90.0)
    field: str = Field(default="GBTDS-SIM")


def create_app(engine: BrokerEngine) -> FastAPI:
    """Create the configured FastAPI application wrapping ``engine``."""
    cfg = engine.config

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            try:
                engine.db.close()
            except Exception:
                pass

    app = FastAPI(
        title="Roman·BinML Galactic Bulge Time-Domain Broker",
        description=(
            "Low-cost, gap-aware 6-class Galactic Bulge stellar time-domain broker for the "
            "Nancy Grace Roman Space Telescope (GBTDS). Powered by BinML."
        ),
        version=binml.__version__,
        lifespan=lifespan,
    )

    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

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

    @app.get("/api/v1/status")
    def status():
        meta = engine.db.get_all_meta()
        summary = engine.db.get_summary_counts()
        return {
            "status": "ok",
            "utc": utc_now_iso(),
            "mode": cfg.mode,
            "replay_enabled": cfg.mode == "replay" and engine.ingestor is not None,
            "current_day": float(meta.get("current_day", 0.0)),
            "window_days": 72.0,
            "step_days": cfg.step_days,
            "provenance": {
                "binml_version": meta.get("binml_version"),
                "weights_name": cfg.weights,
                "weights_sha256": cfg.weights_sha256,
                "backend": engine.clf.backend,
                "anomaly_threshold": cfg.anomaly_threshold,
                "microlensing_threshold": cfg.microlensing_threshold,
                "persistence_required": cfg.persistence_required,
                "replay_source": cfg.replay_source if cfg.mode == "replay" else None,
                "replay_seed": cfg.replay_seed if cfg.mode == "replay" else None,
                "last_ingest_utc": meta.get("last_ingest_utc"),
                "last_inference_ms": meta.get("last_inference_ms"),
                "last_ms_per_event": meta.get("last_ms_per_event"),
                "public_url": cfg.public_url,
                "brahmaand_url": cfg.brahmaand_url,
                "scientific_notice": (
                    "BinML provides research triage and anomaly ranking for partial Roman-like "
                    "seasons (calibrated 90% purity threshold = 0.9563 with 2-update persistence). "
                    "Use to prioritise modelling and human vetting, not autonomous follow-up triggering."
                ),
            },
            "roman_timeline": ROMAN_TIMELINE,
            "counts": summary["counts"],
            "recent_runs": summary["recent_runs"],
        }

    @app.get("/api/v1/alerts")
    def list_alerts(
        tier: Optional[str] = Query(None, description="ALL | ALERTS | ANOMALIES | ANOMALY_CONFIRMED | ANOMALY_CANDIDATE | MICROLENSING | WATCH | VARIABLES"),
        label: Optional[str] = Query(None, description="Flat | PSPL | NonPSPL | PeriodicVar | LongPeriodVar | Eruptive"),
        min_p_nonpspl: float = Query(0.0, ge=0.0, le=1.0),
        min_p_micro: float = Query(0.0, ge=0.0, le=1.0),
        min_persistence: int = Query(0, ge=0),
        search: Optional[str] = Query(None),
        ra: Optional[float] = Query(None, ge=0.0, le=360.0, description="ICRS RA in degrees [0, 360] for cone search"),
        dec: Optional[float] = Query(None, ge=-90.0, le=90.0, description="ICRS Dec in degrees [-90, 90] for cone search"),
        radius: Optional[float] = Query(None, gt=0.0, le=180.0, description="Cone radius in degrees"),
        sort: str = Query("priority", description="priority | p_nonpspl | p_micro | delta_p | persistence | latest"),
        limit: int = Query(200, ge=1, le=2000),
        offset: int = Query(0, ge=0),
        include_truth: bool = Query(False, description="Include RMDC26/sim ground truth label in replay mode"),
    ):
        cone_vals = (ra, dec, radius)
        if any(v is not None for v in cone_vals) and not all(v is not None for v in cone_vals):
            raise HTTPException(status_code=422, detail="Cone search requires all three of ra, dec, and radius")
        if all(v is not None for v in cone_vals) and not all(math.isfinite(float(v)) for v in cone_vals):
            raise HTTPException(status_code=422, detail="ra, dec, and radius must be finite")
        rows, total = engine.db.query_alerts(
            tier=tier,
            label=label,
            min_p_nonpspl=min_p_nonpspl,
            min_p_micro=min_p_micro,
            min_persistence=min_persistence,
            search=search,
            ra_deg=ra,
            dec_deg=dec,
            radius_deg=radius,
            sort=sort,
            limit=limit,
            offset=offset,
        )
        allow_truth = include_truth and cfg.mode == "replay"
        items = [_decorate_alert(r, cfg, include_truth=allow_truth) for r in rows]
        return {
            "generated": utc_now_iso(),
            "source": "BinML Roman Broker · GBTDS Microlensing Triage",
            "survey": "Roman-GBTDS",
            "current_day": float(engine.db.get_meta("current_day", 0.0)),
            "threshold": cfg.anomaly_threshold,
            "persistence_required": cfg.persistence_required,
            "total": total,
            "count": len(items),
            "alerts": items,
            "transients": items,  # Brahmaand fetchNear() / loadSnapshot() compatibility
        }

    @app.get("/api/v1/alerts.csv")
    def export_alerts_csv(
        tier: Optional[str] = Query("ALERTS"),
        min_p_nonpspl: float = Query(0.0, ge=0.0, le=1.0),
        min_p_micro: float = Query(0.0, ge=0.0, le=1.0),
        limit: int = Query(2000, ge=1, le=10000),
    ):
        rows, _ = engine.db.query_alerts(
            tier=tier, min_p_nonpspl=min_p_nonpspl, min_p_micro=min_p_micro, limit=limit
        )
        buf = io.StringIO()
        buf.write(f"# Roman-BinML Microlensing Broker Alert Export ({utc_now_iso()})\n")
        buf.write(f"# weights={cfg.weights} sha256={cfg.weights_sha256} threshold={cfg.anomaly_threshold:.6f} persistence={cfg.persistence_required}\n")
        buf.write(f"# season_day={float(engine.db.get_meta('current_day', 0.0)):.2f}\n")
        cols = [
            "oid", "ra_deg", "dec_deg", "galactic_l", "galactic_b", "field",
            "m_base_ref", "baseline_source", "ndet", "latest_label", "alert_tier",
            "p_nonpspl", "p_pspl", "p_micro", "delta_p_nonpspl", "persistence_nonpspl",
            "p_flat", "p_periodic", "p_lpv", "p_eruptive", "xmatch_summary",
        ]
        writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=roman_binml_alerts.csv"},
        )

    @app.get("/api/v1/snapshot/tonight-roman.json")
    def brahmaand_snapshot(limit: int = Query(500, ge=1, le=2000)):
        """Exact ``kunalb541/Brahmaand`` ``public/transients/tonight-lsst.json`` contract."""
        rows, total = engine.db.query_alerts(tier="ALERTS", sort="priority", limit=limit)
        if not rows:
            rows, total = engine.db.query_alerts(tier="ALL", sort="priority", limit=min(limit, 100))
        transients = []
        for r in rows:
            d = _decorate_alert(r, cfg, include_truth=False)
            transients.append({
                "oid": d["oid"],
                "ra": d["ra"],
                "dec": d["dec"],
                "firstmjd": d["firstmjd"],
                "lastmjd": d["lastmjd"],
                "ndet": d["ndet"],
                "cls": d["cls"],
                "probability": d["probability"],
                "classifier": d["classifier"],
                "classifierVersion": d["classifierVersion"],
                "survey": "roman",
                "tags": d["tags"],
                "p_nonpspl": round(float(d["p_nonpspl"]), 6),
                "p_micro": round(float(d["p_micro"]), 6),
                "alert_tier": d["alert_tier"],
            })
        return {
            "generated": utc_now_iso(),
            "source": "BinML Roman Broker · Roman GBTDS Microlensing",
            "survey": "Roman-GBTDS",
            "romanCount": len(transients),
            "note": (
                f"BinML gap-aware checkpoint (threshold={cfg.anomaly_threshold:.4f}, "
                f"persistence={cfg.persistence_required}x2d). Season day "
                f"{float(engine.db.get_meta('current_day', 0.0)):.1f}/72.0."
            ),
            "count": len(transients),
            "total": total,
            "transients": transients,
        }

    @app.get("/api/v1/skymap")
    def skymap():
        return {
            "current_day": float(engine.db.get_meta("current_day", 0.0)),
            "threshold": cfg.anomaly_threshold,
            "stars": engine.db.get_skymap(),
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
            "evolution": engine.db.get_prob_history(oid),
            "catalogs": engine.db.get_catalog_matches(oid),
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
                pt = {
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

    @app.get("/api/v1/alerts/{oid}/probabilities")
    def get_probabilities(
        oid: str,
        format: str = Query("full", description="full | brahmaand"),
    ):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        classes = _class_probs_list(ev, cfg)
        if format == "brahmaand":
            return classes
        return {
            "oid": oid,
            "threshold": cfg.anomaly_threshold,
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
    async def run_catalog_xmatch(oid: str, force: bool = Query(False)):
        ev = await asyncio.to_thread(engine.db.get_event, oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        cached = await asyncio.to_thread(engine.db.get_catalog_matches, oid)
        has_error = any(m.get("status") == "error" for m in cached)
        # In live mode, protect external TAP/VSX APIs from unauthenticated cache-busting;
        # only retry when cache is empty or a previous catalog query errored.
        allow_refetch = (not cached) or has_error or (force and cfg.mode == "replay")
        if cached and not allow_refetch:
            return {
                "oid": oid,
                "cached": True,
                "summary": ev["xmatch_summary"],
                "matches": cached,
            }
        matches, summary = await engine.matcher.crossmatch_all(ev["ra_deg"], ev["dec_deg"])
        await asyncio.to_thread(engine.db.save_catalog_matches, oid, matches, summary)
        stored = await asyncio.to_thread(engine.db.get_catalog_matches, oid)
        return {
            "oid": oid,
            "cached": False,
            "summary": summary,
            "matches": stored,
        }

    @app.get("/api/v1/alerts/{oid}/export.csv")
    def export_event_csv(oid: str):
        ev = engine.db.get_event(oid)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event {oid!r} not found")
        bands = engine.db.get_lightcurve(oid)
        t_start_mjd = float(ev["t_start_bjd"]) - 2400000.5
        buf = io.StringIO()
        buf.write(f"# Roman-BinML Event Photometry Export ({utc_now_iso()})\n")
        buf.write(
            f"# oid={_clean_comment(oid)} ra_deg={ev['ra_deg']:.6f} dec_deg={ev['dec_deg']:.6f} "
            f"field={_clean_comment(ev['field'])}\n"
        )
        buf.write(
            f"# m_base_ref={ev['m_base_ref']:.4f} baseline_source={_clean_comment(ev['baseline_source'])} "
            f"t_start_mjd={t_start_mjd:.6f}\n"
        )
        buf.write(
            f"# label={_clean_comment(ev['latest_label'])} alert_tier={_clean_comment(ev['alert_tier'])} "
            f"p_nonpspl={ev['p_nonpspl']:.5f} p_micro={ev['p_micro']:.5f}\n"
        )
        buf.write(f"# weights={_clean_comment(cfg.weights)} sha256={cfg.weights_sha256}\n")
        writer = csv.writer(buf)
        writer.writerow(["band", "mjd", "day_since_season_start", "mag", "mag_err"])
        for band, pts in bands.items():
            for p in pts:
                writer.writerow([band, p["mjd"], round(p["mjd"] - t_start_mjd, 5), p["mag"], p["mag_err"]])
        buf.seek(0)
        safe_oid = "".join(c for c in oid if c.isalnum() or c in ("-", "_")) or "event"
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={safe_oid}_lightcurve.csv"},
        )

    @app.post("/api/v1/replay/step")
    def replay_step(step_days: Optional[float] = Query(None, gt=0.0, le=36.0)):
        if cfg.mode != "replay" or engine.ingestor is None:
            raise HTTPException(status_code=403, detail="Replay controls are disabled in live mode")
        return engine.step_replay(step_days=step_days)

    @app.post("/api/v1/replay/reset")
    def replay_reset(bootstrap_days: float = Query(16.0, ge=0.0, le=72.0)):
        if cfg.mode != "replay" or engine.ingestor is None:
            raise HTTPException(status_code=403, detail="Replay controls are disabled in live mode")
        return engine.reset_replay(bootstrap_days=bootstrap_days)

    # -- Event Simulator Lab (any astrophysical time-series event) ------------------------
    @app.get("/api/v1/simulate/presets")
    def list_simulation_presets():
        return {"presets": EVENT_PRESETS}

    @app.post("/api/v1/simulate/preview")
    def simulate_preview(req: SimulateRequest):
        """Stateless simulation + full 72-day BinML streaming evolution (safe in live & replay modes)."""
        if req.event_type not in EVENT_PRESETS:
            raise HTTPException(status_code=422, detail=f"Unknown event_type {req.event_type!r}")
        sim_ev = simulate_event(req.event_type, params=req.params, seed=req.seed)
        bands_2tuple = {b: (t, m) for b, (t, m, _e) in sim_ev.bands.items()}
        days, probs_mat = engine.clf.predict_evolution(
            bands_2tuple, m_base_ref=sim_ev.m_base_ref, t_start=0.0, n_steps=req.n_steps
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

        final_pred = engine.clf.predict(bands_2tuple, m_base_ref=sim_ev.m_base_ref, t_start=0.0)
        # Peak-preserving decimation for fast JSON rendering
        out_bands: Dict[str, List[Dict[str, float]]] = {}
        for b, (t, m, e) in sim_ev.bands.items():
            cap = 900 if b == "F146" else 300
            stride = max(1, math.ceil(t.size / cap)) if t.size > cap else 1
            idx_keep = set(range(0, t.size, stride))
            idx_keep.add(t.size - 1)
            if b == "F146" and t.size > 30:
                # Preserve both brightest spikes (microlensing/flares) and faintest dips (transits/eclipses)!
                order_m = np.argsort(m)
                idx_keep.update(int(i) for i in order_m[:15])
                idx_keep.update(int(i) for i in order_m[-15:])
            out_bands[b] = [
                {"day": round(float(t[i]), 4), "mag": round(float(m[i]), 4), "mag_err": round(float(e[i]), 4)}
                for i in sorted(idx_keep)
            ]

        return {
            "event_type": sim_ev.event_type,
            "label_hint": sim_ev.label_hint,
            "m_base_ref": sim_ev.m_base_ref,
            "params": sim_ev.params,
            "threshold": cfg.anomaly_threshold,
            "final_label": final_pred.label,
            "final_probabilities": {k: round(v, 5) for k, v in final_pred.probabilities.items()},
            "evolution": evolution,
            "bands": out_bands,
        }

    @app.post("/api/v1/simulate/inject")
    def simulate_inject(req: SimulateRequest):
        """Inject a custom simulated star into the active replay stream up to current_day."""
        if cfg.mode != "replay" or engine.ingestor is None or not hasattr(engine.ingestor, "add_simulated_event"):
            raise HTTPException(status_code=403, detail="Live injection is only available in replay mode")
        if req.event_type not in EVENT_PRESETS:
            raise HTTPException(status_code=422, detail=f"Unknown event_type {req.event_type!r}")

        tag = req.event_type.upper()[:6]
        oid = (req.oid or f"SIM-{tag}-{abs(int(req.seed)) % 10000:04d}").strip()
        oid = "".join(c for c in oid if c.isalnum() or c in ("-", "_"))[:32] or "SIM-CUSTOM"

        engine.ingestor.add_simulated_event(
            oid=oid,
            event_type=req.event_type,
            ra_deg=req.ra_deg,
            dec_deg=req.dec_deg,
            field=req.field[:24],
            params=req.params,
            seed=req.seed,
        )
        cur_day = max(float(engine.db.get_meta("current_day", 0.0)), cfg.step_days)
        # Feed this star strictly causally in 2-day increments up to cur_day so its prob_history matches live stars!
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
