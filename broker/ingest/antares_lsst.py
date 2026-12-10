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

import json
import logging
import math
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np

from pipeline.lsst.features_lsst import (
    MAX_SEQ_LEN_LSST,
    encode_lsst_metadata,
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
MAX_ANTARES_RESPONSE_BYTES = 10_485_760  # 10 MB safety cap
DEFAULT_ANTARES_LSST_TAGS: Tuple[str, ...] = ("young_rubin_transients",)

# Schlafly & Finkbeiner (2011) A_r / E(B-V) conversion for SDSS extinction_r -> Milky Way E(B-V)
_SDSS_AR_PER_EBV = 2.285


def _safe_json_obj(resp: httpx.Response) -> Dict[str, Any]:
    if len(resp.content) > MAX_ANTARES_RESPONSE_BYTES:
        raise ValueError(f"Upstream ANTARES response exceeds {MAX_ANTARES_RESPONSE_BYTES} byte safety cap")
    parsed = resp.json()
    return parsed if isinstance(parsed, dict) else {}


def fetch_antares_lsst_loci(
    tag: str = "young_rubin_transients",
    *,
    limit: int = 20,
    api_base: str = ANTARES_V2_API_BASE,
    client: Optional[httpx.Client] = None,
) -> List[Dict[str, Any]]:
    """Fetch latest live Rubin/LSST loci (`lsst:*`) matching an ANTARES v2 tag."""
    own = client is None
    cli = client or httpx.Client(timeout=20.0, follow_redirects=True)
    base = api_base.rstrip("/")
    es_q = {"query": {"term": {"tags": tag}}}
    out: List[Dict[str, Any]] = []
    seen = set()
    try:
        # ANTARES v2 returns 10 loci per page; paginate up to ceil(limit/10) + 1 pages max
        max_pages = max(1, min(6, (int(limit) + 9) // 10 + 1))
        for page_num in range(1, max_pages + 1):
            if len(out) >= limit:
                break
            r = cli.get(
                f"{base}/loci",
                params={
                    "elasticsearch_query": json.dumps(es_q),
                    "sort": "-properties.newest_alert_observation_time",
                    "page[number]": page_num,
                    "page[size]": 10,
                },
            )
            r.raise_for_status()
            rows = _safe_json_obj(r).get("data") or []
            if not rows:
                break
            for item in rows:
                loc = item.get("locus") if isinstance(item, dict) and isinstance(item.get("locus"), dict) else item
                if not isinstance(loc, dict):
                    continue
                lid = str(loc.get("locus_id") or loc.get("id") or "").strip()
                if not lid or lid in seen:
                    continue
                props = loc.get("properties") or {}
                newest_id = str(props.get("newest_alert_id") or "")
                # Keep strictly Vera C. Rubin / LSST loci (never mix historical ZTF-only loci!)
                if not newest_id.startswith("lsst:"):
                    continue
                seen.add(lid)
                out.append(loc)
                if len(out) >= limit:
                    break
        return out
    finally:
        if own:
            cli.close()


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
    try:
        r_loc = cli.get(f"{base}/loci/{lid}")
        r_loc.raise_for_status()
        loc_data = _safe_json_obj(r_loc).get("data") or {}
        if isinstance(loc_data, dict) and isinstance(loc_data.get("locus"), dict):
            loc_data = loc_data["locus"]

        r_al = cli.get(f"{base}/loci/{lid}/alerts")
        r_al.raise_for_status()
        alerts = [a for a in (_safe_json_obj(r_al).get("data") or []) if isinstance(a, dict)]

        cat_matches: List[Dict[str, Any]] = []
        try:
            r_cat = cli.get(f"{base}/loci/{lid}/catalog-matches")
            if r_cat.status_code == 200:
                cat_matches = [c for c in (_safe_json_obj(r_cat).get("data") or []) if isinstance(c, dict)]
        except Exception as exc:
            log.debug("ANTARES catalog-matches skipped for %s: %s", lid, exc)

        return loc_data if isinstance(loc_data, dict) else {}, alerts, cat_matches
    finally:
        if own:
            cli.close()


def tokenize_antares_v2_lsst_locus(
    locus_data: Dict[str, Any],
    alerts: Sequence[Dict[str, Any]],
    catalog_matches: Sequence[Dict[str, Any]] = (),
    *,
    use_v2_meta: bool = True,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
    filter_artifacts: bool = True,
) -> Dict[str, Any]:
    """Convert an ANTARES v2 Rubin/LSST locus + alerts + catalog matches into `BinML-LSST` tensors."""
    mjds: List[float] = []
    bands: List[str] = []
    fluxes_njy: List[float] = []
    errs_njy: List[float] = []
    dets: List[bool] = []
    seen_keys = set()

    dia_oid: str = ""
    ra_f = _valid_float(locus_data.get("ra"), -360.0, 360.0)
    dec_f = _valid_float(locus_data.get("dec"), -90.0, 90.0)
    best_rel: Optional[float] = None
    n_filtered = 0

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
            continue

        t = _valid_float(p.get("lsst_diaSource_midpointMjdTai") or p.get("ant_mjd") or al.get("mjd"), 40000.0, 90000.0)
        b_raw = p.get("lsst_diaSource_band") or p.get("ant_passband")
        fl = _valid_float(p.get("lsst_diaSource_psfFlux"))
        fe = _valid_float(p.get("lsst_diaSource_psfFluxErr"), 1e-9, 1e15)
        if t is None or b_raw is None or fl is None or fe is None:
            continue
        b = str(b_raw).strip().lower()
        if b not in ("u", "g", "r", "i", "z", "y"):
            continue
        key = (b, round(t, 4))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        mjds.append(t)
        bands.append(b)
        fluxes_njy.append(fl)
        errs_njy.append(fe)
        dets.append(True)

        if not dia_oid and p.get("lsst_diaSource_diaObjectId") is not None:
            dia_oid = str(p["lsst_diaSource_diaObjectId"]).strip()
        if ra_f is None:
            ra_f = _valid_float(p.get("lsst_diaSource_ra") or p.get("ant_ra"), -360.0, 360.0)
        if dec_f is None:
            dec_f = _valid_float(p.get("lsst_diaSource_dec") or p.get("ant_dec"), -90.0, 90.0)
        rel_v = _valid_float(p.get("lsst_diaSource_reliability"), 0.0, 1.0)
        if rel_v is not None:
            best_rel = rel_v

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
    vsx_type: Optional[str] = None
    gaia_name: Optional[str] = None
    simbad_otype: Optional[str] = None

    for cm in catalog_matches:
        cname = str(cm.get("catalog_name") or "").strip().lower()
        cp = cm.get("properties") if isinstance(cm.get("properties"), dict) else {}
        cm_ra = _valid_float(cm.get("ra"), -360.0, 360.0)
        cm_dec = _valid_float(cm.get("dec"), -90.0, 90.0)
        sep_arcsec: Optional[float] = None
        if ra_f is not None and dec_f is not None and cm_ra is not None and cm_dec is not None:
            sep_arcsec = angular_sep_deg(ra_f, dec_f, cm_ra, cm_dec) * 3600.0

        if "tns" in cname:
            tns_name = str(cp.get("name") or cp.get("fullname") or cm.get("object_id") or "").strip() or tns_name
            tns_type = str(cp.get("type") or cp.get("objtype") or "").strip() or tns_type
        elif "vsx" in cname:
            vsx_type = str(cp.get("Type") or cp.get("type") or "").strip() or vsx_type
        elif "gaia" in cname:
            gaia_name = str(cm.get("object_id") or "").strip() or gaia_name
        elif "simbad" in cname:
            simbad_otype = str(cp.get("otype") or "").strip() or simbad_otype

        if any(tok in cname for tok in ("sdss_gals", "legacy", "glade", "ned", "milliquas")):
            z_c = _valid_float(cp.get("z") or cp.get("photoz") or cp.get("z_phot"), 1e-4, 10.0)
            ze_c = _valid_float(cp.get("zErr") or cp.get("photoz_err") or cp.get("z_phot_err"), 0.0, 5.0)
            mg_c = _valid_float(cp.get("petroMag_g") or cp.get("modelMag_g") or cp.get("mag_g"), 10.0, 35.0)
            mr_c = _valid_float(cp.get("petroMag_r") or cp.get("modelMag_r") or cp.get("mag_r"), 10.0, 35.0)
            ar_c = _valid_float(cp.get("extinction_r"), 0.0, 30.0)
            if ar_c is not None and mwebv is None:
                mwebv = ar_c / _SDSS_AR_PER_EBV
            if host_nm == 0 or (sep_arcsec is not None and (host_sep_arcsec is None or sep_arcsec < host_sep_arcsec)):
                host_nm = 1
                if z_c is not None:
                    host_pz = z_c
                    host_pze = ze_c if ze_c is not None else 0.08
                if sep_arcsec is not None and sep_arcsec <= 120.0:
                    host_sep_arcsec = sep_arcsec
                if mg_c is not None:
                    host_mg = mg_c
                if mr_c is not None:
                    host_mr = mr_c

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
    }
    return tok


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


def poll_live_antares_lsst(
    store: LSSTAlertStore,
    scorer: OnnxLSSTEnsembleScorer,
    *,
    tags: Sequence[str] = DEFAULT_ANTARES_LSST_TAGS,
    per_tag: int = 20,
    max_total: int = 40,
    api_base: str = ANTARES_V2_API_BASE,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Poll live public Rubin/LSST alerts from NOIRLab ANTARES v2, score with ONNX ensemble, and store."""
    scored = 0
    errors = 0
    seen_lids = set()
    by_tag: Dict[str, int] = {}

    with httpx.Client(timeout=25.0, follow_redirects=True) as cli:
        for tag in tags:
            if scored >= max_total or (stop_event is not None and stop_event.is_set()):
                break
            try:
                loci = fetch_antares_lsst_loci(tag, limit=per_tag, api_base=api_base, client=cli)
            except Exception as exc:
                log.warning("ANTARES LSST tag poll failed for %s: %s", tag, exc)
                errors += 1
                continue
            tag_cnt = 0
            for loc in loci:
                if scored >= max_total or (stop_event is not None and stop_event.is_set()):
                    break
                lid = str(loc.get("locus_id") or loc.get("id") or "").strip()
                if not lid or lid in seen_lids:
                    continue
                seen_lids.add(lid)
                try:
                    res = fetch_and_score_live_antares_locus(lid, scorer, api_base=api_base, client=cli)
                    if stop_event is not None and stop_event.is_set():
                        break
                    store.upsert_alert(
                        dia_object_id=res["dia_object_id"],
                        score=res["score"],
                        live_meta=res["live_meta"],
                        raw_photometry=res["raw_photometry"],
                        fink_tag=f"antares:{tag}",
                    )
                    scored += 1
                    tag_cnt += 1
                except Exception as exc:
                    log.warning("ANTARES LSST locus score failed for %s (%s): %s", lid, tag, exc)
                    errors += 1
            by_tag[tag] = tag_cnt

    now = utc_now_iso()
    if stop_event is None or not stop_event.is_set():
        store.set_state("last_antares_poll_utc", now)
        store.set_state("last_antares_poll_summary", {"scored": scored, "errors": errors, "by_tag": by_tag})
    return {"source": "antares_v2", "scored": scored, "errors": errors, "by_tag": by_tag, "polled_at": now}
