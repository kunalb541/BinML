"""Shared Stage-B multimodal catalog + cutout + physics (`v3.2` / `v5` / `v9.1`) enrichment for LSST/Rubin alerts.

Reused identically by:
  1. Interactive `POST /api/v1/lsst/alerts/{dia_object_id}/xmatch`
  2. Background Stage-B auto-enrichment loop in `_lsst_poll_loop` (ensuring feeds, Atom RSS, CSVs,
     and single-event drawers display persistent `v9.1` classifications automatically without clicking).
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import math
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import quote

import httpx
import numpy as np

from pipeline.lsst.classes_lsst_v2 import broad5_prob_dict
from .catalogs import gaia_match, summarize_xmatch
from .db import angular_sep_deg
from .ingest.antares_lsst import ANTARES_V2_API_BASE, AntaresWait, _exact_rubin_id, antares_waits, note_rate_limit
from .ingest.fink_lsst import (
    FINK_LSST_API_BASE, _fink_object_id, _fink_object_row, _safe_json_list, fetch_fink_objects_batch, is_saturated,
)
from .lsst_db import LSSTAlertStore
from .rubin_stamps import stamp_request, stamp_request_async
from .lsst_scorer import _build_conformal_set, _superclass_probs_v1

log = logging.getLogger(__name__)

_FINK_SRC_COLS = (
    "r:diaObjectId,r:diaSourceId,r:band,r:snr,r:midpointMjdTai,"
    "r:extendedness,r:reliability,r:apFlux,r:psfFlux,r:psfFluxErr,"
    "r:templateFlux,r:templateFluxErr,r:scienceFlux,r:scienceFluxErr,"
    "r:ixx,r:iyy,r:ixxPSF,r:iyyPSF,r:psfChi2,r:psfNdata,r:isDipole,r:pixelFlags_saturated,"
    "f:xm_legacydr8_zphot,f:xm_legacydr8_e_zphot,f:xm_legacydr8_pstar,f:xm_mangrove_lum_dist"
)
_FINK_OBJ_COLS = "r:diaObjectId," + ",".join(
    f"r:{b}_{s}"
    for b in ("u", "g", "r", "i", "z", "y")
    for s in (
        "psfFluxMean",
        "psfFluxSigma",
        "psfFluxMax",
        "psfFluxMin",
        "psfFluxMaxSlope",
        "psfFluxErrMean",
        "psfFluxNdata",
        "scienceFluxMean",
    )
)


def resolve_antares_locus_id(row: Dict[str, Any]) -> Optional[str]:
    fink_lbl = str(row.get("fink_main_label") or "")
    if fink_lbl.startswith("ANTARES:"):
        lid = fink_lbl.split("ANTARES:", 1)[1].strip()
        return lid or None
    return None


def _number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _alternative(cn, props, sep):
    """Accept only identified counterparts within the original direct search cone."""
    if cn == "vsx" and sep <= 5 and props.get("name") and props.get("type"):
        return dict(catalog="VSX", matched=True, status="ok", match_name=str(props["name"]),
                    otype=str(props["type"]), period_days=_number(props.get("period")),
                    sep_arcsec=round(sep, 3), raw={})
    if cn == "gaia_dr3_gaia_source" and sep <= 3:
        sid = str(props.get("source_id") or "")
        if not sid.isdigit() or not int(sid) or _number(props.get("phot_g_mean_mag")) is None:
            return None
        fields = ("phot_g_mean_mag", "bp_rp", "parallax", "parallax_over_error", "pm", "pmra",
                  "pmdec", "ruwe", "classprob_dsc_combmod_star", "classprob_dsc_combmod_galaxy",
                  "classprob_dsc_combmod_quasar")
        row = [sid, None, None, *(_number(props.get(k)) for k in fields), props.get("phot_variable_flag"), None]
        match = gaia_match(row, sep, None)
        match["raw"].pop("n_within_radius")
        return match


def _merge_alternatives(matches, summary, catalogs):
    alternatives = {}
    for item in catalogs:
        match = item.pop("_alternative", None)
        if match:
            alternatives[match["catalog"]] = match
    replaced = False
    output = []
    for direct in matches:
        match = alternatives.get(direct["catalog"])
        if direct.get("status") == "error" and match:
            output.append(dict(match, provider="ANTARES", direct_status="error"))
            replaced = True
        else:
            output.append(direct)
    return output, summarize_xmatch(output) if replaced else summary


def parse_antares_catalog_items(items: Sequence[Dict[str, Any]], coords=None) -> List[Dict[str, Any]]:
    out_cats: List[Dict[str, Any]] = []
    seen: set[str] = set()
    def distance(it):
        ra, dec = _number(it.get("ra")), _number(it.get("dec"))
        if coords is not None and ra is not None and dec is not None and 0 <= ra <= 360 and abs(dec) <= 90:
            return angular_sep_deg(*coords, ra, dec) * 3600, "coordinates"
        sep = _number((it.get("extra") or {}).get("separation"))
        if sep is not None and sep >= 0:
            return sep, "locus"
        return math.inf, None

    ranked = [(distance(it), it) for it in items if isinstance(it, dict)]
    for (rad, method), it in sorted(ranked, key=lambda pair: pair[0][0]):
        cn = str(it.get("catalog_name") or (it.get("attributes") or {}).get("catalog_name") or "").strip()
        if not cn or cn in seen:
            continue
        props = it.get("properties") or (it.get("attributes") or {}).get("properties") or {}
        if not isinstance(props, dict):
            continue
        counterpart = _alternative(cn, props, rad) if method == "coordinates" else None
        name_val = (
            props.get("name")
            or props.get("main_id")
            or props.get("Name")
            or props.get("Object Name")
            or props.get("objid")
            or it.get("object_id")
            or cn
        )
        otype_val = (
            props.get("type")
            or props.get("Type")
            or props.get("otype")
            or props.get("broad_type")
            or props.get("best_class_name")
            or ""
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
        out_cats.append(
            {
                "catalog": cn,
                "match_name": str(name_val),
                "otype": str(otype_val) if otype_val else None,
                "sep_arcsec": round(rad, 3) if method else None,
                "separation_source": method,
                **({"_alternative": counterpart} if counterpart else {}),
                "extra": extra,
            }
        )
        seen.add(cn)
        if len(out_cats) >= 10:
            break
    return out_cats


def _object_sources(rows, oid):
    """The detections that the refinement may read: its source features and its choice of an image.

    A saturated one takes no part, as in the first classification. The image viewer has its own request."""
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict) and _fink_object_id(r) == oid and not is_saturated(r)]


def _best_source(rows):
    # Use the same detection for the stamp request and the stored provenance.
    valid = (r for r in rows if _exact_rubin_id(r.get("r:diaSourceId")) is not None)
    return max(valid, key=lambda r: abs(_number(r.get("r:snr")) or 0.0), default=None)


def _extract_cutout_dict(srows, selected, cutout_json=None):
    if not srows:
        return None
    out = {"dia_sources": srows}
    if selected is None or not isinstance(cutout_json, dict):
        return out
    # Fink sends Difference first. JSON order cannot determine model channels.
    channels = {name.lower(): cutout_json.get("b:cutout" + name)
                for name in ("Science", "Template", "Difference")}
    if all(value is not None for value in channels.values()):
        out.update(channels)
        out["dia_source_id"] = str(selected["r:diaSourceId"])
        out["stamp_meta"] = {
            "mjd_tai": _number(selected.get("r:midpointMjdTai")),
            "band": selected.get("r:band"),
            "psf_flux_njy": _number(selected.get("r:psfFlux")),
        }
    return out


async def fetch_antares_catalog_matches_async(
    locus_id: Optional[str],
    *,
    api_base: str = ANTARES_V2_API_BASE,
    coords=None,
) -> List[Dict[str, Any]]:
    if not locus_id:
        return []
    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=False) as cli:
            r = await cli.get(f"{api_base.rstrip('/')}/loci/{quote(locus_id, safe='')}/catalog-matches")
            if r.status_code != 200:
                return []
            items = r.json().get("data") or []
        return parse_antares_catalog_items(items, coords)
    except Exception:
        return []


def fetch_antares_catalog_matches(
    locus_id: Optional[str],
    *,
    api_base: str = ANTARES_V2_API_BASE,
    coords=None,
    client: Optional[httpx.Client] = None,
) -> List[Dict[str, Any]]:
    if not locus_id:
        return []
    own = client is None
    cli = client or httpx.Client(timeout=6.0, follow_redirects=False)
    try:
        r = cli.get(f"{api_base.rstrip('/')}/loci/{quote(locus_id, safe='')}/catalog-matches")
        if r.status_code != 200:
            return []
        items = r.json().get("data") or []
        return parse_antares_catalog_items(items, coords)
    except AntaresWait:  # Only from a client with the hooks of `note_rate_limit`.
        raise
    except Exception:
        return []
    finally:
        if own:
            cli.close()


async def fetch_fink_cutouts_and_sources_async(
    dia_object_id: str,
    scorer: Any,
    *,
    api_base: str = FINK_LSST_API_BASE,
) -> Optional[Dict[str, Any]]:
    if scorer is None or not (getattr(scorer, "v5_cutout_fusion", None) or getattr(scorer, "v91_physics_fusion", None)):
        return None
    oid_str = str(dia_object_id)
    if not oid_str.isdigit():
        return None
    base = api_base.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as cli:
            rs = await stamp_request_async(cli, f"{base}/api/v1/sources", json={"diaObjectId": oid_str, "columns": _FINK_SRC_COLS})
            if rs.status_code != 200:
                return None
            srows = _object_sources(rs.json(), oid_str)
            selected = _best_source(srows)
            if selected is None:
                return _extract_cutout_dict(srows, None)
            dsid = str(selected["r:diaSourceId"])
            rc = await stamp_request_async(cli, f"{base}/api/v1/cutouts", json={"diaSourceId": dsid, "kind": "All", "output-format": "array"})
            cj = rc.json() if rc.status_code == 200 else None
            return _extract_cutout_dict(srows, selected, cj)
    except Exception:
        return None


def fetch_fink_cutouts_and_sources_sync(
    dia_object_id: str,
    scorer: Any,
    *,
    api_base: str = FINK_LSST_API_BASE,
    client: Optional[httpx.Client] = None,
    retry_budget=None,
) -> Optional[Dict[str, Any]]:
    if scorer is None or not (getattr(scorer, "v5_cutout_fusion", None) or getattr(scorer, "v91_physics_fusion", None)):
        return None
    oid_str = str(dia_object_id)
    if not oid_str.isdigit():
        return None
    own = client is None
    cli = client or httpx.Client(timeout=6.0, follow_redirects=True)
    base = api_base.rstrip("/")
    try:
        rs = stamp_request(cli, f"{base}/api/v1/sources", retry_budget=retry_budget,
                           json={"diaObjectId": oid_str, "columns": _FINK_SRC_COLS})
        if rs.status_code != 200:
            return None
        srows = _object_sources(rs.json(), oid_str)
        selected = _best_source(srows)
        if selected is None:
            return _extract_cutout_dict(srows, None)
        dsid = str(selected["r:diaSourceId"])
        rc = stamp_request(cli, f"{base}/api/v1/cutouts", retry_budget=retry_budget,
                           json={"diaSourceId": dsid, "kind": "All", "output-format": "array"})
        cj = rc.json() if rc.status_code == 200 else None
        return _extract_cutout_dict(srows, selected, cj)
    except Exception:
        return None
    finally:
        if own:
            cli.close()


async def fetch_fink_diaobject_async(
    dia_object_id: str,
    scorer: Any,
    *,
    api_base: str = FINK_LSST_API_BASE,
) -> Optional[Dict[str, Any]]:
    if scorer is None or not getattr(scorer, "v91_physics_fusion", None):
        return None
    oid_str = str(dia_object_id)
    if not oid_str.isdigit():
        return None
    try:
        async with httpx.AsyncClient(timeout=4.5, follow_redirects=True) as cli:
            ro = await cli.post(
                f"{api_base.rstrip('/')}/api/v1/objects",
                json={"diaObjectId": oid_str, "columns": _FINK_OBJ_COLS, "output-format": "json"},
            )
            if ro.status_code != 200:
                return None
            return _fink_object_row(_safe_json_list(ro), oid_str)
    except Exception:
        return None


def _abs_sin_b(ra_deg: float, dec_deg: float) -> float:
    ra_r, dec_r = math.radians(ra_deg), math.radians(dec_deg)
    sin_b = (
        math.sin(math.radians(27.12825)) * math.sin(dec_r)
        + math.cos(math.radians(27.12825)) * math.cos(dec_r) * math.cos(ra_r - math.radians(192.85948))
    )
    return abs(sin_b)


def _derive_plasticc_and_superclass(
    probs_sky: Dict[str, float],
    row: Dict[str, Any],
    scorer: Any,
) -> Dict[str, Any]:
    """Compute PLAsTiCC/balanced probs & superclass dict consistently from refined sky probs."""
    cls_names = list(getattr(scorer, "class_names", ()) or probs_sky.keys())
    p_sky = np.asarray([max(float(probs_sky.get(c, 0.0)), 1e-8) for c in cls_names], dtype=np.float64)
    p_sky /= float(p_sky.sum())

    if hasattr(scorer, "sky_prior") and hasattr(scorer, "plasticc_prior") and len(scorer.sky_prior) == len(p_sky):
        ratio = np.clip(scorer.plasticc_prior / np.maximum(scorer.sky_prior, 1e-12), 1e-4, 1e4)
        p_pl = p_sky * ratio
        p_pl /= max(float(p_pl.sum()), 1e-12)
        if hasattr(scorer, "q95_plasticc") and len(scorer.q95_plasticc) == len(p_pl):
            cset_pl, _ = _build_conformal_set(p_pl, scorer.q95_plasticc, cls_names)
        else:
            cset_pl = list(row.get("conformal_set_95_plasticc") or [])
        top_pl_idx = int(np.argmax(p_pl))
        top_class_pl = cls_names[top_pl_idx]
        top_prob_pl = round(float(p_pl[top_pl_idx]), 5)
        probs_pl = {cls_names[i]: round(float(p_pl[i]), 5) for i in range(len(cls_names))}
    else:
        probs_pl = dict(row.get("probabilities_plasticc") or probs_sky)
        top_class_pl = str(row.get("top_class_plasticc") or row.get("top_class") or cls_names[0])
        top_prob_pl = float(row.get("top_prob_plasticc") or row.get("top_prob") or 0.0)
        cset_pl = list(row.get("conformal_set_95_plasticc") or [])

    is_v2 = bool(getattr(scorer, "is_v2", True))
    if is_v2 and len(p_sky) == 20:
        sc_raw = broad5_prob_dict(p_sky)
        sc_out = {k: round(float(v), 5) for k, v in sc_raw.items()}
    elif (not is_v2) and len(p_sky) == 14:
        sc_raw = _superclass_probs_v1(p_sky)
        sc_out = {k: round(float(v), 5) for k, v in sc_raw.items()}
    else:
        sc_out = dict(row.get("superclass_probabilities") or {})
    return {
        "top_class_plasticc": top_class_pl,
        "top_prob_plasticc": top_prob_pl,
        "probabilities_plasticc": probs_pl,
        "conformal_set_95_plasticc": cset_pl,
        "superclass_probabilities": sc_out,
    }


def _extract_catalog_meta(matches: Sequence[Dict[str, Any]], antares_cats: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    for m in matches:
        if not m.get("matched"):
            continue
        cat = m.get("catalog")
        if cat == "TNS" and m.get("match_name"):
            meta["tns_name"] = m["match_name"]
            meta.pop("tns_type", None)
            if m.get("otype"):
                meta["tns_type"] = m["otype"]
        elif cat == "VSX" and m.get("otype"):
            meta["vsx_type"] = m["otype"]
        elif cat == "SIMBAD" and m.get("otype"):
            meta["simbad_otype"] = m["otype"]
        elif cat == "GAIA_DR3" and m.get("match_name"):
            meta["gaia_name"] = m["match_name"]
    for c in antares_cats:
        if c.get("catalog") == "tns_public_objects" and c.get("match_name") and "tns_name" not in meta:
            meta["tns_name"] = c["match_name"]
            if c.get("otype"):
                meta["tns_type"] = c["otype"]
    return meta


def apply_multimodal_refinement(
    row: Dict[str, Any],
    scorer: Any,
    *,
    ra_deg: float,
    dec_deg: float,
    matches: Sequence[Dict[str, Any]] = (),
    antares_cats: Sequence[Dict[str, Any]] = (),
    cutout_arrs: Optional[Dict[str, Any]] = None,
    fink_diaobj: Optional[Dict[str, Any]] = None,
    photometry: Optional[Dict[str, Any]] = None,
    allow_phot_only_v91: bool = False,
) -> Dict[str, Any]:
    """Refine an original light-curve score once, or return only catalog metadata."""
    # A previous fusion output is never a valid base for another pass.
    # Legacy objects can still request fresh catalog evidence without a scorer.
    if scorer is not None and str(row.get("model_stage") or "v2.1").startswith(("v3", "v5", "v9")):
        raise ValueError("Refinement needs the original light-curve score")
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
                v32_refined = scorer.refine_with_catalogs(
                    probs_raw,
                    gaia=gaia_m,
                    wise=wise_m,
                    n_obs=int(row.get("n_valid_obs") or 10),
                    jsd=float(row.get("epistemic_jsd") or 0.0),
                    maha_norm=float(row.get("mahalanobis_norm_score") or 0.6),
                    abs_sin_b=_abs_sin_b(ra_deg, dec_deg),
                )
        except Exception:
            v32_refined = None

    base_probs = (
        v32_refined["probabilities"]
        if isinstance(v32_refined, dict) and isinstance(v32_refined.get("probabilities"), dict)
        else probs_raw
    )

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
                    v5_cutout_refined["dia_source_id"] = cutout_arrs.get("dia_source_id")
                    v5_cutout_refined["stamp_meta"] = cutout_arrs.get("stamp_meta")
                    v5_cutout_refined["catalogs_used"] = list((v32_refined or {}).get("catalogs_used") or [])
        except Exception:
            v5_cutout_refined = None

    phot_raw = photometry or row.get("photometry_json") or row.get("photometry")
    if isinstance(phot_raw, str):
        try:
            phot_raw = json.loads(phot_raw)
        except Exception:
            phot_raw = None

    v91_physics_refined = None
    has_v91_modalities = bool(
        has_stamps
        or fink_diaobj
        or (cutout_arrs and cutout_arrs.get("dia_sources"))
        or (allow_phot_only_v91 and isinstance(phot_raw, dict))
    )
    if (
        scorer is not None
        and hasattr(scorer, "refine_with_physics_v91")
        and getattr(scorer, "v91_physics_fusion", None)
        and isinstance(base_probs, dict)
        and "Flat" not in base_probs
        and has_v91_modalities
    ):
        try:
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
                ra_deg=ra_deg,
                dec_deg=dec_deg,
            )
            if isinstance(v91_physics_refined, dict):
                if has_stamps and "Cutout" in (v91_physics_refined.get("modalities_used") or []):
                    v91_physics_refined["dia_source_id"] = cutout_arrs.get("dia_source_id")
                    v91_physics_refined["stamp_meta"] = cutout_arrs.get("stamp_meta")
                else:
                    v91_physics_refined["dia_source_id"] = None
                v91_physics_refined["catalogs_used"] = list((v32_refined or {}).get("catalogs_used") or [])
        except Exception:
            v91_physics_refined = None

    if isinstance(v91_physics_refined, dict):
        best_stage = "v9.1"
        best_ref = v91_physics_refined
    elif isinstance(v5_cutout_refined, dict):
        best_stage = "v5"
        best_ref = v5_cutout_refined
    elif isinstance(v32_refined, dict):
        best_stage = "v3.2"
        best_ref = v32_refined
    else:
        best_stage = str(row.get("model_stage") or "v2.1")
        best_ref = None

    score_update: Optional[Dict[str, Any]] = None
    if isinstance(best_ref, dict) and isinstance(best_ref.get("probabilities"), dict):
        p_sky_dict = best_ref["probabilities"]
        derived = _derive_plasticc_and_superclass(p_sky_dict, row, scorer)
        # An explicitly empty refined set carries information about the new score.
        cset_sky = list(best_ref.get("conformal_set_95", row.get("conformal_set_95")) or [])
        score_update = {
            "top_class": str(best_ref["top_class"]),
            "top_prob": float(best_ref["top_prob"]),
            "probabilities": p_sky_dict,
            "conformal_set_95": cset_sky,
            "conformal_set_size": len(cset_sky),
            "mahalanobis_norm_score": float(row.get("mahalanobis_norm_score") or 0.0),
            "is_ood_95": bool(row.get("is_ood_95")),
            "is_ood_99": bool(row.get("is_ood_99")),
            "epistemic_jsd": float(row.get("epistemic_jsd") or 0.0),
            "is_class99_anomaly_candidate": bool(row.get("is_class99_anomaly_candidate")),
            **derived,
        }

    return {
        "v32_refined": v32_refined,
        "v5_cutout_refined": v5_cutout_refined,
        "v91_physics_refined": v91_physics_refined,
        "best_stage": best_stage,
        "score_update": score_update,
        "catalog_meta": _extract_catalog_meta(matches, antares_cats),
    }


async def enrich_single_alert_async(
    row: Dict[str, Any],
    scorer: Any,
    cat_matcher: Any,
    *,
    photometry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run live async cross-match + `v3.2`/`v5`/`v9.1` refinement for one object."""
    ra_f = float(row["ra_deg"])
    dec_f = float(row["dec_deg"])
    oid = str(row["dia_object_id"])
    locus_id = resolve_antares_locus_id(row)

    (matches, summary), antares_cats, cutout_arrs, fink_diaobj = await asyncio.gather(
        cat_matcher.crossmatch_all(ra_f, dec_f),
        fetch_antares_catalog_matches_async(locus_id, coords=(ra_f, dec_f)),
        fetch_fink_cutouts_and_sources_async(oid, scorer),
        fetch_fink_diaobject_async(oid, scorer),
    )

    matches, summary = _merge_alternatives(matches, summary, antares_cats)
    known_stored = {
        "tns_name": row.get("tns_name"),
        "tns_type": row.get("tns_type"),
        "vsx_type": row.get("vsx_type"),
        "simbad_otype": row.get("simbad_otype"),
        "gaia_name": row.get("gaia_name"),
        "hostgal_photoz": row.get("hostgal_photoz"),
    }

    res = apply_multimodal_refinement(
        row,
        scorer,
        ra_deg=ra_f,
        dec_deg=dec_f,
        matches=matches,
        antares_cats=antares_cats,
        cutout_arrs=cutout_arrs,
        fink_diaobj=fink_diaobj,
        photometry=photometry,
        allow_phot_only_v91=False,
    )

    payload = {
        "dia_object_id": oid,
        "ra_deg": ra_f,
        "dec_deg": dec_f,
        "summary": summary,
        "matches": matches,
        "antares_catalogs": antares_cats,
        "known_stored": known_stored,
        "v32_refined": res["v32_refined"],
        "v5_cutout_refined": res["v5_cutout_refined"],
        "v91_physics_refined": res["v91_physics_refined"],
        "model_stage": res["best_stage"],
    }
    return {
        "payload": payload,
        "score_update": res["score_update"],
        "best_stage": res["best_stage"],
        "catalog_meta": res["catalog_meta"],
    }


def enrich_batch_sync(
    store: LSSTAlertStore,
    scorer: Any,
    cat_matcher: Any,
    *,
    batch_size: int = 24,
    stop_event: Optional[threading.Event] = None,
    max_workers: int = 3,
) -> Dict[str, Any]:
    """Stage-B background worker: batch-enrich un-refined (`v2.1` or stale) alerts to `v9.1`."""
    if scorer is None:
        return {"checked": 0, "upgraded": 0, "errors": 0}
    target_prefix = "v9" if getattr(scorer, "v91_physics_fusion", None) else ("v5" if getattr(scorer, "v5_cutout_fusion", None) else "v3")
    # This store method supplies the saved base for the accepted photometry,
    # including when a previous classification is still visible in the API.
    rows = store.list_alerts_needing_enrichment(limit=batch_size, target_stage_prefix=target_prefix,
                                                antares=not antares_waits(store))
    scheduled = getattr(cat_matcher, "scheduled_bulk", False) is True
    if not rows and not scheduled:
        return {"checked": 0, "upgraded": 0, "errors": 0}

    numeric_oids = [str(r["dia_object_id"]) for r in rows if str(r["dia_object_id"]).isdigit()]
    jobs = {}

    async def _gather_cats() -> List[Any]:
        coords = [(float(r["ra_deg"]), float(r["dec_deg"])) for r in rows]
        if scheduled:
            from .lsst_bulk import scheduled_catalogs
            results, status = await scheduled_catalogs(store, cat_matcher, coords)
            jobs.update(status)
            return results
        if hasattr(cat_matcher, "crossmatch_batch"):
            return await cat_matcher.crossmatch_batch(coords)
        return await asyncio.gather(*(cat_matcher.crossmatch_all(*pair) for pair in coords))

    async def _inputs():
        # Independent providers. Keep a single Fink batch in flight while
        # polling catalog jobs, then join both before refining any object.
        future = None
        if numeric_oids and getattr(scorer, "v91_physics_fusion", None):
            future = asyncio.create_task(asyncio.to_thread(fetch_fink_objects_batch, numeric_oids))
        started = time.monotonic()
        results = await _gather_cats()
        seconds = round(time.monotonic() - started, 2)
        objects = {}
        if future is not None:
            try:
                objects = await future
            except Exception as exc:
                log.debug("Stage-B batch /objects failed: %s", exc)
        return results, seconds, objects

    unavailable, deferred = Counter(), Counter()
    recovered = Counter()
    partial = 0
    upgraded = 0
    errors = 0
    checked = 0

    # Three retry tokens for the whole batch, even during a provider outage.
    retry_budget = threading.Semaphore(3)
    cutouts_used = 0

    def _fetch_one(row):
        """What ANTARES and Fink hold on this object."""
        if stop_event is not None and stop_event.is_set():
            return None
        oid = str(row["dia_object_id"])
        ra = row.get("ra_deg")
        dec = row.get("dec_deg")
        if ra is None or dec is None:
            return None
        ra_f, dec_f = float(ra), float(dec)
        locus_id = resolve_antares_locus_id(row)
        antares_cats = fetch_antares_catalog_matches(locus_id, client=cli, coords=(ra_f, dec_f)) if locus_id else []
        cutout_arrs = fetch_fink_cutouts_and_sources_sync(
            oid, scorer, client=cli, retry_budget=retry_budget,
        ) if oid.isdigit() else None
        return ra_f, dec_f, antares_cats, cutout_arrs

    def _enrich_one(idx_row):
        idx, row = idx_row
        own = fetched[idx].result()
        if own is None or stop_event is not None and stop_event.is_set():
            return None
        ra_f, dec_f, antares_cats, cutout_arrs = own
        oid = str(row["dia_object_id"])
        matches, summary = cat_results[idx]
        matches, summary = _merge_alternatives(matches, summary, antares_cats)
        phot = store.get_lightcurve(oid)
        res = apply_multimodal_refinement(
            row,
            scorer,
            ra_deg=ra_f,
            dec_deg=dec_f,
            matches=matches,
            antares_cats=antares_cats,
            cutout_arrs=cutout_arrs,
            fink_diaobj=fink_objs.get(oid),
            photometry=phot,
            allow_phot_only_v91=True,
        )
        known_stored = {
            "tns_name": row.get("tns_name"),
            "tns_type": row.get("tns_type"),
            "vsx_type": row.get("vsx_type"),
            "simbad_otype": row.get("simbad_otype"),
            "gaia_name": row.get("gaia_name"),
            "hostgal_photoz": row.get("hostgal_photoz"),
        }
        stage_to_store = res["best_stage"]
        if res["score_update"] is not None:
            if target_prefix == "v9" and not stage_to_store.startswith("v9"):
                stage_to_store = f"v9.1-{stage_to_store}"
        elif target_prefix == "v9":
            stage_to_store = "v9.1-base"

        payload = {
            "dia_object_id": oid,
            "ra_deg": ra_f,
            "dec_deg": dec_f,
            "summary": summary,
            "matches": matches,
            "antares_catalogs": antares_cats,
            "known_stored": known_stored,
            "v32_refined": res["v32_refined"],
            "v5_cutout_refined": res["v5_cutout_refined"],
            "v91_physics_refined": res["v91_physics_refined"],
            "model_stage": stage_to_store,
        }
        return row, res, stage_to_store, payload

    workers = max(1, min(int(max_workers), 4))
    # HTTPX clients are thread-safe. Reuse connections within this batch
    # only, closing the pool after the last worker finishes on shutdown.
    hooks = note_rate_limit(store)
    with httpx.Client(timeout=6.0, follow_redirects=True, event_hooks=hooks) as cli, ThreadPoolExecutor(max_workers=workers) as pool:
        # The star catalogs and the objects' own data take about as long, and neither needs the other.
        fetched = [pool.submit(_fetch_one, r) for r in rows]
        cat_results, catalog_seconds, fink_objs = asyncio.run(_inputs())
        for matches, _ in cat_results:
            missing = [m for m in matches if m.get("status") == "error"]
            partial += int(bool(missing))
            unavailable.update(m["catalog"] for m in missing)
            deferred.update(m["catalog"] for m in missing if m.get("raw", {}).get("deferred"))
        futs = {pool.submit(_enrich_one, (i, r)): r["dia_object_id"] for i, r in enumerate(rows)}
        for fut in as_completed(futs):
            if stop_event is not None and stop_event.is_set():
                break
            checked += 1
            try:
                out = fut.result()
                if out is None:
                    continue
                row_m, res, stage_to_store, payload = out
                oid, latest_mjd = str(row_m["dia_object_id"]), row_m.get("latest_mjd")
                recovered.update(m["catalog"] for m in payload["matches"] if m.get("provider") == "ANTARES")
                if res["score_update"] is not None:
                    saved = store.update_enrichment(
                        oid,
                        expected_alert=row_m,
                        score=res["score_update"],
                        model_stage=stage_to_store,
                        enriched_mjd=latest_mjd,
                        enrich_payload=payload,
                        catalog_meta=res["catalog_meta"],
                    )
                    if saved and stage_to_store == res["best_stage"] and stage_to_store.startswith(target_prefix):
                        upgraded += 1
                        refined = payload["v91_physics_refined"] or payload["v5_cutout_refined"] or {}
                        if refined.get("dia_source_id"):
                            cutouts_used += 1
                else:
                    # Mark as checked at latest_mjd so Stage-B does not spin on un-upgradable rows
                    base_score = {
                        "top_class": row_m["top_class"],
                        "top_prob": row_m["top_prob"],
                        "top_class_plasticc": row_m["top_class_plasticc"],
                        "top_prob_plasticc": row_m["top_prob_plasticc"],
                        "probabilities": row_m["probabilities"],
                        "probabilities_plasticc": row_m["probabilities_plasticc"],
                        "superclass_probabilities": row_m["superclass_probabilities"],
                        "conformal_set_95": row_m["conformal_set_95"],
                        "conformal_set_size": row_m["conformal_set_size"],
                        "conformal_set_95_plasticc": row_m["conformal_set_95_plasticc"],
                        "mahalanobis_norm_score": row_m["mahalanobis_norm_score"],
                        "is_ood_95": row_m["is_ood_95"],
                        "is_ood_99": row_m["is_ood_99"],
                        "epistemic_jsd": row_m["epistemic_jsd"],
                        "is_class99_anomaly_candidate": row_m["is_class99_anomaly_candidate"],
                    }
                    store.update_enrichment(
                        oid,
                        expected_alert=row_m,
                        score=base_score,
                        model_stage=stage_to_store,
                        enriched_mjd=latest_mjd,
                        enrich_payload=payload,
                        catalog_meta=res["catalog_meta"],
                    )
            except AntaresWait:
                continue  # Without its ANTARES catalogs it is not refined. It stays in the queue.
            except Exception as exc:
                log.warning("Stage-B enrichment failed for %s: %s", futs[fut], exc)
                errors += 1

    return {"checked": checked, "upgraded": upgraded, "errors": errors, "catalog_jobs": jobs,
            "cutouts_used": cutouts_used, "partial_catalog_rows": partial, "catalog_unavailable": dict(unavailable),
            "catalog_recovered": dict(recovered), "catalog_deferred": dict(deferred), "catalog_seconds": catalog_seconds}
