"""Real-time Rubin Observatory / LSST community broker alert packet adapters.

Translates live alert packets from:
  1. **NOIRLab ANTARES** (`locus` JSON/dict with timeseries + `properties`)
  2. **Fink Broker** (LSST/ZTF AVRO-decoded alert dict: `diaObject`, `diaSource`, `prvDiaSources`, `prvDiaForcedSources`)
  3. **Rubin Science Pipelines DP1 / Alert Packet v7+** (`diaSources` + `forcedSources` in `nJy`, AB ZP=31.4)

directly into `BinMLv6LSST` input tensors and returns structured, calibrated broker triage payloads
(14-class probabilities, 4-way super-class probabilities, 95% Mondrian conformal sets, 128-D
Mahalanobis OOD scores, 3-seed epistemic JSD, and a Class-99 novel-anomaly candidate flag).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.lsst.tns_metadata import fink_tns

from pipeline.lsst.classes_lsst import (
    CLASS_NAMES_LSST,
    CLASS_TO_SUPERCLASS_LSST,
    N_CLASSES_LSST,
    SUPERCLASS_NAMES_LSST,
)
from pipeline.lsst.features_lsst import (
    MAX_SEQ_LEN_LSST,
    NJY_TO_FLUXCAL,
    causal_mag_to_lsst_relative_flux,
    encode_lsst_metadata,
    find_causal_mag_trigger_mjd,
    nJy_to_fluxcal,
    tokenize_lsst_lightcurve,
)
from pipeline.lsst.metrics_lsst import (
    apply_ensemble_prior_mode_probs,
    mix_ensemble_uniform_log_likelihoods,
)
from pipeline.v2.calibrate import TempBiasCalibration


def _first_not_none(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Return the first value in `d` for `keys` that is explicitly not None (AVRO nullable-field safe!)."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def from_lsst_dia_packet(
    dia_sources: Sequence[Dict[str, Any]],
    forced_sources: Optional[Sequence[Dict[str, Any]]] = None,
    dia_object: Optional[Dict[str, Any]] = None,
    *,
    flux_in_nJy: bool = True,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
) -> Dict[str, np.ndarray]:
    """Convert Rubin Science Pipelines (`diaSource` + `diaForcedSource` + `diaObject`) into model tokens.

    Follows official Rubin DP1 / Alert Packet schema (nullable-field safe):
      - time key: `midpointMjdTai` | `midPointMjdTai` | `mjd`
      - band key: `band` | `filterName` | `passband` (`u,g,r,i,z,y`)
      - flux keys: `psfFlux` & `psfFluxErr` (in `nJy` when `flux_in_nJy=True`), or `flux` & `flux_err`
    """
    mjds: List[float] = []
    bands: List[Any] = []
    fluxes: List[float] = []
    errs: List[float] = []
    dets: List[bool] = []

    def _ingest(rows: Sequence[Dict[str, Any]], is_det: bool) -> None:
        for row in rows or ():
            if not isinstance(row, dict):
                continue
            t = _first_not_none(row, "midpointMjdTai", "midPointMjdTai", "mjd")
            b = _first_not_none(row, "band", "filterName", "passband")
            psf_fl = row.get("psfFlux")
            psf_fe = row.get("psfFluxErr")
            try:
                if psf_fl is not None and psf_fe is not None:
                    fl_val = float(psf_fl) * (NJY_TO_FLUXCAL if flux_in_nJy else 1.0)
                    fe_val = float(psf_fe) * (NJY_TO_FLUXCAL if flux_in_nJy else 1.0)
                else:
                    fl_raw = row.get("flux")
                    fe_raw = row.get("flux_err")
                    if fl_raw is None or fe_raw is None:
                        continue
                    fl_val = float(fl_raw) * (NJY_TO_FLUXCAL if flux_in_nJy else 1.0)
                    fe_val = float(fe_raw) * (NJY_TO_FLUXCAL if flux_in_nJy else 1.0)
                if t is None or b is None:
                    continue
                tv = float(t)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(tv) and math.isfinite(fl_val) and math.isfinite(fe_val) and fe_val > 0.0):
                continue
            raw_det = row.get("detected_bool")
            det_val = is_det if raw_det is None else bool(raw_det)
            mjds.append(tv)
            bands.append(b)
            fluxes.append(fl_val)
            errs.append(fe_val)
            dets.append(det_val)

    _ingest(dia_sources, is_det=True)
    if forced_sources:
        _ingest(forced_sources, is_det=False)

    obj = dia_object or {}
    meta_vec = encode_lsst_metadata(
        hostgal_photoz=_first_not_none(obj, "hostgal_photoz", "photoz"),
        hostgal_photoz_err=_first_not_none(obj, "hostgal_photoz_err", "photoz_err"),
        mwebv=_first_not_none(obj, "mwebv", "ebv"),
        ddf_bool=_first_not_none(obj, "ddf_bool", default=0),
        ra_deg=_first_not_none(obj, "ra"),
        dec_deg=_first_not_none(obj, "decl", "dec"),
    )
    return tokenize_lsst_lightcurve(
        mjd=np.asarray(mjds, dtype=np.float64),
        bands=bands,
        flux=np.asarray(fluxes, dtype=np.float64),
        flux_err=np.asarray(errs, dtype=np.float64),
        detected=np.asarray(dets, dtype=np.bool_),
        meta_vec=meta_vec,
        horizon_days=horizon_days,
        max_len=max_len,
    )


def from_fink_alert(
    alert: Dict[str, Any],
    *,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
) -> Dict[str, np.ndarray]:
    """Convert a Fink LSST AVRO alert packet (`diaSource`, `prvDiaSources`, `prvDiaForcedSources`, `diaObject`)."""
    sources: List[Dict[str, Any]] = []
    if isinstance(alert.get("prvDiaSources"), list):
        sources.extend(alert["prvDiaSources"])
    if isinstance(alert.get("diaSource"), dict):
        sources.append(alert["diaSource"])
    forced = alert.get("prvDiaForcedSources") or []
    dia_obj = dict(alert.get("diaObject") or {})
    if _first_not_none(dia_obj, "ra") is None and isinstance(alert.get("diaSource"), dict):
        dia_obj["ra"] = alert["diaSource"].get("ra")
        dia_obj["decl"] = _first_not_none(alert["diaSource"], "decl", "dec")
    return from_lsst_dia_packet(
        dia_sources=sources,
        forced_sources=forced,
        dia_object=dia_obj,
        flux_in_nJy=True,
        horizon_days=horizon_days,
        max_len=max_len,
    )


def from_antares_locus(
    locus: Dict[str, Any],
    *,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
) -> Dict[str, np.ndarray]:
    """Convert a NOIRLab ANTARES locus JSON payload (`ra`, `dec`, `properties`, `alerts`/`timeseries`).

    Handles mixed-unit packets cleanly (per-row `psfFlux` nJy -> FLUXCAL vs FLUXCAL `flux`/`ant_flux`),
    merges flux and magnitude rows without dropping either, handles explicit `None` fields safely, and
    performs strictly causal baseline estimation when `horizon_days` is specified on magnitude rows!
    """
    props = locus.get("properties") or {}
    rows = locus.get("alerts") or locus.get("timeseries") or []
    t_parts: List[np.ndarray] = []
    b_parts: List[Any] = []
    f_parts: List[np.ndarray] = []
    e_parts: List[np.ndarray] = []
    d_parts: List[np.ndarray] = []

    mjds_f, bands_f, fluxes_f, errs_f, dets_f = [], [], [], [], []
    mag_rows: Dict[str, List[Tuple[float, float, float]]] = {}

    for r in rows:
        p = r.get("properties") if isinstance(r.get("properties"), dict) else r
        t = _first_not_none(p, "lsst_diaSource_midpointMjdTai", "ant_mjd", "mjd", "midpointMjdTai", "midPointMjdTai")
        b = _first_not_none(p, "lsst_diaSource_band", "ant_passband", "band", "passband", "filterName")
        if t is None or b is None:
            continue

        # Per-row unit handling: `lsst_diaSource_psfFlux` / `psfFlux` is always Rubin nJy (ZP=31.4); `flux`/`ant_flux` is FLUXCAL (ZP=27.5)
        psf_fl = _first_not_none(p, "lsst_diaSource_psfFlux", "psfFlux")
        psf_fe = _first_not_none(p, "lsst_diaSource_psfFluxErr", "psfFluxErr")
        if psf_fl is not None and psf_fe is not None:
            fl_c, fe_c = nJy_to_fluxcal(np.array([float(psf_fl)]), np.array([float(psf_fe)]))
            raw_det = p.get("detected_bool")
            mjds_f.append(float(t))
            bands_f.append(b)
            fluxes_f.append(float(fl_c[0]))
            errs_f.append(float(fe_c[0]))
            dets_f.append(True if raw_det is None else bool(raw_det))
            continue

        cal_fl = _first_not_none(p, "ant_flux", "flux")
        cal_fe = _first_not_none(p, "ant_flux_err", "flux_err")
        if cal_fl is not None and cal_fe is not None:
            raw_det = p.get("detected_bool")
            mjds_f.append(float(t))
            bands_f.append(b)
            fluxes_f.append(float(cal_fl))
            errs_f.append(float(cal_fe))
            dets_f.append(True if raw_det is None else bool(raw_det))
            continue

        m = _first_not_none(p, "ant_mag", "mag")
        me = _first_not_none(p, "ant_magerr", "magerr", "mag_err")
        if m is not None and me is not None:
            mag_rows.setdefault(str(b), []).append((float(t), float(m), float(me)))

    # Compute a SINGLE global causal trigger across flux + ALL magnitude bands BEFORE baseline estimation
    t_trig_global: Optional[float] = None
    t_cut_global: Optional[float] = None
    if horizon_days is not None:
        trig_cands: List[float] = []
        early_cands: List[float] = []
        if mjds_f:
            tf = np.asarray(mjds_f, dtype=np.float64)
            ff = np.asarray(fluxes_f, dtype=np.float64)
            ef = np.asarray(errs_f, dtype=np.float64)
            df = np.asarray(dets_f, dtype=np.bool_)
            ok_f = np.isfinite(tf) & np.isfinite(ff) & np.isfinite(ef) & (ef > 1e-6)
            if np.any(ok_f):
                tf_ok, ff_ok, ef_ok, df_ok = tf[ok_f], ff[ok_f], ef[ok_f], df[ok_f]
                early_cands.append(float(np.min(tf_ok)))
                det_hit = df_ok if np.any(df_ok) else (np.abs(ff_ok) >= 5.0 * ef_ok)
                if np.any(det_hit):
                    trig_cands.append(float(np.min(tf_ok[det_hit])))
        for pts in mag_rows.values():
            arr = np.asarray(pts, dtype=np.float64)
            ok_m = (
                np.isfinite(arr[:, 0])
                & np.isfinite(arr[:, 1])
                & np.isfinite(arr[:, 2])
                & (arr[:, 2] > 1e-6)
                & (arr[:, 2] < 5.0)
                & (arr[:, 1] > 0.0)
                & (arr[:, 1] < 40.0)
            )
            if np.any(ok_m):
                early_cands.append(float(np.min(arr[ok_m, 0])))
                tm_trig = find_causal_mag_trigger_mjd(arr[:, 0], arr[:, 1], arr[:, 2])
                if tm_trig is not None:
                    trig_cands.append(tm_trig)
        if trig_cands:
            t_trig_global = min(trig_cands)
        elif early_cands:
            t_trig_global = min(early_cands)
        if t_trig_global is not None:
            t_cut_global = t_trig_global + float(horizon_days)

    if mjds_f:
        tf = np.asarray(mjds_f, dtype=np.float64)
        ff = np.asarray(fluxes_f, dtype=np.float64)
        ef = np.asarray(errs_f, dtype=np.float64)
        df = np.asarray(dets_f, dtype=np.bool_)
        if t_cut_global is not None:
            vis_f = tf <= t_cut_global
            tf, ff, ef, df = tf[vis_f], ff[vis_f], ef[vis_f], df[vis_f]
            bf_vis = [b for b, keep in zip(bands_f, vis_f.tolist()) if keep]
        else:
            bf_vis = bands_f
        if tf.size > 0:
            t_parts.append(tf)
            b_parts.extend(bf_vis)
            f_parts.append(ff)
            e_parts.append(ef)
            d_parts.append(df)

    if mag_rows:
        for bname, pts in mag_rows.items():
            arr = np.asarray(pts, dtype=np.float64)
            # Strictly causal global horizon truncation BEFORE estimating per-band baseline & FLUXCAL!
            tb, flb, feb, detb = causal_mag_to_lsst_relative_flux(
                arr[:, 0],
                arr[:, 1],
                arr[:, 2],
                horizon_days=None,
                t_cut_mjd=t_cut_global,
            )
            if tb.size > 0:
                t_parts.append(tb)
                b_parts.extend([bname] * int(tb.size))
                f_parts.append(flb)
                e_parts.append(feb)
                d_parts.append(detb)

    mjd_arr = np.concatenate(t_parts) if t_parts else np.zeros(0, dtype=np.float64)
    fl_arr = np.concatenate(f_parts) if f_parts else np.zeros(0, dtype=np.float64)
    fe_arr = np.concatenate(e_parts) if e_parts else np.zeros(0, dtype=np.float64)
    det_arr = np.concatenate(d_parts) if d_parts else np.zeros(0, dtype=np.bool_)

    meta_vec = encode_lsst_metadata(
        hostgal_photoz=_first_not_none(props, "hostgal_photoz", "photoz"),
        hostgal_photoz_err=_first_not_none(props, "hostgal_photoz_err", "photoz_err"),
        mwebv=_first_not_none(props, "mwebv", "ebv", "ant_ebv"),
        ddf_bool=_first_not_none(props, "ddf_bool", default=0),
        ra_deg=_first_not_none(locus, "ra") if _first_not_none(locus, "ra") is not None else _first_not_none(props, "ant_ra", "ra"),
        dec_deg=_first_not_none(locus, "dec", "decl") if _first_not_none(locus, "dec", "decl") is not None else _first_not_none(props, "ant_dec", "dec", "decl"),
    )
    # Already globally truncated to `t_cut_global` when `horizon_days` is set -> pass `t_trigger_mjd` cleanly
    return tokenize_lsst_lightcurve(
        mjd=mjd_arr,
        bands=b_parts,
        flux=fl_arr,
        flux_err=fe_arr,
        detected=det_arr,
        meta_vec=meta_vec,
        horizon_days=None,
        max_len=max_len,
        t_trigger_mjd=t_trig_global,
    )


def _safe_finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _safe_nonneg_float(val: Any) -> Optional[float]:
    fv = _safe_finite_float(val)
    return fv if (fv is not None and fv >= 0.0) else None


def _safe_pos_float(val: Any) -> Optional[float]:
    fv = _safe_finite_float(val)
    return fv if (fv is not None and fv > 0.0) else None


def _clean_xm_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("fail", "none", "null", "unknown", "nan", "0", "-1"):
        return None
    return s


def from_fink_lsst_api(
    sources_rows: Sequence[Dict[str, Any]],
    fp_rows: Optional[Sequence[Dict[str, Any]]] = None,
    object_row: Optional[Dict[str, Any]] = None,
    *,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
    include_metadata: bool = False,
) -> Dict[str, Any]:
    """Translate live `https://api.lsst.fink-portal.org` (`lsst.v11_2`) `/sources` + `/fp` JSON into `BinMLv6LSST` tensors.

    Handles live Vera C. Rubin Observatory DIA alerts:
      - Merges `diaSource` detections (`detected=True`) with `diaForcedSource` forced photometry
        (`detected=False`, deduplicated by `(band, round(mjd, 4))` so detections are never doubled
        while preserving signed negative baseline flux!).
      - Converts Rubin `r:psfFlux` / `r:psfFluxErr` from `nJy` (AB ZP=31.4) to FLUXCAL (ZP=27.5).
      - Infers contextual `hostgal_photoz` cleanly without falsely forcing Galactic on uncatalogued SNe:
          1. Confirmed Gaia DR3 star (`Plx / e_Plx > 5`) or VSX/GCVS star or `pstar >= 0.95` -> `hostgal_photoz = 0.0`
          2. Legacy Survey DR8 host galaxy (`zphot > 0`) -> `hostgal_photoz = zphot, err = e_zphot`
          3. Otherwise (hostless / uncatalogued) -> `hostgal_photoz = None` (`has_photoz = 0.0`)
    """
    src_list = [r for r in (sources_rows or ()) if isinstance(r, dict)]
    fp_list = [r for r in (fp_rows or ()) if isinstance(r, dict)]

    mjds: List[float] = []
    bands: List[Any] = []
    fluxes_njy: List[float] = []
    errs_njy: List[float] = []
    dets: List[bool] = []
    seen_det_keys = set()
    src_with_mjd: List[Tuple[float, Dict[str, Any]]] = []

    for r in src_list:
        t = _first_not_none(r, "r:midpointMjdTai", "midpointMjdTai", "midPointMjdTai", "mjd")
        b = _first_not_none(r, "r:band", "band", "filterName")
        fl = _first_not_none(r, "r:psfFlux", "psfFlux")
        fe = _first_not_none(r, "r:psfFluxErr", "psfFluxErr")
        if t is None or b is None or fl is None or fe is None:
            continue
        try:
            tf, flf, fef = float(t), float(fl), float(fe)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(tf) and math.isfinite(flf) and math.isfinite(fef) and fef > 0.0):
            continue
        src_with_mjd.append((tf, r))
        key = (str(b).strip().lower(), round(tf, 4))
        if key in seen_det_keys:
            continue
        seen_det_keys.add(key)
        mjds.append(tf)
        bands.append(b)
        fluxes_njy.append(flf)
        errs_njy.append(fef)
        dets.append(True)

    seen_fp_keys = set()
    for r in fp_list:
        t = _first_not_none(r, "r:midpointMjdTai", "midpointMjdTai", "midPointMjdTai", "mjd")
        b = _first_not_none(r, "r:band", "band", "filterName")
        fl = _first_not_none(r, "r:psfFlux", "psfFlux")
        fe = _first_not_none(r, "r:psfFluxErr", "psfFluxErr")
        if t is None or b is None or fl is None or fe is None:
            continue
        try:
            tf, flf, fef = float(t), float(fl), float(fe)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(tf) and math.isfinite(flf) and math.isfinite(fef) and fef > 0.0):
            continue
        key = (str(b).strip().lower(), round(tf, 4))
        if key in seen_det_keys or key in seen_fp_keys:
            continue
        seen_fp_keys.add(key)
        mjds.append(tf)
        bands.append(b)
        fluxes_njy.append(flf)
        errs_njy.append(fef)
        dets.append(False)

    fl_cal, fe_cal = nJy_to_fluxcal(
        np.asarray(fluxes_njy, dtype=np.float64),
        np.asarray(errs_njy, dtype=np.float64),
    )

    # Sort diaSource rows newest-first by midpointMjdTai so chronological ordering never alters metadata!
    src_newest_first = [r for _t, r in sorted(src_with_mjd, key=lambda pair: pair[0], reverse=True)]
    if not src_newest_first:
        src_newest_first = src_list
    obj = object_row if isinstance(object_row, dict) else {}
    latest = src_newest_first[0] if src_newest_first else (obj or (fp_list[0] if fp_list else {}))

    def _scan_src(key: str) -> Any:
        for row in src_newest_first:
            if row.get(key) is not None:
                return row.get(key)
        return obj.get(key)

    ra_f = _safe_finite_float(_first_not_none(obj, "r:ra", "ra"))
    if ra_f is None:
        ra_f = _safe_finite_float(_first_not_none(latest, "r:ra", "ra"))
    dec_f = _safe_finite_float(_first_not_none(obj, "r:dec", "dec"))
    if dec_f is None:
        dec_f = _safe_finite_float(_first_not_none(latest, "r:dec", "dec"))

    # Galactic vs Extragalactic photo-z resolution (strictly observation-time cross-matches!)
    plx = _safe_pos_float(_scan_src("f:xm_gaiadr3_Plx"))
    e_plx = _safe_pos_float(_scan_src("f:xm_gaiadr3_e_Plx"))
    pstar = _safe_pos_float(_scan_src("f:xm_legacydr8_pstar"))
    vsx_type = _clean_xm_str(_scan_src("f:xm_vsx_Type"))
    gcvs_type = _clean_xm_str(_scan_src("f:xm_gcvs_type"))
    zphot = _safe_pos_float(_scan_src("f:xm_legacydr8_zphot"))
    e_zphot = _safe_pos_float(_scan_src("f:xm_legacydr8_e_zphot"))

    is_confirmed_star = bool(
        (plx is not None and e_plx is not None and (plx / e_plx) >= 5.0)
        or (vsx_type is not None)
        or (gcvs_type is not None)
        or (pstar is not None and pstar >= 0.95)
    )
    if is_confirmed_star:
        host_pz: Optional[float] = 0.0
        host_pze: Optional[float] = 0.0
    elif zphot is not None:
        host_pz = zphot
        host_pze = e_zphot if e_zphot is not None else 0.05
    else:
        host_pz = None
        host_pze = None

    mjd_arr = np.asarray(mjds, dtype=np.float64)
    det_arr = np.asarray(dets, dtype=np.bool_)
    # Compute DDF flag causally from visible (post-horizon) observation count (zero future leak!)
    n_visible = int(mjd_arr.size)
    if horizon_days is not None and mjd_arr.size > 0:
        t_trig_est = float(mjd_arr[det_arr].min()) if np.any(det_arr) else float(mjd_arr.min())
        n_visible = int(np.sum(mjd_arr <= (t_trig_est + float(horizon_days))))
    ddf_flag = 1 if n_visible >= 250 else 0

    meta_vec = encode_lsst_metadata(
        hostgal_photoz=host_pz,
        hostgal_photoz_err=host_pze,
        mwebv=None,
        ddf_bool=ddf_flag,
        ra_deg=ra_f,
        dec_deg=dec_f,
    )
    tok = tokenize_lsst_lightcurve(
        mjd=mjd_arr,
        bands=bands,
        flux=fl_cal,
        flux_err=fe_cal,
        detected=det_arr,
        meta_vec=meta_vec,
        horizon_days=horizon_days,
        max_len=max_len,
    )
    if not include_metadata:
        return tok

    dia_oid = str(_first_not_none(obj, "r:diaObjectId", "diaObjectId") or _first_not_none(latest, "r:diaObjectId", "diaObjectId") or "")
    tns_name, tns_type = fink_tns(src_newest_first, obj, _clean_xm_str)
    tok["live_meta"] = {
        "dia_object_id": dia_oid,
        "ra": ra_f,
        "dec": dec_f,
        "latest_mjd": max(mjds) if mjds else None,
        "first_mjd": min(mjds) if mjds else None,
        "n_dia_sources": len(seen_det_keys),
        "n_forced_sources": len(seen_fp_keys),
        "hostgal_photoz": host_pz,
        "hostgal_photoz_err": host_pze,
        "is_confirmed_star": is_confirmed_star,
        "tns_name": tns_name,
        "tns_type": tns_type,
        "simbad_otype": _clean_xm_str(_scan_src("f:xm_simbad_otype")),
        "vsx_type": vsx_type or gcvs_type,
        "gaia_name": _clean_xm_str(_scan_src("f:xm_gaiadr3_DR3Name")),
        "fink_snn_score": _safe_nonneg_float(_scan_src("f:clf_snnSnVsOthers_score")),
        "fink_cats_class": _scan_src("f:clf_cats_class"),
        "fink_cats_score": _safe_nonneg_float(_scan_src("f:clf_cats_score")),
        "fink_main_label": _clean_xm_str(obj.get("f:main_label_classifier")),
    }
    tok["raw_photometry"] = {
        "mjd": mjds,
        "band": [str(b).strip().lower() for b in bands],
        "flux_fluxcal": [round(float(x), 4) for x in fl_cal.tolist()],
        "flux_err_fluxcal": [round(float(x), 4) for x in fe_cal.tolist()],
        "detected": dets,
    }
    return tok


def score_lsst_tokenized_ensemble(
    tok: Dict[str, np.ndarray],
    members: Sequence[Tuple[Any, Any, Any]],
    *,
    ens_calibrator: Optional[TempBiasCalibration] = None,
    ens_temperature: float = 1.0,
    ens_bias: Optional[Sequence[float]] = None,
    member_source_priors: Optional[Sequence[np.ndarray]] = None,
    source_prior: Optional[np.ndarray] = None,
    target_prior: Optional[np.ndarray] = None,
    conformal_q95: Optional[np.ndarray] = None,
    ens_maha_thresholds: Optional[Sequence[float]] = None,
    jsd_ood_threshold: float = 0.08,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Score a single tokenized LSST alert with a calibrated (1..M)-seed PyTorch `BinMLv6LSST` ensemble.

    Lazy-imports `torch` so tokenizers & broker adapters remain 100% zero-PyTorch at runtime!
    Uses the exact same uniform-likelihood mixture -> ensemble `(T_ens, b_ens)` -> analytical Bayes
    prior shift (`PLAsTiCC` or `Rubin-Sky`) formula as `deploy/modal_train_lsst.py` (never distorting
    `target_prior` by `1 / T_ens`), full-ensemble Mahalanobis OOD, valid Mondrian conformal sets
    (including `+inf` uncalibrated quantiles for coverage safety), and Class-99 triage.
    """
    import torch

    with torch.no_grad():
        dev = device or next(members[0][0].parameters()).device
        obs_t = torch.from_numpy(tok["obs_feats"][None]).float().to(dev)
        time_t = torch.from_numpy(tok["times"][None]).float().to(dev)
        band_t = torch.from_numpy(tok["bands"][None]).long().to(dev)
        val_t = torch.from_numpy(tok["valid"][None]).bool().to(dev)
        meta_t = torch.from_numpy(tok["meta"][None]).float().to(dev)
        bstat_t = torch.from_numpy(tok["band_stats"][None]).float().to(dev)

        raw_logits_list, cal_list, md_norm95_list, md_norm99_list = [], [], [], []
        for model, cal, maha in members:
            model.eval()
            logits, embed = model(obs_t, time_t, band_t, val_t, meta_t, bstat_t, return_embed=True)
            raw_logits_list.append(logits.float().cpu().numpy())
            cal_list.append(cal)
            md = float(maha.score(embed.float().cpu().numpy())[0])
            md_norm95_list.append(md / max(float(maha.threshold_95), 1e-12))
            md_norm99_list.append(md / max(float(maha.threshold_99), 1e-12))

    if member_source_priors is not None:
        src_priors = member_source_priors
    elif source_prior is not None:
        src_priors = np.asarray(source_prior, dtype=np.float64)
    else:
        src_priors = np.full(N_CLASSES_LSST, 1.0 / N_CLASSES_LSST, dtype=np.float64)

    lp_unif_mix, jsd_arr = mix_ensemble_uniform_log_likelihoods(raw_logits_list, cal_list, src_priors)
    jsd = float(jsd_arr[0])

    if ens_calibrator is not None:
        eff_ens_cal = ens_calibrator
    else:
        b_arr = np.zeros(N_CLASSES_LSST, dtype=np.float64) if ens_bias is None else np.asarray(ens_bias, dtype=np.float64)
        eff_ens_cal = TempBiasCalibration(
            temperature=max(float(ens_temperature), 1e-4),
            prior_bias=b_arr,
            nll_before=0.0,
            nll_after=0.0,
            ece_before=0.0,
            ece_after=0.0,
            normalize_logits=False,
        )

    probs = apply_ensemble_prior_mode_probs(lp_unif_mix, eff_ens_cal, target_prior=target_prior)[0]
    top_idx = int(np.argmax(probs))

    sc_probs = {name: 0.0 for name in SUPERCLASS_NAMES_LSST}
    for c_idx in range(N_CLASSES_LSST):
        sc_name = SUPERCLASS_NAMES_LSST[CLASS_TO_SUPERCLASS_LSST[c_idx]]
        sc_probs[sc_name] += float(probs[c_idx])

    md_ens = float(np.mean(md_norm95_list))
    md_ens99 = float(np.mean(md_norm99_list))
    if ens_maha_thresholds is not None and len(ens_maha_thresholds) == 2:
        is_m95 = md_ens > float(ens_maha_thresholds[0])
        is_m99 = md_ens > float(ens_maha_thresholds[1])
    else:
        # Consistent across ALL M ensemble members (never member-0-only!)
        is_m95 = md_ens > 1.0
        is_m99 = md_ens99 > 1.0

    conf_set: List[str] = []
    has_finite_conf = False
    if conformal_q95 is not None:
        q95 = np.asarray(conformal_q95, dtype=np.float64)
        # Include `+inf` uncalibrated quantiles to preserve >=95% Mondrian coverage;
        # guard `is_empty_conf` so empty-set OOD only triggers when all quantiles are finite.
        has_finite_conf = bool(np.all(np.isfinite(q95)))
        conf_set = [
            CLASS_NAMES_LSST[c]
            for c in range(N_CLASSES_LSST)
            if (not math.isnan(float(q95[c]))) and ((1.0 - float(probs[c])) <= float(q95[c]))
        ]

    is_empty_conf = has_finite_conf and (len(conf_set) == 0)
    is_class99_cand = bool(is_m99 or (is_m95 and jsd >= jsd_ood_threshold) or is_empty_conf)

    return {
        "top_class": CLASS_NAMES_LSST[top_idx],
        "top_prob": round(float(probs[top_idx]), 5),
        "n_valid_obs": int(tok["n_valid"]),
        "probabilities": {CLASS_NAMES_LSST[c]: round(float(probs[c]), 5) for c in range(N_CLASSES_LSST)},
        "superclass_probabilities": {k: round(v, 5) for k, v in sc_probs.items()},
        "conformal_set_95": conf_set,
        "conformal_set_size": len(conf_set),
        "mahalanobis_norm_score": round(md_ens, 4),
        "is_ood_95": bool(is_m95),
        "is_ood_99": bool(is_m99),
        "epistemic_jsd": round(float(jsd), 5),
        "is_class99_anomaly_candidate": is_class99_cand,
    }
