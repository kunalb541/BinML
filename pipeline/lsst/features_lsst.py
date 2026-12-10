"""Continuous-time, uncertainty-aware feature tokenizer for Rubin/LSST 6-band DIA photometry.

Key astrophysical & anti-leakage design invariants:
  1. **Signed DIA Flux Preservation:** ~43–44% of Rubin/LSST difference-imaging forced-photometry
     points have negative flux (`flux < 0`). We NEVER take `log10(flux)` or convert DIA fluxes
     to magnitudes; instead we use exact signed `asinh` (luptitude-like) flux + signed SNR.
  2. **Strict Causal Prefix Isolation:** When truncating to `horizon_days` after the first
     detection (`t_trigger`), ALL normalizers, time gaps (`dt`), flux slopes, magnitude baselines,
     and per-band summary stats are computed EXCLUSIVELY on the causally visible subset (`mjd <= t_cut`).
  3. **Strict Zero-Leakage Contextual Metadata:** `hostgal_specz`, `true_z`, `true_distmod`,
     and simulation truth columns NEVER enter model inputs. Only live Rubin alert-stream
     metadata (`hostgal_photoz`, `hostgal_photoz_err`, `mwebv`, `ddf_bool`, `is_galactic`,
     Galactic latitude `sin(b)` from `(RA, Dec)`) are encoded — with configurable photo-z
     dropout during training so the model remains accurate when host photo-z is missing.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from pipeline.lsst.classes_lsst import LSST_BAND_TO_IDX, N_BANDS_LSST

MAX_SEQ_LEN_LSST: int = 384
OBS_FEAT_DIM_LSST: int = 9
META_DIM_LSST: int = 8
BAND_STAT_DIM_LSST: int = N_BANDS_LSST * 5  # 30 causal per-band summary features

# Global signed-flux reference scale (PLAsTiCC / SNANA FLUXCAL zero-point 27.5 units)
GLOBAL_FLUX_SCALE: float = 10.0
FLUXCAL_ZP: float = 27.5
# Conversion from Rubin/LSST DP1 / Alert Packet psfFlux [nJy] (AB ZP = 31.4) to FLUXCAL (ZP = 27.5):
#   m_AB = -2.5 log10(F_nJy) + 31.4 = -2.5 log10(F_cal) + 27.5  =>  F_cal = F_nJy * 10^(-0.4 * 3.9)
NJY_TO_FLUXCAL: float = 10.0 ** (-0.4 * (31.4 - FLUXCAL_ZP))  # ~0.027542287


def equatorial_to_galactic_sin_b(ra_deg: float, dec_deg: float) -> float:
    """Compute exact `sin(b_gal)` (J2000 ICRS -> IAU 1958 Galactic) without external dependencies."""
    if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        return 0.0
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    # J2000 North Galactic Pole: alpha_G = 192.85948 deg, delta_G = +27.12825 deg
    ra_g = math.radians(192.85948)
    dec_g = math.radians(27.12825)
    sin_b = math.sin(dec) * math.sin(dec_g) + math.cos(dec) * math.cos(dec_g) * math.cos(ra - ra_g)
    return float(max(-1.0, min(1.0, sin_b)))


def mag_to_lsst_relative_flux(
    mag: np.ndarray,
    mag_err: np.ndarray,
    baseline_mag: Optional[float] = None,
    flux_scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert magnitude light curves (e.g. Zenodo-ML rubin-sim / OGLE / ZTF) to signed FLUXCAL DIA flux.

    Quiescent baseline (`mag == m0`) maps to `flux == 0.0`; brightening (`mag < m0`) maps to
    positive flux; dimming (`mag > m0`) maps to negative flux. When `flux_scale` is None (default),
    uses exact PLAsTiCC FLUXCAL zero-point `27.5`: `F_base = 10**(-0.4 * (m0 - 27.5))`.
    Invalid (`~ok`) positions are sanitized cleanly to `(0.0, 1.0)`.
    """
    m = np.asarray(mag, dtype=np.float64)
    me = np.asarray(mag_err, dtype=np.float64)
    ok = np.isfinite(m) & np.isfinite(me) & (me > 1e-6) & (me < 5.0) & (m > 0.0) & (m < 40.0)
    flux = np.zeros_like(m, dtype=np.float64)
    flux_err = np.ones_like(m, dtype=np.float64)
    if not np.any(ok):
        return flux, flux_err, ok

    m0 = float(baseline_mag) if (baseline_mag is not None and math.isfinite(float(baseline_mag))) else float(np.median(m[ok]))
    scale = float(flux_scale) if (flux_scale is not None and math.isfinite(float(flux_scale)) and float(flux_scale) > 0.0) else float(10.0 ** (-0.4 * (m0 - FLUXCAL_ZP)))
    dm = np.clip(m[ok] - m0, -15.0, 15.0)
    ratio = np.power(10.0, -0.4 * dm)
    ln10_over_2p5 = math.log(10.0) / 2.5
    flux[ok] = (ratio - 1.0) * scale
    flux_err[ok] = np.maximum(ln10_over_2p5 * ratio * me[ok] * scale, 1e-4)
    return flux, flux_err, ok


def find_causal_mag_trigger_mjd(
    mjd: np.ndarray,
    mag: np.ndarray,
    mag_err: np.ndarray,
    baseline_mag: Optional[float] = None,
) -> Optional[float]:
    """Strictly causal first-detection trigger MJD on a single-band magnitude series.

    Returns `None` if no observation satisfies the 5-sigma causal trigger condition
    (never reads future points after index `i`).
    """
    t = np.asarray(mjd, dtype=np.float64)
    m = np.asarray(mag, dtype=np.float64)
    me = np.asarray(mag_err, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(me) & (me > 1e-6) & (me < 5.0) & (m > 0.0) & (m < 40.0)
    if not np.any(ok):
        return None
    t, m, me = t[ok], m[ok], me[ok]
    order = np.argsort(t, kind="mergesort")
    t, m, me = t[order], m[order], me[order]
    if baseline_mag is not None and math.isfinite(float(baseline_mag)):
        z_causal = np.abs(m - float(baseline_mag)) / me
        hits = np.flatnonzero(z_causal >= 5.0)
        return float(t[hits[0]]) if hits.size > 0 else None
    for i in range(3, t.size):
        med_past = float(np.median(m[:i]))
        if abs(float(m[i]) - med_past) >= 5.0 * float(me[i]):
            return float(t[i])
    return None


def causal_mag_to_lsst_relative_flux(
    mjd: np.ndarray,
    mag: np.ndarray,
    mag_err: np.ndarray,
    baseline_mag: Optional[float] = None,
    horizon_days: Optional[float] = None,
    flux_scale: Optional[float] = None,
    t_cut_mjd: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal magnitude -> signed relative FLUXCAL conversion with optional prefix truncation.

    When `t_cut_mjd is not None`, truncates directly to `mjd <= t_cut_mjd` BEFORE computing baseline
    and relative flux (used for multi-band / mixed flux+mag global causal horizons).
    Otherwise when `horizon_days is not None`:
      1. Sorts chronologically.
      2. Detects `t_trigger` strictly causally via `find_causal_mag_trigger_mjd` (never reading future).
      3. Truncates to `mjd <= t_trigger + horizon_days` FIRST.
      4. Computes `baseline_mag` (if None) and relative DIA fluxes EXCLUSIVELY on the visible prefix!

    Returns `(mjd_vis, flux_vis, flux_err_vis, det_vis)` containing only valid visible points.
    """
    t = np.asarray(mjd, dtype=np.float64)
    m = np.asarray(mag, dtype=np.float64)
    me = np.asarray(mag_err, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(me) & (me > 1e-6) & (me < 5.0) & (m > 0.0) & (m < 40.0)
    if not np.any(ok):
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_f, empty_f, empty_f, np.zeros(0, dtype=np.bool_)

    t, m, me = t[ok], m[ok], me[ok]
    order = np.argsort(t, kind="mergesort")
    t, m, me = t[order], m[order], me[order]

    if t_cut_mjd is not None:
        vis = t <= float(t_cut_mjd)
        t, m, me = t[vis], m[vis], me[vis]
    elif horizon_days is not None:
        t_trig = find_causal_mag_trigger_mjd(t, m, me, baseline_mag=baseline_mag)
        if t_trig is None:
            t_trig = float(t[0])
        vis = t <= (t_trig + float(horizon_days))
        t, m, me = t[vis], m[vis], me[vis]

    if t.size == 0:
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_f, empty_f, empty_f, np.zeros(0, dtype=np.bool_)

    fl, fe, ok2 = mag_to_lsst_relative_flux(m, me, baseline_mag=baseline_mag, flux_scale=flux_scale)
    t, fl, fe = t[ok2], fl[ok2], fe[ok2]
    det = np.abs(fl) >= 5.0 * fe
    return t, fl, fe, det


def nJy_to_fluxcal(flux_nJy: np.ndarray, flux_err_nJy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert Rubin Science Pipelines `psfFlux` / `psfFluxErr` in nanoJanskys (AB ZP=31.4) to FLUXCAL (ZP=27.5)."""
    return (
        np.asarray(flux_nJy, dtype=np.float64) * NJY_TO_FLUXCAL,
        np.asarray(flux_err_nJy, dtype=np.float64) * NJY_TO_FLUXCAL,
    )


def parse_band_array(bands: Sequence[Any]) -> np.ndarray:
    """Map integer, integer-valued float (0.0..5.0), or string ('u'..'y' / 'lsstu'..'lssty') band labels to int8 [0..5]."""
    arr = np.asarray(bands)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int8)
    if np.issubdtype(arr.dtype, np.integer):
        out = arr.astype(np.int8)
        return np.where((out >= 0) & (out < N_BANDS_LSST), out, -1).astype(np.int8)
    if np.issubdtype(arr.dtype, np.floating):
        out = np.full(arr.shape, -1, dtype=np.int8)
        fin = np.isfinite(arr) & (np.floor(arr) == arr)
        iv = np.where(fin, arr, -1).astype(np.int64)
        valid = fin & (iv >= 0) & (iv < N_BANDS_LSST)
        out[valid] = iv[valid].astype(np.int8)
        return out
    out = np.full(arr.shape, -1, dtype=np.int8)
    for i, val in enumerate(arr.tolist()):
        if val is None:
            continue
        if isinstance(val, (int, np.integer)):
            iv = int(val)
            if 0 <= iv < N_BANDS_LSST:
                out[i] = iv
            continue
        if isinstance(val, (float, np.floating)):
            if math.isfinite(float(val)) and float(val).is_integer():
                iv = int(val)
                if 0 <= iv < N_BANDS_LSST:
                    out[i] = iv
            continue
        if isinstance(val, (bytes, bytearray, np.bytes_)):
            s = bytes(val).decode("utf-8", errors="ignore").strip().lower()
        else:
            s = str(val).strip().lower()
        if s.startswith("lsst"):
            s = s[4:]
        if s in LSST_BAND_TO_IDX:
            out[i] = LSST_BAND_TO_IDX[s]
        else:
            try:
                fv = float(s)
                if math.isfinite(fv) and fv.is_integer() and 0 <= int(fv) < N_BANDS_LSST:
                    out[i] = int(fv)
            except ValueError:
                pass
    return out


def compute_trigger_mjd(
    mjd: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    detected: Optional[np.ndarray] = None,
    *,
    causal_fallback: bool = False,
) -> float:
    """Return the causal alert-trigger timestamp `t_trigger` (first detection MJD).

    When `causal_fallback=True` (enforced whenever `horizon_days is not None`) and no 5-sigma or
    `detected` observation exists, falls back strictly causally to `float(np.min(mjd))` rather than
    peeking into the future with global `argmax(snr)`.
    """
    if mjd.size == 0:
        return 0.0
    if detected is not None:
        det_m = np.asarray(detected, dtype=np.bool_)
        if np.any(det_m):
            return float(np.min(mjd[det_m]))
    snr = np.abs(flux) / np.maximum(flux_err, 1e-6)
    hi = snr >= 5.0
    if np.any(hi):
        return float(np.min(mjd[hi]))
    if causal_fallback:
        return float(np.min(mjd))
    return float(mjd[int(np.argmax(snr))])


def _select_indices_capped(
    mjd: np.ndarray,
    snr_abs: np.ndarray,
    detected: np.ndarray,
    t_trig: float,
    max_len: int,
) -> np.ndarray:
    """Select up to `max_len` observations strictly preserving chronological order, `t_trigger`, and peak SNR."""
    n = mjd.size
    if n <= max_len:
        return np.arange(n, dtype=np.int64)
    chosen = np.zeros(n, dtype=np.bool_)
    # 1. Always pin exact trigger observation (`t_trigger`) and global peak-SNR observation!
    trig_idx = int(np.argmin(np.abs(mjd - t_trig)))
    peak_idx = int(np.argmax(snr_abs))
    chosen[trig_idx] = True
    chosen[peak_idx] = True

    # 2. Uniform timeline coverage (up to max_len // 2)
    n_unif = max(1, max_len // 2)
    unif_idx = np.unique(np.linspace(0, n - 1, n_unif).round().astype(np.int64))
    chosen[unif_idx] = True

    # 3. Fill remaining budget with highest-SNR & detected observations
    rem = max_len - int(chosen.sum())
    if rem > 0:
        priority = snr_abs + np.where(detected, 50.0, 0.0)
        priority[chosen] = -1.0
        if rem < n:
            top_extra = np.argpartition(priority, -rem)[-rem:]
            chosen[top_extra] = True
        else:
            chosen[:] = True
    return np.flatnonzero(chosen)


def encode_lsst_metadata(
    hostgal_photoz: Optional[float] = None,
    hostgal_photoz_err: Optional[float] = None,
    mwebv: Optional[float] = None,
    ddf_bool: Optional[Any] = None,
    ra_deg: Optional[float] = None,
    dec_deg: Optional[float] = None,
    drop_photoz: bool = False,
) -> np.ndarray:
    """Encode strictly observation-time contextual metadata into `META_DIM_LSST=8` floats.

    NEVER accepts spectroscopic redshift (`hostgal_specz`) or simulation truth labels.
    When `drop_photoz=True` (training augmentation or hostless/Galactic inference), masks
    `hostgal_photoz` and `hostgal_photoz_err` to `0.0` with `has_photoz = 0.0`.
    """
    pz_valid = (
        (not drop_photoz)
        and (hostgal_photoz is not None)
        and math.isfinite(float(hostgal_photoz))
        and float(hostgal_photoz) >= 0.0
    )
    pz = float(np.clip(float(hostgal_photoz), 0.0, 5.0)) if pz_valid else 0.0
    pze_valid = (
        pz_valid
        and (hostgal_photoz_err is not None)
        and math.isfinite(float(hostgal_photoz_err))
        and float(hostgal_photoz_err) >= 0.0
    )
    pze = float(np.clip(float(hostgal_photoz_err), 0.0, 2.0)) if pze_valid else 0.0

    is_gal = 1.0 if (pz_valid and pz == 0.0) else 0.0
    has_pz = 1.0 if pz_valid else 0.0

    ebv = float(mwebv) if (mwebv is not None and math.isfinite(float(mwebv)) and float(mwebv) >= 0.0) else 0.0
    ebv_feat = math.log1p(min(ebv, 20.0)) / 3.0

    ddf = 0.0
    if ddf_bool is not None:
        try:
            fv = float(ddf_bool)
            if math.isfinite(fv) and fv > 0.0:
                ddf = 1.0
        except (TypeError, ValueError):
            ddf = 0.0

    if ra_deg is not None and dec_deg is not None and math.isfinite(float(ra_deg)) and math.isfinite(float(dec_deg)):
        sin_b = equatorial_to_galactic_sin_b(float(ra_deg), float(dec_deg))
        abs_sin_b = abs(sin_b)
    else:
        sin_b = 0.0
        abs_sin_b = 0.0

    return np.asarray(
        [
            is_gal,
            pz / 2.0,
            pze,
            has_pz,
            ebv_feat,
            ddf,
            sin_b,
            abs_sin_b,
        ],
        dtype=np.float32,
    )


def tokenize_lsst_lightcurve(
    mjd: np.ndarray,
    bands: Sequence[Any],
    flux: np.ndarray,
    flux_err: np.ndarray,
    detected: Optional[np.ndarray] = None,
    meta_vec: Optional[np.ndarray] = None,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
    drop_bands: Optional[Sequence[int]] = None,
    t_trigger_mjd: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Tokenize an irregular 6-band Rubin/LSST light curve into fixed-shape model inputs.

    Strictly causal when `horizon_days` is provided: every observation with
    `mjd > t_trigger + horizon_days` is discarded BEFORE computing scales, gaps, slopes,
    and per-band summary statistics.
    """
    t = np.asarray(mjd, dtype=np.float64)
    b = parse_band_array(bands)
    f = np.asarray(flux, dtype=np.float64)
    fe = np.asarray(flux_err, dtype=np.float64)
    if detected is None:
        det = (np.abs(f) >= 5.0 * np.maximum(fe, 1e-6))
    else:
        det = np.asarray(detected, dtype=np.bool_)

    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (fe > 1e-6) & (b >= 0) & (b < N_BANDS_LSST)
    if drop_bands:
        for db in drop_bands:
            ok &= (b != int(db))

    t, b, f, fe, det = t[ok], b[ok], f[ok], fe[ok], det[ok]
    if t.size > 0:
        order = np.argsort(t, kind="mergesort")
        t, b, f, fe, det = t[order], b[order], f[order], fe[order], det[order]

    if t_trigger_mjd is not None and math.isfinite(float(t_trigger_mjd)):
        t_trig = float(t_trigger_mjd)
    else:
        t_trig = compute_trigger_mjd(t, f, fe, det, causal_fallback=(horizon_days is not None)) if t.size > 0 else 0.0
    if horizon_days is not None and t.size > 0:
        vis = t <= (t_trig + float(horizon_days))
        t, b, f, fe, det = t[vis], b[vis], f[vis], fe[vis], det[vis]

    obs_feats = np.zeros((max_len, OBS_FEAT_DIM_LSST), dtype=np.float32)
    times_out = np.zeros((max_len,), dtype=np.float32)
    bands_out = np.zeros((max_len,), dtype=np.int8)
    valid_out = np.zeros((max_len,), dtype=np.bool_)
    band_stats = np.zeros((N_BANDS_LSST, 5), dtype=np.float32)
    meta_out = np.asarray(meta_vec, dtype=np.float32) if meta_vec is not None else np.zeros((META_DIM_LSST,), dtype=np.float32)

    if t.size == 0:
        return {
            "obs_feats": obs_feats,
            "times": times_out,
            "bands": bands_out,
            "valid": valid_out,
            "meta": meta_out,
            "band_stats": band_stats.reshape(-1),
            "n_valid": 0,
        }

    snr_all = np.clip(np.divide(f, np.maximum(fe, 1e-12), out=np.zeros_like(f), where=np.isfinite(f) & np.isfinite(fe)), -1e12, 1e12)
    asinh_glob_all = np.arcsinh(np.clip(f / GLOBAL_FLUX_SCALE, -1e12, 1e12))
    for bi in range(N_BANDS_LSST):
        mb = b == bi
        cnt = int(mb.sum())
        if cnt == 0:
            continue
        band_stats[bi, 0] = 1.0
        band_stats[bi, 1] = math.log1p(cnt) / 5.0
        band_stats[bi, 2] = float(np.max(asinh_glob_all[mb]))
        band_stats[bi, 3] = float(np.min(asinh_glob_all[mb]))
        band_stats[bi, 4] = float(np.arcsinh(np.max(np.abs(snr_all[mb])) / 3.0))

    keep = _select_indices_capped(t, np.abs(snr_all), det, t_trig, max_len)
    t, b, f, fe, det = t[keep], b[keep], f[keep], fe[keep], det[keep]
    n = int(t.size)

    med_err = float(np.median(fe))
    p95_abs = float(np.percentile(np.abs(f), 95.0))
    obj_scale = max(p95_abs, med_err, 1.0)
    if not math.isfinite(obj_scale):
        obj_scale = 1e12

    t_rel = t - t_trig
    dt_any = np.empty(n, dtype=np.float64)
    dt_any[0] = 0.0
    if n > 1:
        dt_any[1:] = np.maximum(np.diff(t), 0.0)

    dt_same = np.zeros(n, dtype=np.float64)
    slope_same = np.zeros(n, dtype=np.float64)
    last_t = np.full(N_BANDS_LSST, np.nan, dtype=np.float64)
    last_f = np.zeros(N_BANDS_LSST, dtype=np.float64)
    last_fe = np.ones(N_BANDS_LSST, dtype=np.float64)
    for i in range(n):
        bi = int(b[i])
        if math.isfinite(last_t[bi]):
            dt_b = max(float(t[i] - last_t[bi]), 0.0)
            dt_same[i] = dt_b
            df_raw = float(f[i]) - float(last_f[bi])
            df_b = max(-1e12, min(1e12, df_raw)) if math.isfinite(df_raw) else (1e12 if df_raw > 0 else -1e12)
            fe_pair = math.hypot(min(float(fe[i]), 1e12), min(float(last_fe[bi]), 1e12))
            denom = max(fe_pair, 1e-6) * max(dt_b, 0.05)
            ratio = max(-1e12, min(1e12, df_b / denom)) if denom > 0.0 else 0.0
            slope_same[i] = math.asinh(ratio)
        last_t[bi] = float(t[i])
        last_f[bi] = float(f[i])
        last_fe[bi] = float(fe[i])

    snr_kept = np.clip(np.divide(f, np.maximum(fe, 1e-12)), -1e12, 1e12)
    obs_feats[:n, 0] = np.arcsinh(np.clip(f / GLOBAL_FLUX_SCALE, -1e12, 1e12)).astype(np.float32)
    obs_feats[:n, 1] = np.arcsinh(np.clip(f / obj_scale, -1e12, 1e12)).astype(np.float32)
    obs_feats[:n, 2] = np.arcsinh(snr_kept / 3.0).astype(np.float32)
    obs_feats[:n, 3] = (np.log1p(np.clip(fe, 0.0, 1e12)) / 5.0).astype(np.float32)
    obs_feats[:n, 4] = det.astype(np.float32)
    obs_feats[:n, 5] = (np.log1p(np.clip(dt_any, 0.0, 1e6)) / 5.0).astype(np.float32)
    obs_feats[:n, 6] = (np.log1p(np.clip(dt_same, 0.0, 1e6)) / 5.0).astype(np.float32)
    obs_feats[:n, 7] = slope_same.astype(np.float32)
    obs_feats[:n, 8] = np.clip(t_rel / 365.25, -3.0, 3.0).astype(np.float32)
    obs_feats = np.nan_to_num(obs_feats, nan=0.0, posinf=30.0, neginf=-30.0)
    band_stats = np.nan_to_num(band_stats, nan=0.0, posinf=30.0, neginf=-30.0)

    times_out[:n] = np.clip(t_rel, -1500.0, 1500.0).astype(np.float32)
    bands_out[:n] = b.astype(np.int8)
    valid_out[:n] = True

    return {
        "obs_feats": obs_feats,
        "times": times_out,
        "bands": bands_out,
        "valid": valid_out,
        "meta": meta_out,
        "band_stats": band_stats.reshape(-1),
        "n_valid": n,
    }
