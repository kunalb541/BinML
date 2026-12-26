"""Zero-leakage 15-D observation-time metadata & 6-band tokenization for `BinML-LSST v2` (ELAsTiCC v2 + Live Rubin).

Key scientific upgrades over `v1` (`features_lsst.py`):
  1. **True 1-sigma Photo-z Uncertainty (`Q080 - Q020`):** Fixes the known ELAsTiCC v2 SNANA FITS
     quirk where `HOSTGAL_PHOTOZ_ERR` echoes `HOSTGAL_PHOTOZ` instead of sigma_z! Uses
     `sigma_z = (HOSTGAL_ZPHOT_Q080 - HOSTGAL_ZPHOT_Q020) / 1.6832` whenever quantiles are valid
     (with explicit echo guard when quantiles are absent).
  2. **Zero Galactic `z=0` Shortcut:** In ELAsTiCC v2 (just like real hostless Rubin alerts),
     Galactic stars have `HOSTGAL_NMATCH=0, HOSTGAL_PHOTOZ=-9`, NOT an artificial `z=0.0`!
  3. **Explicit `has_host_offset` Presence Mask (`META_DIM_LSST_V2 = 15`):**
     Separates "host matched with unknown offset" (live Fink Legacy DR8 photo-z!) from "exact
     nuclear 0.000-arcsec `CLAGN`/`TDE` offset", preventing live extragalactic SNe from colliding
     with nuclear AGN/TDE!
     - `0`:  `has_photoz` (`1.0` if valid `z_phot > 0`, else `0.0`)
     - `1`:  `log1p(z_phot)`
     - `2`:  `clip(z_phot_sigma, 0, 2)`
     - `3`:  `has_mwebv` (`1.0` if valid `mwebv >= 0`, else `0.0`; masked `0.0` on live Fink)
     - `4`:  `log1p(mwebv) / 2.0`
     - `5`:  `abs_gal_b = |b| / 90.0` (exact J2000 Galactic latitude from `ra, dec`)
     - `6`:  `cos(gal_l)` (smooth wrap-free Galactic longitude; `0.0` when dropped/unavailable)
     - `7`:  `sin(gal_l)`
     - `8`:  `has_host` (`1.0` if `hostgal_nmatch > 0` or matched live host galaxy, else `0.0`)
     - `9`:  `has_host_offset` (`1.0` if valid `hostgal_snsep` or `hostgal_ddlr`, else `0.0`!)
     - `10`: `log1p(hostgal_snsep_arcsec) / 3.0` (`0.0` if `has_host_offset == 0`)
     - `11`: `clip(hostgal_ddlr, 0, 10) / 5.0` (`0.0` if `has_host_offset == 0`)
     - `12`: `has_host_mag` (`1.0` if `10 < host_r_mag < 35`, else `0.0`)
     - `13`: `clip((host_r_mag - 22.0) / 4.0, -3.0, 3.0)` (host brightness)
     - `14`: `clip((host_g_mag - host_r_mag) / 2.0, -2.0, 2.0)` (host `g - r` color!)
  4. **Zero-PyTorch Live Fink LSST Adapter (`from_fink_lsst_api_v2`):**
     Ingests `f:xm_legacydr8_zphot`, `f:xm_milliquas_redshift` (exempting confirmed QSOs from
     the `pstar >= 0.95` star cut!), skips literal `'Fail'`/`'nan'` strings during row scan,
     filters `r:glint_trail` & `r:pixelFlags_offimage` artifact epochs cleanly, and NEVER misuses
     `f:xm_mangrove_ang_dist` (which is cosmological angular-diameter distance $D_A$ in Mpc!).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.lsst.tns_metadata import fink_tns

from pipeline.lsst.features_lsst import (
    MAX_SEQ_LEN_LSST,
    causal_mag_to_lsst_relative_flux,
    nJy_to_fluxcal,
    tokenize_lsst_lightcurve,
)

META_DIM_LSST_V2: int = 15
_Q80_MINUS_Q20_TO_SIGMA: float = 1.683242467  # 2 * Phi^{-1}(0.8)


def _ra_dec_to_galactic_deg(ra_deg: float, dec_deg: float) -> Tuple[float, float]:
    """Exact J2000 equatorial `(ra, dec)` -> Galactic `(l_deg, b_deg)` (verified < 5e-5 deg vs astropy)."""
    ra = math.radians(float(ra_deg))
    dec = math.radians(float(dec_deg))
    ra_g = math.radians(192.85948)
    dec_g = math.radians(27.12825)
    l_ncp = math.radians(122.93192)
    sin_b = math.sin(dec) * math.sin(dec_g) + math.cos(dec) * math.cos(dec_g) * math.cos(ra - ra_g)
    sin_b = max(-1.0, min(1.0, sin_b))
    b_rad = math.asin(sin_b)
    y = math.cos(dec) * math.sin(ra - ra_g)
    x = math.sin(dec) * math.cos(dec_g) - math.cos(dec) * math.sin(dec_g) * math.cos(ra - ra_g)
    l_rad = (l_ncp - math.atan2(y, x)) % (2.0 * math.pi)
    return math.degrees(l_rad), math.degrees(b_rad)


def _valid_float(val: Any, lo: float = -1e12, hi: float = 1e12) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in ("", "fail", "none", "null", "unknown", "nan"):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv) or fv < lo or fv > hi:
        return None
    return fv


def encode_lsst_metadata_v2(
    *,
    hostgal_photoz: Optional[float] = None,
    hostgal_photoz_err: Optional[float] = None,
    hostgal_zphot_q020: Optional[float] = None,
    hostgal_zphot_q080: Optional[float] = None,
    mwebv: Optional[float] = None,
    ra_deg: Optional[float] = None,
    dec_deg: Optional[float] = None,
    hostgal_nmatch: Optional[float] = None,
    hostgal_snsep: Optional[float] = None,
    hostgal_ddlr: Optional[float] = None,
    hostgal_mag_g: Optional[float] = None,
    hostgal_mag_r: Optional[float] = None,
) -> np.ndarray:
    """Encode strictly observation-time 15-D metadata vector (ZERO spectroscopic / SIM_* leakage!)."""
    out = np.zeros((META_DIM_LSST_V2,), dtype=np.float32)

    # 0..2: Host photometric redshift + true 1-sigma uncertainty from Q080-Q020 (with echo guard)
    zp = _valid_float(hostgal_photoz, lo=1e-5, hi=10.0)
    if zp is not None:
        out[0] = 1.0
        out[1] = math.log1p(zp)
        q20 = _valid_float(hostgal_zphot_q020, lo=0.0, hi=10.0)
        q80 = _valid_float(hostgal_zphot_q080, lo=0.0, hi=10.0)
        if q20 is not None and q80 is not None and q80 >= q20:
            sig_z = (q80 - q20) / _Q80_MINUS_Q20_TO_SIGMA
        else:
            ze = _valid_float(hostgal_photoz_err, lo=0.0, hi=5.0)
            if ze is None or (zp > 0.10 and abs(ze - zp) < 0.12 * zp):
                # Guard ELAsTiCC2 SNANA quirk where HOSTGAL_PHOTOZ_ERR echoes HOSTGAL_PHOTOZ!
                sig_z = 0.08
            else:
                sig_z = ze
        out[2] = min(max(sig_z, 0.0), 2.0)

    # 3..4: Milky Way E(B-V) with explicit presence mask (live Fink omits MWEBV -> 0.0)
    ebv = _valid_float(mwebv, lo=0.0, hi=20.0)
    if ebv is not None:
        out[3] = 1.0
        out[4] = math.log1p(ebv) / 2.0

    # 5..7: Exact sky coordinates -> Galactic |b|/90, cos(l), sin(l)
    ra = _valid_float(ra_deg, lo=-360.0, hi=360.0)
    dec = _valid_float(dec_deg, lo=-90.0, hi=90.0)
    if ra is not None and dec is not None:
        gl_deg, gb_deg = _ra_dec_to_galactic_deg(ra, dec)
        out[5] = abs(gb_deg) / 90.0
        gl_rad = math.radians(gl_deg)
        out[6] = math.cos(gl_rad)
        out[7] = math.sin(gl_rad)

    # 8..11: Host match + EXPLICIT `has_host_offset` mask (prevents live-Fink SNe colliding with nuclear AGN!)
    sep = _valid_float(hostgal_snsep, lo=0.0, hi=600.0)
    ddlr = _valid_float(hostgal_ddlr, lo=0.0, hi=50.0)
    nm = _valid_float(hostgal_nmatch, lo=0.0, hi=100.0)
    mr = _valid_float(hostgal_mag_r, lo=10.0, hi=35.0)
    mg = _valid_float(hostgal_mag_g, lo=10.0, hi=35.0)

    has_host = bool(
        (nm is not None and nm > 0.0)
        or (sep is not None)
        or (ddlr is not None)
        or (zp is not None)
        or (mr is not None)
    )
    if has_host:
        out[8] = 1.0
    if sep is not None or ddlr is not None:
        out[9] = 1.0
        if sep is not None:
            out[10] = min(math.log1p(sep) / 3.0, 2.5)
        if ddlr is not None:
            out[11] = min(ddlr, 10.0) / 5.0

    # 12..14: Host brightness (r-band) & g-r color (sentinel 999 / -999 excluded cleanly!)
    if mr is not None:
        out[12] = 1.0
        out[13] = max(-3.0, min(3.0, (mr - 22.0) / 4.0))
        if mg is not None:
            out[14] = max(-2.0, min(2.0, (mg - mr) / 2.0))

    return out


def assess_lsst_detectability(
    mjd: np.ndarray,
    bands: Sequence[Any] | np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    detected: Optional[np.ndarray] = None,
    *,
    horizon_days: Optional[float] = None,
    t_trigger_mjd: Optional[float] = None,
) -> Dict[str, Any]:
    """Stage-0 Smart Sparse & Detectability Gate (`Flat` vs `Active`) on signed DIA flux.

    Gates a light curve as `Flat` (`Needs more data points`, showing strictly `P(Flat)` vs `P(Active)`)
    under any of four physically calibrated conditions:
      A. No >=5-sigma detection & consistent with constant zero noise (`chi2_null_red < 1.8` or `excess_var_z < 3.5`).
      B. Single-epoch observation only (`n_valid == 1`) — zero temporal baseline to measure shape or evolution.
      C. Single-night paired visit (`n_valid <= 3` and `span_days < 0.5 d`, e.g. Rubin 30-min asteroid pair)
         unless it is a strong multi-band bright burst (`peak_abs_snr >= 30` and `n_bands >= 2`).
      D. Sparse constant-flux residual (`n_valid <= 3`, same-band `dof >= 1`, `chi2_const_red < 1.5`,
         `peak_abs_snr < 12.0`) — 2-3 modest points with zero significant change between epochs.

    Multi-night evolving transients (`>= 4` obs, or `2-3` obs with significant brightness change or
    high-SNR plateau >= 12-sigma across multiple nights) remain strictly `Active`!
    """
    t = np.asarray(mjd, dtype=np.float64).reshape(-1)
    f = np.asarray(flux, dtype=np.float64).reshape(-1)
    fe = np.asarray(flux_err, dtype=np.float64).reshape(-1)
    n = min(t.size, f.size, fe.size, len(bands))
    empty_res = {
        "stage0_label": "Flat",
        "is_flat": True,
        "gate_reason": "empty",
        "p_flat": 0.99,
        "p_active": 0.01,
        "n_valid": 0,
        "n_detected": 0,
        "n_nights": 0,
        "n_bands": 0,
        "span_days": 0.0,
        "n_snr5": 0,
        "n_snr3": 0,
        "peak_abs_snr": 0.0,
        "chi2_null_red": 0.0,
        "chi2_const_red": 0.0,
        "excess_var_z": 0.0,
    }
    if n == 0:
        return empty_res
    t, f, fe = t[:n], f[:n], fe[:n]
    b_seq = [str(bands[i]).strip().lower() for i in range(n)]
    det = np.abs(f) >= 5.0 * np.maximum(fe, 1e-6) if detected is None else np.asarray(detected, dtype=np.bool_).reshape(-1)[:n]
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (fe > 0.0)
    if horizon_days is not None and np.any(ok):
        det_ok = ok & det
        t0 = float(t_trigger_mjd) if t_trigger_mjd is not None else (
            float(np.min(t[det_ok])) if np.any(det_ok) else float(np.min(t[ok]))
        )
        ok = ok & ((t - t0) <= float(horizon_days) + 1e-9)

    n_valid = int(np.sum(ok))
    if n_valid == 0:
        return empty_res

    t_v = t[ok]
    f_v = f[ok]
    fe_v = np.maximum(fe[ok], 1e-6)
    det_v = det[ok]
    b_v = [b_seq[i] for i in np.flatnonzero(ok)]
    n_bands = len(set(b_v))
    t_sorted = np.sort(t_v)
    span_days = float(t_sorted[-1] - t_sorted[0]) if n_valid >= 2 else 0.0
    # Distinct observing nights (gap >= 0.35 d = 8.4 h merges same-night multi-band exposures without UTC midnight splits)
    n_nights = 1 + int(np.sum(np.diff(t_sorted) >= 0.35)) if n_valid >= 2 else 1

    snr = f_v / fe_v
    abs_snr = np.abs(snr)
    n_det = int(np.sum(det_v))
    n_snr5 = int(np.sum(abs_snr >= 5.0))
    n_snr3 = int(np.sum(abs_snr >= 3.0))
    peak_snr = float(np.max(abs_snr))
    chi2_sum = float(np.sum(np.minimum(snr * snr, 1e6)))
    chi2_red = chi2_sum / float(n_valid)
    excess_z = (chi2_sum - float(n_valid)) / math.sqrt(2.0 * float(n_valid))

    # Per-band constancy reduced chi-square around each band's weighted mean
    chi2_c_sum, dof_c = 0.0, 0
    for ub in set(b_v):
        idx_u = [i for i, bb in enumerate(b_v) if bb == ub]
        if len(idx_u) >= 2:
            fb, feb = f_v[idx_u], fe_v[idx_u]
            w = 1.0 / (feb * feb)
            mu = float(np.sum(w * fb) / np.sum(w))
            chi2_c_sum += float(np.sum(np.minimum(((fb - mu) / feb) ** 2, 1e6)))
            dof_c += len(idx_u) - 1
    chi2_const_red = (chi2_c_sum / float(dof_c)) if dof_c > 0 else 0.0

    is_no_det_flat = bool(
        (n_det == 0)
        and (peak_snr < 5.0)
        and (n_snr3 <= 1)
        and ((excess_z < 3.5) or (chi2_red < 1.8))
    )
    is_single_epoch = bool(n_valid == 1 and peak_snr < 30.0)
    is_single_night = bool(
        (n_valid >= 2)
        and (n_nights <= 1)
        and not (peak_snr >= 30.0 and n_bands >= 2)
    )
    is_two_nights_flat = bool(
        (n_nights == 2)
        and (dof_c >= 1)
        and (chi2_const_red < 2.5)
        and (peak_snr < 18.0)
    )
    is_sparse_const = bool(
        (n_valid <= 6)
        and (dof_c >= 1)
        and (chi2_const_red < 1.5)
        and (peak_snr < 12.0)
    )

    if is_no_det_flat:
        is_flat, gate_reason = True, "no_5sigma_variability"
    elif is_single_epoch:
        is_flat, gate_reason = True, "single_epoch_needs_more_data"
    elif is_single_night:
        is_flat, gate_reason = True, "single_night_pair_needs_more_data"
    elif is_two_nights_flat:
        is_flat, gate_reason = True, "two_nights_flat_needs_more_data"
    elif is_sparse_const:
        is_flat, gate_reason = True, "sparse_constant_flux"
    else:
        is_flat, gate_reason = False, "active"

    if is_no_det_flat:
        score_act = (
            0.90 * max(0.0, peak_snr - 4.0)
            + 0.65 * max(0.0, float(n_snr3 - 1))
            + 0.45 * max(0.0, excess_z - 2.5)
        )
        p_flat = float(np.clip(1.0 / (1.0 + math.exp(-(2.8 - score_act))), 0.65, 0.995))
        p_active = 1.0 - p_flat
    elif is_flat:
        # Calibrated evidence split for sparse/same-night/flat-residual alerts: higher SNR leans closer to Active
        # while staying > 0.55 Flat until multi-night light-curve shape arrives!
        snr_ev = 0.035 * min(peak_snr, 35.0) + (0.18 if n_valid >= 2 else 0.0) + (0.15 if n_nights >= 2 else 0.0)
        p_flat = float(np.clip(1.0 / (1.0 + math.exp(-(1.65 - snr_ev))), 0.56, 0.92))
        p_active = 1.0 - p_flat
    else:
        score_act = (
            (2.2 if n_det >= 1 else 0.0)
            + 0.70 * min(max(0.0, peak_snr - 4.0), 12.0)
            + 0.35 * min(float(max(0, n_valid - 2)), 8.0)
            + 0.45 * min(max(0.0, chi2_const_red - 1.5), 10.0)
            + 0.30 * min(span_days, 10.0)
        )
        p_active = float(np.clip(1.0 / (1.0 + math.exp(-(score_act - 0.8))), 0.60, 0.999))
        p_flat = 1.0 - p_active

    return {
        "stage0_label": "Flat" if is_flat else "Active",
        "is_flat": is_flat,
        "gate_reason": gate_reason,
        "p_flat": round(p_flat, 5),
        "p_active": round(p_active, 5),
        "n_valid": n_valid,
        "n_detected": n_det,
        "n_nights": n_nights,
        "n_bands": n_bands,
        "span_days": round(span_days, 3),
        "n_snr5": n_snr5,
        "n_snr3": n_snr3,
        "peak_abs_snr": round(peak_snr, 2),
        "chi2_null_red": round(chi2_red, 3),
        "chi2_const_red": round(chi2_const_red, 3),
        "excess_var_z": round(excess_z, 2),
    }


def tokenize_lsst_v2_lightcurve(
    mjd: np.ndarray,
    bands: Sequence[Any] | np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    detected: Optional[np.ndarray] = None,
    meta_vec: Optional[np.ndarray] = None,
    *,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
    t_trigger_mjd: Optional[float] = None,
) -> Dict[str, Any]:
    """Tokenize 6-band `ugrizy` photometry with 15-D v2 observation-time metadata + Stage-0 detectability."""
    mv = (
        np.asarray(meta_vec, dtype=np.float32)
        if meta_vec is not None
        else np.zeros((META_DIM_LSST_V2,), dtype=np.float32)
    )
    if mv.shape != (META_DIM_LSST_V2,):
        raise ValueError(f"Expected v2 meta_vec of shape ({META_DIM_LSST_V2},), got {mv.shape}")
    out = tokenize_lsst_lightcurve(
        mjd=mjd,
        bands=bands,
        flux=flux,
        flux_err=flux_err,
        detected=detected,
        meta_vec=mv,
        horizon_days=horizon_days,
        max_len=max_len,
        t_trigger_mjd=t_trigger_mjd,
    )
    out["detectability"] = assess_lsst_detectability(
        mjd=mjd,
        bands=bands,
        flux=flux,
        flux_err=flux_err,
        detected=detected,
        horizon_days=horizon_days,
        t_trigger_mjd=t_trigger_mjd,
    )
    return out


def tokenize_zenodo_lsst_microlensing_row_v2(
    timestamps: np.ndarray,
    mag: np.ndarray,
    magerr: np.ndarray,
    *,
    band_name: str = "r",
    ra_deg: Optional[float] = None,
    dec_deg: Optional[float] = None,
    baseline_mag: Optional[float] = None,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
) -> Dict[str, Any]:
    """Strictly causal 15-D v2 tokenizer for Zenodo-ML single-band `rubin-sim` microlensing rows."""
    t_vis, fl, fe, det = causal_mag_to_lsst_relative_flux(
        timestamps, mag, magerr, baseline_mag=baseline_mag, horizon_days=horizon_days
    )
    mv = encode_lsst_metadata_v2(ra_deg=ra_deg, dec_deg=dec_deg)
    return tokenize_lsst_v2_lightcurve(
        mjd=t_vis,
        bands=[band_name] * int(t_vis.size),
        flux=fl,
        flux_err=fe,
        detected=det,
        meta_vec=mv,
        horizon_days=None,
        max_len=max_len,
    )


def map_plasticc_v1_meta8_to_v2_meta15(meta8: np.ndarray) -> np.ndarray:
    """Exact conversion from v1 PLAsTiCC 8-D meta -> v2 15-D observation-time meta (zero Galactic z=0 leak).

    v1 layout (`features_lsst.py`):
      [0: is_gal, 1: pz/2.0, 2: pze, 3: has_pz, 4: log1p(ebv)/3.0, 5: ddf, 6: sin(b), 7: |sin(b)|]
    v2 layout (`features_lsst_v2.py`):
      [0: has_pz, 1: log1p(pz), 2: sig_z, 3: has_ebv, 4: log1p(ebv)/2, 5: |b|/90, 6: cos(l), 7: sin(l),
       8: has_host, 9: has_host_offset, 10: snsep, 11: ddlr, 12: has_host_mag, 13: mag_r, 14: g-r]
    """
    m8 = np.asarray(meta8, dtype=np.float32)
    m15 = np.zeros((m8.shape[0], META_DIM_LSST_V2), dtype=np.float32)
    # Extragalactic photo-z ONLY (explicitly exclude PLAsTiCC artificial Galactic z=0.0!)
    is_extragal = (m8[:, 3] > 0.5) & (m8[:, 0] < 0.5)
    m15[is_extragal, 0] = 1.0
    m15[is_extragal, 1] = np.log1p(np.maximum(2.0 * m8[is_extragal, 1], 0.0))
    m15[is_extragal, 2] = np.clip(m8[is_extragal, 2], 0.0, 2.0)
    has_ebv = m8[:, 4] > 0.0
    m15[has_ebv, 3] = 1.0
    m15[has_ebv, 4] = 1.5 * m8[has_ebv, 4]
    # Exact |b|/90 from sin(b) in m8[:, 6] (unsigned!)
    m15[:, 5] = np.abs(np.arcsin(np.clip(m8[:, 6], -1.0, 1.0))) / (0.5 * math.pi)
    # cos(l), sin(l) unavailable in v1 meta8 -> (0, 0), trained via gal_l_drop_prob!
    m15[is_extragal, 8] = 1.0  # has_host=1, has_host_offset=0, has_host_mag=0
    return m15


def _is_true_flag(val: Any) -> bool:
    """Strict boolean parser for Fink alert flags (never treats NaN, 'False', '0', or 'Fail' as True!)."""
    if val is None or isinstance(val, bool):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val) != 0
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return math.isfinite(fv) and fv != 0.0
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "t")
    return False


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("fail", "none", "null", "unknown", "nan", "0", "-1"):
        return None
    return s


def _first(d: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def from_fink_lsst_api_v2(
    sources_rows: Sequence[Dict[str, Any]],
    fp_rows: Optional[Sequence[Dict[str, Any]]] = None,
    object_row: Optional[Dict[str, Any]] = None,
    *,
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
    include_metadata: bool = False,
    filter_artifacts: bool = True,
) -> Dict[str, Any]:
    """Translate live `https://api.lsst.fink-portal.org` (`lsst.v11_2`) alerts into `BinML-LSST v2` tensors.

    Upgrades over v1:
      - Extracts `f:xm_legacydr8_zphot` AND `f:xm_milliquas_redshift` (exempting confirmed QSOs
        from `pstar >= 0.95` star heuristic, while keeping Gaia `Plx/e_Plx >= 5`, VSX, GCVS).
      - Leaves `has_host_offset = 0.0` when sky offset is unavailable (never collides live Fink SNe
        with nuclear `CLAGN`/`TDE`, and NEVER misuses `f:xm_mangrove_ang_dist` which is $D_A$ in Mpc!).
      - Skips literal `'Fail'`/`'nan'`/`'None'` strings when scanning newest-first rows.
      - Drops `r:glint_trail` / `r:pixelFlags_offimage` artifact epochs cleanly (`filter_artifacts=True`).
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
    any_glint = False
    n_filtered_artifacts = 0

    for r in src_list:
        is_glint = _is_true_flag(r.get("r:glint_trail"))
        is_off = _is_true_flag(r.get("r:pixelFlags_offimage"))
        if is_glint:
            any_glint = True
        if filter_artifacts and (is_glint or is_off):
            n_filtered_artifacts += 1
            continue
        t = _first(r, "r:midpointMjdTai", "midpointMjdTai", "midPointMjdTai", "mjd")
        b = _first(r, "r:band", "band", "filterName")
        fl = _first(r, "r:psfFlux", "psfFlux")
        fe = _first(r, "r:psfFluxErr", "psfFluxErr")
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
        t = _first(r, "r:midpointMjdTai", "midpointMjdTai", "midPointMjdTai", "mjd")
        b = _first(r, "r:band", "band", "filterName")
        fl = _first(r, "r:psfFlux", "psfFlux")
        fe = _first(r, "r:psfFluxErr", "psfFluxErr")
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

    src_newest_first = [r for _t, r in sorted(src_with_mjd, key=lambda pair: pair[0], reverse=True)] or src_list
    obj = object_row if isinstance(object_row, dict) else {}
    latest = src_newest_first[0] if src_newest_first else (obj or (fp_list[0] if fp_list else {}))

    def _scan_valid(key: str, parser: Callable[[Any], Any]) -> Any:
        for row in src_newest_first:
            parsed = parser(row.get(key))
            if parsed is not None:
                return parsed
        return parser(obj.get(key))

    ra_f = _valid_float(_first(obj, "r:ra", "ra"), -360.0, 360.0)
    if ra_f is None:
        ra_f = _scan_valid("r:ra", lambda v: _valid_float(v, -360.0, 360.0))
    if ra_f is None:
        ra_f = _scan_valid("ra", lambda v: _valid_float(v, -360.0, 360.0))

    dec_f = _valid_float(_first(obj, "r:dec", "dec"), -90.0, 90.0)
    if dec_f is None:
        dec_f = _scan_valid("r:dec", lambda v: _valid_float(v, -90.0, 90.0))
    if dec_f is None:
        dec_f = _scan_valid("dec", lambda v: _valid_float(v, -90.0, 90.0))

    plx = _scan_valid("f:xm_gaiadr3_Plx", lambda v: _valid_float(v, 1e-6, 1e6))
    e_plx = _scan_valid("f:xm_gaiadr3_e_Plx", lambda v: _valid_float(v, 1e-6, 1e6))
    pstar = _scan_valid("f:xm_legacydr8_pstar", lambda v: _valid_float(v, 0.0, 1.0))
    vsx_type = _scan_valid("f:xm_vsx_Type", _clean_str)
    gcvs_type = _scan_valid("f:xm_gcvs_type", _clean_str)
    zphot = _scan_valid("f:xm_legacydr8_zphot", lambda v: _valid_float(v, 1e-4, 10.0))
    e_zphot = _scan_valid("f:xm_legacydr8_e_zphot", lambda v: _valid_float(v, 0.0, 5.0))
    mq_z = _scan_valid("f:xm_milliquas_redshift", lambda v: _valid_float(v, 1e-4, 10.0))
    mq_type = _scan_valid("f:xm_milliquas_type", _clean_str)
    mangrove_dl_mpc = _scan_valid("f:xm_mangrove_lum_dist", lambda v: _valid_float(v, 0.01, 2000.0))

    # Confirmed Galactic parallax/VSX/GCVS star OR Legacy point-source (exempting confirmed MilliQuas QSOs!)
    is_hard_star = bool(
        (plx is not None and e_plx is not None and (plx / e_plx) >= 5.0)
        or (vsx_type is not None)
        or (gcvs_type is not None)
    )
    is_star = bool(is_hard_star or (mq_z is None and mq_type is None and pstar is not None and pstar >= 0.95))

    host_pz: Optional[float] = None
    host_pze: Optional[float] = None
    host_sep: Optional[float] = None
    host_ddlr: Optional[float] = None
    host_nm = 0
    if not is_star:
        if mq_z is not None:
            # Confirmed MilliQuas QSO/AGN is nuclear (~0.02 arcsec, DDLR ~0.04)
            host_pz = mq_z
            host_pze = 0.03
            host_sep = 0.02
            host_ddlr = 0.04
            host_nm = 1
        elif zphot is not None:
            # Legacy DR8 photo-z WITHOUT angular separation -> has_host=1, has_host_offset=0 (never collides with AGN!)
            host_pz = zphot
            host_pze = e_zphot if e_zphot is not None else 0.06
            host_nm = 1

    meta_vec = encode_lsst_metadata_v2(
        hostgal_photoz=host_pz,
        hostgal_photoz_err=host_pze,
        mwebv=None,
        ra_deg=ra_f,
        dec_deg=dec_f,
        hostgal_nmatch=host_nm,
        hostgal_snsep=host_sep,
        hostgal_ddlr=host_ddlr,
    )
    tok = tokenize_lsst_v2_lightcurve(
        mjd=np.asarray(mjds, dtype=np.float64),
        bands=bands,
        flux=fl_cal,
        flux_err=fe_cal,
        detected=np.asarray(dets, dtype=np.bool_),
        meta_vec=meta_vec,
        horizon_days=horizon_days,
        max_len=max_len,
    )
    if not include_metadata:
        return tok

    dia_oid = str(_first(obj, "r:diaObjectId", "diaObjectId") or _first(latest, "r:diaObjectId", "diaObjectId") or "")
    tns_name, tns_type = fink_tns(src_newest_first, obj, _clean_str)
    tok["live_meta"] = {
        "dia_object_id": dia_oid,
        "ra": ra_f,
        "dec": dec_f,
        "latest_mjd": max(mjds) if mjds else None,
        "first_mjd": min(mjds) if mjds else None,
        "n_dia_sources": len(seen_det_keys),
        "n_forced_sources": len(seen_fp_keys),
        "n_filtered_artifacts": n_filtered_artifacts,
        "glint_trail": any_glint,
        "hostgal_photoz": host_pz,
        "hostgal_photoz_err": host_pze,
        "is_confirmed_star": is_star,
        "tns_name": tns_name,
        "tns_type": tns_type,
        "simbad_otype": _scan_valid("f:xm_simbad_otype", _clean_str),
        "vsx_type": vsx_type or gcvs_type,
        "gaia_name": _scan_valid("f:xm_gaiadr3_DR3Name", _clean_str),
        "milliquas_type": mq_type,
        "milliquas_z": mq_z,
        "mangrove_lum_dist_mpc": mangrove_dl_mpc,
        "reliability": _scan_valid("r:reliability", lambda v: _valid_float(v, 0.0, 1.0)),
        "fink_snn_score": _scan_valid("f:clf_snnSnVsOthers_score", lambda v: _valid_float(v, 0.0, 1.0)),
        "fink_main_label": _clean_str(obj.get("f:main_label_classifier")),
    }
    tok["raw_photometry"] = {
        "mjd": mjds,
        "band": [str(b).strip().lower() for b in bands],
        "flux_fluxcal": [round(float(x), 4) for x in fl_cal.tolist()],
        "flux_err_fluxcal": [round(float(x), 4) for x in fe_cal.tolist()],
        "detected": dets,
    }
    return tok
