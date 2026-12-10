"""BinML v2.2 — Audited 12.1-min / 66-s 10-Class Galactic Bulge Simulator & 9-Channel Binner.

Physically verified Roman GBTDS simulator (leaving frozen v1 `pipeline/photometry.py` untouched!):
  1. **Calibrated 66-s ROTAC 2025 Aperture Photometry (`ROMAN_BANDS_V22`):** Applies 3x3 WFI
     encircled-energy aperture corrections (-0.20/-0.18/-0.26 mag) and full 66-s sky+zodiacal+
     unresolved-bulge+thermal+read-noise backgrounds so `SNR(F146=21.2) ~ 110` (`5σ ~ 25.1 AB`),
     `F146` remains deeper than `F087` (+0.65 mag) and `F213` (+1.80 mag) at ALL `bkg_mult`, and
     `_observe_v2` injects the 1-mmag systematic floor into `mag_obs` so `E[z^2] == 1.0` across all
     magnitudes (eliminating the bright-star `intra_chi2` shortcut).
  2. **100% Exact Filter-Wheel Slot Replacement & Real 6h/12h RMDC26 Pauses:** Colour visits
     replace exact displaced 12.1-min F146 slots (random F087/F213 lead), plus 5-8 RMDC26 pauses
     including 15% merged ~12.1 h pauses (`0.46-0.56 d`).
  3. **Physically Bounded Keplerian Eclipsing Binaries + Chromatic T1 != T2 + Diluted BEBs:**
     Keplerian `P^(-2/3)` eclipse width, exact luminosity-bounded primary/secondary depths
     (`d1_b <= k^2/(1+k^2 J_b)`, `d2_b <= k^2 J_b/(1+k^2 J_b)` — 0% unphysical eclipses),
     quadrature-normalized contact EBs, eccentric timing/widths, and shared bulge blending
     `f_s in [0.05, 1.0]` across ALL 10 classes so diluted BEBs explicitly overlap Transits.
  4. **Quadratic Limb-Darkened Mandel-Agol Transits + Single-Transit Cold Planets:** Exact
     circle-circle overlap with `k = sqrt(depth)`, eclipsed-lune midpoint LD radius (<3% error
     even at grazing `z = 1.0`), grazing small planets up to `min(0.98, 1 + 0.5*k)`, and 20%
     single-transit cold planets (`P in [36, 300] d`).
  5. **Full Bulge Diversity & Exact Causal Relabelling:** Shared Mróz+2019 `tE`/`u0` priors for
     `PSPL` and `NonPSPL` with GULLS finite-source single lenses (`rho in [0.001, 1.0]`) and
     Bulge-projected (`beta = -5.5 deg`) annual parallax; grazing FFPs (`u0 <= 1.45*rho`);
     continuous Kowalski+2013 cooling `StellarFlare` (`delta(0^-) == delta(0^+)`) with chromatic
     spots and strict flare-only causal relabelling (`-> Pulsator` or `-> Flat` if no flare falls
     inside `[0, t_cut]`); full v1 `LongPeriodVar` (OSARG/SRV/Mira) & `Eruptive` (DN/WZSge/Bumper).
  6. **Observable Reference Baselines, SNR-Physical Jitter & Non-Saturating `asinh(z/5)` SNR:**
     Caps unobservable faint colour baselines at the 3σ survey limit, guards Season-1 empirical
     quantiles against outburst-only sparse colour bands, uses SNR-physical catalog jitter, and
     compresses SNR smoothly via `asinh(z/5)`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace as _dc_replace
from typing import Dict, Optional, Tuple

import numpy as np

from pipeline.assemble import _pspl_refit_dchi2
from pipeline.generators import (
    GENERATORS as V1_GENERATORS,
    espl_magnification,
    pspl_magnification,
    sample_amp_ratio_k,
)
from pipeline.photometry import (
    ROMAN_BANDS_AUDITED,
    Band,
    BulgeExtinction,
    blend_fraction_in_band,
    observe,
    photometric_sigma,
)
from pipeline.priors import DEFAULT_PRIORS
from .classes_v2 import BAND_BINS_V6, CLASS_NAMES_V2, IN_CH_V6, DetectabilityRuleV2, label_of_v2

WINDOW_DAYS_V2 = 72.0
_BAND_ORDER = ("F146", "F087", "F213")

# Calibrated 66-s ROTAC 2025 3x3-aperture photometry (leaves frozen pipeline/photometry.py untouched!)
# Applies realistic WFI encircled-energy aperture offsets (-0.20, -0.18, -0.26 mag) and full 66-s
# sky + zodiacal + unresolved-bulge + thermal + 9-pixel H4RG-10 read-noise variance:
#   F146: SNR(21.2, bkg=1x) = 109.9, 5σ depth = 25.06 AB, 3σ = 25.63 AB
#   F087: 3σ = 24.98 AB (+0.65 mag shallower than F146 across ALL bkg_mult in [0.5, 10])
#   F213: 3σ = 23.82 AB (+1.80 mag shallower than F146 across ALL bkg_mult in [0.5, 10])
_SAT_SHIFT_66S = 2.5 * math.log10(66.0 / 46.8)  # +0.373 mag fainter saturation for 66s vs 46.8s
ROMAN_BANDS_V22: Dict[str, Band] = {
    "F146": _dc_replace(
        ROMAN_BANDS_AUDITED["F146"],
        zeropoint=27.384,
        background_e2=12000.0,
        saturation_ab=round(ROMAN_BANDS_AUDITED["F146"].saturation_ab + _SAT_SHIFT_66S, 2),
    ),
    "F087": _dc_replace(
        ROMAN_BANDS_AUDITED["F087"],
        zeropoint=26.122,
        background_e2=3800.0,
        saturation_ab=round(ROMAN_BANDS_AUDITED["F087"].saturation_ab + _SAT_SHIFT_66S, 2),
    ),
    "F213": _dc_replace(
        ROMAN_BANDS_AUDITED["F213"],
        zeropoint=25.603,
        background_e2=12500.0,
        saturation_ab=round(ROMAN_BANDS_AUDITED["F213"].saturation_ab + _SAT_SHIFT_66S, 2),
    ),
}
_F087_READ_NOISE_FLOOR_E2 = 900.0  # 9-pixel H4RG-10 read-noise variance floor

# Galactic Bulge ecliptic latitude for geocentric annual parallax projection (Gould 2004)
_BULGE_SIN_BETA = math.sin(math.radians(-5.5))

# Quadratic NIR limb-darkening coefficients (u1, u2) per Roman band (Claret-like G/K/M average)
_QUAD_LD: Dict[str, Tuple[float, float]] = {
    "F087": (0.36, 0.24),
    "F146": (0.21, 0.22),
    "F213": (0.12, 0.18),
}


@dataclass(frozen=True)
class SurveyConfigV2:
    window_days: float = WINDOW_DAYS_V2
    m_base_min: float = 17.5
    m_base_max: float = 26.5
    bkg_mult_min: float = 0.5
    bkg_mult_max: float = 10.0
    snr_threshold: float = 3.0
    min_usable_epochs: int = 20
    apply_filter_wheel_displacement: bool = True
    apply_rmdc_pauses: bool = True
    rules: DetectabilityRuleV2 = DetectabilityRuleV2()


@dataclass
class EventV2:
    true_class: str
    label: str
    label_index: int
    bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]  # band -> (t_days, mag_obs, mag_err)
    m_base_bands: Dict[str, float]
    dchi2_event: float
    dchi2_anomaly: float
    max_amp_mag: float
    params: Dict[str, float]


# --------------------------------------------------------------------------- Intrinsic Bulge SEDs & Photometry
def _planck_bnu(lam_um: float, temp_k: float) -> float:
    hc_k_um = 14387.77  # um * K
    x = min(hc_k_um / max(lam_um * temp_k, 1.0), 80.0)
    return float((lam_um ** -3.0) / max(math.expm1(x), 1e-12))


def _planck_bnu_vec(lam_um: float, temp_k: np.ndarray) -> np.ndarray:
    hc_k_um = 14387.77
    x = np.minimum(hc_k_um / np.maximum(lam_um * temp_k, 1.0), 80.0)
    return (lam_um ** -3.0) / np.maximum(np.expm1(x), 1e-12)


def _planck_ab_offset(lam_um: float, ref_um: float, teff_k: float) -> float:
    """Approximate intrinsic AB magnitude colour m(lam) - m(ref) from a Planck blackbody."""
    f_lam = _planck_bnu(lam_um, teff_k)
    f_ref = _planck_bnu(ref_um, teff_k)
    return float(-2.5 * math.log10(max(f_lam / f_ref, 1e-12)))


def amp_ratio_in_band_v22(band_name: str, ratio_k: float) -> float:
    """Chromatic amplitude ratio relative to I (~0.80 um) using audited ROMAN_BANDS_V22 wavelengths."""
    lam_i, lam_k = 0.80, 2.13
    lam = ROMAN_BANDS_V22[band_name].wavelength_um
    t = math.log(lam / lam_i) / math.log(lam_k / lam_i)
    return float(max(ratio_k, 1e-3) ** t)


def _band_snr_limit_mag(band: Band, snr_threshold: float = 3.0) -> float:
    """Analytic AB magnitude where single-epoch SNR equals ``snr_threshold``."""
    # Solve F / sqrt(F + bkg) = snr_threshold (neglecting tiny 0.001 mag sys_floor at SNR=3)
    s2 = snr_threshold * snr_threshold
    f_lim = 0.5 * (s2 + math.sqrt(s2 * s2 + 4.0 * s2 * band.background_e2))
    return float(band.zeropoint - 2.5 * math.log10(max(f_lim / band.exposure_s, 1e-12)))


def _observe_v2(
    band: Band,
    mag_true: np.ndarray,
    rng: np.random.Generator,
    snr_threshold: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrap frozen v1 `observe()` and inject `band.sys_floor_mag` scatter so E[z^2] == 1 at all mags."""
    usable, mag_obs, mag_err = observe(band, mag_true, rng, snr_threshold, noise_mult=1.0)
    if usable.any() and band.sys_floor_mag > 0.0:
        n_u = int(usable.sum())
        mag_obs[usable] = mag_obs[usable] + rng.normal(0.0, band.sys_floor_mag, size=n_u)
    return usable, mag_obs, mag_err


def _sample_teff_for_class(true_class: str, rng: np.random.Generator) -> float:
    if true_class == "StellarFlare":
        return float(rng.uniform(2900.0, 3900.0))   # cool M-dwarf flare host
    if true_class == "LongPeriodVar":
        return float(rng.uniform(3200.0, 4500.0))   # RGB / AGB giant
    if true_class == "Transit":
        return float(rng.uniform(3300.0, 6400.0))   # M/K/G/F main-sequence dwarf host
    return float(rng.uniform(3300.0, 6800.0))       # general bulge star


def _sample_shared_blending(rng: np.random.Generator) -> float:
    """Shared Galactic Bulge source flux fraction f_s across ALL classes (enables diluted BEBs!)."""
    if rng.random() < 0.30:
        return float(10.0 ** rng.uniform(math.log10(0.05), math.log10(0.25)))
    return float(rng.uniform(0.15, 1.0))


# --------------------------------------------------------------------------- Cadence & Gaps
def _audited_band_grid(
    rng: np.random.Generator,
    cfg: SurveyConfigV2,
) -> Dict[str, np.ndarray]:
    """Generate native 12.1-min F146 and staggered 6-h F087/F213 timestamps with exact wheel & pauses."""
    w = cfg.window_days
    dt146 = ROMAN_BANDS_V22["F146"].cadence_minutes / 1440.0
    dt_col = ROMAN_BANDS_V22["F087"].cadence_minutes / 1440.0
    stride_col = max(int(round(dt_col / dt146)), 2)  # 30 slots = 363.0 min (~6.05 h)
    half_stride = stride_col // 2                    # 15 slots = 181.5 min (~3.025 h stagger)

    phase0 = float(rng.uniform(0.0, dt146))
    t_all = np.arange(phase0, w, dt146, dtype=np.float64)
    if cfg.apply_filter_wheel_displacement and t_all.size > 0:
        # Roman WFI filter-wheel scheduling: exact 12.1-min F146 slots are replaced 1-for-1 by F087/F213
        k0 = int(rng.integers(0, stride_col))
        idx_a = np.arange(k0, t_all.size, stride_col, dtype=np.int64)
        idx_b = np.arange((k0 + half_stride) % stride_col, t_all.size, stride_col, dtype=np.int64)
        if rng.random() < 0.5:
            idx_087, idx_213 = idx_a, idx_b
        else:
            idx_087, idx_213 = idx_b, idx_a
        keep_146 = np.ones(t_all.size, dtype=np.bool_)
        keep_146[idx_087] = False
        keep_146[idx_213] = False
        t146 = t_all[keep_146]
        t087 = t_all[idx_087]
        t213 = t_all[idx_213]
    else:
        col_off = float(rng.uniform(0.0, dt_col))
        t146 = t_all
        t087 = np.arange(col_off % dt_col, w, dt_col, dtype=np.float64)
        t213 = np.arange((col_off + 0.5 * dt_col) % dt_col, w, dt_col, dtype=np.float64)

    # RMDC26 observing pauses: 5-8 pauses of ~6.2 h (0.22-0.29 d) PLUS occasional merged ~12.1 h
    # pauses (0.46-0.56 d) observed in RMDC26 Seasons 1, 2, and 8 (rmdc26_schedule.json).
    if cfg.apply_rmdc_pauses:
        season_end = float(rng.uniform(70.5, w))
        n_pauses = int(rng.integers(5, 9))
        p_starts = rng.uniform(0.8, season_end - 0.8, size=n_pauses)
        is_long = rng.random(size=n_pauses) < 0.15
        p_durs = np.where(
            is_long,
            rng.uniform(0.46, 0.56, size=n_pauses),   # ~11.0-13.4 h merged pauses
            rng.uniform(0.22, 0.29, size=n_pauses),   # ~5.3-7.0 h standard pauses
        )

        def _drop_pauses(arr: np.ndarray) -> np.ndarray:
            if arr.size == 0:
                return arr
            keep = arr <= season_end
            for ps, pd in zip(p_starts, p_durs):
                keep &= ~((arr >= ps) & (arr <= ps + pd))
            return arr[keep]

        t146, t087, t213 = _drop_pauses(t146), _drop_pauses(t087), _drop_pauses(t213)

    return {"F146": t146, "F087": t087, "F213": t213}


# --------------------------------------------------------------------------- Analytic Signal Models
def _espl_magnification(t: np.ndarray, t0: float, tE: float, u0: float, rho: float) -> np.ndarray:
    """Exact Lee et al. (2009) / Yoo et al. (2004) finite-source single-lens magnification."""
    if rho <= 1e-4:
        return pspl_magnification(t, t0, tE, max(abs(u0), 1e-6))
    return espl_magnification(t, t0, tE, max(abs(u0), 1e-6), rho)


def _flare_blackbody_ratios(teff_k: float, t_flare_k: float = 9000.0) -> Dict[str, float]:
    """Self-consistent flare / host Planck contrast ratios normalized to F146 = 1.0."""
    c146 = _planck_bnu(ROMAN_BANDS_V22["F146"].wavelength_um, t_flare_k) / _planck_bnu(
        ROMAN_BANDS_V22["F146"].wavelength_um, teff_k
    )
    out = {}
    for b in _BAND_ORDER:
        lam = ROMAN_BANDS_V22[b].wavelength_um
        cb = _planck_bnu(lam, t_flare_k) / _planck_bnu(lam, teff_k)
        out[b] = float(cb / max(c146, 1e-12))
    return out


def _transit_flux_delta(
    t: np.ndarray,
    period: float,
    t0: float,
    duration: float,
    depth_flux: float,
    b_imp: float,
    u1: float,
    u2: float = 0.0,
) -> np.ndarray:
    """Quadratic limb-darkened Mandel-Agol transit profile with accurate eclipsed-lune LD.

    Uses exact planet-to-star radius ratio `k = sqrt(depth_flux)` for the circle-circle overlap
    fraction and evaluates quadratic limb darkening `I(mu) = 1 - u1*(1 - mu) - u2*(1 - mu)^2` at
    the eclipsed-lune radial midpoint `0.5*(1 + max(z - k, 0))` during partial overlap (<3% error
    even for grazing `z >= 1.0` transits).
    """
    half_dur = 0.5 * max(duration, 0.015)
    k = math.sqrt(max(depth_flux, 1e-6))
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    x = np.abs(phase) / half_dur
    inside = x < 1.0
    delta = np.zeros_like(t, dtype=np.float64)
    if not np.any(inside):
        return delta

    xi = x[inside]
    z_max = 1.0 + k
    span_sq = max(z_max * z_max - b_imp * b_imp, 1e-6)
    z = np.sqrt(b_imp * b_imp + span_sq * (xi * xi))

    overlap = np.zeros_like(z)
    full = z <= (1.0 - k)
    overlap[full] = 1.0
    part = (~full) & (z < (1.0 + k))
    if np.any(part):
        zp = z[part]
        kap0 = np.arccos(np.clip((k * k + zp * zp - 1.0) / (2.0 * k * zp), -1.0, 1.0))
        kap1 = np.arccos(np.clip((1.0 + zp * zp - k * k) / (2.0 * zp), -1.0, 1.0))
        tri = 0.5 * np.sqrt(np.maximum(4.0 * zp * zp - (1.0 + zp * zp - k * k) ** 2, 0.0))
        overlap[part] = np.clip((k * k * kap0 + kap1 - tri) / (math.pi * k * k), 0.0, 1.0)

    # Eclipsed-lune radial midpoint prevents extreme-limb underestimate during ingress/grazing
    r_eff = np.where(part, 0.5 * (1.0 + np.maximum(z - k, 0.0)), z)
    r_eff = np.clip(r_eff, 0.0, 0.9999)
    mu = np.sqrt(np.maximum(1.0 - r_eff * r_eff, 0.0))
    ld_norm = max(1.0 - u1 / 3.0 - u2 / 6.0, 0.25)
    ld = (1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2) / ld_norm
    delta[inside] = -depth_flux * overlap * ld
    return delta


def _flare_flux_delta(
    t: np.ndarray,
    t_peaks: np.ndarray,
    amps_f146: np.ndarray,
    tau_rise: np.ndarray,
    tau_fast: np.ndarray,
    tau_slow: np.ndarray,
    band_lam_um: float,
    teff_k: float,
    t_flare_peak: float,
    t_flare_tail: float,
) -> np.ndarray:
    """Davenport (2014) / Mendoza (2022) flare profile with continuous Kowalski (2013) cooling.

    `T(dt) = T_tail + (T_peak - T_tail) * exp(-max(dt, 0) / tau_cool)` is strictly continuous at
    `dt = 0` (`delta(0^-) == delta(0^+)` to machine precision) while smoothly cooling redward in
    the gradual decay phase.
    """
    delta = np.zeros_like(t, dtype=np.float64)
    lam146 = ROMAN_BANDS_V22["F146"].wavelength_um
    c146_peak = _planck_bnu(lam146, t_flare_peak) / _planck_bnu(lam146, teff_k)
    host_b = _planck_bnu(band_lam_um, teff_k)
    for tp, amp, tr, tf, ts in zip(t_peaks, amps_f146, tau_rise, tau_fast, tau_slow):
        dt = t - tp
        rise = np.where(dt <= 0.0, np.exp(-0.5 * np.clip(dt / max(tr, 1e-4), -40.0, 0.0) ** 2), 0.0)
        pos_dt = np.maximum(dt, 0.0)
        decay = np.where(
            dt > 0.0,
            0.68 * np.exp(-np.clip(pos_dt / max(tf, 1e-4), 0.0, 60.0))
            + 0.32 * np.exp(-np.clip(pos_dt / max(ts, 1e-4), 0.0, 60.0)),
            0.0,
        )
        env = rise + decay
        # Continuous post-peak blackbody cooling from T_peak -> T_tail over tau_cool = 1.5 * tau_fast
        tau_cool = max(1.5 * tf, 1e-4)
        temp_t = np.where(
            dt > 0.0,
            t_flare_tail + (t_flare_peak - t_flare_tail) * np.exp(-np.clip(pos_dt / tau_cool, 0.0, 60.0)),
            t_flare_peak,
        )
        scale_t = (_planck_bnu_vec(band_lam_um, temp_t) / max(host_b, 1e-12)) / max(c146_peak, 1e-12)
        delta += amp * env * scale_t
    return delta


def _pspl_parallax_delta(
    t: np.ndarray,
    t0: float,
    tE: float,
    u0: float,
    rho: float,
    pi_e: float,
    phi_p: float,
    theta_pi: float = 0.0,
) -> np.ndarray:
    """Single-lens ESPL/PSPL with Galactic-Bulge (`beta=-5.5 deg`) geocentric annual parallax."""
    if pi_e <= 1e-4:
        return _espl_magnification(t, t0, tE, u0, rho) - 1.0
    dt = t - t0
    ang = 2.0 * math.pi * dt / 365.25
    # Geocentric Earth-orbit projection onto Bulge sky plane (N/E ellipse with sin|beta| = 0.09585)
    ds_e = (np.cos(ang + phi_p) - math.cos(phi_p)) + ang * math.sin(phi_p)
    ds_n = _BULGE_SIN_BETA * ((np.sin(ang + phi_p) - math.sin(phi_p)) - ang * math.cos(phi_p))
    c_th, s_th = math.cos(theta_pi), math.sin(theta_pi)
    du_par = pi_e * (c_th * ds_e + s_th * ds_n)
    du_perp = pi_e * (-s_th * ds_e + c_th * ds_n)
    u = np.maximum(np.hypot(u0 + du_perp, dt / max(tE, 1e-3) + du_par), 1e-6)
    if rho <= 1e-4:
        amp = (u * u + 2.0) / (u * np.sqrt(u * u + 4.0))
        return amp - 1.0
    return espl_magnification(u, 0.0, 1.0, 0.0, rho) - 1.0


def _eval_class_delta(
    true_class: str,
    t_dict: Dict[str, np.ndarray],
    rng: np.random.Generator,
    window_days: float,
    teff_k: float = 3500.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Sample physical parameters for ``true_class`` and evaluate fractional flux delta per band.

    Returns ``(deltas, params, flare_only_deltas)`` where ``flare_only_deltas`` is non-None only
    for ``StellarFlare`` so causal relabelling checks flare detectability separately from host spots.
    """
    params: Dict[str, float] = {}
    out: Dict[str, np.ndarray] = {}

    if true_class == "Flat":
        return {b: np.zeros_like(t) for b, t in t_dict.items()}, params, None

    if true_class == "PSPL":
        # Share exact Mroz+2019 tE and u0 support with NonPSPL (rejection-sampled tE >= 1.5 d)
        tE = 16.3
        for _ in range(200):
            cand = float(DEFAULT_PRIORS.sample_tE(rng))
            if cand >= 1.5:
                tE = cand
                break
        u0 = max(float(DEFAULT_PRIORS.sample_u0(rng)), 0.002)
        pad = min(0.5 * tE, 0.5 * window_days)
        t0 = float(rng.uniform(-pad, window_days + pad))
        # Large finite-source single lenses (rho in [0.1, 1.0]) matching GULLS/RMDC26!
        r_draw = rng.random()
        if r_draw < 0.35:
            rho = 0.0
        elif r_draw < 0.80:
            rho = float(10.0 ** rng.uniform(-3.0, -1.0))
        else:
            rho = float(10.0 ** rng.uniform(-1.0, 0.0))
        # Bulge-projected annual parallax on 25% of long-tE single lenses
        pi_e = float(10.0 ** rng.uniform(math.log10(0.02), math.log10(0.35))) if (tE > 25.0 and rng.random() < 0.25) else 0.0
        phi_p = float(rng.uniform(0.0, 2.0 * math.pi))
        theta_pi = float(rng.uniform(0.0, 2.0 * math.pi))
        params.update(t0=t0, tE=tE, u0=u0, rho=rho, pi_e=pi_e)
        for b, t in t_dict.items():
            out[b] = _pspl_parallax_delta(t, t0, tE, u0, rho, pi_e, phi_p, theta_pi)
        return out, params, None

    if true_class == "FFP":
        # Sub-day to 1.5-day Free-Floating Planet (Johnson et al. 2020 finite-source ESPL)
        tE = float(10.0 ** rng.uniform(math.log10(0.05), math.log10(1.5)))
        rho = float(10.0 ** rng.uniform(math.log10(0.05), math.log10(5.0)))
        u0_max = max(1.25, 1.45 * rho)
        u0 = float(rng.uniform(0.005, u0_max))
        t0 = float(rng.uniform(0.2, window_days - 0.2))
        params.update(t0=t0, tE=tE, u0=u0, rho=rho)
        for b, t in t_dict.items():
            out[b] = _espl_magnification(t, t0, tE, u0, rho) - 1.0
        return out, params, None

    if true_class == "NonPSPL":
        gen = V1_GENERATORS["NonPSPL"]
        p1 = gen.sample(rng, window_days)
        pad = min(0.5 * p1["tE"], 0.5 * window_days)
        p1["t0"] = float(rng.uniform(-pad, window_days + pad))
        for b, t in t_dict.items():
            out[b] = gen.delta(t, p1, b)
        p1.pop("_delta_cache", None)
        params.update({k: float(v) for k, v in p1.items() if isinstance(v, (int, float))})
        return out, params, None

    if true_class == "Transit":
        # 80% multi-transit (0.5-35 d) + 20% single-transit cold planets (36-300 d; Wilson+2023)
        if rng.random() < 0.20:
            period = float(10.0 ** rng.uniform(math.log10(36.0), math.log10(300.0)))
            t0 = float(rng.uniform(2.0, window_days - 2.0))
        else:
            period = float(10.0 ** rng.uniform(math.log10(0.5), math.log10(35.0)))
            t0 = float(rng.uniform(0.0, min(period, window_days * 0.85)))
        depth_flux = float(10.0 ** rng.uniform(math.log10(0.0028), math.log10(0.045)))
        k = math.sqrt(depth_flux)
        # Allow grazing transits even for small planets (b + k > 1 produces realistic V-shapes)
        b_imp = float(rng.uniform(0.0, min(0.98, 1.0 + 0.5 * k)))
        rho_star = float(np.clip((5778.0 / max(teff_k, 2900.0)) ** 1.6 * 10.0 ** rng.normal(0.0, 0.15), 0.15, 12.0))
        chord = math.sqrt(max((1.0 + k) ** 2 - b_imp * b_imp, 0.04))
        dur = float(np.clip(0.07563 * ((period / rho_star) ** (1.0 / 3.0)) * chord, 0.03, 0.60))
        params.update(period=period, t0=t0, duration=dur, depth_flux=depth_flux, b_imp=b_imp, rho_star=rho_star)
        for b, t in t_dict.items():
            u1, u2 = _QUAD_LD[b]
            out[b] = _transit_flux_delta(t, period, t0, dur, depth_flux, b_imp, u1, u2)
        return out, params, None

    if true_class == "EclipsingBinary":
        period = float(10.0 ** rng.uniform(math.log10(0.22), math.log10(45.0)))
        t0 = float(rng.uniform(0.0, min(period, window_days * 0.9)))
        w_phase = float(np.clip(rng.uniform(0.025, 0.11) * (period ** (-2.0 / 3.0)), 0.0035, 0.18))
        # Physically bounded two-star eclipses: occ_frac in [0.15, 1.0] guarantees <=100% area/flux
        t1_k = max(teff_k, 3200.0)
        t2_k = float(t1_k * rng.uniform(0.55, 1.0))
        k_rad = float(rng.uniform(0.25, 1.0))
        k_sq = k_rad * k_rad
        occ_frac = float(rng.uniform(0.15, 1.0))
        ecc = float(rng.uniform(0.0, 0.35)) if (period > 2.0 and rng.random() < 0.45) else 0.0
        omega = float(rng.uniform(0.0, 2.0 * math.pi))
        sec_phase = float(np.clip(0.5 + (2.0 / math.pi) * ecc * math.cos(omega), 0.25, 0.75))
        w2_phase = float(np.clip(w_phase * ((1.0 + ecc * math.sin(omega)) / max(1.0 - ecc * math.sin(omega), 0.4)), 0.0035, 0.20))
        sec_geom = float(rng.uniform(0.85, 1.15)) if ecc > 0.0 else 1.0
        ellip = float(rng.uniform(0.0, 0.08)) if period < 2.5 else float(rng.uniform(0.0, 0.015))

        lam146 = ROMAN_BANDS_V22["F146"].wavelength_um
        j_146 = _planck_bnu(lam146, t2_k) / max(_planck_bnu(lam146, t1_k), 1e-12)
        d1_ref = float((occ_frac * k_sq) / (1.0 + k_sq * j_146))
        d2_ref = float((min(occ_frac * sec_geom, 1.0) * k_sq * j_146) / (1.0 + k_sq * j_146))
        params.update(
            period=period, t0=t0, d1=d1_ref, d2=d2_ref,
            w_phase=w_phase, ellip=ellip, ecc=ecc, k_rad=k_rad, occ_frac=occ_frac,
        )

        ph_grid = np.linspace(0.0, 1.0, 256, endpoint=False)
        dp_grid = np.minimum(ph_grid, 1.0 - ph_grid)
        ds_grid = np.minimum(np.abs(ph_grid - sec_phase), 1.0 - np.abs(ph_grid - sec_phase))
        el_grid = -ellip * np.cos(4.0 * math.pi * ph_grid)

        for b, t in t_dict.items():
            lam_b = ROMAN_BANDS_V22[b].wavelength_um
            j_b = _planck_bnu(lam_b, t2_k) / max(_planck_bnu(lam_b, t1_k), 1e-12)
            # Exact physical luminosity-weighted eclipse depths (0% >100% violations!)
            d1_b = float((occ_frac * k_sq) / (1.0 + k_sq * j_b))
            d2_b = float((min(occ_frac * sec_geom, 1.0) * k_sq * j_b) / (1.0 + k_sq * j_b))
            # Normalize out-of-eclipse quadrature maximum to delta = 0 (fixes contact-EB depression)
            raw_grid = -d1_b * np.exp(-0.5 * (dp_grid / w_phase) ** 2.4) - d2_b * np.exp(-0.5 * (ds_grid / w2_phase) ** 2.4) + el_grid
            quad_max = float(np.max(raw_grid))

            ph = ((t - t0) / period) % 1.0
            d_p = np.minimum(ph, 1.0 - ph)
            d_s = np.minimum(np.abs(ph - sec_phase), 1.0 - np.abs(ph - sec_phase))
            ec1 = -d1_b * np.exp(-0.5 * (d_p / w_phase) ** 2.4)
            ec2 = -d2_b * np.exp(-0.5 * (d_s / w2_phase) ** 2.4)
            el = -ellip * np.cos(4.0 * math.pi * ph)
            # Re-normalize flux relative to quadrature maximum (1 + raw) / (1 + quad_max) - 1
            out[b] = np.clip((1.0 + ec1 + ec2 + el) / max(1.0 + quad_max, 0.15) - 1.0, -0.92, 0.5)
        return out, params, None

    if true_class == "Pulsator":
        kind = str(rng.choice(["RRab", "RRc", "dSct", "Cepheid", "Spot"], p=[0.35, 0.20, 0.20, 0.15, 0.10]))
        if kind == "RRab":
            period = float(np.clip(rng.normal(0.556, 0.07), 0.35, 0.95))
            amp_i = float(np.clip(rng.normal(0.62, 0.18), 0.15, 1.1))
            harm = [(1.0, 0.0), (0.45, 4.0), (0.30, 2.1), (0.20, 0.4)]
            ratio_k = sample_amp_ratio_k(rng, "RRab")
        elif kind == "RRc":
            period = float(np.clip(rng.normal(0.33, 0.05), 0.20, 0.48))
            amp_i = float(np.clip(rng.normal(0.28, 0.08), 0.08, 0.55))
            harm = [(1.0, 0.0), (0.12, 3.9)]
            ratio_k = sample_amp_ratio_k(rng, "RRc")
        elif kind == "dSct":
            period = float(10.0 ** rng.uniform(math.log10(0.025), math.log10(0.30)))
            amp_i = float(np.clip(rng.normal(0.12, 0.06), 0.025, 0.40))
            harm = [(1.0, 0.0), (0.15, 3.5)]
            ratio_k = sample_amp_ratio_k(rng, "dSct")
        elif kind == "Cepheid":
            period = float(10.0 ** rng.uniform(math.log10(1.0), math.log10(25.0)))
            amp_i = float(rng.uniform(0.18, 1.1))
            harm = [(1.0, 0.0), (0.32, 3.8), (0.15, 1.9)]
            ratio_k = sample_amp_ratio_k(rng, "RRab")
        else:
            period = float(10.0 ** rng.uniform(math.log10(0.5), math.log10(30.0)))
            amp_i = float(10.0 ** rng.uniform(math.log10(0.025), math.log10(0.18)))
            harm = [(1.0, 0.0), (float(rng.uniform(0.15, 0.55)), float(rng.uniform(0.0, 6.28)))]
            ratio_k = float(np.clip(0.65 * 10.0 ** rng.normal(0.0, 0.08), 0.35, 1.0))

        phase0 = float(rng.uniform(0.0, 1.0))
        ph_ref = np.linspace(0.0, 1.0, 512, endpoint=False)
        s_ref = np.zeros_like(ph_ref)
        for k_h, (ah, phi_h) in enumerate(harm, start=1):
            s_ref += ah * np.cos(-2.0 * math.pi * k_h * ph_ref + phi_h)
        s_ref = -s_ref
        mu_ref, ptp_ref = float(np.mean(s_ref)), max(float(np.ptp(s_ref)), 1e-6)
        spot_drift = float(rng.uniform(0.7, 1.3)) if kind == "Spot" else 1.0
        params.update(period=period, amp_i=amp_i, ratio_k=ratio_k)
        for b, t in t_dict.items():
            ph = np.mod(t / period + phase0, 1.0)
            s = np.zeros_like(ph)
            for k_h, (ah, phi_h) in enumerate(harm, start=1):
                s += ah * np.cos(-2.0 * math.pi * k_h * ph + phi_h)
            shape = (-s - mu_ref) / ptp_ref
            if kind == "Spot":
                # Time-based envelope (invariant to pauses/filter-wheel/band cadence differences!)
                shape = shape * (1.0 + (spot_drift - 1.0) * (t / max(window_days, 1e-6)))
            dm = amp_i * amp_ratio_in_band_v22(b, ratio_k) * shape
            out[b] = 10.0 ** (-0.4 * dm) - 1.0
        return out, params, None

    if true_class == "LongPeriodVar":
        # Full v1 peer-reviewed generator: 60% multi-periodic OSARGs + 30% SRVs + 10% Miras
        gen = V1_GENERATORS["LongPeriodVar"]
        p1 = gen.sample(rng, window_days)
        for b, t in t_dict.items():
            out[b] = gen.delta(t, p1, b)
        dom_p = float(p1["periods"][0][0]) if p1.get("periods") else 0.0
        params.update(period=dom_p, amp_i=float(p1["amp_I"]), ratio_k=float(p1["ratio_k"]))
        return out, params, None

    if true_class == "Eruptive":
        # Full v1 peer-reviewed generator: 55% recurrent DN + 15% WZ Sge + 30% Be Bumpers
        gen = V1_GENERATORS["Eruptive"]
        p1 = gen.sample(rng, window_days)
        for b, t in t_dict.items():
            out[b] = gen.delta(t, p1, b)
        params.update(t_start=float(p1["t_start"]), amp_i=float(p1["amp_I"]), ratio_k=float(p1["ratio_k"]))
        return out, params, None

    if true_class == "StellarFlare":
        n_flares = int(rng.choice([1, 1, 1, 2, 3]))
        t_peaks = rng.uniform(0.5, window_days - 0.5, size=n_flares)
        amps_mag = 10.0 ** rng.uniform(math.log10(0.03), math.log10(0.85), size=n_flares)
        amps_flux = 10.0 ** (0.4 * amps_mag) - 1.0
        tau_rise = rng.uniform(0.003, 0.025, size=n_flares)
        tau_fast = rng.uniform(0.012, 0.10, size=n_flares)
        tau_slow = tau_fast * rng.uniform(2.5, 5.0, size=n_flares)
        t_flare_peak = float(rng.uniform(8000.0, 11000.0))
        t_flare_tail = max(5500.0, t_flare_peak - float(rng.uniform(2000.0, 3500.0)))

        # Optional chromatic M-dwarf rotational spot modulation on 40% of flare stars
        add_spot = rng.random() < 0.40
        spot_p = float(10.0 ** rng.uniform(math.log10(0.4), math.log10(15.0)))
        spot_amp_i = float(rng.uniform(0.006, 0.028)) if add_spot else 0.0
        spot_ratio_k = float(np.clip(0.65 * 10.0 ** rng.normal(0.0, 0.08), 0.35, 1.0))
        spot_ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
        params.update(
            n_flares=float(n_flares),
            peak_amp_mag=float(amps_mag.max()),
            t_peak=float(t_peaks.min()),
            t_flare_k=t_flare_peak,
            t_flare_tail_k=t_flare_tail,
            has_spot=1.0 if add_spot else 0.0,
        )
        flare_only: Dict[str, np.ndarray] = {}
        for b, t in t_dict.items():
            fl = _flare_flux_delta(
                t, t_peaks, amps_flux, tau_rise, tau_fast, tau_slow,
                ROMAN_BANDS_V22[b].wavelength_um, teff_k, t_flare_peak, t_flare_tail,
            )
            flare_only[b] = fl
            if add_spot:
                dm_spot = spot_amp_i * amp_ratio_in_band_v22(b, spot_ratio_k) * np.sin(2.0 * math.pi * t / spot_p + spot_ph0)
                spot_delta = 10.0 ** (-0.4 * dm_spot) - 1.0
                out[b] = fl + spot_delta
            else:
                out[b] = fl
        return out, params, flare_only

    raise ValueError(f"Unknown v2 class {true_class!r}")


# --------------------------------------------------------------------------- Event Assembly v2.2
def simulate_event_v2(
    true_class: str,
    rng: np.random.Generator,
    cfg: SurveyConfigV2 = SurveyConfigV2(),
    ext: Optional[BulgeExtinction] = None,
    t_cut_days: float = WINDOW_DAYS_V2,
) -> Optional[EventV2]:
    """Simulate one audited v2.2 10-class Roman GBTDS event with STRICTLY CAUSAL prefix labelling."""
    ext = ext or BulgeExtinction()
    ref_band = ROMAN_BANDS_V22["F146"]
    a_ks = ext.sample_a_ks(rng)
    ext_ref = ext.extinction_mag(ref_band, a_ks)

    # Match bright coverage across Flat, EclipsingBinary (incl. BEBs), and Transit to kill m_base shortcuts
    if true_class in ("Flat", "EclipsingBinary") and rng.random() < 0.60:
        m_base_ref_obs = float(rng.uniform(cfg.m_base_min, min(22.5, cfg.m_base_max)))
    else:
        m_base_ref_obs = float(rng.uniform(cfg.m_base_min, cfg.m_base_max))

    teff = _sample_teff_for_class(true_class, rng)
    f_s_ref = _sample_shared_blending(rng)
    blend_colour = float(rng.normal(0.0, 0.6))
    bkg_mult = float(10.0 ** rng.uniform(math.log10(cfg.bkg_mult_min), math.log10(cfg.bkg_mult_max)))

    t_dict = _audited_band_grid(rng, cfg)
    deltas, params, flare_only = _eval_class_delta(true_class, t_dict, rng, cfg.window_days, teff_k=teff)

    bands_obs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    m_base_bands: Dict[str, float] = {}
    dchi2_event = 0.0
    max_amp_mag = 0.0
    dchi2_flare = 0.0
    max_amp_flare = 0.0
    ref_truth = None

    for bname in _BAND_ORDER:
        band0: Band = ROMAN_BANDS_V22[bname]
        bkg_eff = band0.background_e2 * bkg_mult
        if bname == "F087":
            bkg_eff = max(bkg_eff, _F087_READ_NOISE_FLOOR_E2)
        band = _dc_replace(band0, background_e2=bkg_eff)
        t = t_dict[bname]
        f_s_b = blend_fraction_in_band(f_s_ref, band, ref_band, blend_colour, ext, a_ks)
        flux_ratio = np.maximum(1.0 + f_s_b * deltas[bname], 1e-6)

        sed_col = _planck_ab_offset(band.wavelength_um, ref_band.wavelength_um, teff)
        ext_col = ext.extinction_mag(band, a_ks) - ext_ref
        blend_base_shift = -2.5 * math.log10(max(f_s_ref / max(f_s_b, 1e-4), 1e-4))
        m_base_b = m_base_ref_obs + sed_col + ext_col + blend_base_shift

        mag_true = m_base_b - 2.5 * np.log10(flux_ratio)
        usable, mag_obs, mag_err = _observe_v2(band, mag_true, rng, cfg.snr_threshold)
        sigma = photometric_sigma(band, mag_true, noise_mult=1.0)

        # For colour bands undetectable in quiescence (outburst-only detection), cap reference baseline
        # at the 3σ survey limit rather than leaking an unobservable oracle 28-mag catalog baseline!
        if bname != "F146":
            m_lim_b = _band_snr_limit_mag(band, cfg.snr_threshold)
            m_base_bands[bname] = min(m_base_b, m_lim_b)
        else:
            m_base_bands[bname] = m_base_b

        vis = usable & (t <= t_cut_days)
        if vis.any():
            resid = (mag_true[vis] - m_base_b) / sigma[vis]
            dchi2_event += float(np.sum(resid * resid))
            max_amp_mag = max(max_amp_mag, float(np.max(np.abs(mag_true[vis] - m_base_b))))

            if flare_only is not None:
                # Causal flare-only signal check (independent of continuous M-dwarf host starspot!)
                fl_flux = np.maximum(1.0 + f_s_b * flare_only[bname][vis], 1e-6)
                fl_dm = -2.5 * np.log10(fl_flux)
                fl_res = fl_dm / sigma[vis]
                dchi2_flare += float(np.sum(fl_res * fl_res))
                max_amp_flare = max(max_amp_flare, float(np.max(np.abs(fl_dm))))

        if bname == "F146":
            ref_truth = (t[vis], mag_true[vis], sigma[vis], m_base_b, f_s_b)
        bands_obs[bname] = (t[vis], mag_obs[vis], mag_err[vis])

    if bands_obs["F146"][0].size < cfg.min_usable_epochs:
        return None

    # Strictly causal SNR-conditioned observability relabelling
    rules = cfg.rules
    label = true_class
    dchi2_anom = 0.0
    if true_class == "Transit":
        if dchi2_event < rules.dchi2_transit or max_amp_mag < rules.min_amp_transit:
            label = "Flat"
    elif true_class == "StellarFlare":
        # Flare MUST be causally detectable inside [0, t_cut]; spot-only prefixes demote to Pulsator/Flat!
        if dchi2_flare < rules.dchi2_impulsive or max_amp_flare < rules.min_amp_std:
            if dchi2_event >= rules.dchi2_event_std and max_amp_mag >= rules.min_amp_std:
                label = "Pulsator"
            else:
                label = "Flat"
    elif true_class == "FFP":
        if dchi2_event < rules.dchi2_impulsive or max_amp_mag < rules.min_amp_std:
            label = "Flat"
    elif true_class != "Flat":
        if dchi2_event < rules.dchi2_event_std or max_amp_mag < rules.min_amp_std:
            label = "Flat"

    if label == "NonPSPL" and ref_truth is not None and ref_truth[0].size >= 10:
        dchi2_anom, anom_amp = _pspl_refit_dchi2(*ref_truth, params, multistart=True)
        if dchi2_anom < rules.dchi2_anomaly or anom_amp < rules.min_amp_anomaly:
            label = "FFP" if params.get("tE", 10.0) < 1.5 else "PSPL"

    params.update(
        m_base_f146=m_base_ref_obs,
        teff_k=teff,
        a_ks=a_ks,
        bkg_mult=bkg_mult,
        f_s_ref=f_s_ref,
    )
    return EventV2(
        true_class=true_class,
        label=label,
        label_index=label_of_v2(label),
        bands=bands_obs,
        m_base_bands=m_base_bands,
        dchi2_event=dchi2_event,
        dchi2_anomaly=dchi2_anom,
        max_amp_mag=max_amp_mag,
        params=params,
    )


# --------------------------------------------------------------------------- 9-Channel Uncertainty-Aware Binner
def bin_band_v6(
    t: np.ndarray,
    mag: np.ndarray,
    mag_err: np.ndarray,
    m_base_band: float,
    nbins: int,
    expected_per_bin: float,
    window_days: float = WINDOW_DAYS_V2,
    t_start: float = 0.0,
    mag_scale: float = 1.0,
    z_asinh_scale: float = 5.0,
) -> Tuple[np.ndarray, bool]:
    """Bin one band into ``(nbins, 9)`` float32 channels strictly from MEASURED photometry.

    Channels:
      0: dm_mean / mag_scale      (per-band baseline-relative mean)
      1: dm_min  / mag_scale      (brightest excursion)
      2: dm_max  / mag_scale      (faintest excursion — transits/eclipses!)
      3: frac                     (observed occupancy in [0, 1])
      4: obs_mask                 (1 if >=1 epoch in bin else 0)
      5: asinh(z_mean / 5)        (non-saturating SNR mean — linear at <=5 sigma, log at bright peaks!)
      6: asinh(z_min  / 5)        (brightest SNR spike without +-50 sigma flat-topping)
      7: asinh(z_max  / 5)        (deepest SNR dip without +-50 sigma flat-topping)
      8: intra_chi2               (log1p(mean(((dm - dm_mean)/mag_err)^2)) — kills noise-ratio shortcut!)
    """
    out = np.zeros((nbins, IN_CH_V6), dtype=np.float32)
    t = np.asarray(t, dtype=np.float64).ravel()
    m = np.asarray(mag, dtype=np.float64).ravel()
    e = np.asarray(mag_err, dtype=np.float64).ravel()
    ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e) & (e > 1e-5)
    t, m, e = t[ok], m[ok], e[ok]
    if t.size == 0:
        return out, False

    rel = t - t_start
    inw = (rel >= 0.0) & (rel < window_days)
    rel, m, e = rel[inw], m[inw], e[inw]
    if rel.size == 0:
        return out, False

    idx = np.clip(np.floor(rel * (nbins / window_days)).astype(np.int64), 0, nbins - 1)
    order = np.argsort(idx)
    idx, m, e = idx[order], m[order], e[order]
    dm = m - m_base_band
    z_raw = np.clip(dm / e, -5000.0, 5000.0)

    ubins, start_idx, counts = np.unique(idx, return_index=True, return_counts=True)
    dm_mean = np.add.reduceat(dm, start_idx) / counts
    dm_min = np.minimum.reduceat(dm, start_idx)
    dm_max = np.maximum.reduceat(dm, start_idx)

    z_mean = np.arcsinh((np.add.reduceat(z_raw, start_idx) / counts) / z_asinh_scale)
    z_min = np.arcsinh(np.minimum.reduceat(z_raw, start_idx) / z_asinh_scale)
    z_max = np.arcsinh(np.maximum.reduceat(z_raw, start_idx) / z_asinh_scale)

    # Dimensionless intra-bin scatter relative to reported measurement uncertainty
    dm_bin_mean_per_pt = np.repeat(dm_mean, counts)
    chi2_pt = np.clip(((dm - dm_bin_mean_per_pt) / e) ** 2, 0.0, 1000.0)
    intra_chi2 = np.log1p(np.add.reduceat(chi2_pt, start_idx) / np.maximum(counts - 1, 1))
    intra_chi2 = np.where(counts >= 2, intra_chi2, 0.0)

    out[ubins, 0] = (dm_mean / mag_scale).astype(np.float32)
    out[ubins, 1] = (dm_min / mag_scale).astype(np.float32)
    out[ubins, 2] = (dm_max / mag_scale).astype(np.float32)
    out[ubins, 3] = np.minimum(counts / max(expected_per_bin, 1.0), 1.0).astype(np.float32)
    out[ubins, 4] = 1.0
    out[ubins, 5] = z_mean.astype(np.float32)
    out[ubins, 6] = z_min.astype(np.float32)
    out[ubins, 7] = z_max.astype(np.float32)
    out[ubins, 8] = intra_chi2.astype(np.float32)
    return out, True


def bin_event_v6(
    ev: EventV2,
    t_cut_days: float = WINDOW_DAYS_V2,
    baseline_jitter_rng: Optional[np.random.Generator] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, bool], np.ndarray]:
    """Bin an ``EventV2`` (optionally truncated to ``[0, t_cut_days]``) into ``BinMLv6`` inputs.

    When ``baseline_jitter_rng`` is supplied (training-shard generation), injects realistic
    per-band baseline uncertainty:
      * 35% Season-1 empirical faint-side quantile (`percentile(m, U(45, 65))`) when the band has
        >= 50% quiescent temporal coverage in `[0, t_cut]` (prevents outburst-only Malmquist bias).
      * 65% (or outburst-sparse fallback) SNR-physical catalog uncertainty
        `hypot(LogU(0.5, 3) mmag, U(0.05, 0.35) * median(mag_err) / sqrt(min(N, 200)))`.
    """
    expected = {
        "F146": (WINDOW_DAYS_V2 / BAND_BINS_V6["F146"]) / (ROMAN_BANDS_V22["F146"].cadence_minutes / 1440.0),
        "F087": (WINDOW_DAYS_V2 / BAND_BINS_V6["F087"]) / (ROMAN_BANDS_V22["F087"].cadence_minutes / 1440.0),
        "F213": (WINDOW_DAYS_V2 / BAND_BINS_V6["F213"]) / (ROMAN_BANDS_V22["F213"].cadence_minutes / 1440.0),
    }
    feats: Dict[str, np.ndarray] = {}
    present: Dict[str, bool] = {}
    m_base_used: Dict[str, float] = {}

    use_emp_s1 = baseline_jitter_rng is not None and baseline_jitter_rng.random() < 0.35
    emp_q = float(baseline_jitter_rng.uniform(45.0, 65.0)) if use_emp_s1 else 55.0
    t_eff = min(float(t_cut_days), WINDOW_DAYS_V2)

    for b in _BAND_ORDER:
        t, m, e = ev.bands[b]
        if t_cut_days < WINDOW_DAYS_V2 and t.size > 0:
            sel = t <= t_cut_days
            t, m, e = t[sel], m[sel], e[sel]

        mb = ev.m_base_bands[b]
        if baseline_jitter_rng is not None and t.size > 0:
            exp_total = t_eff / (ROMAN_BANDS_V22[b].cadence_minutes / 1440.0)
            quiescent_cov = (b == "F146") or (t.size >= max(10, int(0.50 * exp_total)))
            if use_emp_s1 and t.size >= 10 and quiescent_cov:
                mb = float(np.percentile(m, emp_q))
            else:
                med_e = float(np.median(e))
                sig_sys = float(10.0 ** baseline_jitter_rng.uniform(math.log10(0.0005), math.log10(0.003)))
                sig_stat = float(baseline_jitter_rng.uniform(0.05, 0.35)) * med_e / math.sqrt(max(min(t.size, 200), 1))
                sig_b = math.hypot(sig_sys, sig_stat)
                mb = mb + float(baseline_jitter_rng.normal(0.0, sig_b))
        m_base_used[b] = mb
        arr, pres = bin_band_v6(t, m, e, mb, BAND_BINS_V6[b], expected[b])
        feats[b] = arr
        present[b] = pres

    c087 = (m_base_used["F087"] - m_base_used["F146"]) if present["F087"] else 0.0
    c213 = (m_base_used["F146"] - m_base_used["F213"]) if present["F213"] else 0.0
    colours = np.array([c087, c213], dtype=np.float32)
    return feats, present, colours
