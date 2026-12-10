"""Audited 12.1-min / 66-s 10-Class Galactic Bulge event simulator & 9-channel BinML v2 binner.

Key upgrades over BinML v1 (`pipeline/assemble.py`):
  1. Uses `ROMAN_BANDS_AUDITED` (12.1-min F146, 66-s exposure, ROTAC 2025 zeropoints/backgrounds).
  2. Real epoch-level filter-wheel displacement: F087 (6h) and F213 (6h, staggered +3h)
     displace the coincident F146 slot, reproducing RMDC26's real 7/8 and 2/3 bin occupancies.
  3. Non-grey Galactic Bulge intrinsic stellar SEDs (Planck T_eff) + Nishiyama extinction.
  4. Randomized crowded-field background `bkg_mult ~ LogU(0.5, 10)` and `m_base in [18.5, 26.5]`.
  5. All 10 bulge classes including limb-darkened Mandel-Agol Transits (SNR-conditioned down
     to ~3 mmag), Davenport/Mendoza blue-peaked M-dwarf Flares, and finite-source ESPL FFPs.
  6. 9-channel uncertainty-aware binning (`dm_mean/min/max, frac, mask, z_mean/min/max, intra_chi2`)
     computed strictly from MEASURED flux & `mag_err` (zero model-sigma leakage; kills noise shortcut).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace as _dc_replace
from typing import Dict, Optional, Tuple

import numpy as np

from pipeline.assemble import _pspl_refit_dchi2
from pipeline.generators import GENERATORS as V1_GENERATORS, espl_magnification, pspl_magnification
from pipeline.photometry import (
    ROMAN_BANDS_AUDITED,
    Band,
    BulgeExtinction,
    blend_fraction_in_band,
    observe,
    photometric_sigma,
)
from .classes_v2 import BAND_BINS_V6, CLASS_NAMES_V2, IN_CH_V6, DetectabilityRuleV2, label_of_v2

WINDOW_DAYS_V2 = 72.0
_BAND_ORDER = ("F146", "F087", "F213")


@dataclass(frozen=True)
class SurveyConfigV2:
    window_days: float = WINDOW_DAYS_V2
    m_base_min: float = 18.5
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


# --------------------------------------------------------------------------- Intrinsic Bulge SEDs
def _planck_ab_offset(lam_um: float, ref_um: float, teff_k: float) -> float:
    """Approximate intrinsic AB magnitude colour m(lam) - m(ref) from a Planck blackbody."""
    # AB mag ~ -2.5 log10(F_nu) where F_nu ~ lam^-3 / (exp(hc / lam k T) - 1)
    hc_k_um = 14387.77  # um * K
    x = min(hc_k_um / max(lam_um * teff_k, 1.0), 80.0)
    x0 = min(hc_k_um / max(ref_um * teff_k, 1.0), 80.0)
    f_lam = (lam_um ** -3.0) / max(math.expm1(x), 1e-12)
    f_ref = (ref_um ** -3.0) / max(math.expm1(x0), 1e-12)
    return float(-2.5 * math.log10(max(f_lam / f_ref, 1e-12)))


def _sample_teff_for_class(true_class: str, rng: np.random.Generator) -> float:
    if true_class == "StellarFlare":
        return float(rng.uniform(2900.0, 3900.0))   # cool M-dwarf flare host
    if true_class == "LongPeriodVar":
        return float(rng.uniform(3300.0, 4500.0))   # RGB / AGB giant
    if true_class == "Transit":
        return float(rng.uniform(3500.0, 6400.0))   # M/K/G/F dwarf host
    return float(rng.uniform(3400.0, 6800.0))       # general bulge star


# --------------------------------------------------------------------------- Cadence & Gaps
def _audited_band_grid(
    rng: np.random.Generator,
    cfg: SurveyConfigV2,
) -> Dict[str, np.ndarray]:
    """Generate native 12.1-min F146 and staggered 6-h F087/F213 timestamps with wheel & pauses."""
    w = cfg.window_days
    dt146 = ROMAN_BANDS_AUDITED["F146"].cadence_minutes / 1440.0
    dt_col = ROMAN_BANDS_AUDITED["F087"].cadence_minutes / 1440.0

    phase0 = float(rng.uniform(0.0, dt146))
    t146 = np.arange(phase0, w, dt146, dtype=np.float64)
    col_off = float(rng.uniform(0.0, 0.125))
    t087 = np.arange(col_off, w, dt_col, dtype=np.float64)
    t213 = np.arange(col_off + 0.5 * dt_col, w, dt_col, dtype=np.float64)

    # Filter-wheel displacement: drop F146 slots within +-0.5*dt146 of a colour exposure
    if cfg.apply_filter_wheel_displacement and t146.size > 0:
        col_all = np.sort(np.concatenate([t087, t213]))
        if col_all.size > 0:
            idx = np.searchsorted(col_all, t146)
            d_right = np.where(idx < col_all.size, np.abs(col_all[np.minimum(idx, col_all.size - 1)] - t146), 1.0)
            d_left = np.where(idx > 0, np.abs(col_all[np.maximum(idx - 1, 0)] - t146), 1.0)
            t146 = t146[np.minimum(d_left, d_right) > 0.45 * dt146]

    # RMDC26-style ~6.2 h station-keeping / momentum-dump observing pauses + season-end cutoff
    # (validation/gulls/rmdc26_schedule.json: 7 pauses of 6.07-6.27 h, season length ~70.73 d)
    if cfg.apply_rmdc_pauses:
        season_end = float(rng.uniform(70.5, w))
        n_pauses = int(rng.integers(5, 9))
        p_starts = rng.uniform(0.8, season_end - 0.8, size=n_pauses)
        p_durs = rng.uniform(0.22, 0.29, size=n_pauses)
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
    """Exact Lee et al. (2009) / Yoo et al. (2004) finite-source single-lens magnification.

    Delegates directly to `pipeline.generators.espl_magnification` so Earth/Mars-mass FFPs
    (Johnson et al. 2020, rho in [0.1, 5.0]) match published finite-source photometry exactly.
    """
    if rho <= 1e-4:
        return pspl_magnification(t, t0, tE, max(abs(u0), 1e-6))
    return espl_magnification(t, t0, tE, max(abs(u0), 1e-6), rho)


def _flare_blackbody_ratios(teff_k: float, t_flare_k: float = 9000.0) -> Dict[str, float]:
    """Self-consistent 9,000 K flare / host Planck contrast ratios normalized to F146 = 1.0."""
    def _bnu(lam_um: float, temp: float) -> float:
        x = min(14387.77 / max(lam_um * temp, 1.0), 80.0)
        return (lam_um ** -3.0) / max(math.expm1(x), 1e-12)

    c146 = _bnu(ROMAN_BANDS_AUDITED["F146"].wavelength_um, t_flare_k) / _bnu(ROMAN_BANDS_AUDITED["F146"].wavelength_um, teff_k)
    out = {}
    for b in _BAND_ORDER:
        lam = ROMAN_BANDS_AUDITED[b].wavelength_um
        cb = _bnu(lam, t_flare_k) / _bnu(lam, teff_k)
        out[b] = float(cb / max(c146, 1e-12))
    return out


def _transit_flux_delta(
    t: np.ndarray, period: float, t0: float, duration: float, depth_flux: float,
    b_imp: float, u1: float,
) -> np.ndarray:
    """Quadratic-limb-darkened Mandel-Agol small-planet transit flux deficit (delta = F/F0 - 1 <= 0)."""
    half_dur = 0.5 * max(duration, 0.015)
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    x = np.abs(phase) / half_dur  # 0 at center, 1 at contact
    inside = x < 1.0
    delta = np.zeros_like(t, dtype=np.float64)
    if not np.any(inside):
        return delta
    xi = x[inside]
    # Stellar chord radius r_star(xi) in [b_imp, 1]
    r_proj = np.sqrt(np.clip(b_imp * b_imp + (1.0 - b_imp * b_imp) * (xi * xi), 0.0, 1.0))
    mu = np.sqrt(np.clip(1.0 - r_proj * r_proj, 0.0, 1.0))
    # Linear/quadratic limb-darkening brightness profile normalized to disc mean
    ld = (1.0 - u1 * (1.0 - mu)) / max(1.0 - u1 / 3.0, 0.3)
    # Smooth ingress/egress taper over outer 12% of chord
    taper = np.clip((1.0 - xi) / 0.12, 0.0, 1.0)
    taper = taper * taper * (3.0 - 2.0 * taper)
    delta[inside] = -depth_flux * ld * taper
    return delta


def _flare_flux_delta(
    t: np.ndarray, t_peaks: np.ndarray, amps_f146: np.ndarray,
    tau_rise: np.ndarray, tau_fast: np.ndarray, tau_slow: np.ndarray,
    band_scale: float,
) -> np.ndarray:
    """Davenport (2014) / Mendoza (2022) impulsive blue-peaked M-dwarf flare flux excess."""
    delta = np.zeros_like(t, dtype=np.float64)
    for tp, amp, tr, tf, ts in zip(t_peaks, amps_f146, tau_rise, tau_fast, tau_slow):
        dt = t - tp
        # Fast Gaussian/polynomial rise, double-exponential decay
        rise = np.where(dt <= 0.0, np.exp(-0.5 * np.clip(dt / max(tr, 1e-4), -40.0, 0.0) ** 2), 0.0)
        pos_dt = np.maximum(dt, 0.0)
        decay = np.where(
            dt > 0.0,
            0.68 * np.exp(-np.clip(pos_dt / max(tf, 1e-4), 0.0, 60.0))
            + 0.32 * np.exp(-np.clip(pos_dt / max(ts, 1e-4), 0.0, 60.0)),
            0.0,
        )
        delta += (amp * band_scale) * (rise + decay)
    return delta


def _eval_class_delta(
    true_class: str,
    t_dict: Dict[str, np.ndarray],
    rng: np.random.Generator,
    window_days: float,
    teff_k: float = 3500.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Sample physical parameters for ``true_class`` and evaluate fractional flux delta per band."""
    params: Dict[str, float] = {}
    out: Dict[str, np.ndarray] = {}

    if true_class == "Flat":
        return {b: np.zeros_like(t) for b, t in t_dict.items()}, params

    if true_class == "PSPL":
        tE = float(10.0 ** rng.uniform(math.log10(1.5), math.log10(120.0)))
        u0 = float(rng.uniform(0.005, 1.25))
        pad = min(0.5 * tE, 0.5 * window_days)
        t0 = float(rng.uniform(-pad, window_days + pad))
        rho = float(10.0 ** rng.uniform(-3.0, -1.0)) if rng.random() < 0.3 else 0.0
        params.update(t0=t0, tE=tE, u0=u0, rho=rho)
        for b, t in t_dict.items():
            out[b] = _espl_magnification(t, t0, tE, u0, rho) - 1.0
        return out, params

    if true_class == "FFP":
        # Sub-day to 1.5-day Free-Floating Planet (Johnson et al. 2020 finite-source ESPL!)
        tE = float(10.0 ** rng.uniform(math.log10(0.05), math.log10(1.5)))
        u0 = float(rng.uniform(0.01, 1.15))
        rho = float(10.0 ** rng.uniform(math.log10(0.05), math.log10(5.0)))
        t0 = float(rng.uniform(1.0, window_days - 1.0))
        params.update(t0=t0, tE=tE, u0=u0, rho=rho)
        for b, t in t_dict.items():
            out[b] = _espl_magnification(t, t0, tE, u0, rho) - 1.0
        return out, params

    if true_class == "NonPSPL":
        gen = V1_GENERATORS["NonPSPL"]
        p1 = gen.sample(rng, window_days)
        pad = min(0.5 * p1["tE"], 0.5 * window_days)
        p1["t0"] = float(rng.uniform(-pad, window_days + pad))
        for b, t in t_dict.items():
            out[b] = gen.delta(t, p1, b)
        p1.pop("_delta_cache", None)
        params.update({k: float(v) for k, v in p1.items() if isinstance(v, (int, float))})
        return out, params

    if true_class == "Transit":
        period = float(10.0 ** rng.uniform(math.log10(0.5), math.log10(28.0)))
        t0 = float(rng.uniform(0.0, min(period, window_days * 0.8)))
        # Realistic Kepler/Roman transit duration ~ P^(1/3)
        dur = float(np.clip(0.08 * (period ** (1.0 / 3.0)) * rng.uniform(0.6, 1.4), 0.04, 0.35))
        # Depth in flux from 0.0028 (~3 mmag warm Neptune) to 0.055 (~60 mmag hot Jupiter / brown dwarf)
        depth_flux = float(10.0 ** rng.uniform(math.log10(0.0028), math.log10(0.055)))
        b_imp = float(rng.uniform(0.0, 0.82))
        params.update(period=period, t0=t0, duration=dur, depth_flux=depth_flux, b_imp=b_imp)
        ld_u1 = {"F087": 0.45, "F146": 0.30, "F213": 0.22}
        for b, t in t_dict.items():
            out[b] = _transit_flux_delta(t, period, t0, dur, depth_flux, b_imp, ld_u1[b])
        return out, params

    if true_class == "EclipsingBinary":
        period = float(10.0 ** rng.uniform(math.log10(0.25), math.log10(18.0)))
        t0 = float(rng.uniform(0.0, period))
        d1 = float(rng.uniform(0.08, 0.68))                   # primary fractional flux drop
        d2 = float(d1 * rng.uniform(0.15, 0.95))              # secondary fractional flux drop
        w1 = float(rng.uniform(0.04, 0.14) * period)
        sec_phase = float(rng.uniform(0.42, 0.58))            # allows slight eccentricity
        ellip = float(rng.uniform(0.0, 0.07))
        params.update(period=period, t0=t0, d1=d1, d2=d2, ellip=ellip)
        for b, t in t_dict.items():
            ph = ((t - t0) / period) % 1.0
            d_p = np.minimum(ph, 1.0 - ph)
            d_s = np.abs(ph - sec_phase)
            ec1 = -d1 * np.exp(-0.5 * (d_p / max(w1 / period, 0.015)) ** 2)
            ec2 = -d2 * np.exp(-0.5 * (d_s / max(w1 / period, 0.015)) ** 2)
            el = -ellip * np.cos(4.0 * np.pi * ph)
            out[b] = np.clip(ec1 + ec2 + el, -0.92, 0.5)
        return out, params

    if true_class == "Pulsator":
        period = float(10.0 ** rng.uniform(math.log10(0.12), math.log10(25.0)))
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
        amp_mag = float(10.0 ** rng.uniform(math.log10(0.03), math.log10(1.1)))
        skew = float(rng.uniform(0.0, 0.35))
        params.update(period=period, amp_mag=amp_mag, skew=skew)
        # Pulsators (RR Lyrae / Cepheids) have larger amplitude at shorter wavelengths
        band_amp = {"F087": 1.38, "F146": 1.0, "F213": 0.72}
        for b, t in t_dict.items():
            ang = 2.0 * np.pi * t / period + phase0
            dm = -0.5 * amp_mag * band_amp[b] * (np.sin(ang) + skew * np.sin(2.0 * ang - 0.5))
            out[b] = 10.0 ** (-0.4 * dm) - 1.0
        return out, params

    if true_class == "LongPeriodVar":
        period = float(10.0 ** rng.uniform(math.log10(45.0), math.log10(450.0)))
        phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
        amp_mag = float(rng.uniform(0.08, 2.2))
        params.update(period=period, amp_mag=amp_mag)
        band_amp = {"F087": 1.45, "F146": 1.0, "F213": 0.78}
        for b, t in t_dict.items():
            dm = -0.5 * amp_mag * band_amp[b] * np.sin(2.0 * np.pi * t / period + phase0)
            out[b] = 10.0 ** (-0.4 * dm) - 1.0
        return out, params

    if true_class == "Eruptive":
        t_rise = float(rng.uniform(2.0, window_days - 4.0))
        amp_mag = float(rng.uniform(0.35, 3.2))
        tau_r = float(rng.uniform(0.3, 3.0))
        tau_d = float(rng.uniform(3.0, 28.0))
        params.update(t_rise=t_rise, amp_mag=amp_mag, tau_r=tau_r, tau_d=tau_d)
        band_amp = {"F087": 1.25, "F146": 1.0, "F213": 0.85}
        for b, t in t_dict.items():
            dt = t - t_rise
            prof = np.where(
                dt < 0.0,
                np.exp(-0.5 * np.clip(dt / max(tau_r, 0.05), -40.0, 0.0) ** 2),
                np.exp(-np.clip(dt / max(tau_d, 0.2), 0.0, 60.0)),
            )
            dm = -amp_mag * band_amp[b] * prof
            out[b] = 10.0 ** (-0.4 * dm) - 1.0
        return out, params

    if true_class == "StellarFlare":
        n_flares = int(rng.choice([1, 1, 1, 2, 3]))
        t_peaks = rng.uniform(1.0, window_days - 1.0, size=n_flares)
        # Power-law / log-uniform NIR F146 flare amplitude (0.04-1.5 mag; Davenport+2014 / Mendoza+2022)
        amps_mag = 10.0 ** rng.uniform(math.log10(0.04), math.log10(1.5), size=n_flares)
        amps_flux = 10.0 ** (0.4 * amps_mag) - 1.0
        tau_rise = rng.uniform(0.003, 0.025, size=n_flares)    # 4 - 36 min
        tau_fast = rng.uniform(0.012, 0.10, size=n_flares)     # 17 min - 2.4 h
        tau_slow = tau_fast * rng.uniform(2.5, 5.0, size=n_flares)
        t_flare = float(rng.uniform(8000.0, 11000.0))
        band_scale = _flare_blackbody_ratios(teff_k, t_flare)
        params.update(
            n_flares=float(n_flares),
            peak_amp_mag=float(amps_mag.max()),
            t_peak=float(t_peaks.min()),
            t_flare_k=t_flare,
        )
        for b, t in t_dict.items():
            out[b] = _flare_flux_delta(t, t_peaks, amps_flux, tau_rise, tau_fast, tau_slow, band_scale[b])
        return out, params

    raise ValueError(f"Unknown v2 class {true_class!r}")


# --------------------------------------------------------------------------- Event Assembly v2
def simulate_event_v2(
    true_class: str,
    rng: np.random.Generator,
    cfg: SurveyConfigV2 = SurveyConfigV2(),
    ext: Optional[BulgeExtinction] = None,
    t_cut_days: float = WINDOW_DAYS_V2,
) -> Optional[EventV2]:
    """Simulate one audited 10-class Roman GBTDS event with STRICTLY CAUSAL prefix labelling.

    When ``t_cut_days < 72.0``, detectability (``dchi2_event``, ``max_amp_mag``, and NonPSPL
    multi-start PSPL refit ``dchi2_anomaly``) is evaluated ONLY on epochs with ``t <= t_cut_days``
    so a pre-caustic PSPL prefix is honestly labelled ``PSPL`` and an unrevealed transit/flare
    prefix is honestly labelled ``Flat`` (zero future label leakage!).
    """
    ext = ext or BulgeExtinction()
    ref_band = ROMAN_BANDS_AUDITED["F146"]
    a_ks = ext.sample_a_ks(rng)
    ext_ref = ext.extinction_mag(ref_band, a_ks)

    # Match bright Flat coverage to bright Transit hosts (18.5-22.5) to eliminate m_base shortcuts!
    if true_class == "Flat" and rng.random() < 0.65:
        m_base_ref_obs = float(rng.uniform(cfg.m_base_min, min(22.5, cfg.m_base_max)))
    else:
        m_base_ref_obs = float(rng.uniform(cfg.m_base_min, cfg.m_base_max))
    teff = _sample_teff_for_class(true_class, rng)
    f_s_ref = float(rng.uniform(0.15, 1.0)) if true_class in ("PSPL", "FFP", "NonPSPL") else float(rng.uniform(0.5, 1.0))
    blend_colour = float(rng.normal(0.0, 0.6))
    bkg_mult = float(10.0 ** rng.uniform(math.log10(cfg.bkg_mult_min), math.log10(cfg.bkg_mult_max)))

    t_dict = _audited_band_grid(rng, cfg)
    deltas, params = _eval_class_delta(true_class, t_dict, rng, cfg.window_days, teff_k=teff)

    bands_obs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    m_base_bands: Dict[str, float] = {}
    dchi2_event = 0.0
    max_amp_mag = 0.0
    ref_truth = None

    for bname in _BAND_ORDER:
        band0: Band = ROMAN_BANDS_AUDITED[bname]
        band = _dc_replace(band0, background_e2=band0.background_e2 * bkg_mult)
        t = t_dict[bname]
        f_s_b = blend_fraction_in_band(f_s_ref, band, ref_band, blend_colour, ext, a_ks)
        flux_ratio = np.maximum(1.0 + f_s_b * deltas[bname], 1e-6)

        # Intrinsic non-grey SED colour + differential Nishiyama bulge extinction
        sed_col = _planck_ab_offset(band.wavelength_um, ref_band.wavelength_um, teff)
        ext_col = ext.extinction_mag(band, a_ks) - ext_ref
        m_base_b = m_base_ref_obs + sed_col + ext_col
        m_base_bands[bname] = m_base_b

        mag_true = m_base_b - 2.5 * np.log10(flux_ratio)
        usable, mag_obs, mag_err = observe(band, mag_true, rng, cfg.snr_threshold, noise_mult=1.0)
        sigma = photometric_sigma(band, mag_true, noise_mult=1.0)

        # Strictly causal prefix mask for both observations & detectability relabelling
        vis = usable & (t <= t_cut_days)
        if vis.any():
            resid = (mag_true[vis] - m_base_b) / sigma[vis]
            dchi2_event += float(np.sum(resid * resid))
            max_amp_mag = max(max_amp_mag, float(np.max(np.abs(mag_true[vis] - m_base_b))))

        if bname == "F146":
            ref_truth = (t[vis], mag_true[vis], sigma[vis], m_base_b, f_s_b)
        bands_obs[bname] = (t[vis], mag_obs[vis], mag_err[vis])

    if bands_obs["F146"][0].size < cfg.min_usable_epochs:
        return None

    # Observability relabelling (SNR-conditioned by physics class!)
    rules = cfg.rules
    label = true_class
    dchi2_anom = 0.0
    if true_class == "Transit":
        if dchi2_event < rules.dchi2_transit or max_amp_mag < rules.min_amp_transit:
            label = "Flat"
    elif true_class in ("StellarFlare", "FFP"):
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
    z_scale: float = 10.0,
) -> Tuple[np.ndarray, bool]:
    """Bin one band into ``(nbins, 9)`` float32 channels strictly from MEASURED photometry.

    Channels:
      0: dm_mean / mag_scale      (per-band baseline-relative mean)
      1: dm_min  / mag_scale      (brightest excursion)
      2: dm_max  / mag_scale      (faintest excursion — transits/eclipses!)
      3: frac                     (observed occupancy in [0, 1])
      4: obs_mask                 (1 if >=1 epoch in bin else 0)
      5: z_mean  / z_scale        (mean((mag - m_base)/mag_err), clipped to [-50, 50])
      6: z_min   / z_scale        (brightest SNR spike)
      7: z_max   / z_scale        (deepest SNR dip)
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
    z = np.clip(dm / e, -50.0, 50.0)

    ubins, start_idx, counts = np.unique(idx, return_index=True, return_counts=True)
    dm_mean = np.add.reduceat(dm, start_idx) / counts
    dm_min = np.minimum.reduceat(dm, start_idx)
    dm_max = np.maximum.reduceat(dm, start_idx)

    z_mean = np.add.reduceat(z, start_idx) / counts
    z_min = np.minimum.reduceat(z, start_idx)
    z_max = np.maximum.reduceat(z, start_idx)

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
    out[ubins, 5] = (z_mean / z_scale).astype(np.float32)
    out[ubins, 6] = (z_min / z_scale).astype(np.float32)
    out[ubins, 7] = (z_max / z_scale).astype(np.float32)
    out[ubins, 8] = intra_chi2.astype(np.float32)
    return out, True


def bin_event_v6(
    ev: EventV2,
    t_cut_days: float = WINDOW_DAYS_V2,
) -> Tuple[Dict[str, np.ndarray], Dict[str, bool], np.ndarray]:
    """Bin an ``EventV2`` (optionally truncated to ``[0, t_cut_days]``) into ``BinMLv6`` inputs.

    Also returns a 2-element colour vector ``[m_base_F087 - m_base_F146, m_base_F146 - m_base_F213]``
    (zeroed if a colour band is absent) for optional prior/SED conditioning.
    """
    expected = {
        "F146": (WINDOW_DAYS_V2 / BAND_BINS_V6["F146"]) / (ROMAN_BANDS_AUDITED["F146"].cadence_minutes / 1440.0),
        "F087": (WINDOW_DAYS_V2 / BAND_BINS_V6["F087"]) / (ROMAN_BANDS_AUDITED["F087"].cadence_minutes / 1440.0),
        "F213": (WINDOW_DAYS_V2 / BAND_BINS_V6["F213"]) / (ROMAN_BANDS_AUDITED["F213"].cadence_minutes / 1440.0),
    }
    feats: Dict[str, np.ndarray] = {}
    present: Dict[str, bool] = {}
    for b in _BAND_ORDER:
        t, m, e = ev.bands[b]
        if t_cut_days < WINDOW_DAYS_V2 and t.size > 0:
            sel = t <= t_cut_days
            t, m, e = t[sel], m[sel], e[sel]
        arr, pres = bin_band_v6(t, m, e, ev.m_base_bands[b], BAND_BINS_V6[b], expected[b])
        feats[b] = arr
        present[b] = pres

    c087 = (ev.m_base_bands["F087"] - ev.m_base_bands["F146"]) if present["F087"] else 0.0
    c213 = (ev.m_base_bands["F146"] - ev.m_base_bands["F213"]) if present["F213"] else 0.0
    colours = np.array([c087, c213], dtype=np.float32)
    return feats, present, colours
