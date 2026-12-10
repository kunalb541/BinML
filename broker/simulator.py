"""Astrophysical time-series event simulator for Roman GBTDS (F146 / F087 / F213).

Supports generating realistic 72-day high-cadence Roman Galactic Bulge light curves
for 10 distinct astrophysical event families — including both BinML's 6 trained classes
and out-of-distribution bulge phenomena (exoplanet transits, M-dwarf flares, free-floating
planets) so astronomers can interactively stress-test classifier response:

  1. ``binary_microlens`` — Binary / planetary caustic-crossing microlensing (NonPSPL)
  2. ``pspl``             — Standard single-lens Paczynski microlensing (PSPL)
  3. ``ffp_microlens``    — Short-timescale free-floating planet candidate (tE ~ 0.3-1.2 d)
  4. ``transit``          — Limb-darkened transiting exoplanet (Hot Jupiter / warm Neptune)
  5. ``eclipsing_binary`` — Detached / Algol eclipsing binary (primary + secondary eclipses)
  6. ``rr_lyrae``         — Asymmetric RR Lyrae / delta Scuti pulsator (PeriodicVar)
  7. ``mira_lpv``         — Chromatic Mira / OSARG long-period variable (LongPeriodVar)
  8. ``dwarf_nova``       — Cataclysmic variable / dwarf nova outburst (Eruptive)
  9. ``stellar_flare``    — Chromatic M-dwarf / dMe rapid flare (blue-peaked in F087)
  10. ``flat``            — Quiescent bulge baseline star with realistic photometric noise
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Typical RMDC26 Season 1 ~6.2-hour intra-season F146 observing pauses (days since season start)
DEFAULT_SEASON_PAUSES: Tuple[Tuple[float, float], ...] = (
    (9.40, 9.66),
    (20.15, 20.41),
    (31.80, 32.06),
    (43.25, 43.51),
    (54.90, 55.16),
    (65.30, 65.56),
)

EVENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "transit": {
        "title": "Exoplanet Transit (Hot Jupiter)",
        "category": "Exoplanet / OOD Stress Test",
        "description": "Periodic limb-darkened transit dips (~1-4% flux drop, achromatic across F087/F146/F213).",
        "defaults": {
            "m_base": 19.2, "period": 3.45, "duration_hr": 3.6, "depth_mag": 0.032,
            "t0": 1.8, "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "binary_microlens": {
        "title": "Planetary / Binary Caustic (NonPSPL)",
        "category": "Microlensing Anomaly",
        "description": "PSPL envelope with sharp caustic entry/exit spikes and interior U-shaped trough.",
        "defaults": {
            "m_base": 20.4, "t0": 32.0, "tE": 18.0, "u0": 0.18, "caustic_amp": 1.35,
            "caustic_offset": 2.2, "caustic_width": 0.18, "double_caustic": True,
            "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "pspl": {
        "title": "Single-Lens Microlensing (PSPL)",
        "category": "Microlensing",
        "description": "Smooth, symmetric, achromatic Paczynski magnification curve.",
        "defaults": {
            "m_base": 20.6, "t0": 34.0, "tE": 16.0, "u0": 0.16, "f_s": 0.88,
            "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "ffp_microlens": {
        "title": "Free-Floating Planet (Sub-Day tE)",
        "category": "Microlensing / Short-tE",
        "description": "Ultra-short microlensing spike (tE ~ 0.6 d) from an unbound planetary-mass lens.",
        "defaults": {
            "m_base": 20.1, "t0": 28.5, "tE": 0.65, "u0": 0.14, "f_s": 0.95,
            "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "stellar_flare": {
        "title": "M-Dwarf Stellar Flare",
        "category": "Stellar Activity / OOD",
        "description": "Impulsive blue-peaked magnetic flare (stronger in F087 than F213) with fast rise and exponential tail.",
        "defaults": {
            "m_base": 20.2, "t0": 26.0, "amplitude": 0.85, "rise_hr": 0.45, "decay_hr": 3.5,
            "n_flares": 2, "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "dwarf_nova": {
        "title": "Dwarf Nova / CV Outburst (Eruptive)",
        "category": "Eruptive Variable",
        "description": "Cataclysmic variable / Be outburst: rapid brightening followed by multi-day chromatic decay.",
        "defaults": {
            "m_base": 20.8, "t0": 24.0, "amplitude": 1.65, "t_rise": 0.45, "t_decay": 5.2,
            "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "eclipsing_binary": {
        "title": "Eclipsing Binary (Detached Algol)",
        "category": "Periodic Variable",
        "description": "Strict periodic primary & secondary eclipses with flat out-of-eclipse baseline.",
        "defaults": {
            "m_base": 19.6, "period": 2.35, "amplitude": 0.48, "secondary_ratio": 0.42,
            "eclipse_width": 0.038, "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "rr_lyrae": {
        "title": "RR Lyrae Pulsator (PeriodicVar)",
        "category": "Periodic Variable",
        "description": "Asymmetric sawtooth radial pulsation (0.4-0.8 d period) with chromatic amplitude.",
        "defaults": {
            "m_base": 19.4, "period": 0.56, "amplitude": 0.36,
            "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "mira_lpv": {
        "title": "Mira / OSARG Giant (LongPeriodVar)",
        "category": "Long-Period Variable",
        "description": "Slow, high-amplitude chromatic red-giant pulsation (100-250 d period).",
        "defaults": {
            "m_base": 18.8, "period": 155.0, "amplitude": 0.72, "phase0": 0.6,
            "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "flat": {
        "title": "Quiescent Baseline Star (Flat)",
        "category": "Baseline Control",
        "description": "Constant bulge star with realistic Roman magnitude-dependent photometric scatter.",
        "defaults": {
            "m_base": 20.5, "noise_mult": 1.0, "include_pauses": True,
        },
    },
    "hltds_snia": {
        "title": "HLTDS High-z SN Ia (Non-GBTDS 5d Cadence)",
        "category": "Roman HLTDS Extragalactic",
        "description": "5-day cadence Roman High-Latitude Time-Domain Survey Type Ia SN with NIR secondary shoulder.",
        "defaults": {
            "m_base": 23.4, "t0": 20.0, "amplitude": 2.4, "t_rise": 4.2, "t_decay": 16.0,
            "cadence_days": 5.0, "noise_mult": 1.0, "include_pauses": False,
        },
    },
    "hltds_tde": {
        "title": "HLTDS Tidal Disruption Event (Non-GBTDS)",
        "category": "Roman HLTDS Extragalactic",
        "description": "5-day cadence nuclear TDE with rapid rise, blue-peaked color, and t^(-5/3) power-law tail.",
        "defaults": {
            "m_base": 22.8, "t0": 18.0, "amplitude": 2.2, "t_rise": 5.5, "t_fb": 18.0,
            "cadence_days": 5.0, "noise_mult": 1.0, "include_pauses": False,
        },
    },
    "hltds_kilonova": {
        "title": "Roman ToO / HLTDS Kilonova (Lanthanide NIR)",
        "category": "Roman ToO / Fast NIR",
        "description": "Fast-reddening kilonova: rapid F087 fade (~2 d) with sustained F213 lanthanide-rich NIR glow (~8 d).",
        "defaults": {
            "m_base": 23.8, "t0": 16.0, "amplitude": 2.6, "t_rise": 0.6, "t_decay": 3.5,
            "cadence_days": 0.75, "noise_mult": 1.0, "include_pauses": False,
        },
    },
    "hlwas_agn_drw": {
        "title": "HLWAS / GAS Stochastic AGN (DRW)",
        "category": "Roman HLWAS / Non-GBTDS",
        "description": "Multi-day cadence damped random walk (Ornstein-Uhlenbeck) bluer-when-brighter AGN variability.",
        "defaults": {
            "m_base": 21.8, "sigma_drw": 0.28, "tau_days": 18.0,
            "cadence_days": 2.0, "noise_mult": 1.0, "include_pauses": False,
        },
    },
}


@dataclass
class SimulatedEvent:
    event_type: str
    label_hint: str
    m_base_ref: float
    params: Dict[str, Any]
    bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]  # band -> (rel_days, mag, mag_err)


def _apply_pauses(t: np.ndarray) -> np.ndarray:
    keep = np.ones(t.size, dtype=bool)
    for lo, hi in DEFAULT_SEASON_PAUSES:
        keep &= ~((t >= lo) & (t <= hi))
    return keep


def _pspl_dm(t: np.ndarray, t0: float, tE: float, u0: float, f_s: float = 0.88) -> np.ndarray:
    u = np.hypot(max(abs(u0), 1e-3), (t - t0) / max(tE, 0.05))
    amp = (u * u + 2.0) / (u * np.sqrt(u * u + 4.0))
    flux_ratio = f_s * amp + (1.0 - f_s)
    return -2.5 * np.log10(np.maximum(flux_ratio, 1e-6))


def _transit_dm(t: np.ndarray, period: float, t0: float, duration_days: float, depth_mag: float) -> np.ndarray:
    """Smooth limb-darkened Mandel-Agol-like periodic transit dip (positive mag = dimming)."""
    p = max(period, 0.2)
    half_dur = max(duration_days * 0.5, 0.005)
    # Phase distance from nearest transit center in days, in [-P/2, P/2]
    dt = ((t - t0 + 0.5 * p) % p) - 0.5 * p
    x = np.abs(dt) / half_dur
    in_tr = x < 1.0
    dm = np.zeros_like(t, dtype=np.float64)
    if np.any(in_tr):
        # Smooth quadratic limb-darkened ingress/egress shape
        mu = np.sqrt(np.maximum(0.0, 1.0 - x[in_tr] ** 2))
        profile = 1.0 - 0.35 * (1.0 - mu)
        # Smooth edges so ingress/egress spans ~15% of transit duration
        edge = np.clip((1.0 - x[in_tr]) / 0.18, 0.0, 1.0)
        smooth_edge = edge * edge * (3.0 - 2.0 * edge)
        dm[in_tr] = depth_mag * profile * smooth_edge
    return dm


def simulate_event(
    event_type: str,
    params: Optional[Dict[str, Any]] = None,
    seed: int = 20261210,
    cadence_f146_min: float = 12.1,
    include_colour_bands: bool = True,
) -> SimulatedEvent:
    """Generate a realistic 72-day multi-band Roman GBTDS light curve for any supported event type."""
    if event_type not in EVENT_PRESETS:
        raise ValueError(f"unknown event_type {event_type!r}; choose from {sorted(EVENT_PRESETS)}")

    cfg = dict(EVENT_PRESETS[event_type]["defaults"])
    if params:
        for k, v in params.items():
            if v is not None:
                cfg[k] = v

    rng = np.random.default_rng(int(seed))
    m_base = float(np.clip(float(cfg.get("m_base", 20.2)), 15.5, 25.0))
    noise_mult = float(np.clip(float(cfg.get("noise_mult", 1.0)), 0.1, 5.0))
    include_pauses = bool(cfg.get("include_pauses", True))

    cad_days_opt = cfg.get("cadence_days")
    if cad_days_opt is not None:
        cad_d = float(np.clip(float(cad_days_opt), 0.05, 10.0))
        t146 = np.arange(0.15, 72.0, cad_d)
        t087 = np.arange(0.18, 72.0, cad_d)
        t213 = np.arange(0.21, 72.0, cad_d)
    else:
        t146 = np.arange(0.02, 72.0, cadence_f146_min / (60.0 * 24.0))
        if include_pauses:
            t146 = t146[_apply_pauses(t146)]
        t087 = np.arange(0.10, 72.0, 0.25)
        t213 = np.arange(0.22, 72.0, 0.25)

    # Pre-generate shared latent Damped Random Walk (OU process) on a fine 0.1-day grid for coherent multi-band AGN!
    drw_grid_t = np.arange(0.0, 72.5, 0.1)
    drw_grid_y = np.zeros_like(drw_grid_t)
    if event_type == "hlwas_agn_drw":
        sig_drw = float(np.clip(float(cfg.get("sigma_drw", 0.28)), 0.02, 1.5))
        tau_d = max(float(cfg.get("tau_days", 18.0)), 1.0)
        phi = float(np.exp(-0.1 / tau_d))
        innov = sig_drw * float(np.sqrt(max(1.0 - phi * phi, 1e-6)))
        drw_grid_y[0] = float(rng.normal(0.0, sig_drw))
        for k in range(1, drw_grid_t.size):
            drw_grid_y[k] = phi * drw_grid_y[k - 1] + float(rng.normal(0.0, innov))

    # Bulge extinction colors
    c_087 = float(rng.uniform(0.8, 1.7))
    c_213 = float(rng.uniform(-0.85, -0.3))

    sig146 = float(np.clip(0.006 * 10 ** (0.18 * (m_base - 19.0)), 0.004, 0.06)) * noise_mult
    sig087 = sig146 * 1.55
    sig213 = sig146 * 1.25

    def _eval_curve(t_arr: np.ndarray, chrom: float) -> np.ndarray:
        if event_type == "transit":
            return _transit_dm(
                t_arr,
                period=float(cfg.get("period", 3.45)),
                t0=float(cfg.get("t0", 1.8)),
                duration_days=float(cfg.get("duration_hr", 3.6)) / 24.0,
                depth_mag=float(cfg.get("depth_mag", 0.032)),
            )

        if event_type in ("pspl", "ffp_microlens"):
            return _pspl_dm(
                t_arr,
                t0=float(cfg.get("t0", 30.0)),
                tE=float(cfg.get("tE", 16.0 if event_type == "pspl" else 0.65)),
                u0=float(cfg.get("u0", 0.16)),
                f_s=float(cfg.get("f_s", 0.9)),
            )

        if event_type == "binary_microlens":
            t0 = float(cfg.get("t0", 32.0))
            tE = float(cfg.get("tE", 18.0))
            u0 = float(cfg.get("u0", 0.18))
            amp_c = float(cfg.get("caustic_amp", 1.35))
            t_c1 = float(np.clip(t0 + float(cfg.get("caustic_offset", 2.2)), 4.0, 66.0))
            w_c = max(float(cfg.get("caustic_width", 0.18)), 0.04)
            base = _pspl_dm(t_arr, t0, tE, u0, float(cfg.get("f_s", 0.88)))
            c1 = -amp_c * np.exp(-0.5 * ((t_arr - t_c1) / w_c) ** 2)
            if bool(cfg.get("double_caustic", True)):
                t_c2 = min(69.0, t_c1 + float(cfg.get("caustic_sep", 3.2)))
                c2 = -(0.85 * amp_c) * np.exp(-0.5 * ((t_arr - t_c2) / (w_c * 1.15)) ** 2)
                inside = (t_arr > t_c1) & (t_arr < t_c2)
                plateau = np.where(inside, -0.32 * amp_c, 0.0)
                return base + c1 + c2 + plateau
            return base + c1

        if event_type == "stellar_flare":
            t0 = float(cfg.get("t0", 26.0))
            amp = float(cfg.get("amplitude", 0.85))
            tr = max(float(cfg.get("rise_hr", 0.45)) / 24.0, 0.004)
            td = max(float(cfg.get("decay_hr", 3.5)) / 24.0, 0.02)
            n_flares = max(1, min(5, int(cfg.get("n_flares", 2))))
            dm = np.zeros_like(t_arr)
            # Chromatic: M-dwarf flares are much stronger in blue F087 than red F213
            c_scale = 1.0 if chrom == 1.0 else (1.85 if chrom > 1.0 else 0.45)
            for k in range(n_flares):
                tk = t0 + k * 14.5
                ak = amp * (0.72 ** k)
                dt = t_arr - tk
                prof = np.where(dt < 0.0, np.exp(np.clip(dt / tr, -60.0, 0.0)), np.exp(np.clip(-dt / td, -60.0, 0.0)))
                dm -= c_scale * ak * prof
            return dm

        if event_type == "dwarf_nova":
            t0 = float(cfg.get("t0", 24.0))
            amp = float(cfg.get("amplitude", 1.65))
            tr = max(float(cfg.get("t_rise", 0.45)), 0.05)
            td = max(float(cfg.get("t_decay", 5.2)), 0.3)
            dt = t_arr - t0
            prof = np.where(dt < 0.0, np.exp(np.clip(dt / tr, -60.0, 0.0)), np.exp(np.clip(-dt / td, -60.0, 0.0)))
            return -chrom * amp * prof

        if event_type == "eclipsing_binary":
            p = max(float(cfg.get("period", 2.35)), 0.2)
            amp = float(cfg.get("amplitude", 0.48))
            sec = float(cfg.get("secondary_ratio", 0.42))
            w = max(float(cfg.get("eclipse_width", 0.038)), 0.01)
            ph0 = float(cfg.get("phase0", 0.15))
            ph = ((t_arr / p) + ph0) % 1.0
            d1 = amp * np.exp(-0.5 * ((ph - 0.25) / w) ** 2)
            d2 = (sec * amp) * np.exp(-0.5 * ((ph - 0.75) / w) ** 2)
            return chrom * (d1 + d2)

        if event_type == "rr_lyrae":
            p = max(float(cfg.get("period", 0.56)), 0.08)
            amp = float(cfg.get("amplitude", 0.36))
            ph0 = float(cfg.get("phase0", 0.3))
            ph = ((t_arr / p) + ph0) % 1.0
            return chrom * amp * (0.65 * np.sin(2.0 * np.pi * ph) + 0.28 * np.sin(4.0 * np.pi * ph + 0.6))

        if event_type == "mira_lpv":
            p = max(float(cfg.get("period", 155.0)), 40.0)
            amp = float(cfg.get("amplitude", 0.72))
            ph0 = float(cfg.get("phase0", 0.6))
            th = 2.0 * np.pi * t_arr / p + ph0
            return chrom * amp * (np.sin(th) + 0.2 * np.cos(2.0 * th))

        if event_type == "hltds_snia":
            t0 = float(cfg.get("t0", 20.0))
            amp = float(cfg.get("amplitude", 2.4))
            tr = max(float(cfg.get("t_rise", 4.2)), 0.5)
            td = max(float(cfg.get("t_decay", 16.0)), 2.0)
            dt = t_arr - t0
            main_p = np.where(
                dt < 0.0,
                np.exp(-0.5 * np.clip(dt / tr, -30.0, 0.0) ** 2),
                np.exp(np.clip(-dt / td, -60.0, 0.0)),
            )
            # Authentic NIR Type Ia secondary shoulder (~25 d post-peak, stronger in red F213 than blue F087)
            nir_w = 0.08 if chrom > 1.1 else (0.36 if chrom < 0.9 else 0.22)
            bump = nir_w * np.exp(-0.5 * ((dt - 25.0) / 6.5) ** 2)
            return -amp * (main_p + bump)

        if event_type == "hltds_tde":
            t0 = float(cfg.get("t0", 18.0))
            amp = float(cfg.get("amplitude", 2.2))
            tr = max(float(cfg.get("t_rise", 5.5)), 0.5)
            t_fb = max(float(cfg.get("t_fb", 18.0)), 3.0)
            dt = t_arr - t0
            prof = np.where(dt < 0.0, np.exp(-0.5 * (dt / tr) ** 2), np.power(1.0 + np.maximum(dt, 0.0) / t_fb, -5.0 / 3.0))
            return -chrom * amp * prof

        if event_type == "hltds_kilonova":
            t0 = float(cfg.get("t0", 16.0))
            amp = float(cfg.get("amplitude", 2.6))
            tr = max(float(cfg.get("t_rise", 0.6)), 0.1)
            td_base = max(float(cfg.get("t_decay", 3.5)), 0.5)
            # Chromatic cooling: blue F087 decays 2x faster, red F213 lanthanide glow lasts 2x longer!
            td = td_base * (0.55 if chrom > 1.1 else (1.95 if chrom < 0.9 else 1.0))
            dt = t_arr - t0
            prof = np.where(dt < 0.0, np.exp(np.clip(dt / tr, -60.0, 0.0)), np.exp(np.clip(-dt / td, -60.0, 0.0)))
            return -amp * prof

        if event_type == "hlwas_agn_drw":
            return chrom * np.interp(t_arr, drw_grid_t, drw_grid_y)

        return np.zeros_like(t_arr)

    m146 = m_base + _eval_curve(t146, 1.0) + rng.normal(0.0, sig146, t146.size)
    bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "F146": (t146, m146, np.full(t146.size, sig146, dtype=np.float64)),
    }
    if include_colour_bands:
        m087 = (m_base + c_087) + _eval_curve(t087, 1.35) + rng.normal(0.0, sig087, t087.size)
        m213 = (m_base + c_213) + _eval_curve(t213, 0.72) + rng.normal(0.0, sig213, t213.size)
        bands["F087"] = (t087, m087, np.full(t087.size, sig087, dtype=np.float64))
        bands["F213"] = (t213, m213, np.full(t213.size, sig213, dtype=np.float64))

    label_hint_map = {
        "transit": "Transit (Exoplanet)",
        "binary_microlens": "NonPSPL (Binary/Planet)",
        "pspl": "PSPL (Single Lens)",
        "ffp_microlens": "FFP (Sub-Day Microlens)",
        "stellar_flare": "M-Dwarf Flare",
        "dwarf_nova": "Eruptive (Dwarf Nova)",
        "eclipsing_binary": "PeriodicVar (EB)",
        "rr_lyrae": "PeriodicVar (RR Lyrae)",
        "mira_lpv": "LongPeriodVar (Mira)",
        "flat": "Flat (Quiescent)",
        "hltds_snia": "HLTDS SN Ia (Non-GBTDS)",
        "hltds_tde": "HLTDS TDE (Non-GBTDS)",
        "hltds_kilonova": "ToO / HLTDS Kilonova",
        "hlwas_agn_drw": "HLWAS AGN (DRW)",
    }
    return SimulatedEvent(
        event_type=event_type,
        label_hint=label_hint_map[event_type],
        m_base_ref=round(m_base, 4),
        params=cfg,
        bands=bands,
    )
