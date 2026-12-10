"""Parametric 6-band (ugrizy) Vera C. Rubin Observatory / LSST light-curve simulator for interactive testing.

Generates physically grounded, signed difference-imaging flux (FLUXCAL, AB ZP = 27.5) curves across
all 6 optical passbands (`u, g, r, i, z, y`) with realistic single-season AND multi-season (2–3 yr)
Rubin WFD/DDF observing cadence, annual ~180-day solar-conjunction visibility gaps, pre-trigger
forced-photometry baselines, and observation-time metadata (`15-D` v2 or `8-D` v1) for live stateless
scoring with `BinML-LSST v2` (`20-class` ELAsTiCC v2 3-seed ONNX ensemble).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

LSST_BANDS: Tuple[str, ...] = ("u", "g", "r", "i", "z", "y")
# Approximate relative Rubin WFD visit weights and DIA sky+host+PSF 1σ noise floors (FLUXCAL, ZP=27.5)
_BAND_WEIGHTS = np.array([0.07, 0.14, 0.24, 0.24, 0.19, 0.12], dtype=np.float64)
_BAND_NOISE = {"u": 15.0, "g": 8.0, "r": 9.5, "i": 13.0, "z": 19.0, "y": 32.0}
_MJD_ORIGIN = 61020.0  # Rubin Year-1 science operations epoch
_RUBIN_SEASON_DAYS = 185.0  # Typical annual field visibility window (~6 months)
_RUBIN_GAP_DAYS = 180.25    # Annual solar-conjunction visibility gap (~6 months)
_RUBIN_YEAR_DAYS = _RUBIN_SEASON_DAYS + _RUBIN_GAP_DAYS  # 365.25 d


LSST_SIM_PRESETS: Dict[str, Dict[str, Any]] = {
    # ---------------- Multi-Season Rubin / LSST Events (2–3 Observing Seasons) ----------------
    "agn": {
        "title": "Active Galactic Nucleus (AGN)",
        "category": "Extragalactic · Multi-Season",
        "multi_season": True,
        "expected_class": "AGN",
        "description": "Stochastic Damped Random Walk (DRW) accretion-disk variability oscillating above and below reference flux across 3 Rubin observing seasons.",
        "defaults": {"amp_flux": 240.0, "tau_drw": 150.0, "host_z": 0.95, "n_seasons": 3, "cadence_d": 2.3},
        "fields": [
            {"key": "amp_flux", "label": "DRW Amplitude (FLUXCAL)", "min": 40, "max": 3000, "step": 20},
            {"key": "tau_drw", "label": "DRW damping time τ (d)", "min": 40, "max": 350, "step": 15},
            {"key": "host_z", "label": "Host photo-z", "min": 0.10, "max": 2.2, "step": 0.05},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "slsn": {
        "title": "Superluminous Supernova (SLSN-I)",
        "category": "Extragalactic · Multi-Season",
        "multi_season": True,
        "expected_class": "SLSN-I",
        "description": "Magnetar-powered blue explosion in a faint dwarf host with slow ~55 d rise and extended decline persisting across the 6-month solar gap into Season 2.",
        "defaults": {"peak_flux": 320.0, "t_rise": 55.0, "t_fall": 165.0, "host_z": 0.98, "n_seasons": 3, "cadence_d": 2.5},
        "fields": [
            {"key": "peak_flux", "label": "Peak g/r Flux (FLUXCAL)", "min": 60, "max": 3500, "step": 20},
            {"key": "t_rise", "label": "Rise timescale (d)", "min": 25, "max": 100, "step": 5},
            {"key": "t_fall", "label": "Decline timescale (d)", "min": 70, "max": 320, "step": 10},
            {"key": "host_z", "label": "Host photo-z", "min": 0.25, "max": 1.8, "step": 0.05},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "pisn": {
        "title": "Pair-Instability Supernova (PISN)",
        "category": "Extragalactic · Multi-Season",
        "multi_season": True,
        "expected_class": "PISN",
        "description": "Ultra-massive thermonuclear disruption with a broad red-peaked dome (~115 d rise) and multi-hundred-day nickel tail visible across 2–3 Rubin seasons.",
        "defaults": {"peak_flux": 480.0, "t_rise": 120.0, "t_fall": 240.0, "host_z": 0.92, "n_seasons": 3, "cadence_d": 2.6},
        "fields": [
            {"key": "peak_flux", "label": "Peak r/i Flux (FLUXCAL)", "min": 60, "max": 3000, "step": 20},
            {"key": "t_rise", "label": "Rise timescale (d)", "min": 60, "max": 180, "step": 5},
            {"key": "t_fall", "label": "Radioactive tail (d)", "min": 110, "max": 420, "step": 15},
            {"key": "host_z", "label": "Host photo-z", "min": 0.20, "max": 1.5, "step": 0.05},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "tde": {
        "title": "Tidal Disruption Event (TDE)",
        "category": "Extragalactic · Multi-Season",
        "multi_season": True,
        "expected_class": "TDE",
        "description": "Nuclear star disruption around an SMBH: persistently blue (u/g bright) with a t^(-5/3) fallback tail extending across the solar gap into Season 2.",
        "defaults": {"peak_flux": 480.0, "t_decay": 54.0, "host_z": 0.34, "n_seasons": 2, "cadence_d": 2.3},
        "fields": [
            {"key": "peak_flux", "label": "Peak g-band Flux (FLUXCAL)", "min": 80, "max": 5000, "step": 30},
            {"key": "t_decay", "label": "Fallback timescale (d)", "min": 20, "max": 140, "step": 4},
            {"key": "host_z", "label": "Host photo-z", "min": 0.05, "max": 0.9, "step": 0.03},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "dwarf_nova": {
        "title": "Recurrent Dwarf Nova (Dwarf-Nova)",
        "category": "Galactic · Multi-Season",
        "multi_season": True,
        "expected_class": "Dwarf-Nova",
        "description": "Galactic cataclysmic variable undergoing recurrent blue-peaked (u/g bright) accretion-disk outbursts across 3 Rubin observing seasons.",
        "defaults": {"peak_flux": 3600.0, "recur_d": 145.0, "outburst_d": 4.5, "n_seasons": 3, "cadence_d": 3.5},
        "fields": [
            {"key": "peak_flux", "label": "Outburst Flux (FLUXCAL)", "min": 250, "max": 12000, "step": 100},
            {"key": "recur_d", "label": "Recurrence interval (d)", "min": 35, "max": 180, "step": 5},
            {"key": "outburst_d", "label": "Outburst width (d)", "min": 3.0, "max": 16.0, "step": 0.5},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "ulens_long": {
        "title": "Multi-Season Microlensing (uLens-Single)",
        "category": "Galactic · Multi-Season",
        "multi_season": True,
        "expected_class": "uLens-Single",
        "description": "Long-timescale (tE ~ 115 d) heavy-lens Galactic microlensing with annual Earth-orbital parallax asymmetry spanning multiple Rubin seasons.",
        "defaults": {"peak_flux": 1250.0, "tE": 115.0, "u0": 0.28, "pi_E": 0.14, "n_seasons": 3, "cadence_d": 2.3},
        "fields": [
            {"key": "peak_flux", "label": "Peak r-band ΔFlux (FLUXCAL)", "min": 150, "max": 8000, "step": 80},
            {"key": "tE", "label": "Einstein timescale tE (d)", "min": 50, "max": 240, "step": 5},
            {"key": "u0", "label": "Impact parameter u0", "min": 0.08, "max": 0.85, "step": 0.04},
            {"key": "pi_E", "label": "Annual parallax πE", "min": 0.0, "max": 0.35, "step": 0.02},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "cepheid": {
        "title": "Classical Cepheid (Cepheid)",
        "category": "Galactic · Multi-Season",
        "multi_season": True,
        "expected_class": "Cepheid",
        "description": "Bright Galactic-disk Cepheid variable (P ~ 8.5 d) showing large-amplitude periodic sawtooth pulsations across 3 Rubin observing seasons.",
        "defaults": {"amp_flux": 6200.0, "period_d": 8.5, "n_seasons": 3, "cadence_d": 2.3},
        "fields": [
            {"key": "amp_flux", "label": "r-band Amplitude (FLUXCAL)", "min": 800, "max": 18000, "step": 250},
            {"key": "period_d", "label": "Pulsation period (d)", "min": 2.0, "max": 35.0, "step": 0.5},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "rrl": {
        "title": "RR Lyrae Pulsator (RRL)",
        "category": "Galactic · Multi-Season",
        "multi_season": True,
        "expected_class": "RRL",
        "description": "Asymmetric sawtooth Galactic halo pulsator (P ~ 0.54 d) oscillating cleanly around zero difference flux across 3 Rubin observing seasons.",
        "defaults": {"amp_flux": 2400.0, "period_d": 0.54, "n_seasons": 3, "cadence_d": 2.3},
        "fields": [
            {"key": "amp_flux", "label": "r-band Amplitude (FLUXCAL)", "min": 250, "max": 8000, "step": 50},
            {"key": "period_d", "label": "Pulsation period (d)", "min": 0.28, "max": 0.95, "step": 0.03},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    "eb": {
        "title": "Eclipsing Binary (EB)",
        "category": "Galactic · Multi-Season",
        "multi_season": True,
        "expected_class": "EB",
        "description": "Detached Galactic eclipsing binary producing sharp negative-flux primary and secondary eclipses across 3 Rubin observing seasons.",
        "defaults": {"depth_flux": 240.0, "period_d": 1.85, "sec_ratio": 0.48, "n_seasons": 3, "cadence_d": 2.3},
        "fields": [
            {"key": "depth_flux", "label": "Primary eclipse depth (FLUXCAL)", "min": 50, "max": 3000, "step": 20},
            {"key": "period_d", "label": "Orbital period (d)", "min": 0.4, "max": 12.0, "step": 0.15},
            {"key": "sec_ratio", "label": "Secondary/Primary depth ratio", "min": 0.1, "max": 0.95, "step": 0.05},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.5, "max": 8.0, "step": 0.5},
        ],
    },
    # ---------------- Single-Season Rubin / LSST Transients (Expandable to 1–3 Seasons) ----------------
    "snia": {
        "title": "Type Ia Supernova (SNIa)",
        "category": "Extragalactic · Single-Season",
        "multi_season": False,
        "expected_class": "SNIa",
        "description": "Thermonuclear supernova with ~17 d fireball rise, blue-to-red SALT2 evolution, i/z secondary IR bump, and optional multi-year baseline.",
        "defaults": {"peak_flux": 580.0, "t_rise": 16.0, "t_fall": 16.0, "host_z": 0.25, "n_seasons": 1, "cadence_d": 2.0},
        "fields": [
            {"key": "peak_flux", "label": "Peak r-band Flux (FLUXCAL)", "min": 80, "max": 5000, "step": 40},
            {"key": "t_rise", "label": "Rise timescale (d)", "min": 8, "max": 28, "step": 1},
            {"key": "t_fall", "label": "r-band decline τ (d)", "min": 10, "max": 40, "step": 1},
            {"key": "host_z", "label": "Host photo-z", "min": 0.05, "max": 1.0, "step": 0.03},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.0, "max": 6.0, "step": 0.5},
        ],
    },
    "snii": {
        "title": "Type II-P Supernova (SNII)",
        "category": "Extragalactic · Single-Season",
        "multi_season": False,
        "expected_class": "SNII",
        "description": "Core-collapse hydrogen-rich supernova with sharp shock rise, 85-day recombination plateau, reddening, and optional Season 2 radioactive tail.",
        "defaults": {"peak_flux": 420.0, "plateau_d": 85.0, "host_z": 0.28, "n_seasons": 1, "cadence_d": 2.2},
        "fields": [
            {"key": "peak_flux", "label": "Plateau r-band Flux (FLUXCAL)", "min": 60, "max": 5000, "step": 30},
            {"key": "plateau_d", "label": "Plateau duration (d)", "min": 40, "max": 120, "step": 5},
            {"key": "host_z", "label": "Host photo-z", "min": 0.03, "max": 0.7, "step": 0.03},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.0, "max": 6.0, "step": 0.5},
        ],
    },
    "kn": {
        "title": "Kilonova (KN · BNS Merger)",
        "category": "Extragalactic · Single-Season",
        "multi_season": False,
        "expected_class": "KN",
        "description": "Ultra-fast r-process transient fading within 3–8 days with rapid blue-to-red (g -> i/z/y) color evolution.",
        "defaults": {"peak_flux": 420.0, "t_fade": 2.2, "host_z": 0.12, "n_seasons": 1, "cadence_d": 0.9},
        "fields": [
            {"key": "peak_flux", "label": "Peak Flux (FLUXCAL)", "min": 60, "max": 4000, "step": 30},
            {"key": "t_fade", "label": "Fade e-folding (d)", "min": 0.8, "max": 6.0, "step": 0.2},
            {"key": "host_z", "label": "Host photo-z", "min": 0.02, "max": 0.25, "step": 0.01},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 0.4, "max": 3.0, "step": 0.2},
        ],
    },
    "ulens_single": {
        "title": "Single-Lens Microlensing (uLens-Single)",
        "category": "Galactic · Single-Season",
        "multi_season": False,
        "expected_class": "uLens-Single",
        "description": "Achromatic symmetric Paczynski magnification event in the Galactic disk (identical fractional shape across g/r/i/z).",
        "defaults": {"peak_flux": 1400.0, "tE": 28.0, "u0": 0.28, "n_seasons": 1, "cadence_d": 2.0},
        "fields": [
            {"key": "peak_flux", "label": "Peak r-band ΔFlux (FLUXCAL)", "min": 150, "max": 9000, "step": 100},
            {"key": "tE", "label": "Einstein timescale tE (d)", "min": 5, "max": 120, "step": 2},
            {"key": "u0", "label": "Impact parameter u0", "min": 0.08, "max": 0.85, "step": 0.04},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.0, "max": 6.0, "step": 0.5},
        ],
    },
    "ulens_binary": {
        "title": "Binary Microlensing (uLens-Binary)",
        "category": "Galactic · Single-Season",
        "multi_season": False,
        "expected_class": "uLens-Binary",
        "description": "Achromatic Galactic microlensing with sharp double-horn caustic entry/exit anomaly superimposed on the Paczynski envelope.",
        "defaults": {"peak_flux": 1550.0, "tE": 34.0, "u0": 0.30, "anom_amp": 2.2, "n_seasons": 1, "cadence_d": 1.6},
        "fields": [
            {"key": "peak_flux", "label": "Envelope ΔFlux (FLUXCAL)", "min": 150, "max": 9000, "step": 100},
            {"key": "tE", "label": "Einstein timescale tE (d)", "min": 8, "max": 140, "step": 2},
            {"key": "u0", "label": "Impact parameter u0", "min": 0.10, "max": 0.75, "step": 0.05},
            {"key": "anom_amp", "label": "Caustic spike multiplier", "min": 0.8, "max": 4.5, "step": 0.2},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 0.8, "max": 5.0, "step": 0.4},
        ],
    },
    "mdwarf_flare": {
        "title": "M-Dwarf Stellar Flare (M-dwarf)",
        "category": "Galactic · Single-Season",
        "multi_season": False,
        "expected_class": "M-dwarf",
        "description": "Impulsive, blue-peaked Galactic magnetic flare lasting minutes to a couple hours on a quiet baseline (expandable to 3-season monitoring).",
        "defaults": {"peak_flux": 520.0, "decay_h": 1.2, "n_seasons": 1, "cadence_d": 1.8},
        "fields": [
            {"key": "peak_flux", "label": "Peak u/g Flux (FLUXCAL)", "min": 80, "max": 8000, "step": 40},
            {"key": "decay_h", "label": "Decay timescale (hours)", "min": 0.3, "max": 8.0, "step": 0.3},
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 0.5, "max": 6.0, "step": 0.3},
        ],
    },
    "flat": {
        "title": "Flat / Quiescent Star (Stage-0 Gate)",
        "category": "Galactic · Non-Variable (Stage-0)",
        "multi_season": False,
        "expected_class": "Flat",
        "description": "Constant non-varying star with zero astrophysical variability above Rubin sky noise — triggers the Stage-0 hierarchical detectability gate (Flat vs Active).",
        "defaults": {"n_seasons": 1, "cadence_d": 3.0},
        "fields": [
            {"key": "n_seasons", "label": "Observing seasons (1–3 yr)", "min": 1, "max": 3, "step": 1},
            {"key": "cadence_d", "label": "In-season cadence (d)", "min": 1.0, "max": 8.0, "step": 0.5},
        ],
    },
}

_GALACTIC_PRESETS = frozenset(
    {"ulens_single", "ulens_binary", "ulens_long", "mdwarf_flare", "rrl", "cepheid", "dwarf_nova", "eb", "flat"}
)


def _sample_rubin_visit_times(
    rng: np.random.Generator,
    *,
    event_type: str,
    n_seasons: int,
    cadence_d: float,
    pre_days: float,
    post_days_single: float,
    t_peak_rel: float,
    recur_d: float = 76.0,
) -> Tuple[np.ndarray, List[List[float]], List[List[float]]]:
    """Sample realistic Rubin/LSST WFD night visits across `1..3` observing seasons with solar gaps.

    Returns `(t_rel_days, season_windows_rel, solar_gaps_rel)`.
    Total visits are kept comfortably below `MAX_SEQ_LEN_LSST = 384` so `BinML-LSST v2`
    ingests every observing season without truncating late seasons.
    """
    n_seasons = max(1, min(3, int(round(n_seasons))))
    if n_seasons == 1:
        n_vis = max(55, min(220, int((pre_days + post_days_single) / cadence_d)))
        t_rel = np.sort(rng.uniform(-pre_days, post_days_single, size=n_vis))
        season_windows = [[-pre_days, post_days_single]]
        solar_gaps: List[List[float]] = []
    else:
        max_per_season = max(55, int(285 // n_seasons))
        per_season = max(48, min(max_per_season, int(_RUBIN_SEASON_DAYS / cadence_d)))
        parts: List[np.ndarray] = []
        season_windows = []
        solar_gaps = []
        for s_idx in range(n_seasons):
            s_start = -pre_days + s_idx * _RUBIN_YEAR_DAYS
            s_end = s_start + _RUBIN_SEASON_DAYS
            season_windows.append([round(s_start, 2), round(s_end, 2)])
            parts.append(np.sort(rng.uniform(s_start, s_end, size=per_season)))
            if s_idx + 1 < n_seasons:
                g_start = s_end
                g_end = -pre_days + (s_idx + 1) * _RUBIN_YEAR_DAYS
                solar_gaps.append([round(g_start, 2), round(g_end, 2)])
        t_rel = np.sort(np.concatenate(parts))

    # Add targeted cadence visits inside active observing seasons for rapid features
    extra_parts: List[np.ndarray] = []
    if event_type == "kn":
        extra_parts.append(rng.uniform(t_peak_rel - 0.4, t_peak_rel + 6.5, size=20))
    elif event_type == "mdwarf_flare":
        extra_parts.append(np.array([t_peak_rel, t_peak_rel + 0.008, t_peak_rel + 0.022, t_peak_rel + 0.045]))
    elif event_type == "ulens_binary":
        extra_parts.append(rng.uniform(t_peak_rel - 4.0, t_peak_rel + 14.0, size=24))
    elif event_type == "dwarf_nova":
        for s_start, s_end in season_windows:
            k0 = math.ceil((s_start + 8.0) / max(recur_d, 20.0))
            t_burst = k0 * max(recur_d, 20.0)
            if s_start + 4.0 < t_burst < s_end - 4.0:
                extra_parts.append(rng.uniform(t_burst - 2.5, t_burst + 6.0, size=8))

    if extra_parts:
        t_rel = np.sort(np.concatenate([t_rel] + extra_parts))
    if t_rel.size > 340:
        idx = np.linspace(0, t_rel.size - 1, 340).astype(int)
        t_rel = t_rel[idx]
    return t_rel, season_windows, solar_gaps


def _simulate_drw_series(
    t_rel: np.ndarray,
    rng: np.random.Generator,
    *,
    tau_drw: float,
    amp_flux: float,
) -> np.ndarray:
    """Exact discrete-time Ornstein–Uhlenbeck Damped Random Walk (Kelly et al. 2009)."""
    n = t_rel.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    tau = max(15.0, float(tau_drw))
    sigma = float(amp_flux)
    x = np.empty(n, dtype=np.float64)
    x[0] = rng.normal(0.0, sigma)
    for i in range(1, n):
        dt = max(0.0, float(t_rel[i] - t_rel[i - 1]))
        phi = math.exp(-dt / tau)
        x[i] = phi * x[i - 1] + sigma * math.sqrt(max(0.0, 1.0 - phi * phi)) * rng.normal()
    x = x - float(np.median(x[: min(n, 30)])) * 0.55
    return x


def simulate_lsst_event(
    event_type: str,
    params: Dict[str, Any] | None = None,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Simulate a 6-band `ugrizy` Rubin/LSST DIA light curve in FLUXCAL (ZP=27.5) with observation-time metadata."""
    if event_type not in LSST_SIM_PRESETS:
        raise ValueError(f"Unknown LSST event_type={event_type!r}. Choices: {sorted(LSST_SIM_PRESETS)}")
    spec = LSST_SIM_PRESETS[event_type]
    p = dict(spec["defaults"])
    if params:
        for k, v in params.items():
            if k in p and v is not None:
                p[k] = float(v)

    n_seasons = max(1, min(3, int(round(float(p.get("n_seasons", 1))))))
    p["n_seasons"] = n_seasons

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    cadence = max(0.35, min(12.0, float(p.get("cadence_d", 2.3))))
    pre_days = 45.0 if event_type not in ("slsn", "pisn", "ulens_long") else 35.0
    post_days_single = 155.0 if event_type in ("snii", "tde", "ulens_single", "ulens_binary", "rrl", "slsn", "pisn", "ulens_long") else 115.0

    # Place event peak intelligently so multi-season long transients span across the Season 1 -> Season 2 solar gap
    if event_type == "slsn":
        t_peak_rel = 105.0 if n_seasons >= 2 else 65.0
    elif event_type == "pisn":
        t_peak_rel = 155.0 if n_seasons >= 2 else 85.0
    elif event_type == "ulens_long":
        t_peak_rel = 130.0 if n_seasons >= 2 else 65.0
    elif event_type == "tde":
        t_peak_rel = 72.0 if n_seasons >= 2 else 24.0
    elif event_type == "snia":
        t_peak_rel = 24.0
    elif event_type == "snii":
        t_peak_rel = 16.0
    elif event_type == "kn":
        t_peak_rel = 4.0
    elif event_type == "mdwarf_flare":
        t_peak_rel = 58.0
    else:
        t_peak_rel = 42.0

    t_rel, season_windows_rel, solar_gaps_rel = _sample_rubin_visit_times(
        rng,
        event_type=event_type,
        n_seasons=n_seasons,
        cadence_d=cadence,
        pre_days=pre_days,
        post_days_single=post_days_single,
        t_peak_rel=t_peak_rel,
        recur_d=float(p.get("recur_d", 76.0)),
    )

    band_idx = rng.choice(len(LSST_BANDS), size=t_rel.size, p=_BAND_WEIGHTS)
    bands = [LSST_BANDS[int(i)] for i in band_idx]
    mjd_zero = _MJD_ORIGIN + pre_days
    mjds = mjd_zero + t_rel
    season_windows_mjd = [[round(mjd_zero + a, 3), round(mjd_zero + b, 3)] for a, b in season_windows_rel]
    solar_gaps_mjd = [[round(mjd_zero + a, 3), round(mjd_zero + b, 3)] for a, b in solar_gaps_rel]

    is_gal = event_type in _GALACTIC_PRESETS
    if event_type == "cepheid":
        # Thin Galactic disk / plane (|b| ~ 4–6 deg, higher reddening E(B-V) ~ 0.65)
        ra = float(rng.uniform(260.0, 267.0))
        dec = float(rng.uniform(-30.0, -24.0))
        mwebv = float(rng.uniform(0.55, 0.78))
    elif is_gal:
        # Authentic Rubin WFD thick-disk / halo Galactic coordinates (|b| ~ 16–26 deg, E(B-V) ~ 0.06–0.11)
        ra = float(rng.uniform(222.0, 246.0))
        dec = float(rng.uniform(-38.0, -24.0))
        mwebv = float(rng.uniform(0.06, 0.105))
    else:
        # Extragalactic WFD footprint (|b| ~ 35–55 deg, low E(B-V) ~ 0.02–0.055)
        ra = float(rng.uniform(45.0, 115.0))
        dec = float(rng.uniform(-42.0, -10.0))
        mwebv = float(rng.uniform(0.020, 0.055))

    host_z = None if is_gal else float(p.get("host_z", 0.4))
    host_z_err = None if is_gal else round(max(0.015, 0.035 * (1.0 + float(host_z))), 4)
    if is_gal:
        host_snsep = None
        host_mag_r = None
        host_gr = None
    else:
        if event_type == "agn":
            host_snsep = float(rng.uniform(0.005, 0.025))
            host_mag_r = float(23.2 + 1.8 * float(host_z))
            host_gr = float(0.28 + 0.20 * float(host_z))
        elif event_type == "tde":
            host_snsep = float(rng.uniform(0.02, 0.14))
            host_mag_r = float(21.8 + 3.2 * float(host_z))
            host_gr = float(0.65 + 0.45 * float(host_z))
        elif event_type == "slsn":
            host_snsep = float(rng.uniform(0.08, 0.25))
            host_mag_r = float(23.8 + 1.6 * float(host_z))
            host_gr = float(0.32 + 0.22 * float(host_z))
        elif event_type == "pisn":
            host_snsep = float(rng.uniform(0.10, 0.28))
            host_mag_r = float(23.5 + 1.8 * float(host_z))
            host_gr = float(0.55 + 0.30 * float(host_z))
        else:
            host_snsep = float(rng.uniform(0.22, 0.65))
            host_mag_r = float(20.6 + 3.6 * float(host_z))
            host_gr = float(0.65 + 0.55 * float(host_z))

    drw_base = (
        _simulate_drw_series(t_rel, rng, tau_drw=float(p["tau_drw"]), amp_flux=float(p["amp_flux"]))
        if event_type == "agn"
        else None
    )

    f_true = np.zeros_like(t_rel)
    for i, (t, b) in enumerate(zip(t_rel, bands)):
        if event_type == "agn":
            assert drw_base is not None
            col = {"u": 1.38, "g": 1.18, "r": 1.00, "i": 0.86, "z": 0.76, "y": 0.68}[b]
            f_true[i] = drw_base[i] * col

        elif event_type == "slsn":
            amp = float(p["peak_flux"])
            tr = max(15.0, float(p["t_rise"]))
            tf = max(40.0, float(p["t_fall"]))
            dt = t - t_peak_rel
            cool = {
                "u": 0.75 * math.exp(-max(0.0, dt) / 110.0),
                "g": 1.15 * math.exp(-max(0.0, dt) / 180.0),
                "r": 1.08,
                "i": 0.94,
                "z": 0.78,
                "y": 0.62,
            }[b]
            if dt > -tr * 1.65:
                if dt < 0:
                    env = math.exp(-0.5 * (dt / (0.55 * tr)) ** 2)
                else:
                    env = (1.0 + dt / tf) ** (-1.85)
                f_true[i] = amp * cool * env

        elif event_type == "pisn":
            amp = float(p["peak_flux"])
            tr = max(40.0, float(p["t_rise"]))
            tf = max(80.0, float(p["t_fall"]))
            dt = t - t_peak_rel
            cool = {
                "u": 0.04,
                "g": 0.22 * math.exp(-max(0.0, dt) / 110.0),
                "r": 0.72 * math.exp(-max(0.0, dt) / 190.0),
                "i": 1.12,
                "z": 1.28,
                "y": 1.15,
            }[b]
            if dt > -tr * 1.6:
                if dt < 0:
                    env = math.exp(-0.5 * (dt / (0.58 * tr)) ** 2)
                else:
                    env = 1.0 / (1.0 + math.exp((dt - 0.75 * tf) / (0.28 * tf)))
                f_true[i] = amp * cool * env

        elif event_type == "tde":
            amp = float(p["peak_flux"])
            td = max(12.0, float(p["t_decay"]))
            dt = t - t_peak_rel
            col = {"u": 1.48, "g": 1.26, "r": 0.82, "i": 0.56, "z": 0.40, "y": 0.30}[b]
            if dt > -30.0:
                if dt < 0:
                    env = math.exp(-0.5 * (dt / 12.0) ** 2)
                else:
                    env = (1.0 + dt / td) ** (-5.0 / 3.0)
                f_true[i] = amp * col * env

        elif event_type == "dwarf_nova":
            amp = float(p["peak_flux"])
            recur = max(25.0, float(p["recur_d"]))
            width = max(2.0, float(p["outburst_d"]))
            cyc_idx = math.floor((t + 0.35 * recur) / recur)
            dt_cyc = t - (cyc_idx * recur)
            col = {"u": 1.38, "g": 1.24, "r": 1.00, "i": 0.80, "z": 0.65, "y": 0.52}[b]
            amp_mod = 0.82 + 0.36 * (0.5 + 0.5 * math.sin(1.9 * cyc_idx + 0.7))
            if -2.5 < dt_cyc < width * 3.2:
                rise = 1.0 / (1.0 + math.exp(-(dt_cyc + 0.6) / 0.45))
                fall = math.exp(-max(0.0, dt_cyc - 0.35 * width) / (0.65 * width))
                f_true[i] = amp * amp_mod * col * rise * fall

        elif event_type == "ulens_long":
            amp = float(p["peak_flux"])
            te = max(25.0, float(p["tE"]))
            u0 = max(0.04, float(p["u0"]))
            pi_e = max(0.0, float(p.get("pi_E", 0.14)))
            col = {"u": 0.35, "g": 0.78, "r": 1.00, "i": 1.12, "z": 1.18, "y": 1.10}[b]
            tau_0 = (t - t_peak_rel) / te
            omega = 2.0 * math.pi / 365.25
            tau_par = tau_0 + pi_e * math.sin(omega * (t - t_peak_rel) + 0.55)
            beta_par = u0 + 0.65 * pi_e * (math.cos(omega * (t - t_peak_rel) + 0.55) - math.cos(0.55))
            u = max(0.04, math.hypot(beta_par, tau_par))
            mag_a = (u * u + 2.0) / (u * math.sqrt(u * u + 4.0))
            a_peak = (u0 * u0 + 2.0) / (u0 * math.sqrt(u0 * u0 + 4.0))
            frac = (mag_a - 1.0) / max(a_peak - 1.0, 1e-6)
            f_true[i] = amp * col * frac

        elif event_type == "cepheid":
            amp = float(p["amp_flux"])
            per = max(1.0, float(p["period_d"]))
            col = {"u": 0.35, "g": 0.92, "r": 1.00, "i": 0.90, "z": 0.80, "y": 0.72}[b]
            ph = ((t / per) % 1.0 + 1.0) % 1.0
            wave = (ph / 0.28) if ph < 0.28 else (1.0 - (ph - 0.28) / 0.72)
            f_true[i] = amp * col * (wave - 0.45) * 1.6

        elif event_type == "eb":
            depth = float(p["depth_flux"])
            per = max(0.2, float(p["period_d"]))
            sec_r = max(0.05, min(1.0, float(p.get("sec_ratio", 0.48))))
            col = {"u": 0.78, "g": 1.04, "r": 1.00, "i": 0.94, "z": 0.88, "y": 0.80}[b]
            ph = ((t / per) % 1.0 + 1.0) % 1.0
            d1 = min(ph, 1.0 - ph)
            d2 = abs(ph - 0.5)
            dip = math.exp(-0.5 * (d1 / 0.048) ** 2) + sec_r * math.exp(-0.5 * (d2 / 0.050) ** 2)
            f_true[i] = depth * col * (0.06 - dip)

        elif event_type == "snia":
            amp = float(p["peak_flux"])
            tr = max(4.0, float(p["t_rise"]))
            tf = max(6.0, float(p["t_fall"]))
            z_d = 1.0 + float(p.get("host_z", 0.25))
            col = {"u": 0.38, "g": 1.08, "r": 1.00, "i": 0.74, "z": 0.58, "y": 0.44}[b]
            tf_b = tf * {"u": 0.55, "g": 0.75, "r": 1.00, "i": 0.95, "z": 1.00, "y": 1.05}[b]
            dt = (t - t_peak_rel) / z_d
            if -tr < dt < 90.0:
                if dt <= 0.0:
                    u = (dt + tr) / tr
                    env = u * u
                else:
                    env = 0.88 * math.exp(-dt / tf_b) + 0.12 * math.exp(-dt / 42.0)
                    if b in ("i", "z", "y"):
                        env += 0.32 * math.exp(-0.5 * ((dt - 26.0) / 6.5) ** 2)
                f_true[i] = amp * col * env

        elif event_type == "snii":
            amp = float(p["peak_flux"])
            plat = max(30.0, float(p["plateau_d"]))
            dt = t - t_peak_rel
            if dt > -6.0:
                rise = 1.0 / (1.0 + math.exp(-dt / 1.8))
                fall = 1.0 / (1.0 + math.exp((dt - plat) / 9.0))
                tail = 0.16 * math.exp(-max(0.0, dt - plat) / 111.0) * (1.0 - fall)
                cool = {"u": math.exp(-max(0.0, dt) / 14.0) * 1.15, "g": math.exp(-max(0.0, dt) / 38.0) * 1.1,
                        "r": 1.0, "i": 0.94, "z": 0.84, "y": 0.72}[b]
                f_true[i] = amp * cool * (rise * fall + tail)

        elif event_type == "kn":
            amp = float(p["peak_flux"])
            tf = max(0.5, float(p["t_fade"]))
            dt = t - t_peak_rel
            if dt > -0.4:
                rise = 1.0 / (1.0 + math.exp(-(dt + 0.15) / 0.18))
                tau_b = tf * {"u": 0.45, "g": 0.65, "r": 1.0, "i": 1.45, "z": 1.9, "y": 2.3}[b]
                col = {"u": 0.95, "g": 1.18, "r": 1.00, "i": 0.88, "z": 0.82, "y": 0.75}[b]
                f_true[i] = amp * col * rise * math.exp(-max(0.0, dt) / tau_b)

        elif event_type in ("ulens_single", "ulens_binary"):
            amp = float(p["peak_flux"])
            te = max(3.0, float(p["tE"]))
            u0 = max(0.04, float(p["u0"]))
            col = {"u": 0.35, "g": 0.78, "r": 1.00, "i": 1.12, "z": 1.18, "y": 1.10}[b]
            u = math.hypot(u0, (t - t_peak_rel) / te)
            mag_a = (u * u + 2.0) / (u * math.sqrt(u * u + 4.0))
            a_peak = (u0 * u0 + 2.0) / (u0 * math.sqrt(u0 * u0 + 4.0))
            frac = (mag_a - 1.0) / max(a_peak - 1.0, 1e-6)
            if event_type == "ulens_binary":
                anom = float(p.get("anom_amp", 2.2))
                dt_c = t - (t_peak_rel + 0.16 * te)
                w_c = max(1.6, 0.11 * te)
                in_caustic = abs(dt_c) < w_c
                u_trough = 0.55 if in_caustic else 0.0
                horn = anom * (
                    math.exp(-0.5 * ((dt_c + w_c) / (0.18 * w_c)) ** 2)
                    + u_trough
                    + 1.15 * math.exp(-0.5 * ((dt_c - w_c) / (0.18 * w_c)) ** 2)
                )
                frac = frac + horn * 0.75
            f_true[i] = amp * col * frac

        elif event_type == "mdwarf_flare":
            amp = float(p["peak_flux"])
            tau_d = max(0.008, float(p["decay_h"]) / 24.0)
            dt = t - t_peak_rel
            col = {"u": 2.1, "g": 1.45, "r": 0.72, "i": 0.38, "z": 0.22, "y": 0.14}[b]
            if -0.004 < dt < 6.0 * tau_d:
                env = math.exp(-0.5 * (dt / (0.10 * tau_d)) ** 2) if dt < 0 else math.exp(-dt / tau_d)
                f_true[i] = amp * col * env

        elif event_type == "rrl":
            amp = float(p["amp_flux"])
            per = max(0.15, float(p["period_d"]))
            col = {"u": 0.65, "g": 1.25, "r": 1.00, "i": 0.72, "z": 0.55, "y": 0.45}[b]
            ph = ((t / per) % 1.0 + 1.0) % 1.0
            wave = (ph / 0.14) if ph < 0.14 else (1.0 - (ph - 0.14) / 0.86)
            f_true[i] = amp * col * (wave - 0.36) * 1.35

    f_err = np.array(
        [math.hypot(_BAND_NOISE[b], 0.02 * math.sqrt(abs(ft) * 16.0)) for b, ft in zip(bands, f_true)],
        dtype=np.float64,
    )
    f_obs = f_true + rng.normal(0.0, f_err)
    detected = np.abs(f_obs) >= 5.0 * f_err
    span_days = round(float(mjds[-1] - mjds[0]), 2) if mjds.size > 1 else 0.0

    return {
        "event_type": event_type,
        "title": spec["title"],
        "category": spec["category"],
        "multi_season": n_seasons >= 2,
        "expected_class": spec["expected_class"],
        "params": p,
        "seed": int(seed),
        "mjd": mjds,
        "bands": bands,
        "flux": f_obs,
        "flux_err": f_err,
        "detected": detected,
        "seasons": {
            "n_seasons": n_seasons,
            "span_days": span_days,
            "season_windows_mjd": season_windows_mjd,
            "solar_gaps_mjd": solar_gaps_mjd,
        },
        "meta": {
            "ra": ra,
            "dec": dec,
            "mwebv": mwebv,
            "is_galactic": is_gal,
            "hostgal_photoz": host_z,
            "hostgal_photoz_err": host_z_err,
            "hostgal_snsep": host_snsep,
            "hostgal_mag_r": host_mag_r,
            "hostgal_gr": host_gr,
            "ddf_bool": cadence <= 1.2,
        },
    }
