"""Parametric 6-band (ugrizy) Vera C. Rubin Observatory / LSST light-curve simulator for interactive testing.

Generates physically grounded, signed difference-imaging flux (FLUXCAL, AB ZP = 27.5) curves across
all 6 optical passbands (`u, g, r, i, z, y`) with realistic WFD/DDF cadence, pre-trigger forced-photometry
baselines, and observation-time metadata (`15-D` v2 or `8-D` v1) for live stateless scoring with
`BinML-LSST v2` (`20-class` ELAsTiCC v2 3-seed ONNX ensemble).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

LSST_BANDS: Tuple[str, ...] = ("u", "g", "r", "i", "z", "y")
# Approximate relative Rubin WFD visit weights and sky-noise floors (FLUXCAL, ZP=27.5)
_BAND_WEIGHTS = np.array([0.07, 0.14, 0.24, 0.24, 0.19, 0.12], dtype=np.float64)
_BAND_NOISE = {"u": 16.0, "g": 8.5, "r": 9.5, "i": 12.5, "z": 18.0, "y": 32.0}
_MJD_ORIGIN = 61020.0  # Rubin Year-1 science operations epoch


LSST_SIM_PRESETS: Dict[str, Dict[str, Any]] = {
    "snia": {
        "title": "Type Ia Supernova (SNIa)",
        "category": "Extragalactic · SN-like",
        "expected_class": "SNIa",
        "description": "Thermonuclear supernova with fast ~18 d rise, blue peak color, i/z secondary IR bump, and 50–80 d decline.",
        "defaults": {"peak_flux": 950.0, "t_rise": 17.0, "t_fall": 28.0, "host_z": 0.22, "cadence_d": 2.5},
        "fields": [
            {"key": "peak_flux", "label": "Peak r-band Flux (FLUXCAL)", "min": 120, "max": 8000, "step": 50},
            {"key": "t_rise", "label": "Rise timescale (d)", "min": 8, "max": 30, "step": 1},
            {"key": "t_fall", "label": "Decline timescale (d)", "min": 12, "max": 60, "step": 1},
            {"key": "host_z", "label": "Host photo-z", "min": 0.03, "max": 0.9, "step": 0.02},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 1.0, "max": 6.0, "step": 0.5},
        ],
    },
    "snii": {
        "title": "Type II-P Supernova (SNII)",
        "category": "Extragalactic · SN-like",
        "expected_class": "SNII",
        "description": "Core-collapse hydrogen-rich supernova with sharp shock rise, 85-day recombination plateau, and reddening.",
        "defaults": {"peak_flux": 720.0, "plateau_d": 82.0, "host_z": 0.16, "cadence_d": 2.5},
        "fields": [
            {"key": "peak_flux", "label": "Plateau r-band Flux (FLUXCAL)", "min": 120, "max": 6000, "step": 40},
            {"key": "plateau_d", "label": "Plateau duration (d)", "min": 40, "max": 120, "step": 5},
            {"key": "host_z", "label": "Host photo-z", "min": 0.02, "max": 0.6, "step": 0.02},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 1.0, "max": 6.0, "step": 0.5},
        ],
    },
    "kn": {
        "title": "Kilonova (KN · BNS Merger)",
        "category": "Extragalactic · Fast",
        "expected_class": "KN",
        "description": "Ultra-fast r-process transient fading within 3–8 days with rapid blue-to-red (g -> i/z/y) color evolution.",
        "defaults": {"peak_flux": 680.0, "t_fade": 2.4, "host_z": 0.05, "cadence_d": 0.8},
        "fields": [
            {"key": "peak_flux", "label": "Peak Flux (FLUXCAL)", "min": 150, "max": 5000, "step": 50},
            {"key": "t_fade", "label": "Fade e-folding (d)", "min": 0.8, "max": 6.0, "step": 0.2},
            {"key": "host_z", "label": "Host photo-z", "min": 0.01, "max": 0.15, "step": 0.01},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 0.4, "max": 2.5, "step": 0.2},
        ],
    },
    "tde": {
        "title": "Tidal Disruption Event (TDE)",
        "category": "Extragalactic · Long",
        "expected_class": "TDE",
        "description": "Nuclear star disruption around a supermassive black hole: persistently blue (u/g bright) with t^(-5/3) decay.",
        "defaults": {"peak_flux": 1100.0, "t_decay": 48.0, "host_z": 0.18, "cadence_d": 2.5},
        "fields": [
            {"key": "peak_flux", "label": "Peak g-band Flux (FLUXCAL)", "min": 180, "max": 6000, "step": 50},
            {"key": "t_decay", "label": "Fallback timescale (d)", "min": 20, "max": 110, "step": 4},
            {"key": "host_z", "label": "Host photo-z", "min": 0.03, "max": 0.6, "step": 0.02},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 1.0, "max": 6.0, "step": 0.5},
        ],
    },
    "ulens_single": {
        "title": "Single-Lens Microlensing (uLens-Single)",
        "category": "Galactic · Fast / uLens",
        "expected_class": "uLens-Single",
        "description": "Achromatic symmetric Paczynski magnification event in the Galactic plane (identical fractional shape across g/r/i/z).",
        "defaults": {"peak_flux": 1400.0, "tE": 28.0, "u0": 0.28, "cadence_d": 2.0},
        "fields": [
            {"key": "peak_flux", "label": "Peak r-band ΔFlux (FLUXCAL)", "min": 200, "max": 9000, "step": 100},
            {"key": "tE", "label": "Einstein timescale tE (d)", "min": 5, "max": 90, "step": 2},
            {"key": "u0", "label": "Impact parameter u0", "min": 0.08, "max": 0.85, "step": 0.04},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 1.0, "max": 5.0, "step": 0.5},
        ],
    },
    "ulens_binary": {
        "title": "Binary Microlensing (uLens-Binary)",
        "category": "Galactic · Fast / uLens",
        "expected_class": "uLens-Binary",
        "description": "Achromatic Galactic microlensing with sharp double-horn caustic entry/exit anomaly superimposed on the Paczynski envelope.",
        "defaults": {"peak_flux": 1600.0, "tE": 34.0, "u0": 0.30, "anom_amp": 1.65, "cadence_d": 1.6},
        "fields": [
            {"key": "peak_flux", "label": "Envelope ΔFlux (FLUXCAL)", "min": 250, "max": 9000, "step": 100},
            {"key": "tE", "label": "Einstein timescale tE (d)", "min": 8, "max": 90, "step": 2},
            {"key": "u0", "label": "Impact parameter u0", "min": 0.10, "max": 0.75, "step": 0.05},
            {"key": "anom_amp", "label": "Caustic spike multiplier", "min": 0.6, "max": 3.5, "step": 0.15},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 0.8, "max": 4.0, "step": 0.4},
        ],
    },
    "mdwarf_flare": {
        "title": "M-Dwarf Stellar Flare (M-dwarf)",
        "category": "Galactic · Fast",
        "expected_class": "M-dwarf",
        "description": "Impulsive, blue-peaked Galactic magnetic flare with minutes-to-hours rise and rapid exponential decay.",
        "defaults": {"peak_flux": 2400.0, "decay_h": 2.5, "cadence_d": 0.9},
        "fields": [
            {"key": "peak_flux", "label": "Peak u/g Flux (FLUXCAL)", "min": 300, "max": 12000, "step": 100},
            {"key": "decay_h", "label": "Decay timescale (hours)", "min": 0.5, "max": 12.0, "step": 0.5},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 0.4, "max": 3.0, "step": 0.2},
        ],
    },
    "rrl": {
        "title": "RR Lyrae Pulsator (RRL)",
        "category": "Galactic · Periodic",
        "expected_class": "RRL",
        "description": "Asymmetric sawtooth Galactic pulsator (P ~ 0.55 d) oscillating around zero difference flux across the full baseline.",
        "defaults": {"amp_flux": 480.0, "period_d": 0.56, "cadence_d": 2.2},
        "fields": [
            {"key": "amp_flux", "label": "r-band Amplitude (FLUXCAL)", "min": 100, "max": 3000, "step": 40},
            {"key": "period_d", "label": "Pulsation period (d)", "min": 0.25, "max": 0.95, "step": 0.03},
            {"key": "cadence_d", "label": "Mean visit cadence (d)", "min": 1.0, "max": 5.0, "step": 0.4},
        ],
    },
}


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

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    cadence = max(0.35, min(10.0, float(p.get("cadence_d", 2.5))))
    pre_days = 45.0
    post_days = 155.0 if event_type in ("snii", "tde", "ulens_single", "ulens_binary", "rrl") else 105.0
    t_peak_rel = 18.0 if event_type in ("snia", "tde") else (10.0 if event_type == "snii" else (2.0 if event_type in ("kn", "mdwarf_flare") else 35.0))

    # Build irregular Rubin night-visit sequence + dense burst around rapid peaks (KN / flare / binary caustic)
    n_vis = max(45, min(320, int((pre_days + post_days) / cadence)))
    t_rel = np.sort(rng.uniform(-pre_days, post_days, size=n_vis))
    if event_type in ("kn", "mdwarf_flare"):
        extra = np.sort(rng.uniform(t_peak_rel - 0.5, t_peak_rel + (7.0 if event_type == "kn" else 0.8), size=28))
        t_rel = np.sort(np.concatenate([t_rel, extra]))
    elif event_type == "ulens_binary":
        extra = np.sort(rng.uniform(t_peak_rel - 6.0, t_peak_rel + 10.0, size=24))
        t_rel = np.sort(np.concatenate([t_rel, extra]))

    band_idx = rng.choice(len(LSST_BANDS), size=t_rel.size, p=_BAND_WEIGHTS)
    bands = [LSST_BANDS[int(i)] for i in band_idx]
    mjds = _MJD_ORIGIN + pre_days + t_rel

    is_gal = event_type in ("ulens_single", "ulens_binary", "mdwarf_flare", "rrl")
    ra = float(rng.uniform(264.0, 274.0) if is_gal else rng.uniform(50.0, 160.0))
    dec = float(rng.uniform(-32.0, -24.0) if is_gal else rng.uniform(-42.0, 4.0))
    mwebv = float(rng.uniform(0.18, 0.55) if is_gal else rng.uniform(0.015, 0.075))
    host_z = None if is_gal else float(p.get("host_z", 0.2))
    host_z_err = None if is_gal else round(max(0.012, 0.04 * (1.0 + float(host_z))), 4)
    host_snsep = None if is_gal else float(0.12 if event_type == "tde" else rng.uniform(0.6, 3.2))
    host_mag_r = None if is_gal else float(19.5 + 3.8 * float(host_z))
    host_gr = None if is_gal else float(0.65 + 0.55 * float(host_z))

    # Compute true noise-free DIA flux per band (FLUXCAL, ZP=27.5)
    f_true = np.zeros_like(t_rel)
    for i, (t, b) in enumerate(zip(t_rel, bands)):
        if event_type == "snia":
            amp = float(p["peak_flux"])
            tr = max(3.0, float(p["t_rise"]))
            tf = max(6.0, float(p["t_fall"]))
            col = {"u": 0.52, "g": 1.08, "r": 1.00, "i": 0.78, "z": 0.62, "y": 0.48}[b]
            dt = t - t_peak_rel
            if dt > -tr * 1.4:
                x = dt + tr
                env = max(0.0, (x / tr) * math.exp(1.0 - x / tr)) if dt < 0 else math.exp(-dt / tf)
                bump = 0.28 * math.exp(-0.5 * ((dt - 24.0) / 7.5) ** 2) if b in ("i", "z", "y") else 0.0
                f_true[i] = amp * col * (env + bump)
        elif event_type == "snii":
            amp = float(p["peak_flux"])
            plat = max(30.0, float(p["plateau_d"]))
            dt = t - t_peak_rel
            if dt > -6.0:
                rise = 1.0 / (1.0 + math.exp(-dt / 1.8))
                fall = 1.0 / (1.0 + math.exp((dt - plat) / 9.0))
                tail = 0.16 * math.exp(-max(0.0, dt - plat) / 95.0) * (1.0 - fall)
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
        elif event_type == "tde":
            amp = float(p["peak_flux"])
            td = max(12.0, float(p["t_decay"]))
            dt = t - t_peak_rel
            col = {"u": 1.45, "g": 1.25, "r": 0.82, "i": 0.56, "z": 0.40, "y": 0.30}[b]
            if dt > -28.0:
                if dt < 0:
                    env = math.exp(-0.5 * (dt / 11.0) ** 2)
                else:
                    env = (1.0 + dt / td) ** (-5.0 / 3.0)
                f_true[i] = amp * col * env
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
                anom = float(p.get("anom_amp", 1.65))
                dt_c = t - (t_peak_rel + 0.14 * te)
                w_c = max(0.9, 0.08 * te)
                horn = anom * (
                    math.exp(-0.5 * ((dt_c + w_c) / (0.28 * w_c)) ** 2)
                    + 0.45 * math.exp(-0.5 * (dt_c / (0.85 * w_c)) ** 2)
                    + 0.9 * math.exp(-0.5 * ((dt_c - w_c) / (0.28 * w_c)) ** 2)
                )
                frac = frac + horn * 0.65
            f_true[i] = amp * col * frac
        elif event_type == "mdwarf_flare":
            amp = float(p["peak_flux"])
            tau_d = max(0.015, float(p["decay_h"]) / 24.0)
            dt = t - t_peak_rel
            col = {"u": 1.85, "g": 1.35, "r": 0.75, "i": 0.42, "z": 0.26, "y": 0.18}[b]
            if dt > -0.05:
                if dt < 0:
                    env = math.exp(-0.5 * (dt / (0.12 * tau_d)) ** 2)
                else:
                    env = 0.72 * math.exp(-dt / tau_d) + 0.28 * math.exp(-dt / (4.5 * tau_d))
                f_true[i] = amp * col * env
        elif event_type == "rrl":
            amp = float(p["amp_flux"])
            per = max(0.15, float(p["period_d"]))
            col = {"u": 1.15, "g": 1.25, "r": 1.00, "i": 0.78, "z": 0.65, "y": 0.55}[b]
            ph = ((t / per) % 1.0 + 1.0) % 1.0
            # Classic RRab asymmetric sawtooth (fast rise 0..0.18, slow decline 0.18..1.0)
            wave = (ph / 0.18) if ph < 0.18 else (1.0 - (ph - 0.18) / 0.82)
            f_true[i] = amp * col * (wave - 0.42) * 1.4

    # Realistic sky + Poisson noise and 5σ DIA detection flags
    f_err = np.array([math.hypot(_BAND_NOISE[b], 0.025 * math.sqrt(max(0.0, ft) * 18.0)) for b, ft in zip(bands, f_true)], dtype=np.float64)
    f_obs = f_true + rng.normal(0.0, f_err)
    detected = np.abs(f_obs) >= 5.0 * f_err

    return {
        "event_type": event_type,
        "title": spec["title"],
        "category": spec["category"],
        "expected_class": spec["expected_class"],
        "params": p,
        "seed": int(seed),
        "mjd": mjds,
        "bands": bands,
        "flux": f_obs,
        "flux_err": f_err,
        "detected": detected,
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
