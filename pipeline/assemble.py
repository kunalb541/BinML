"""
BinML v5 — event assembly: window, per-band sampling, noise, detectability, labelling.

Three things this module gets right that the v4 simulator got wrong:

1. **t0 is NOT centred.** v4 drew t0 in the middle half of the window, which teaches a network
   "the peak is near the centre". Here t0 is drawn over a PADDED range extending beyond both
   window edges, so peaks occur anywhere -- including outside the window, leaving only a
   partial rise or fall, exactly as a real season does (Penny et al. 2019 draw t0 over the
   full simulated span and apply detection cuts afterwards).

2. **The baseline is a MODEL quantity, never measured in-window.** F_base = F_source + F_blend
   is known analytically. A long-t_E event never returns to baseline inside one 72-day season;
   estimating the baseline from in-window data would shift the zero point by ~1 mag, is
   unreproducible by a real pipeline, and hands the network a shortcut. Roman photometry is
   absolutely calibrated and a multi-season baseline exists, so the model-defined baseline is
   the physically honest choice.

3. **Labels come from in-window delta-chi^2, not from what we intended to generate.** An event
   whose peak falls outside the window, or whose amplitude is buried by blending and noise, is
   observationally Flat and is RELABELLED Flat. A microlensing event whose anomaly is not
   detectable is observationally PSPL and is labelled PSPL. This kills the label noise that
   would otherwise punish the classifier for failing to see what is not there.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace as _dc_replace
from typing import Dict, List, Optional, Tuple

import numpy as np

from .classes import CLASS_REGISTRY, label_of

# run_shard --legacy-t0-pad: reproduce the generator the July 2026 stress suite was made with (before ef6b0bd,
# 2026-07-28). Its re-pad was `params.setdefault("t0", rng.uniform(...))`: the draw was made (so the random stream
# is the same) but the t0 drawn for the unperturbed timescale was kept, so out-of-range sweeps of tE left ~20% of
# sub-day single lenses peaking outside the season. Never use it for anything but reproducing that suite.
LEGACY_T0_PAD = False
from .priors import DEFAULT_PRIORS
from .generators import GENERATORS, pspl_magnification
from .photometry import (ROMAN_BANDS, BulgeExtinction, observe,
                         blend_fraction_in_band, photometric_sigma)

__all__ = ["SurveyConfig", "BandObs", "Event", "simulate_event", "self_test"]


@dataclass(frozen=True)
class SurveyConfig:
    """One Roman observing season."""
    window_days: float = 72.0
    reference_band: str = "F146"
    # label thresholds, computed against the KNOWN baseline
    # Detection thresholds at their literature values. Read the amplitude floor below
    # before changing either: at Roman's sampling BOTH chi^2 cuts are effectively
    # vestigial, and it is the floor that actually decides the labels.
    dchi2_event: float = 500.0
    dchi2_anomaly: float = 160.0
    # Both delta-chi^2 statistics are computed on NOISE-FREE curves, so neither is a
    # likelihood-ratio statistic: under the null each is identically 0 rather than
    # chi^2-distributed, and each grows in direct proportion to the epoch count. With ~6912
    # F146 epochs, delta-chi^2 = 500 corresponds to a peak amplitude well under 1 mmag, and
    # the same event can cross the anomaly cut on cadence alone (delta-chi^2 4927 at 15 min
    # vs 84 at 24 h for one fixed binary). A fixed chi^2 cut is therefore NOT sufficient on
    # its own -- an earlier comment here claimed the anomaly statistic was epoch-independent,
    # which was simply wrong.
    #
    # What limits a real detection is CORRELATED systematics on day-to-week timescales,
    # which do not average down the way our independent per-epoch noise does; no pipeline
    # claims a sub-mmag detection. Rather than model a full red-noise process, we require a
    # peak amplitude of 20x the 1 mmag systematic floor. This applies to BOTH boundaries:
    # Flat/event, and PSPL/NonPSPL. Omitting it on the latter left 26.9% of NonPSPL-labelled
    # events with an anomaly below the floor the other boundary already enforced.
    #
    # FLAGGED FOR CROSS-CHECK: this is a modelling choice, not a published threshold. Moving
    # it moves both class boundaries, so it must be justified against a real Roman red-noise
    # estimate before the production run.
    min_amplitude_mag: float = 0.02
    snr_threshold: float = 3.0
    # Noise-model knobs for the GULLS/RMDC26 noise ablation (paper/REVISION.md S1.5, experiment 5).
    # noise_mult scales the per-epoch photon-noise term in every band; bkg_mult scales the
    # background VARIANCE (crowded-field light raises noise for faint sources but not bright
    # ones). Both 1.0 = the released photometry, bit-for-bit.
    noise_mult: float = 1.0
    bkg_mult: float = 1.0
    # Resolution of the recorded anomaly onset `t_anom` (days). DEFAULT 7.2 = the legacy grid every
    # released checkpoint and frozen artifact was generated with (10 cuts over 72 d, onset rounded UP
    # to the end of the first detectable interval), so the released pipeline and the paper's
    # coarse-onset sensitivity (validation/cascade_trace.py) reproduce bit-for-bit. Opt in to a finer
    # grid with pipeline.run_shard --onset-resolution-days 0.5: t_anom is then the first cut on the
    # absolute res-grid at which the anomaly is detectable -- the definition the cascade evaluation
    # uses (validation/cascade_reduce.py). NOTE this fixes only the onset's resolution; the gap/cadence
    # relabel that consumes it (pipeline/train.py) remains approximate, because t_anom is when the
    # anomaly first becomes detectable, not where the caustic is (audit 2026-09-09 finding 9, open).
    onset_resolution_days: float = 7.2
    # OBSERVED F146 baseline magnitude range (AB). This is the magnitude AFTER extinction --
    # sampling it before extinction (as an earlier version did) pushed sources to 27+ mag,
    # far below the detection limit, and made every light curve noise-dominated.
    m_base_min: float = 20.0
    m_base_max: float = 25.0
    # t0 padding beyond the window, in units of t_E. 2.0 put most peaks outside the season
    # (a high-magnification event rendered as a flat line); 0.5 keeps peaks reachable while
    # still producing partial rises/falls and out-of-window peaks.
    t0_pad_tE: float = 0.5
    t0_pad_max_frac: float = 0.5    # never pad more than half a window
    min_usable_epochs: int = 20     # below this the event is unusable, not "flat"
    # Truth-based relabelling for training augmentations (2026-09-12; audit findings 8, 9, 10). When on, each
    # event carries noise-free per-bin truth on the reference-band grid of ``truth_bins`` bins: the signal's
    # deviation from baseline (max per bin), and for binaries the anomaly residual against the best static PSPL
    # (max |residual| and sum of (residual/sigma)^2 per bin). Off by default: released shards are unchanged.
    store_truth_bins: bool = False
    truth_bins: int = 864


@dataclass
class BandObs:
    band: str
    t: np.ndarray            # days since window start (usable epochs only)
    mag: np.ndarray          # observed magnitude with noise
    mag_err: np.ndarray
    n_attempted: int         # epochs scheduled before detectability cuts
    f_s: float               # per-band source flux fraction actually used


@dataclass
class Event:
    true_class: str          # what we generated
    label: str               # what it is OBSERVATIONALLY (after delta-chi^2 relabelling)
    label_index: int
    bands: Dict[str, BandObs]
    params: dict
    dchi2_event: float       # vs a flat model, summed over bands
    dchi2_anomaly: float     # vs the REFIT PSPL, reference band only (not summed)
    n_usable_bands: int
    truth: Optional[Dict[str, np.ndarray]] = None   # per-bin noise-free truth (cfg.store_truth_bins)


def _epochs(band_name: str, window_days: float) -> np.ndarray:
    b = ROMAN_BANDS[band_name]
    step = b.cadence_minutes / (60.0 * 24.0)
    n = max(int(round(window_days / step)), 1)
    return np.arange(n) * step


def _band_stride(ref_band: str, band: str) -> Optional[int]:
    """How many reference-band epochs there are per ``band`` epoch, or ``None`` if non-integer.

    Roman's legacy 15-min F146 vs 360-min colour cycle has exact stride 24; the audited
    ROTAC 2025 cadence (12.1-min F146 vs 360-min colour, ratio 29.752) is non-integer, so
    callers fall back to evaluating the achromatic signal directly on the band timestamps.
    """
    step_ref = ROMAN_BANDS[ref_band].cadence_minutes
    step_b = ROMAN_BANDS[band].cadence_minutes
    ratio = step_b / step_ref
    stride = int(round(ratio))
    if stride >= 1 and abs(ratio - stride) <= 1e-9:
        return stride
    return None


_REFIT_MAX_POINTS = 400     # subsample cap: the fit needs shape, not every epoch


def _ref_bin(t, nb: int, window_days: float) -> np.ndarray:
    """Reference-grid bin of each time, as pipeline.cache bins epochs (F146 epoch k -> bin k // 8). floor(t*nb/window)
    alone is not: t = k * 15 min is inexact in binary, and 4% of the epochs would land one bin early."""
    return np.clip(np.floor(np.asarray(t, dtype=np.float64) * (nb / window_days) + 1e-6).astype(np.int64), 0, nb - 1)


def _pspl_refit_dchi2(t: np.ndarray, mag_true: np.ndarray, sigma: np.ndarray,
                      m_base: float, f_s: float, params: Dict[str, float],
                      return_resid: bool = False, multistart: bool = False):
    """Anomaly statistics from the best-fitting PSPL, against a noise-free curve.

    Returns ``(dchi2, peak_deviation_mag)``: the chi^2 the best PSPL cannot absorb, and the
    largest single-epoch magnitude deviation from it. Free parameters are
    (t0, tE, u0, f_s, m_base), seeded from the event's own values -- the right basin, and
    the fit then absorbs whatever a real modeller would, leaving the anomaly alone.

    **Fit on a subsample, evaluate on every epoch.** An earlier version fit AND evaluated on
    400 points and rescaled chi^2 by n/400. A caustic crossing can be far narrower than that
    spacing, so the subsample stepped straight over the anomaly it existed to measure --
    understating delta-chi^2 by up to ~100x. Finding the best-fit parameters only needs the
    broad shape, but scoring the residual needs the full-resolution curve.
    """
    from scipy.optimize import least_squares

    def model_mag(p: np.ndarray, tt: np.ndarray) -> np.ndarray:
        t0, log_tE, u0, logit_fs, mb = p
        tE = math.exp(min(max(log_tE, -20.0), 20.0))       # bounded: LM is unconstrained
        fs = 1.0 / (1.0 + math.exp(-min(max(logit_fs, -30.0), 30.0)))
        A = pspl_magnification(tt, t0, tE, max(abs(u0), 1e-6))
        return mb - 2.5 * np.log10(np.maximum(1.0 + fs * (A - 1.0), 1e-8))

    if t.size > _REFIT_MAX_POINTS:
        sel = np.linspace(0, t.size - 1, _REFIT_MAX_POINTS).astype(int)
        t_fit, mag_fit, sig_fit = t[sel], mag_true[sel], sigma[sel]
    else:
        t_fit, mag_fit, sig_fit = t, mag_true, sigma

    fs0 = min(max(f_s, 1e-3), 1.0 - 1e-3)
    logit_fs0 = math.log(fs0 / (1.0 - fs0))
    tE0 = max(params["tE"], 1e-3)
    p0 = np.array([params["t0"], math.log(tE0), max(abs(params["u0"]), 1e-4), logit_fs0, m_base])

    # Default `multistart=False` preserves exact bit-for-bit reproducibility of the v1 paper
    # (ASCOM-D-26-00349 / commit 5af0d2a). Pass `multistart=True` (used by pipeline/v2/) to add
    # peak-seeded & wide-binary single-lens LM starts that eliminate wide-binary false basins.
    seeds = [p0]
    if multistart:
        i_peak = int(np.argmin(mag_fit))
        t_peak = float(t_fit[i_peak])
        dm_peak = max(float(m_base - mag_fit[i_peak]), 0.02)
        # Exact analytic PSPL u0 from blend-corrected peak source magnification A
        obs_amp = 10.0 ** (0.4 * dm_peak)
        src_amp = max(1.0 + (obs_amp - 1.0) / max(fs0, 0.05), 1.005)
        u0_peak = max(min(math.sqrt(max(2.0 * (src_amp / math.sqrt(src_amp * src_amp - 1.0) - 1.0), 1e-8)), 2.0), 1e-4)
        # Contiguous FWHM around i_peak (avoids spanning inter-peak gaps on double-peaked binaries)
        half_m = m_base - 0.5 * dm_peak
        lo = i_peak
        while lo > 0 and mag_fit[lo - 1] <= half_m:
            lo -= 1
        hi = i_peak
        while hi + 1 < t_fit.size and mag_fit[hi + 1] <= half_m:
            hi += 1
        tE_peak = max(float(t_fit[hi] - t_fit[lo]) if hi > lo else 0.5 * tE0, 0.05)
        seeds.append(np.array([t_peak, math.log(tE_peak), u0_peak, logit_fs0, m_base]))
        # Wide-binary single-component seeds: primary tE / sqrt(1+q) and companion tE * sqrt(q/(1+q))
        q_val = float(params.get("q", 0.0))
        if q_val > 1e-4:
            tE_prim = max(tE0 / math.sqrt(1.0 + q_val), 0.05)
            tE_sec = max(tE0 * math.sqrt(q_val / (1.0 + q_val)), 0.05)
            seeds.append(np.array([t_peak, math.log(tE_prim), u0_peak, logit_fs0, m_base]))
            if abs(math.log(tE_sec) - math.log(tE_prim)) > 0.3:
                seeds.append(np.array([t_peak, math.log(tE_sec), u0_peak, logit_fs0, m_base]))

    best = p0
    best_cost = float(np.sum(((mag_fit - model_mag(p0, t_fit)) / sig_fit) ** 2))
    for seed in seeds:
        try:
            fit = least_squares(lambda p: (mag_fit - model_mag(p, t_fit)) / sig_fit,
                                seed, method="lm", max_nfev=400)
            cost = float(np.sum(fit.fun ** 2))
            if cost < best_cost:
                best = fit.x
                best_cost = cost
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue

    dev = mag_true - model_mag(best, t)                    # FULL-resolution residual
    if return_resid:
        return float(np.sum((dev / sigma) ** 2)), float(np.max(np.abs(dev))), dev
    return float(np.sum((dev / sigma) ** 2)), float(np.max(np.abs(dev)))


def _truth_bins(ref_truth, resid, cfg, band_truth=()) -> Dict[str, np.ndarray]:
    """Noise-free per-bin truth on the reference grid (cfg.truth_bins bins over the window), mirroring the label
    rule: ``vis_amp`` = max |mag_true - m_base_band| over ALL bands' usable epochs in the bin (the rule's amplitude
    is the maximum over bands), ``event_chi2`` = the summed (dev/sigma)^2 of all bands (the rule's dchi2_event);
    for binaries, ``anom_amp`` / ``anom_chi2`` = the reference-band residual against the best static PSPL (max,
    sum), as the rule's anomaly statistics. Colour-band epochs fall in the reference bin containing them."""
    nb = cfg.truth_bins
    vis = np.zeros(nb, np.float32); ec = np.zeros(nb, np.float32)
    aa = np.zeros(nb, np.float32); ac = np.zeros(nb, np.float32)
    to_bin = lambda t: _ref_bin(t, nb, cfg.window_days)
    for t, dev, chi in band_truth:
        if len(t):
            i = to_bin(t)
            np.maximum.at(vis, i, dev.astype(np.float32)); np.add.at(ec, i, chi.astype(np.float32))
    if resid is not None and ref_truth is not None and ref_truth[0].size:
        i = to_bin(ref_truth[0])
        np.maximum.at(aa, i, np.abs(resid).astype(np.float32))
        np.add.at(ac, i, ((resid / ref_truth[2]) ** 2).astype(np.float32))
    return {"vis_amp": vis, "event_chi2": ec, "anom_amp": aa, "anom_chi2": ac}



def _anomaly_onset_day(ref_truth, params, cfg, n_cuts: int = 10,
                       resolution_days: Optional[float] = None) -> float:
    """First day at which the binary anomaly is DETECTABLE in the revealed window [0, t_cut].

    The real-time analogue of the anomaly label: before this day the light curve is a smooth
    Paczynski rise indistinguishable from PSPL, so a truncation-aware label must read PSPL, not
    NonPSPL. Two modes, chosen by ``resolution_days`` (default ``cfg.onset_resolution_days``):

    * legacy (resolution >= window/n_cuts, the default 7.2 d): scan ``n_cuts`` cuts and return the
      first detectable one -- the onset rounded UP to a multiple of 7.2 d. Bit-for-bit the released
      behaviour.
    * fine (e.g. 0.5 d): return the first cut k*res (k = 1, 2, ...) at which the anomaly is
      detectable, scanning the WHOLE grid from the start. The statistic is not monotone in revealed
      time (a longer baseline can let the refit absorb an early deviation), so a coarse-then-fine
      search can miss the first crossing; the full scan cannot, and equals the cascade evaluation's
      first-detectable onset. Cost: up to window/res refits per detectable-anomaly event.
    """
    t, mag, sig, mb, fs = ref_truth
    if t.size < 10:
        return float("inf")
    res = cfg.onset_resolution_days if resolution_days is None else resolution_days
    step = cfg.window_days / n_cuts

    def detectable(tc):
        m = t <= tc
        if int(m.sum()) < 10:
            return False
        d, amp = _pspl_refit_dchi2(t[m], mag[m], sig[m], mb, fs, params)
        return d >= cfg.dchi2_anomaly and amp >= cfg.min_amplitude_mag

    if res >= step - 1e-12:
        for tc in np.linspace(step, cfg.window_days, n_cuts):
            if detectable(tc):
                return float(tc)
        return float("inf")
    n = int(np.floor(cfg.window_days / res + 1e-9))
    cuts = [k * res for k in range(1, n + 1)]
    if cfg.window_days - n * res > 1e-9:          # res does not divide the window: the full window is the last cut,
        cuts.append(cfg.window_days)              # as in the legacy grid, so an anomaly detectable only at the end is found
    for tc in cuts:
        if detectable(tc):
            return float(tc)
    return float("inf")


def simulate_event(true_class: str, rng: np.random.Generator,
                   cfg: SurveyConfig = SurveyConfig(),
                   ext: Optional[BulgeExtinction] = None,
                   priors=None, _return_ref_truth: bool = False,
                   param_override=None) -> Optional[Event]:
    """Simulate one event of ``true_class`` and label it by what is actually observable.

    ``_return_ref_truth`` (debug) additionally returns the reference-band noise-free curve
    ``(t, mag_true, sigma, m_base, f_s)`` -- the exact tuple the anomaly Delta-chi^2 is
    computed from -- so an experiment can recompute the anomaly over a TRUNCATED window and
    ask when a binary first becomes observably non-PSPL.
    """
    ext = ext or BulgeExtinction()
    gen = GENERATORS[true_class]
    ref_band = ROMAN_BANDS[cfg.reference_band]

    # --- source / line-of-sight properties -------------------------------------
    a_ks = ext.sample_a_ks(rng)
    # m_base is the OBSERVED baseline in the reference band. Extinction is then applied
    # DIFFERENTIALLY to the other bands, so the reference band lands exactly in
    # [m_base_min, m_base_max] regardless of the line-of-sight column. Sampling this
    # intrinsically and then reddening pushed observed F146 to 27.6 -- below the 26.2
    # detection limit -- which made every light curve noise-dominated.
    m_base_ref_obs = float(rng.uniform(cfg.m_base_min, cfg.m_base_max))
    ext_ref = ext.extinction_mag(ref_band, a_ks)
    f_s_ref = (priors or DEFAULT_PRIORS).sample_fs(rng)   # was hardcoded 0.1-1.0 (== default prior)
    blend_colour = float(rng.normal(0.0, 0.6))   # (blend - source) colour, mag/dex

    # --- event parameters, with t0 drawn over a PADDED range (never centred) -----
    # Generators that draw physical parameters accept a priors object; the contaminant
    # generators do not take one. Passing it only where accepted keeps hard-regime overrides
    # from silently doing nothing (or raising) on the variable-star classes.
    try:
        params = gen.sample(rng, cfg.window_days, priors=priors) if priors is not None \
            else gen.sample(rng, cfg.window_days)
    except TypeError:
        params = gen.sample(rng, cfg.window_days)
    if "tE" in params:
        pad = min(cfg.t0_pad_tE * params["tE"], cfg.t0_pad_max_frac * cfg.window_days)
        params["t0"] = float(rng.uniform(-pad, cfg.window_days + pad))

    # Out-of-range sweeps redraw specific parameters, possibly BEYOND the training priors,
    # to probe extrapolation. The event is then labelled by the same detectability rule as
    # everything else, so an unobservable OOR event lands in its observable class -- exactly
    # the grading the rest of the pipeline uses.
    if param_override is not None:
        param_override(true_class, params, rng)
        if "tE" in params:                       # re-pad t0 when the override changed tE
            pad = min(cfg.t0_pad_tE * params["tE"], cfg.t0_pad_max_frac * cfg.window_days)
            # unconditional: t0 was already drawn above, so setdefault was a no-op and the
            # t0 pad never tracked an overridden tE (corrupted tE-sweep OOR populations).
            t0_repad = float(rng.uniform(-pad, cfg.window_days + pad))
            if not LEGACY_T0_PAD:
                params["t0"] = t0_repad

    # An ACHROMATIC signal is evaluated ONCE on the finest grid and indexed down to the
    # coarser bands, making "identical in every band" structural rather than a consequence
    # of the underlying code happening to be deterministic. The colour bands sample every
    # Nth reference epoch exactly (360 min / 15 min = 24), which _band_stride verifies.
    fine_t = _epochs(cfg.reference_band, cfg.window_days)
    fine_delta = gen.delta(fine_t, params, cfg.reference_band) if gen.achromatic else None

    bands: Dict[str, BandObs] = {}
    dchi2_event = 0.0
    dchi2_anom = 0.0
    max_amp_mag = 0.0
    band_truth = []                                         # (t, |dev|, (dev/sigma)^2) per band, for truth bins
    ref_truth: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = None

    for bname, band in ROMAN_BANDS.items():
        t = _epochs(bname, cfg.window_days)
        f_s_b = blend_fraction_in_band(f_s_ref, band, ref_band, blend_colour, ext, a_ks)
        if cfg.bkg_mult != 1.0:                    # noise ablation only; default path untouched
            band = _dc_replace(band, background_e2=band.background_e2 * cfg.bkg_mult)

        if fine_delta is not None:
            stride = _band_stride(cfg.reference_band, bname)
            if stride is not None:
                delta = fine_delta[::stride][:t.size]     # exact integer cadence fast path
            else:
                delta = gen.delta(t, params, bname)       # non-integer audited 12.1-min cadence
        else:
            delta = gen.delta(t, params, bname)           # chromatic: per-band by design
        flux_ratio = 1.0 + f_s_b * delta                  # SHARED dilution machinery
        flux_ratio = np.maximum(flux_ratio, 1e-8)

        # Per-band baseline = reference baseline + DIFFERENTIAL EXTINCTION only. SIMPLIFICATION:
        # the source's intrinsic SED colour is not modelled (the source is treated as grey in
        # AB); band-to-band baseline offsets come purely from extinction. Colour information the
        # model uses is therefore extinction- and blending-driven, not intrinsic-colour-driven.
        m_base_band = m_base_ref_obs + (ext.extinction_mag(band, a_ks) - ext_ref)
        mag_true = m_base_band - 2.5 * np.log10(flux_ratio)

        # Noise in FLUX space, detectability judged on the TRUE flux, reported error
        # derived from the MEASURED flux -- see photometry.observe for why each of those
        # three choices matters.
        usable, mag_obs, mag_err = observe(band, mag_true, rng, cfg.snr_threshold, cfg.noise_mult)
        sigma = photometric_sigma(band, mag_true, cfg.noise_mult)   # model sigma, for the chi^2 statistics

        # delta-chi^2 of the NOISE-FREE signal against a FLAT model at the known baseline.
        # Using mag_true (not mag_obs) is essential: an observed-vs-model chi^2 has
        # expectation n_epochs from photon noise alone and would measure nothing.
        if usable.any():
            resid = (mag_true[usable] - m_base_band) / sigma[usable]
            dchi2_event += float(np.sum(resid ** 2))
            max_amp_mag = max(max_amp_mag, float(np.max(np.abs(mag_true[usable] - m_base_band))))
            if cfg.store_truth_bins:
                band_truth.append((t[usable], np.abs(mag_true[usable] - m_base_band), resid ** 2))

        if bname == cfg.reference_band:
            ref_truth = (t[usable], mag_true[usable], sigma[usable], m_base_band, f_s_b)

        # NOTE: mag_err comes from `observe` (measured flux), NOT from `sigma` (model
        # flux). Emitting the model sigma would let a classifier invert the error column
        # to recover the noise-free light curve.
        bands[bname] = BandObs(bname, t[usable], mag_obs[usable], mag_err[usable],
                               int(t.size), float(f_s_b))

    n_usable_bands = sum(1 for b in bands.values() if b.t.size >= 3)
    total_usable = sum(b.t.size for b in bands.values())
    if total_usable < cfg.min_usable_epochs:
        return None                                        # unusable, not a training example

    # --- anomaly delta-chi^2: only meaningful for microlensing ------------------
    # Defined the way a vetting pipeline defines it: fit the BEST PSPL to the anomalous
    # curve and measure what the fit cannot absorb. Comparing against the PSPL built from
    # the binary's own (t0, tE, u0) would charge the anomaly for parameter offsets a real
    # fitter would simply absorb, inflating delta-chi^2 for events with no visible anomaly.
    anom_amp_mag = 0.0
    t_anom = float("inf")
    resid = None
    if true_class == "NonPSPL" and ref_truth is not None and ref_truth[0].size >= 10:
        if cfg.store_truth_bins:
            dchi2_anom, anom_amp_mag, resid = _pspl_refit_dchi2(*ref_truth, params, return_resid=True)
        else:
            dchi2_anom, anom_amp_mag = _pspl_refit_dchi2(*ref_truth, params)
        if dchi2_anom >= cfg.dchi2_anomaly and anom_amp_mag >= cfg.min_amplitude_mag:
            t_anom = _anomaly_onset_day(ref_truth, params, cfg)

    # --- LABEL BY WHAT IS OBSERVABLE -------------------------------------------
    label = true_class
    if dchi2_event < cfg.dchi2_event or max_amp_mag < cfg.min_amplitude_mag:
        label = "Flat"                                     # nothing detectable happened
    elif true_class == "NonPSPL" and (dchi2_anom < cfg.dchi2_anomaly
                                      or anom_amp_mag < cfg.min_amplitude_mag):
        label = "PSPL"                                     # anomaly not detectable -> it IS a PSPL

    # The achromatic cache is an implementation detail; it holds a full-length array and
    # must not travel with the event into metadata or the HDF5 writer.
    params.pop("_delta_cache", None)
    # Line-of-sight properties are not generator parameters but are needed to reconstruct
    # the event (and to check the simulated population against the survey's own priors).
    params["_m_base_ref"] = m_base_ref_obs
    params["_a_ks"] = a_ks
    # only meaningful for events that ARE observably NonPSPL; NaN elsewhere so the field
    # never implies an anomaly for non-binaries.
    if true_class == "NonPSPL" and label == "NonPSPL" and np.isfinite(t_anom):
        params["t_anom"] = float(t_anom)

    ev = Event(true_class=true_class, label=label, label_index=label_of(label),
               bands=bands, params=params, dchi2_event=dchi2_event,
               dchi2_anomaly=dchi2_anom, n_usable_bands=n_usable_bands,
               truth=_truth_bins(ref_truth, resid, cfg, band_truth) if cfg.store_truth_bins else None)
    if _return_ref_truth:
        return ev, ref_truth
    return ev


# ---------------------------------------------------------------------------------
def self_test(verbose: bool = True) -> None:
    rng = np.random.default_rng(7)
    cfg = SurveyConfig()

    # --- INVARIANT 1: epoch counts follow the per-band cadence -------------------
    assert _epochs("F146", 72.0).size == 6912, "F146 must give 6912 epochs at 15 min over 72 d"
    # colour bands: 6-hour cycle each (staggered so one colour point every 3 h)
    assert abs(_epochs("F087", 72.0).size - 288) <= 1, "F087 6 h cadence over 72 d -> ~288"
    assert _epochs("F213", 72.0).size == _epochs("F087", 72.0).size, \
        "F087 and F213 share the same 6 h cycle"

    # --- INVARIANT 2: t0 is NOT centred (the v4 bug) -----------------------------
    t0s = []
    for _ in range(400):
        e = simulate_event("PSPL", rng, cfg)
        if e is not None:
            t0s.append(e.params["t0"])
    t0s = np.array(t0s)
    frac_outside = float(((t0s < 0) | (t0s > cfg.window_days)).mean())
    assert frac_outside > 0.10, (
        f"only {frac_outside:.2f} of peaks fall outside the window -- t0 is still too centred")
    inside = t0s[(t0s >= 0) & (t0s <= cfg.window_days)]
    assert abs(inside.mean() - cfg.window_days / 2) < 0.12 * cfg.window_days, \
        "in-window t0 should be roughly uniform, not concentrated at the centre"

    # --- INVARIANT 3: labelling is by observability, and demotions only go one way
    counts: Dict[str, Dict[str, int]] = {}
    stats = {"usable_bands": [], "n_none": 0}
    band_usable: Dict[str, List[int]] = {b: [] for b in ROMAN_BANDS}
    band_frac_epochs: Dict[str, List[float]] = {b: [] for b in ROMAN_BANDS}
    for cls in CLASS_REGISTRY:
        counts[cls] = {}
        for _ in range(120):
            e = simulate_event(cls, rng, cfg)
            if e is None:
                stats["n_none"] += 1
                continue
            counts[cls][e.label] = counts[cls].get(e.label, 0) + 1
            stats["usable_bands"].append(e.n_usable_bands)
            for bn, bo in e.bands.items():
                band_usable[bn].append(1 if bo.t.size >= 3 else 0)
                band_frac_epochs[bn].append(bo.t.size / max(bo.n_attempted, 1))
            # a generated Flat can never be promoted to an event
            if cls == "Flat":
                assert e.label == "Flat", "a Flat event must never be relabelled as an event"
            # NonPSPL may only be demoted to PSPL or Flat, never to a contaminant
            if cls == "NonPSPL":
                assert e.label in ("NonPSPL", "PSPL", "Flat"), \
                    f"NonPSPL was relabelled to {e.label}"

    # --- INVARIANT 4: Flat really is flat in delta-chi^2 -------------------------
    flat_d = [simulate_event("Flat", rng, cfg) for _ in range(60)]
    flat_d = [e.dchi2_event for e in flat_d if e is not None]
    assert max(flat_d) < cfg.dchi2_event, \
        f"a Flat event exceeded the detection threshold (max dchi2 {max(flat_d):.0f})"

    # --- INVARIANT 5: usable-band statistics (the colour-availability question) ---
    ub = np.array(stats["usable_bands"])
    frac_multi = float((ub >= 2).mean())
    assert 0.0 <= frac_multi <= 1.0

    if verbose:
        print("assemble.self_test PASSED")
        print(f"  t0 outside window: {frac_outside*100:.0f}%  (v4 had 0% -- peaks were centred)")
        print(f"  events with >=2 usable bands: {frac_multi*100:.0f}%")
        print("  PER-BAND usability (does this band yield a light curve at all?):")
        for bn in ROMAN_BANDS:
            u = float(np.mean(band_usable[bn])) * 100
            fe = float(np.mean(band_frac_epochs[bn])) * 100
            print(f"    {bn}: usable in {u:5.1f}% of events, "
                  f"{fe:5.1f}% of scheduled epochs pass detectability")
        col = float(np.mean([a and b for a, b in
                             zip(band_usable['F146'], band_usable['F087'])])) * 100
        print(f"  F146+F087 both usable (true COLOUR available): {col:.1f}%")
        for cls, c in counts.items():
            tot = sum(c.values()) or 1
            shown = ", ".join(f"{k} {v*100//tot}%" for k, v in sorted(c.items()))
            print(f"  generated {cls:14s} -> labelled: {shown}")


if __name__ == "__main__":
    self_test()
