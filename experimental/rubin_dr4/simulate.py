"""Simulated objects observed the way the young Rubin survey really observes.

ELAsTiCC light curves describe a finished three-year survey, with 55 to 285 points each. The live stream is
young: a median of 8 detections over 17 days, few bands, and templates taken about 300 days earlier. Here model
light curves are observed at the times, in the bands and with the noise of real pointings, and go through the
following approximation to alert selection. Subtract the template, apply a five-sigma threshold and a fitted
acceptance curve, then add forced photometry from the first accepted alert onward.

All fluxes are nJy (AB zero point 31.4). Supernovae need `sncosmo`, binary lenses need `VBBinaryLensing`.

Known limits: supernovae that were already bright in the template are missing (about 2% of the reported transients on
the site), and a type Ia ends with its spectral template, about 50 days after the peak.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

BANDS = "ugrizy"
WAVE = dict(u=367.0, g=482.7, r=622.3, i=754.6, z=869.1, y=971.0)  # effective wavelength, nm
C_KMS = 299792.458  # speed of light
EXTINCTION = dict(u=4.145, g=3.237, r=2.273, i=1.684, z=1.323, y=1.088)  # A_band / E(B-V)
# Effective shot-noise coefficients from bright vs faint 2026 Rubin photometry.
# These are estimates for the experimental simulator, not instrument calibrations.
ELECTRONS_PER_NJY = dict(u=0.21, g=1.32, r=1.17, i=0.97, z=0.61, y=0.30)
ALERT_CHANGE_MJD = 61095.5
TEMPLATE_SAMPLES = 2
HC_K = 1.43878e7  # nm K
SATURATION = 16.0  # brighter visits saturate and give no usable difference
SECOND_LENS = 100.0  # smallest chi-square excess over a single lens for the label uLens-Binary


def njy(mag):
    return 10 ** (-0.4 * (np.asarray(mag, float) - 31.4))


def magnitude(flux):
    return 31.4 - 2.5 * np.log10(np.maximum(flux, 1e-9))


# ---------- how Rubin observes ----------

@dataclass
class Pointing:
    """Real visits of one patch of sky, sorted by time."""

    t: np.ndarray
    band: np.ndarray
    err: np.ndarray
    template: dict  # band -> (first, last) template date

    def template_epochs(self, band: str, rng, n: int = TEMPLATE_SAMPLES) -> np.ndarray:
        lo, hi = self.template.get(band, (np.nan, np.nan))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi >= self.t[0] + 400:
            hi = self.t[0] - rng.uniform(60, 340)
            lo = hi - rng.uniform(0, 150)
        return np.sort(rng.uniform(lo, max(hi, lo + 1e-3), n))


def alert_probability(change, err, reference, mjd):
    """Empirical acceptance *conditional* on a significant difference.

    The two regimes describe the archived sample. Do not interpret the breakpoint
    as a measured hardware or pipeline transition. The sign of the difference
    does not enter. Large changes on a blank template saturate the contrast term.
    """
    amplitude = np.abs(np.asarray(change, dtype=float))
    contrast = amplitude / np.maximum(reference, 1e-9)
    snr = amplitude / np.maximum(err, 1e-9)
    early = 0.82 / (1 + (0.018 / np.maximum(contrast, 1e-9)) ** 3)
    late = 0.94 / (1 + (0.046 / np.maximum(contrast, 1e-9)) ** 5)
    late /= 1 + (4.7 / np.maximum(snr, 1e-9)) ** 3.7
    return np.where(np.asarray(mjd) > ALERT_CHANGE_MJD, late, early)


def observe(p: Pointing, flux, rng, *, threshold: float = 5.0, floor: float = 0.005,
            forced: bool = True, empirical_alerts: bool = False, days: float | None = None):
    """Difference photometry of an object whose total flux is `flux(times, band)`.

    Returns times, bands, difference flux, reported error and detection flag, or None without a detection.
    The low-level default isolates the photometric threshold. Shard generation enables empirical acceptance.
    `floor` is a flux-proportional error that the pipeline does not report, as in real light curves. It makes bright
    constant stars look variable, so at least half of the detections must come from a real change.
    `days` keeps only that long after the first detection, before the rule about real changes is applied.
    """
    total = np.zeros(len(p.t))
    base = np.zeros(len(p.t))
    gain = np.empty(len(p.t))
    for b in np.unique(p.band):
        k = p.band == b
        gain[k] = ELECTRONS_PER_NJY[b]
        total[k] = flux(p.t[k], b)
        base[k] = np.mean(flux(p.template_epochs(b, rng), b))
    if not np.isfinite(total).all() or not np.isfinite(base).all():
        return None
    good = total < njy(SATURATION)
    err = np.sqrt(p.err ** 2 + np.clip(total, 0, None) / gain)
    d = total - base + err * rng.standard_normal(len(total)) + floor * total * rng.standard_normal(len(total))
    seen = good & (np.abs(d) >= threshold * err)
    if empirical_alerts:
        seen &= rng.random(len(d)) < alert_probability(d, err, base, p.t)
    if days is not None and seen.any():
        good &= p.t <= p.t[np.argmax(seen)] + days
        seen &= good
    changed = seen & (np.abs(total - base) >= 3 * err)
    if not seen.any() or changed.sum() < 0.5 * seen.sum():
        return None
    k = good & (np.arange(len(d)) >= np.argmax(seen))
    if not forced:
        k &= seen
    return p.t[k], p.band[k], d[k], err[k], seen[k]


# ---------- models: each returns (label, flux function, parameters) ----------

def blackbody(wave_nm, temperature):
    x = np.clip(HC_K / (wave_nm * np.maximum(temperature, 500.0)), 1e-6, 600)
    return (wave_nm / 500.0) ** -3 / np.expm1(x)


def _spread(ebv, band):
    return 10 ** (-0.4 * EXTINCTION[band] * ebv)


def dust(rng):
    return min(rng.exponential(0.04), 0.6)


def microlensing(p: Pointing, rng, binary: bool = False):
    """A star magnified by one or two lenses, blended with its neighbours."""
    r = 17.5 + 7.0 * rng.uniform() ** 0.55
    slope, ebv = rng.uniform(0.0, 1.0), dust(rng)
    colour = dict(u=1.6 + 1.2 * slope, g=0.35 + 0.8 * slope, r=0.0, i=-0.1 - 0.5 * slope, z=-0.15 - 0.8 * slope, y=-0.2 - 0.95 * slope)
    t_e = float(np.clip(np.exp(rng.normal(np.log(25), 0.9)), 2, 400))
    t0 = rng.uniform(p.t[0] - 0.5 * t_e, p.t[-1] + 0.3 * t_e)
    share = rng.uniform(0.2, 1.0)  # the lensed star's part of the light, nearly the same in every band
    blend = {b: np.clip(share + rng.normal(0, 0.05), 0.05, 1) for b in BANDS}
    if binary:
        import VBBinaryLensing
        vbb = VBBinaryLensing.VBBinaryLensing()
        vbb.RelTol = 1e-3
        s, q = np.exp(rng.uniform(np.log(0.3), np.log(3))), np.exp(rng.uniform(np.log(1e-3), 0))
        rho, alpha, u0 = np.exp(rng.uniform(np.log(5e-4), np.log(1e-2))), rng.uniform(0, 2 * np.pi), rng.uniform(-1, 1)

        def magnify(t):
            tau = (np.asarray(t, float) - t0) / t_e
            x, y = tau * np.cos(alpha) - u0 * np.sin(alpha), tau * np.sin(alpha) + u0 * np.cos(alpha)
            return np.array([vbb.BinaryMag2(s, q, a, b, rho) if abs(c) < 6 else 1.0 for a, b, c in zip(x, y, tau)])
    else:
        u0 = rng.uniform(0, 1)

        def magnify(t):
            u2 = u0 ** 2 + ((np.asarray(t, float) - t0) / t_e) ** 2
            return (u2 + 2) / np.sqrt(u2 * (u2 + 4))

    def flux(t, b):
        return njy(r + colour[b]) * _spread(ebv, b) * (blend[b] * magnify(t) + 1 - blend[b])
    return ("uLens-Binary" if binary else "uLens-Single"), flux, dict(t_e=t_e, u0=abs(float(u0)), r=r, t0=t0)


def second_lens_excess(curve, flux, info) -> float:
    """Chi-square of the best single lens on the noise-free light curve. Near zero, nobody could see the second lens."""
    from scipy.optimize import least_squares
    t, band, _, err, _ = curve
    groups = [(band == b, flux(t[band == b], b)) for b in np.unique(band)]

    def misfit(q):
        u2 = q[1] ** 2 + ((t - q[0]) / np.exp(np.clip(q[2], -3, 8))) ** 2 + 1e-12
        a, out = (u2 + 2) / np.sqrt(u2 * (u2 + 4)), np.empty(len(t))
        for k, f in groups:  # brightness and blending of each band follow from a straight-line fit
            m, y = np.column_stack([a[k], np.ones(k.sum())]) / err[k, None], f / err[k]
            out[k] = y - m @ np.linalg.lstsq(m, y, rcond=None)[0]
        return out
    start = (info["t0"], max(info["u0"], 0.02), np.log(info["t_e"]))
    return float(2 * least_squares(misfit, start, x_scale=(info["t_e"], 0.3, 0.5), max_nfev=60).cost)


def dwarf_nova(p: Pointing, rng):
    """Recurring outbursts of a hot disc on top of a faint red star."""
    quiet, amplitude = 20.5 + 6.0 * rng.uniform() ** 0.7, rng.uniform(2.0, 6.5)
    recur = np.exp(rng.uniform(np.log(12), np.log(500)))
    rise, plateau, fall = rng.uniform(0.3, 2.0), rng.uniform(1, 15), rng.uniform(0.6, 2.5)
    ebv = dust(rng)
    first = p.t[0] - 400 - rng.uniform(0, recur)
    starts = np.cumsum(np.r_[first, np.maximum(recur * rng.normal(1, 0.25, int(900 / recur) + 3), plateau + 8)])
    peaks = amplitude * np.clip(rng.normal(1, 0.12, len(starts)), 0.4, 1.4)
    hot = dict(u=-0.15, g=-0.05, r=0.0, i=0.08, z=0.15, y=0.2)
    cool = dict(u=0.6, g=0.5, r=0.0, i=-0.3, z=-0.5, y=-0.6)

    def flux(t, b):
        dt = np.asarray(t, float)[:, None] - starts[None]
        gain = np.where(dt < 0, 0, np.where(dt < rise, dt / rise, 1 - 0.06 * np.clip(dt - rise, 0, plateau) / max(plateau, 1)))
        gain = np.where(dt > rise + plateau, gain - (dt - rise - plateau) / (fall * peaks), gain)
        up = (peaks * np.clip(gain, 0, 1.2)).max(1)
        disc = njy(quiet + hot[b]) * (10 ** (0.4 * up) - 1)
        return (njy(quiet + cool[b]) + disc) * _spread(ebv, b)
    return "Dwarf-Nova", flux, dict(recur=recur, amplitude=amplitude, r=quiet)


def _periodic(label, period, shape, amp, mags, ebv, rng, extra=None):
    phase0 = rng.uniform()

    def flux(t, b):
        phi = (np.asarray(t, float) / period + phase0) % 1
        return njy(mags[b] + amp[b] * shape(phi)) * _spread(ebv, b)
    return label, flux, dict(period=period, amplitude=float(amp["g"]), r=float(mags["r"]), **(extra or {}))


def pulsator(p: Pointing, rng, kind: str):
    """RR Lyrae, delta Scuti stars and Cepheids: sawtooth or sinusoid, larger amplitude in the blue."""
    ebv = dust(rng)
    r = rng.uniform(15.8, 23.5)
    if kind == "RRL":
        saw = rng.uniform() < 0.7
        period, g_amp = (rng.uniform(0.42, 0.85), rng.uniform(0.4, 1.3)) if saw else (rng.uniform(0.22, 0.42), rng.uniform(0.25, 0.6))
        colour = 0.2
    elif kind == "Delta-Scuti":
        saw, period, g_amp, colour = rng.uniform() < 0.35, rng.uniform(0.03, 0.2), np.exp(rng.uniform(np.log(0.06), np.log(0.7))), 0.15
    else:
        period = np.exp(rng.uniform(np.log(1.5), np.log(60)))
        saw, g_amp, colour = True, rng.uniform(0.3, 1.2), 0.5
        r = rng.uniform(15.8, 21.5)
    rise = rng.uniform(0.12, 0.3)
    mags = dict(u=r + colour + 1.1, g=r + colour, r=r, i=r - 0.35 * colour, z=r - 0.5 * colour, y=r - 0.55 * colour)
    amp = {b: g_amp * f for b, f in dict(u=1.0, g=1.0, r=0.72, i=0.57, z=0.52, y=0.5).items()}

    def shape(phi):
        if not saw:
            return -0.5 * np.cos(2 * np.pi * phi)
        return np.where(phi < rise, 0.5 - phi / rise, -0.5 + (phi - rise) / (1 - rise))
    return _periodic(kind, period, shape, amp, mags, ebv, rng)


def eclipsing(p: Pointing, rng):
    """Detached to contact binaries: two eclipses per orbit, nearly the same depth in every band."""
    ebv, r, slope = dust(rng), rng.uniform(15.8, 22.5), rng.uniform(0, 1)
    contact = rng.uniform() < 0.55
    period = rng.uniform(0.22, 0.8) if contact else np.exp(rng.uniform(np.log(0.4), np.log(20)))
    depth = rng.uniform(0.15, 0.8) if contact else rng.uniform(0.15, 1.4)
    second, width = depth * (rng.uniform(0.8, 1.0) if contact else rng.uniform(0.05, 1.0)), rng.uniform(0.012, 0.09)
    mags = dict(u=r + 1.6 + 1.2 * slope, g=r + 0.35 + 0.8 * slope, r=r, i=r - 0.1 - 0.5 * slope, z=r - 0.15 - 0.8 * slope, y=r - 0.2 - 0.95 * slope)
    amp = {b: 1.0 + c for b, c in dict(u=0.08, g=0.04, r=0.0, i=-0.02, z=-0.03, y=-0.03).items()}

    def shape(phi):
        if contact:
            deep = 0.5 * (1 + np.cos(4 * np.pi * phi))
            return np.where((phi < 0.25) | (phi > 0.75), depth, second) * deep
        d1, d2 = np.minimum(phi, 1 - phi), np.abs(phi - 0.5)
        return depth * np.exp(-0.5 * (d1 / width) ** 4) + second * np.exp(-0.5 * (d2 / width) ** 4)
    return _periodic("EB", period, shape, amp, mags, ebv, rng, dict(contact=contact, depth=depth))


def random_walk(start: float, stop: float, step: float, tau: float, sigma: float, rng):
    """Damped random walk with zero mean: times and values on a regular grid."""
    grid = np.arange(start, stop + step, step)
    a = np.exp(-step / tau)
    kick = sigma * np.sqrt(1 - a * a) * rng.standard_normal(len(grid))
    x = np.empty(len(grid))
    x[0] = sigma * rng.standard_normal()
    for k in range(1, len(grid)):
        x[k] = a * x[k - 1] + kick[k]
    return grid, x


def quasar(p: Pointing, rng):
    """Damped random walk shared by all bands, stronger in the blue, inside a constant host galaxy."""
    r, tau = 18.5 + 5.5 * rng.uniform() ** 0.7, np.exp(rng.normal(np.log(250), 0.9))
    sigma = float(np.clip(np.exp(rng.normal(np.log(0.16), 0.45)), 0.03, 0.8))
    colour = rng.normal(0.2, 0.15)
    host = rng.uniform(0, 1.2) if rng.uniform() < 0.5 else 0.0
    grid, x = random_walk(p.t[0] - 1300, p.t[-1], 1.0, tau, sigma, rng)

    def flux(t, b):
        wave = (WAVE[b] / WAVE["g"]) ** -0.48
        m = r + dict(u=1.0, g=1.0, r=0.0, i=-0.6, z=-0.8, y=-0.9)[b] * colour + wave * np.interp(np.asarray(t, float), grid, x)
        return njy(m) + host * njy(r) * dict(u=0.1, g=0.4, r=1.0, i=1.4, z=1.7, y=1.9)[b]
    return "AGN", flux, dict(tau=tau, sigma=sigma, r=r)


# ---------- cosmological transients ----------

class Volume:
    """Redshifts from a comoving volume with a rate that grows as (1+z)^slope."""

    def __init__(self, z_max: float, slope: float):
        self.z = np.linspace(0.005, z_max, 400)
        fine = np.linspace(0, z_max, 20001)
        step = C_KMS / 70 / np.sqrt(0.3 * (1 + fine) ** 3 + 0.7)  # Mpc per unit redshift: flat, H0 = 70, 30% matter
        distance = np.interp(self.z, fine, np.r_[0, np.cumsum((step[1:] + step[:-1]) / 2 * np.diff(fine))])
        pdf = distance ** 2 * np.interp(self.z, fine, step) * (1 + self.z) ** (slope - 1)
        self.cdf = np.cumsum(pdf) / pdf.sum()
        self.modulus = 5 * np.log10(distance * (1 + self.z)) + 25

    def draw(self, rng):
        z = float(np.interp(rng.uniform(), self.cdf, self.z))
        return z, float(np.interp(z, self.z, self.modulus))


# Blackbody transients: peak absolute g magnitude, rise (days), decline time over rise time or in days,
# hot and cool temperature (K), cooling time (days), highest redshift, growth of the rate with redshift.
HOT = {
    "TDE": dict(peak=(-19.0, 0.9), rise=(8, 30), fall=(20, 90), hot=(15e3, 35e3), cool=None, cooling=None, z=1.0, slope=0.0),
    "SLSN-I": dict(peak=(-21.5, 0.6), rise=(18, 60), fall_ratio=(1.3, 2.4), hot=(11e3, 18e3), cool=(5.5e3, 7.5e3), cooling=(25, 60), z=1.5, slope=2.0),
    "PISN": dict(peak=(-20.8, 0.7), rise=(80, 150), fall_ratio=(1.0, 1.6), hot=(9e3, 13e3), cool=(4.5e3, 6e3), cooling=(60, 120), z=1.2, slope=2.0),
    "KN": dict(peak=(-15.8, 0.8), rise=(0.3, 1.2), fall=(3, 7), hot=(8e3, 14e3), cool=(2.2e3, 3.2e3), cooling=(0.8, 2.5), z=0.15, slope=0.0),
    "SNIax": dict(peak=(-16.8, 1.0), rise=(9, 16), fall_ratio=(1.0, 1.7), hot=(9e3, 12e3), cool=(4.5e3, 6e3), cooling=(8, 16), z=0.35, slope=1.5),
    "CART": dict(peak=(-15.9, 0.5), rise=(8, 14), fall_ratio=(0.6, 1.1), hot=(7e3, 9e3), cool=(3.5e3, 4.5e3), cooling=(6, 12), z=0.25, slope=0.0),
    "ILOT": dict(peak=(-12.8, 1.2), rise=(3, 20), fall=(25, 90), hot=(5e3, 7.5e3), cool=(2.5e3, 3.5e3), cooling=(15, 50), z=0.04, slope=0.0),
}


def hot_transient(p: Pointing, rng, volume: Volume, kind: str):
    """An expanding or accreting hot photosphere, at one temperature or cooling."""
    h = HOT[kind]
    z, mu = volume.draw(rng)
    ebv = dust(rng)
    peak, rise = rng.normal(*h["peak"]), rng.uniform(*h["rise"])
    fall = rise * rng.uniform(*h["fall_ratio"]) if "fall_ratio" in h else np.exp(rng.uniform(*np.log(h["fall"])))
    power = kind == "TDE" and rng.uniform() < 0.5
    t_hot = rng.uniform(*h["hot"])
    t_cool, cooling = (rng.uniform(*h["cool"]), rng.uniform(*h["cooling"])) if h["cool"] else (None, None)
    t0 = rng.uniform(p.t[0] - 1.2 * fall * (1 + z), p.t[-1] + rise * (1 + z))
    norm = blackbody(WAVE["g"], t_hot)

    def flux(t, b):
        x = (np.asarray(t, float) - t0) / (1 + z)
        late = np.clip(x, 0, None)
        light = np.where(x < 0, np.exp(-0.5 * (x / (rise / 2)) ** 2), (1 + late / fall) ** (-5 / 3) if power else np.exp(-late / fall))
        light = np.where(x < -2.5 * rise, 0, light)
        temp = np.full_like(x, t_hot) if t_cool is None else t_cool + (t_hot - t_cool) * np.exp(-late / cooling)
        wave = WAVE[b] / (1 + z)
        shape = blackbody(wave, temp) / norm * (np.clip((wave - 120) / 180, 0.05, 1) if t_cool else 1)  # metal lines absorb the UV
        if kind in ("SNIax", "CART", "ILOT"):  # these grow while they cool, so red light follows the decline time and only the colour changes
            shape = shape * blackbody(WAVE["r"], t_hot) / blackbody(WAVE["r"], temp)
        return njy(peak + mu) * (1 + z) * light * shape * _spread(ebv, b)
    return kind, flux, dict(z=z, peak=peak)


def flare_star(p: Pointing, rng):
    """A red dwarf with random flares that last minutes to hours and are strongest in the blue. The template has none,
    because stacking many images removes a flare that is in only one of them."""
    r, ebv = 17.0 + 7.0 * rng.uniform() ** 0.6, 0.3 * dust(rng)
    red = dict(u=4.0, g=1.5, r=0.0, i=-1.3, z=-1.9, y=-2.2)
    span = p.t[-1] - p.t[0] + 1
    count = min(rng.poisson(span * np.exp(rng.uniform(np.log(0.05), np.log(3)))) + 1, 4000)
    start = np.sort(p.t[0] - 1 + span * rng.uniform(size=count))
    size = 0.05 * (1 - rng.uniform(size=count)) ** (-1 / rng.uniform(0.8, 1.3))  # flux at 367 nm over the star's r flux
    decay = np.exp(rng.uniform(np.log(4), np.log(150), count)) / 1440
    hot = {b: blackbody(WAVE[b], 9000.0) / blackbody(WAVE["u"], 9000.0) for b in BANDS}

    def flux(t, b):
        t = np.asarray(t, float)
        dt = t[:, None] - start[None]
        burst = (np.where(dt < 0, 0, np.exp(-np.clip(dt, 0, None) / decay)) * np.minimum(size, 60)).sum(1)
        return (njy(r + red[b]) + njy(r) * burst * hot[b]) * _spread(ebv, b)
    return "M-dwarf", flux, dict(r=r)


# Absolute peak magnitude (mean, scatter). Richardson et al. 2014 and Li et al. 2011. Type IIb belongs to SNIbc, as in `labels.py`.
CORE_COLLAPSE = {"SNII": {"SN IIP": (-16.75, 0.98), "SN IIL": (-17.98, 0.86), "SN IIn": (-18.53, 1.36)},
                 "SNIbc": {"SN IIb": (-16.99, 0.92), "SN Ib": (-17.45, 1.12), "SN Ic": (-17.66, 1.18), "SN Ic-BL": (-18.3, 1.0)}}
# The rare IIn are bright and seen far away. This share makes them about 15% of the detected SNII, as in the ZTF bright sample.
MIX = {"SNII": {"SN IIP": 0.84, "SN IIL": 0.135, "SN IIn": 0.025}, "SNIbc": {"SN IIb": 0.25, "SN Ib": 0.32, "SN Ic": 0.33, "SN Ic-BL": 0.10}}


TYPES = {"SN II": "SN IIP", "SN IIP": "SN IIP", "SN IIL": "SN IIL", "SN IIn": "SN IIn", "SN IIb": "SN IIb", "SN Ib": "SN Ib", "SN Ic": "SN Ic",
         "SN Ic-BL": "SN Ic-BL"}


def template_names(catalogue) -> dict:
    """Core-collapse templates of Vincenzi et al. 2019 (corrected for host dust) by subtype."""
    out = {k: [] for t in CORE_COLLAPSE.values() for k in t}
    for row in catalogue:
        name, kind = str(row.get("name", "")), TYPES.get(str(row.get("type", "")).strip())
        if kind and name.startswith("v19-") and name.endswith("-corr"):
            out[kind].append(name)
    out["SN IIL"] = out["SN IIL"] or out["SN IIP"]  # that library files both under type II
    thin = [k for k, v in out.items() if len(v) < 2]
    if thin:
        raise RuntimeError(f"Too few spectral templates for {thin}")
    return out


class Supernovae:
    """Spectral templates from `sncosmo`, which downloads them on first use."""

    def __init__(self):
        import sncosmo
        sncosmo.conf.remote_timeout = 120.0
        self.sn = sncosmo
        self.volume = {"SNIa": Volume(1.2, 1.5), "SNIa-91bg": Volume(0.6, 1.5), "SNII": Volume(0.8, 3.0), "SNIbc": Volume(0.8, 3.0)}
        self.sources = template_names(sncosmo.models._SOURCES.get_loaders_metadata())
        self.cache = {}

    def source(self, name: str):
        if name not in self.cache:
            self.cache[name] = self.sn.get_source(name)
        return self.cache[name]

    def prefetch(self) -> int:
        """Download everything once, before several processes ask for the same files."""
        names = ["salt3-nir"] + sorted({n for v in self.sources.values() for n in v})
        for n in names:
            for wait in (5, 20, 60, None):
                try:
                    self.source(n)
                    break
                except OSError:  # a slow or busy server
                    if wait is None:
                        raise
                    time.sleep(wait)
        for b in BANDS:  # two processes that both fetch the filters crash each other
            self.sn.get_bandpass(f"lsst{b}")
        return len(names)

    def __call__(self, p: Pointing, rng, kind: str):
        sn = self.sn
        z, mu = self.volume[kind].draw(rng)
        ebv, r_v = dust(rng), 3.1
        if kind in ("SNIa", "SNIa-91bg"):
            sub = kind
            if kind == "SNIa":
                x1, c = float(np.clip(rng.normal(0.2, 1.1), -3, 3)), float(np.clip(rng.normal(-0.04, 0.08) + rng.exponential(0.06), -0.3, 0.4))
                peak = -19.36 - 0.14 * x1 + 3.1 * c + rng.normal(0, 0.12)
            else:  # faint, fast and red: the far end of the normal family
                x1, c, peak = rng.uniform(-3.2, -2.2), rng.uniform(0.25, 0.6), rng.normal(-17.5, 0.5)
            m = sn.Model(source=self.source("salt3-nir"))
            m.set(z=z, x1=x1, c=c)
            m.set_source_peakabsmag(peak, "bessellb", "ab")
        else:
            subs = list(MIX[kind])
            sub = subs[rng.choice(len(subs), p=[MIX[kind][s] for s in subs])]
            mean, scatter = CORE_COLLAPSE[kind][sub]
            m = sn.Model(source=self.source(str(rng.choice(self.sources[sub]))), effects=[sn.CCM89Dust()], effect_names=["host"], effect_frames=["rest"])
            m.set(z=z, hostebv=min(rng.exponential(0.1), 0.8), hostr_v=r_v)
            m.set_source_peakabsmag(float(np.clip(rng.normal(mean, scatter), -21.5, -13)), "bessellr", "ab")
        length = m.maxtime() - m.mintime()
        t0 = rng.uniform(p.t[0] - 0.6 * min(length, 150), p.t[-1] + 0.1 * min(length, 150))
        m.set(t0=t0)

        def flux(t, b):
            t = np.asarray(t, float)
            out = np.zeros(len(t))
            k = (t >= m.mintime()) & (t <= m.maxtime())
            if k.any():
                try:
                    order = np.argsort(t[k])
                    f = np.empty(k.sum())
                    f[order] = m.bandflux(f"lsst{b}", t[k][order], zp=31.4, zpsys="ab")
                    out[k] = np.clip(np.nan_to_num(f), 0, None)
                except ValueError:  # the band lies outside the template's wavelength range
                    pass
            return out * _spread(ebv, b)
        return kind, flux, dict(z=z, sub=sub)


# ---------- driver ----------

COUNTS = {"SNIa": 6000, "SNIa-91bg": 1000, "SNII": 6000, "SNIbc": 4000, "SLSN-I": 2000, "TDE": 3000, "KN": 1500, "PISN": 1000, "M-dwarf": 1500, "SNIax": 1200, "CART": 1000,
          "ILOT": 800, "uLens-Single": 5000, "uLens-Binary": 3000,
          "Dwarf-Nova": 4000, "AGN": 4000, "RRL": 3000, "Delta-Scuti": 2500, "Cepheid": 1500, "EB": 4000}
TEMPLATED = ("SNIa", "SNIa-91bg", "SNII", "SNIbc")
SLOW = TEMPLATED + ("uLens-Binary",)


def make_generator(label: str):
    if label in TEMPLATED:
        sn = Supernovae()
        return lambda p, rng: sn(p, rng, label)
    if label in HOT:
        volume = Volume(HOT[label]["z"], HOT[label]["slope"])
        return lambda p, rng: hot_transient(p, rng, volume, label)
    return {"uLens-Single": microlensing, "uLens-Binary": lambda p, rng: microlensing(p, rng, True), "Dwarf-Nova": dwarf_nova, "AGN": quasar, "M-dwarf": flare_star,
            "RRL": lambda p, rng: pulsator(p, rng, "RRL"), "Delta-Scuti": lambda p, rng: pulsator(p, rng, "Delta-Scuti"),
            "Cepheid": lambda p, rng: pulsator(p, rng, "Cepheid"), "EB": eclipsing}[label]


def load_pointings(path: str):
    """Visits table with columns patch, mjd, band, err, tmin, tmax. Returns patch names, pointings and weights.

    Half of the weight is equal per patch, as on the sky. The other half grows with the square root of the
    visit count, because a tenth of the patches (the deep fields) hold 40% of the real objects.
    """
    import pandas as pd
    v = pd.read_parquet(path).sort_values(["patch", "mjd"])
    known = v.dropna(subset=["tmin", "tmax"]).groupby(["patch", "band"])[["tmin", "tmax"]].median()
    dates = {}
    for (name, band), lo, hi in zip(known.index, known.tmin, known.tmax):
        dates.setdefault(name, {})[band] = (float(lo), float(hi))
    names, first = np.unique(v.patch.to_numpy(str), return_index=True)
    edge = np.append(first, len(v))
    t, band, err = v.mjd.to_numpy(float), v.band.to_numpy(str), v.err.to_numpy(float)
    out = [Pointing(t[i:j], band[i:j], err[i:j], dates.get(name, {})) for name, i, j in zip(names, edge[:-1], edge[1:])]
    w = np.sqrt(np.diff(edge))
    return list(names), out, 0.5 * w / w.sum() + 0.5 / len(w)


def simulate(label: str, count: int, pointings, weight, rng, *, min_detections: int = 3, max_tries: int = 200, days: float | None = None):
    """`count` detected objects of one class. Each has at least `min_detections` detections and 4 points. A binary
    lens counts only when its second lens is visible, because otherwise it looks like a single lens.

    With `days` the light curve ends that long after the first detection, holds detections only, and needs 4 of them
    on 2 nights. Then every detected binary lens counts, whether or not its second lens shows: use it as a lens, not as
    an example of a binary."""
    make = make_generator(label)
    out, tries = [], 0
    while len(out) < count and tries < count * max_tries:
        tries += 1
        where = int(rng.choice(len(pointings), p=weight))
        p = pointings[where]
        name, flux, info = make(p, rng)
        curve = observe(p, flux, rng, empirical_alerts=True, forced=days is None, days=days)
        if curve is None or curve[4].sum() < min_detections or len(curve[0]) < 4:
            continue
        if days is not None and len(np.unique(np.floor(curve[0] - 0.5))) < 2:
            continue
        if days is None and name == "uLens-Binary" and second_lens_excess(curve, flux, info) < SECOND_LENS:
            continue
        out.append((name, curve, dict(info, pointing=where)))
    return out, tries
