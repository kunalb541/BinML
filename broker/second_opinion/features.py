"""Per-object features from public Rubin difference photometry (Fink `/api/v1/sources`).

Everything here is computable at inference time from columns the broker already requests for
Stage B. No class label, catalog type, sky position or field name enters any feature.

`object_features(points)` takes one row per DIA source (columns as returned by Fink, without the
`r:` prefix) and returns one row per `diaObjectId`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = ("u", "g", "r", "i", "z", "y")
ZP_NJY = 31.4
SNR_MIN = 5.0


def _mag(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(f > 0, ZP_NJY - 2.5 * np.log10(np.where(f > 0, f, np.nan)), np.nan)


def _lag_pairs(t: np.ndarray, x: np.ndarray, lo: float, hi: float, cap: int = 4000):
    """Squared differences of `x` for time-ordered pairs with lag in [lo, hi)."""
    n = len(t)
    if n < 2:
        return np.empty(0)
    j0 = np.searchsorted(t, t + lo, side="left")
    j1 = np.searchsorted(t, t + hi, side="left")
    out, left = [], cap
    for i in range(n):
        a, b = max(j0[i], i + 1), j1[i]
        if b > a:
            out.append((x[a:b] - x[i]) ** 2)
            left -= b - a
            if left <= 0:
                break
    return np.concatenate(out) if out else np.empty(0)


def episodes(t: np.ndarray, good: np.ndarray, gap: float = 60.0, min_points: int = 2) -> int:
    """Number of activity episodes: runs of significant points separated by more than `gap` days."""
    s = np.sort(t[good])
    if len(s) == 0:
        return 0
    runs = np.split(s, np.where(np.diff(s) > gap)[0] + 1)
    return int(sum(len(r) >= min_points for r in runs))


def _one(g: pd.DataFrame) -> dict:
    g = g.sort_values("midpointMjdTai")
    t = g.midpointMjdTai.to_numpy(float)
    f, fe = g.psfFlux.to_numpy(float), g.psfFluxErr.to_numpy(float)
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (fe > 0)
    if not ok.any():
        return {}
    g, t, f, fe = g[ok], t[ok], f[ok], fe[ok]
    b = g.band.to_numpy(str)
    snr = f / fe
    sci, tpl = g.scienceFlux.to_numpy(float), g.templateFlux.to_numpy(float)
    n = len(t)
    pos, neg = snr >= SNR_MIN, snr <= -SNR_MIN
    sig = pos | neg
    night = np.floor(t - 0.5)
    o: dict = {
        "n": n, "n_nights": len(np.unique(night)), "n_bands": len(np.unique(b)),
        "span": t[-1] - t[0], "sig_span": np.ptp(t[sig]) if sig.any() else 0.0,
        "snr_med": np.median(np.abs(snr)), "snr_max": snr.max(), "snr_min": snr.min(),
        "frac_pos": pos.mean(), "frac_neg": neg.mean(),
        "both_signs": float(pos.any() and neg.any()),
        "minor_sign": min(pos.sum(), neg.sum()) / max(sig.sum(), 1),
        "episodes": episodes(t, sig), "episodes_pos": episodes(t, pos),
    }
    # significant positive flux separated by a long interval: impossible for most supernovae
    tp = t[pos]
    o["pos_span"] = np.ptp(tp) if len(tp) > 1 else 0.0
    # sign changes between consecutive nights with a significant mean
    ns = pd.Series(np.sign(f) * sig, index=night).groupby(level=0).sum()
    ns = np.sign(ns[ns != 0].to_numpy())
    o["night_sign_changes"] = float(np.mean(ns[1:] != ns[:-1])) if len(ns) > 1 else 0.0
    # image-level quality
    rel = g.reliability.to_numpy(float)
    o.update(rel_med=np.nanmedian(rel) if np.isfinite(rel).any() else np.nan,
             rel_p10=np.nanpercentile(rel, 10) if np.isfinite(rel).any() else np.nan,
             rel_max=np.nanmax(rel) if np.isfinite(rel).any() else np.nan,
             dipole=float(np.mean(g.isDipole.astype(bool))),
             ext_med=_nanmed(g.extendedness.to_numpy(float)),
             chi2dof=_nanmed(g.psfChi2.to_numpy(float) / np.maximum(g.psfNdata.to_numpy(float), 1)),
             ap_psf=_nanmed(g.apFlux.to_numpy(float) / np.where(np.abs(f) > 0, f, np.nan)))
    psf_area = g.ixxPSF.to_numpy(float) + g.iyyPSF.to_numpy(float)
    o["size_ratio"] = _nanmed((g.ixx.to_numpy(float) + g.iyy.to_numpy(float)) / np.where(psf_area > 0, psf_area, np.nan))
    # how large is the change relative to the source itself
    with np.errstate(divide="ignore", invalid="ignore"):
        o["dif_sci"] = _nanmed(np.abs(f) / np.abs(sci))
        o["dif_tpl"] = _nanmed(np.abs(f) / np.where(np.abs(tpl) > 0, np.abs(tpl), np.nan))
    # centroid behaviour in units of its own error (moving stars drift, nuclei do not)
    cd = np.cos(np.radians(np.nanmedian(g.dec)))
    dx = (g.ra.to_numpy(float) - np.nanmedian(g.ra)) * cd * 3600
    dy = (g.dec.to_numpy(float) - np.nanmedian(g.dec)) * 3600
    o["cen_rms"] = float(np.sqrt(np.nanmean(dx**2 + dy**2)))
    er = np.hypot(g.raErr.to_numpy(float), g.decErr.to_numpy(float)) * 3600
    o["cen_chi"] = _nanmed(np.hypot(dx, dy) / np.where(er > 0, er, np.nan))
    # colours and amplitude of the total source
    med_sci, amp, resid = {}, [], np.full(n, np.nan)
    for x in BANDS:
        m = b == x
        if not m.any():
            continue
        med_sci[x] = _nanmed(tpl[m]) if np.isfinite(tpl[m]).any() else np.nan
        if m.sum() >= 2:
            s = np.nanstd(f[m])
            resid[m] = (f[m] - np.nanmedian(f[m])) / max(s, np.median(fe[m]), 1e-9)
            q = sci[m][np.isfinite(sci[m]) & (sci[m] > 0)]
            if len(q) >= 3:
                amp.append(2.5 * np.log10(np.percentile(q, 95) / np.percentile(q, 5)))
    mg = {x: float(_mag(np.array([med_sci.get(x, np.nan)]))[0]) for x in BANDS}
    o.update(tpl_g_r=mg["g"] - mg["r"], tpl_r_i=mg["r"] - mg["i"], tpl_i_z=mg["i"] - mg["z"], tpl_r=mg["r"], tpl_i=mg["i"],
             amp_mag=float(np.max(amp)) if amp else np.nan)
    pk = {x: np.nanmax(np.abs(f[b == x])) for x in np.unique(b)}
    o["dif_g_r"] = 2.5 * np.log10(pk["r"] / pk["g"]) if {"g", "r"} <= pk.keys() and pk["g"] > 0 and pk["r"] > 0 else np.nan
    o["dif_r_i"] = 2.5 * np.log10(pk["i"] / pk["r"]) if {"r", "i"} <= pk.keys() and pk["r"] > 0 and pk["i"] > 0 else np.nan
    o["peak_mag"] = float(_mag(np.array([np.nanmax(np.abs(f))]))[0])
    # variability timescale: share of the variance already present at short lags
    u = np.isfinite(resid)
    if u.sum() >= 4:
        tt, xx = t[u], resid[u]
        tot = 2 * np.var(xx) + 1e-9
        for name, lo, hi in (("sf_hour", 0.01, 0.12), ("sf_day", 0.5, 2.5), ("sf_10d", 5, 15), ("sf_100d", 60, 150)):
            p = _lag_pairs(tt, xx, lo, hi)
            o[name] = float(np.mean(p) / tot) if len(p) >= 3 else np.nan
        o["trend"] = float(np.corrcoef(tt, xx)[0, 1]) if np.std(xx) > 0 and np.ptp(tt) > 0 else 0.0
        o["skew"] = float(np.mean((xx - xx.mean()) ** 3) / (np.std(xx) ** 3 + 1e-9))
    # where the peak falls in the history, and how long the source stays above half of it
    k = int(np.argmax(f))
    o["peak_frac"] = (t[k] - t[0]) / max(t[-1] - t[0], 1e-3)
    hi = f > 0.5 * f[k]
    o["half_width"] = np.ptp(t[hi]) if hi.sum() > 1 and f[k] > 0 else 0.0
    o["max_gap"] = float(np.max(np.diff(t))) if n > 1 else 0.0
    return o


def _nanmed(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def object_features(points: pd.DataFrame) -> pd.DataFrame:
    rows = {oid: _one(g) for oid, g in points.groupby("diaObjectId", sort=False)}
    return pd.DataFrame.from_dict({k: v for k, v in rows.items() if v}, orient="index").rename_axis("diaObjectId")


def physics_flags(feat: pd.DataFrame) -> pd.DataFrame:
    """Label-free contradictions of a supernova interpretation.

    `long`: significant positive flux spread over more than 250 days in at least two separate episodes.
    `flip`: significant flux of both signs, with the rarer sign at least 15% of the significant points.
    """
    return pd.DataFrame({
        "long": (feat.pos_span > 250) & (feat.episodes_pos >= 2),
        "flip": (feat.both_signs > 0) & (feat.minor_sign >= 0.15),
    }, index=feat.index)
