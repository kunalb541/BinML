"""Does a single lens explain a short Rubin light curve, and better than simpler stories?

A lens only magnifies light that was there before. In difference photometry the change in each band is therefore
`source * (magnification - 1)`, with one magnification for all bands. The source may be no brighter than 1.1 times the
reference image plus 0.3 times the median measurement error, in each band. There is no binary lens among the models.
Three rivals: nothing changed (a constant per band), a drift (a line per band), and an outburst that rises and fades
exponentially, with any brightness per band and no need for light beforehand.

The rules in `verdict` were fixed before any network score was compared with them, see `lens_fit_protocol.md`.
"""
from __future__ import annotations

import numpy as np

FLOOR = 0.01  # extra error, as a share of the total flux
T_E = np.geomspace(2.5, 300, 9)
U_0 = np.array([0.01, 0.05, 0.12, 0.25, 0.4, 0.6, 0.8, 1.05])
RISE = np.geomspace(0.4, 50, 8)
FALL = np.geomspace(0.6, 120, 9)
NAMES = ("n", "bands", "lens", "constant", "line", "outburst", "t_e", "u_0", "peak_day")


def magnification(t, p):
    """Rows of `p`: time of the peak, log t_E, u_0."""
    u2 = p[:, 2:3] ** 2 + ((t[None] - p[:, :1]) / np.exp(p[:, 1:2])) ** 2
    return (u2 + 2) / np.sqrt(u2 * (u2 + 4)) - 1


def outburst(t, p):
    """Rows of `p`: time of the peak, log rise time, log fall time."""
    dt = t[None] - p[:, :1]
    return np.exp(np.where(dt < 0, dt / np.exp(p[:, 1:2]), -dt / np.exp(p[:, 2:3])))


def misfit(shape, band, d, w, limit):
    """Chi-square of every row of `shape`, with the best amplitude per band between zero and its limit."""
    c = np.full(len(shape), float((w * d * d).sum()))
    for k in np.unique(band):
        m = band == k
        g = shape[:, m]
        gg, gd = (g * g) @ w[m], g @ (w[m] * d[m])
        a = np.clip(gd / np.maximum(gg, 1e-300), 0, limit[k])
        c += a * a * gg - 2 * a * gd
    return c


def search(model, t, band, d, w, limit, axes, lower, upper, keep: int = 4, rounds: int = 7):
    """Coarse grid, then a shrinking 5 x 5 x 5 grid around the best few."""
    p = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    c = misfit(model(t, p), band, d, w, limit)
    best = p[np.argsort(c)[:keep]]
    step = np.array([np.median(np.diff(a)) for a in axes])
    cube = np.stack(np.meshgrid(*[np.linspace(-1, 1, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for _ in range(rounds):
        q = np.clip(best[:, None] + cube[None] * step, lower, upper)
        c = misfit(model(t, q.reshape(-1, 3)), band, d, w, limit).reshape(len(q), -1)
        i = c.argmin(1)
        best, low = q[np.arange(len(q)), i], c[np.arange(len(q)), i]
        step = step / 2
    k = int(low.argmin())
    return float(low[k]), best[k]


def fit(t, band, diff, err, reference) -> dict:
    """`band` holds 0 to 5, `reference` the flux of the reference image in each of the six bands. All fluxes in nJy."""
    t, band, diff, err, reference = (np.asarray(a) for a in (t, band, diff, err, reference))
    t = t.astype(float) - t.min()
    bands = np.unique(band)
    before = np.maximum(np.nan_to_num(reference.astype(float)), 0)
    e = np.sqrt(err ** 2 + (FLOOR * np.maximum(before[band] + diff, 0)) ** 2 + (FLOOR * before[band]) ** 2)
    w = 1 / e ** 2
    constant = line = 0.0
    for k in bands:
        m = band == k
        s = np.sqrt(w[m])
        for degree in (0, 1):
            a = np.column_stack([np.ones(m.sum()), t[m]][:degree + 1]) * s[:, None]
            r = float(((diff[m] * s - a @ np.linalg.lstsq(a, diff[m] * s, rcond=None)[0]) ** 2).sum())
            constant, line = (constant + r, line) if degree == 0 else (constant, line + r)
    end = t[-1] if t[-1] > 0 else 1.0
    peak = np.r_[-40, -25, -15, -8, np.linspace(-3, end + 3, 24), end + np.array([8, 15, 25, 40])]
    # ceiling for the source in each band, a little above the reference image; a missing reference counts as zero
    limit = {k: 1.1 * before[k] + 0.3 * np.median(err[band == k]) for k in bands}
    free = {k: np.inf for k in bands}
    lens, p = search(magnification, t, band, diff, w, limit, (peak, np.log(T_E), U_0), (-300, np.log(1), 0.003), (end + 300, np.log(500), 2.0))
    burst, _ = search(outburst, t, band, diff, w, free, (peak, np.log(RISE), np.log(FALL)), (-300, np.log(0.05), np.log(0.05)), (end + 300, np.log(500), np.log(500)))
    return dict(zip(NAMES, (len(t), len(bands), lens, constant, line, burst, float(np.exp(p[1])), float(p[2]), float(p[0]))))


def verdict(f, against_outburst: bool = True) -> np.ndarray:
    """True where a lens is an acceptable fit and beats the rivals. `f` is a table with the columns NAMES."""
    from scipy.stats import chi2
    n, nb = f["n"].to_numpy(float), f["bands"].to_numpy(float)
    bic = f["lens"] + (3 + nb) * np.log(n)
    ok = chi2.sf(f["lens"], np.maximum(n - 3 - nb, 1)) > 1e-3
    ok &= (bic < f["constant"] + nb * np.log(n)) & (bic < f["line"] + 2 * nb * np.log(n))
    if against_outburst:  # same number of free parameters
        ok &= f["lens"] <= f["outburst"]
    return np.asarray(ok, bool)
