"""Offline Rubin periodic specialist. No broker writes or changes to the frozen classifier."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from experimental.rubin_audit.benchmark import NAMES, check_scores, log_loss_rows
from pipeline.generators import PeriodicVarGen
from pipeline.lsst.features_lsst import GLOBAL_FLUX_SCALE

CLASSES = ("RRL", "EB", "Delta-Scuti")
LEAVES = np.array([NAMES.index(c) for c in CLASSES])
SEEDS = (71, 153, 907)
ARMS = ("real", "sim", "sim_real", "expanded", "sim_expanded")


@dataclass(frozen=True)
class Curve:
    time: np.ndarray
    band: np.ndarray
    flux: np.ndarray
    error: np.ndarray

    def __post_init__(self):
        if (self.time.ndim != 1 or len(self.time) < 4 or
                any(x.shape != self.time.shape or not np.isfinite(x).all()
                    for x in (self.time, self.band, self.flux, self.error)) or
                (np.diff(self.time) < 0).any() or (self.error <= 0).any() or
                not np.isin(self.band, range(6)).all()):
            raise ValueError("Invalid or sparse Rubin history")

    @classmethod
    def from_archive(cls, d, i):
        # Recover only global, per-measurement transforms. Object normalization,
        # trigger summaries and whole-curve statistics are deliberately excluded.
        ok = d["valid"][i]
        x = d["obs_feats"][i, ok].astype(float)
        return cls(d["times"][i, ok].astype(float), d["bands"][i, ok],
                   GLOBAL_FLUX_SCALE * np.sinh(x[:, 0]), np.expm1(5 * x[:, 3]))


def simulate_triplet(schedule, rng):
    """Match cadence, amplitude scale, per-filter errors and noise across rivals.

    This is a conditional stress experiment on observed visits. It does not draw
    an alert selection function or assume every artificial point was detected.
    """
    gen = PeriodicVarGen()
    t, band, err = schedule.time, schedule.band, schedule.error
    scale = max(np.quantile(abs(schedule.flux), .75), 5 * np.median(err))
    scale *= np.exp(rng.normal(0, .3))
    noise = err * rng.standard_normal(len(t))
    # A template residual is shared by all visits to the same filter.
    template = rng.normal(0, .12, 6)[band]
    colour = np.exp(rng.normal(0, .16, 6))[band]
    result = []
    for kinds in (("RRab", "RRc"), ("EB",), ("dSct",)):
        params = gen.sample(rng, np.ptp(t))
        while params["kind"] not in kinds:
            params = gen.sample(rng, np.ptp(t))
        phase = np.arange(512) / 512
        # Convert a magnitude variation into signed residual flux relative to
        # a full cycle. The absolute brightness comes from the schedule donor.
        grid = gen._raw(phase, params)
        mag = params["amp_I"] / np.ptp(grid)
        baseline = np.power(10., -.4 * mag * grid)
        observed = gen._raw(((t - t[0]) / params["P"] + params["phase0"]) % 1, params)
        delta = (np.power(10., -.4 * mag * observed) - baseline.mean()) / np.ptp(baseline)
        flux = scale * colour * (2 * delta + template) + noise
        result.append(Curve(t, band, flux, err))
    return result


def features(c):
    """Signed amplitude, asymmetry and changes within the same passband."""
    t, b, f, e = c.time, c.band, c.flux, c.error
    snr = f / e
    size = max(np.quantile(abs(f), .75), np.median(e))
    u = np.arcsinh(f / size)
    out = [np.log1p(len(f)), np.log1p(t[-1] - t[0]), len(np.unique(b)),
           np.log1p((np.diff(t) >= .35).sum()), np.mean(f > 0),
           np.log1p(size), np.log1p(np.median(e)), np.log1p(np.median(abs(snr))),
           np.mean(abs(snr) >= 5), *np.quantile(u, [.05, .25, .5, .75, .95])]
    # Adjacent visits per band avoid quadratic weighting of densely sampled fields.
    order = np.lexsort((t, b))
    ii, jj = order[:-1], order[1:]
    same = b[ii] == b[jj]
    i, j = ii[same], jj[same]
    lag = t[j] - t[i]
    step = u[j] - u[i]
    z = abs(f[j] - f[i]) / np.hypot(e[i], e[j])
    for lo, hi in ((0., .02), (.02, .12), (.12, .5), (.5, np.inf)):
        keep = (lag >= lo) & (lag < hi)
        if not keep.any():
            out.extend([0.] * 5)
            continue
        d = step[keep]
        out.extend([np.log1p(len(d)), np.median(abs(d)), np.mean(d > 0),
                    np.mean((f[i[keep]] > 0) != (f[j[keep]] > 0)),
                    np.log1p(np.median(z[keep]))])
    return np.array(out, dtype=float)


def make_simulations(train, repeats=4, seed=20261226):
    """Only pass histories from the training split. No class-specific schedules."""
    rng = np.random.default_rng(seed)
    x = np.array([features(c) for _ in range(repeats) for donor in train
                  for c in simulate_triplet(donor, rng)])
    return x, np.tile(np.arange(3), len(train) * repeats)


def fit_head(real, simulated, arm, seed, updates=320):
    """Same optimizer budget per arm. Keep optimizer state through fine-tuning."""
    if arm not in ARMS or updates < 2:
        raise ValueError("Unknown arm or insufficient updates")
    batches = [simulated] if arm == "sim" else ([simulated, real] if arm.startswith("sim_") else [real])
    # A common transform within each run keeps feature units fixed between stages.
    scaler = StandardScaler().fit(batches[-1][0])
    model = MLPClassifier(hidden_layer_sizes=(24,), alpha=.05, learning_rate_init=.003,
                          batch_size=48, shuffle=False, random_state=seed)
    rng = np.random.default_rng(seed)
    for (x, y), steps in zip(batches, np.array_split(np.arange(updates), len(batches))):
        if set(y.tolist()) != set(range(3)) or len(x) != len(y):
            raise ValueError("The three periodic classes are required")
        z = np.clip(scaler.transform(x), -6, 6)
        weights = 1 / np.sqrt(np.bincount(y)[y])
        for _ in steps:
            rows = rng.choice(len(y), size=48, p=weights / weights.sum())
            model.partial_fit(z[rows], y[rows], classes=np.arange(3))
    return scaler, model


def predict(heads, x):
    return np.mean([m.predict_proba(np.clip(s.transform(x), -6, 6)) for s, m in heads], axis=0)


def calibrate_head(q, y):
    # Fit one scalar; the real calibration split has very few Delta Scuti examples.
    def loss(beta):
        return log_loss_rows(softmax(beta * np.log(q.clip(1e-12)), axis=1), y).mean()
    fit = minimize_scalar(loss, bounds=(.15, 3.), method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError("Calibration failed")
    return float(fit.x)


def mix(p, q, weight):
    """Keep the other 17 scores intact and forbid changes of class family."""
    p = check_scores(p)
    if (q.shape != (len(p), 3) or not np.isfinite(q).all() or (q < 0).any()
            or not np.allclose(q.sum(axis=1), 1.) or not 0 <= weight <= 1):
        raise ValueError("Invalid conditional scores or weight")
    result = p.copy()
    group = p[:, LEAVES]
    result[:, LEAVES] = (1 - weight) * group + weight * q * group.sum(axis=1, keepdims=True)
    allowed = np.isin(p.argmax(1), LEAVES) & np.isin(result.argmax(1), LEAVES)
    result[~allowed] = p[~allowed]
    return result
