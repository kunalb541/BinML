"""Offline, synthetic Roman–Rubin experiment. No production or data-service imports."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np

CLASSES = ("flat", "rr_lyrae", "eclipsing_binary", "long_period", "dwarf_nova",
           "flare", "single_lens", "transit", "sn_like", "agn_like")
SURVEYS = ("roman", "rubin")
BANDS = {"roman": ("F087", "F146", "F213"), "rubin": tuple("ugrizy")}
# Approximate wavelength coordinates for a toy amplitude law, in microns.
WAVE = np.array([.87, 1.46, 2.13, .37, .48, .62, .75, .87, .97])
SPLITS = ("train", "test", "stress", "union")
BASE = ("n_good", "rejected_fraction", "span", "median_gap", "median_err",
        "q01", "q10", "median", "q90", "q99", "sd", "minimum", "maximum",
        "positive_5sigma", "negative_5sigma", "peak_phase", "roughness",
        "lag1", "peak_width", "dip_width", "peak_before_after")
PER_BAND = ("n", "q10", "q90", "sd", "abs_max")
# Each observed row is day, filter index in WAVE, residual, nominal error, bad flag.
# No noiseless truth, seed or source ID goes to the feature extractor.


def schedule(rng, survey, stress):
    """Fictional, deliberately thinned cadences on a common day axis."""
    if survey == "roman":
        step = rng.uniform(1.5, 3.0) / 24 * (2 if stress else 1)
        t = np.arange(0, 72, step)
        t = t + rng.uniform(0, .2 * step, len(t))
        t = t[t < 72]
        band = rng.choice(3, len(t), p=[.08, .84, .08])
        noise = np.array([1.6, 1., 2.])[band]
    else:
        nights = np.sort(rng.choice(np.arange(-108, 72), rng.integers(25, 63), replace=False))
        first = nights + rng.uniform(.05, .28, len(nights))
        second = first[rng.random(len(first)) < .6]
        t = np.sort(np.r_[first, second + rng.uniform(.015, .07, len(second))])
        band = rng.choice(np.arange(3, 9), len(t), p=[.06, .14, .22, .25, .2, .13])
        noise = np.array([2., 1.3, 1., 1., 1.4, 2.])[band - 3]
    gap = rng.uniform(0, 58)
    keep = (rng.random(len(t)) > (.35 if stress else .1)) & (
        (t < gap) | (t > gap + (12 if stress else 2)))
    return t[keep], band[keep], noise[keep]


def signal(rng, label, t, wavelength, *, union=False):
    """One shared, dimensionless variability process evaluated at both schedules."""
    center = rng.uniform(-108, 72) if union else rng.uniform(2, 70)
    dt = t - center
    amp = np.exp(rng.uniform(np.log(3), np.log(80)))
    color = rng.uniform(-.35, .35)
    if label == "flat":
        return np.zeros_like(t)
    if label == "single_lens":
        u = np.hypot(rng.uniform(.08, .8), dt / np.exp(rng.uniform(-.7, 3.8)))
        shape = (u * u + 2) / (u * np.sqrt(u * u + 4)) - 1
        color = 0.
    elif label == "rr_lyrae":
        phase = 2 * np.pi * dt / rng.uniform(.29, .93)
        shape = np.sin(phase) + rng.uniform(.15, .5) * np.sin(2 * phase + .4)
        color -= .6
    elif label == "long_period":
        phase = 2 * np.pi * dt / rng.uniform(46, 350)
        shape = np.sin(phase) + rng.uniform(0, .3) * np.sin(2 * phase + 1)
    elif label in ("eclipsing_binary", "transit"):
        phase = dt / np.exp(rng.uniform(-.6, 3.4))
        width = rng.uniform(.01, .07)
        shape = -np.exp(-.5 * (((phase + .5) % 1 - .5) / width) ** 2)
        if label == "eclipsing_binary":
            shape -= rng.uniform(.1, 1.) * np.exp(-.5 * ((phase % 1 - .5) / width) ** 2)
        else:
            amp *= .4
    elif label in ("flare", "dwarf_nova", "sn_like"):
        rise, fade = {"flare": (.02, .16), "dwarf_nova": (.9, 5.),
                      "sn_like": (12., 28.)}[label]
        rise *= rng.uniform(.4, 2.)
        fade *= rng.uniform(.4, 2.)
        shape = np.exp(-np.abs(dt) / np.where(dt < 0, rise, fade))
        color -= .55
    elif label == "agn_like":
        # The same stochastic path at both instruments, including coincident times.
        unique, inv = np.unique(t, return_inverse=True)
        a = np.exp(-np.diff(unique) / rng.uniform(12, 120))
        path = rng.normal(size=len(unique))
        for i, rho in enumerate(a):
            path[i+1] = rho * path[i] + np.sqrt(1 - rho * rho) * path[i+1]
        shape = path[inv]
        color -= .35
    else:
        raise ValueError(label)
    return amp * shape * (wavelength / .9) ** color


def simulate(seed, split, index, label, *, mixed=False, diverse=False):
    """Paired observations of one mock source. Split streams are disjoint."""
    rng = np.random.default_rng([seed, SPLITS.index(split), index, CLASSES.index(label)])
    stress = split == "stress" or (split == "train" and (mixed or diverse) and index % 2 == 1)
    use_template = split == "union" or (split == "train" and diverse and index % 4 >= 2)
    schedules = [schedule(rng, s, stress) for s in SURVEYS]
    times = np.concatenate([x[0] for x in schedules])
    filters = np.concatenate([x[1] for x in schedules])
    true = signal(rng, label, times, WAVE[filters], union=use_template)
    visible = []
    out = {}
    start = 0
    for name, (t, b, noise) in zip(SURVEYS, schedules):
        n = len(t)
        err = noise * rng.uniform(.75, 1.8) * rng.lognormal(0, .14, n)
        y = true[start:start+n] * rng.uniform(.55, 1.)
        start += n
        if use_template:
            # Template includes source light at a random observed epoch in each band.
            for k in np.unique(b):
                y[b == k] -= rng.choice(y[b == k])
        # Correlated offsets and unflagged positive/negative subtraction errors.
        reference = rng.normal(0, 1.5 if stress else .35, len(WAVE))
        bad = rng.random(n) < (.05 if stress else .015)
        # For post-hoc diagnostics only. Never append this to model inputs.
        visible.append(int(np.sum((np.abs(y) >= 5 * err) & ~bad) >= 2))
        artifacts = bad | (rng.random(n) < (.016 if stress else .002))
        y += reference[b] + err * rng.normal(0, 1.65 if stress else 1., n)
        y += artifacts * err * rng.normal(0, 12, n)
        out[name] = np.column_stack([t, b, y, err, bad])
    return out, visible


def names(survey):
    return list(BASE) + [f"{band}_{stat}" for band in BANDS[survey] for stat in PER_BAND]


def features(rows, survey):
    """Summarize only observed measurements. Missing bands have a zero count."""
    if survey not in SURVEYS or rows.ndim != 2 or rows.shape[1] != 5:
        raise ValueError("expected a known instrument and five observation columns")
    start = 0 if survey == "roman" else 3
    if not np.isin(rows[:, 1], np.arange(start, start + len(BANDS[survey]))).all():
        raise ValueError("unexpected band for instrument")
    good = rows[(rows[:, 4] == 0) & (rows[:, 3] > 0) & np.isfinite(rows).all(axis=1)]
    if len(good) < 3:
        raise ValueError("insufficient usable measurements")
    t, band, y, err, _ = good[np.argsort(good[:, 0], kind="stable")].T
    z = y / err
    q = np.quantile(z, [.01, .1, .5, .9, .99])
    zc = z - q[2]
    span = max(float(np.ptp(t)), 1e-8)
    peak = zc.argmax()
    var = float(np.mean(zc**2)) + 1e-8
    out = [len(good), 1 - len(good) / len(rows), span, np.median(np.diff(t)),
           np.median(err), *q, z.std(), z.min(), z.max(), np.mean(z > 5),
           np.mean(z < -5), (t[peak] - t.min()) / span,
           np.mean(np.diff(zc)**2) / var, np.mean(zc[1:] * zc[:-1]) / var,
           np.mean(zc > .5 * zc.max()), np.mean(zc < .5 * zc.min()),
           (zc[:peak].sum() - zc[peak+1:].sum()) / (np.abs(zc).sum() + 1e-8)]
    for k in range(start, start + len(BANDS[survey])):
        v = z[band == k]
        if len(v):
            out.extend([len(v), *np.quantile(v, [.1, .9]), v.std(), np.abs(v).max()])
        else:
            out.extend([0.] * len(PER_BAND))
    return np.asarray(out)


def sample(seed, split, per_class, *, mixed=False, diverse=False):
    x = {s: [] for s in SURVEYS}
    y, visibility = [], []
    for idx in range(per_class):
        for k, label in enumerate(CLASSES):
            data, visible = simulate(seed, split, idx, label, mixed=mixed, diverse=diverse)
            visibility.append(visible)
            for s in SURVEYS:
                x[s].append(features(data[s], s))
            y.append(k)
    keys = np.array([f"{seed}-{split}-{i}" for i in range(len(y))])
    return {s: (keys.copy(), np.asarray(x[s])) for s in SURVEYS}, np.asarray(y), np.asarray(visibility)


def aligned(x):
    """Require one unique, identically ordered source key per row, outside model features."""
    if not x or set(x) - set(SURVEYS):
        raise ValueError("provide Roman and/or Rubin measurements")
    first = next(iter(x.values()))[0]
    for s, (ids, matrix) in x.items():
        if (ids.ndim != 1 or not np.array_equal(ids, first) or len(ids) != len(set(ids))
                or matrix.shape != (len(ids), len(names(s)))):
            raise ValueError("inconsistent simulated IDs or feature schema")
    return {s: v[1] for s, v in x.items()}


def fit(x, y, seed, trees):
    from sklearn.ensemble import ExtraTreesClassifier

    x = aligned(x)
    views = dict(x, joint=np.column_stack([x[s] for s in SURVEYS]))
    models = {}
    for key, matrix in views.items():
        models[key] = ExtraTreesClassifier(n_estimators=trees, random_state=seed,
                                          min_samples_leaf=3, n_jobs=2).fit(matrix, y)
    return models


def predict(models, x):
    """Return available baselines. Never impute a missing instrument as a flat source."""
    x = aligned(x)
    p = {s: models[s].predict_proba(x[s]) for s in x}
    if len(x) == 2:
        p["mean"] = (p["roman"] + p["rubin"]) / 2
        p["joint"] = models["joint"].predict_proba(np.column_stack([x[s] for s in SURVEYS]))
    return p


def evaluate(y, probs, seed, visibility=None):
    from sklearn.metrics import confusion_matrix, f1_score

    out = {}
    for key, scores in probs.items():
        pred = scores.argmax(axis=1)
        out[key] = {"accuracy": float(np.mean(pred == y)),
                    "macro_f1": float(f1_score(y, pred, average="macro")),
                    "confusion_true_by_pred": confusion_matrix(y, pred).tolist()}
    rng = np.random.default_rng(seed)
    correct = {k: (v.argmax(1) == y).astype(float) for k, v in probs.items()}
    if "joint" not in probs:
        return out
    if visibility is not None:
        # A flat source is never intrinsically visible by this definition.
        groups = {}
        for i, name in enumerate(("neither", "rubin", "roman", "both")):
            mask = (y != 0) & (2 * visibility[:, 0] + visibility[:, 1] == i)
            groups[name] = {"n": int(mask.sum()),
                            "correct": {k: int(a[mask].sum()) for k, a in correct.items()}}
        out["nonflat_nominal_visibility"] = groups
    for key in ("roman", "rubin", "mean"):
        delta = correct["joint"] - correct[key]
        # Fixed class weights in this balanced experiment. Resample within each class.
        draws = sum(rng.choice(delta[y == k], size=(1000, int(np.sum(y == k)))).sum(axis=1)
                    for k in range(len(CLASSES))) / len(y)
        out["joint_minus_" + key] = {"accuracy_diff": float(delta.mean()),
                                      "paired_bootstrap_95": np.quantile(draws, [.025, .975]).tolist()}
    return out


def run(directory, seed=2027, train=800, test=200, trees=128, mixed=False, diverse=False):
    import joblib
    import sklearn

    if min(train, test, trees) <= 0 or not 0 <= seed < 2**32:
        raise ValueError("use positive sizes and a 32-bit unsigned seed")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    report = {"origin": "synthetic_only", "classes": CLASSES, "seed": seed, "mixed_training": mixed or diverse,
              "diverse_templates": diverse,
              "train_per_class": train, "test_per_class_per_split": test, "trees": trees,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "sklearn": sklearn.__version__, "joblib": joblib.__version__},
              "features": {s: names(s) for s in SURVEYS}}
    models = None
    for split in SPLITS:
        x, y, seen = sample(seed, split, train if split == "train" else test, mixed=mixed, diverse=diverse)
        saved = dict(truth=y, source=x["roman"][0], visible=seen, **aligned(x))
        print(split, len(y), flush=True)
        if split == "train":
            models = fit(x, y, seed, trees)
            joblib.dump(models, directory / "synthetic.joblib", compress=3)
            np.savez_compressed(directory / "train.npz", **saved)
        else:
            p = predict(models, x)
            report[split] = evaluate(y, p, seed + SPLITS.index(split), seen)
            np.savez_compressed(directory / f"{split}.npz", **saved,
                                **{k + "_prob": v for k, v in p.items()})
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new local output directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--diverse", action="store_true", help="vary both noise and reference conditions")
    modes.add_argument("--mixed", action="store_true", help="train half the sources in adverse conditions")
    for key, default in (("seed", 2027), ("train", 800), ("test", 200), ("trees", 128)):
        parser.add_argument("--" + key, type=int, default=default)
    run(**vars(parser.parse_args()))
