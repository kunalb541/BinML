"""Offline comparison of Rubin score calibration and a new physical-feature classifier.

Run as a module from the project root. Requires the separately retained development
arrays. This code never writes to an alert database, model directory or paper.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from scipy.stats import binomtest

from broker.lsst_domain import domain
from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2 as NAMES, CLASS_TO_BROAD_V2

SEED = 20261226
K = len(NAMES)
BROAD = np.asarray(CLASS_TO_BROAD_V2)
ROOT = Path("tmp/lsst_v21_finetune")
CACHE = Path("tmp/lsst_v5_cutouts")
# The archived score arrays are positional and have no embedded object IDs.
# Reject changed files, including arbitrary reorderings of the same labels.
DIGESTS = {
    ROOT / "real_rubin_v21_corpus.npz": "db013efe0ec8956531cc46790992b7d8c578805d482b42c2f597bcef1a417503",
    ROOT / "v21_2515_cache.npz": "e08a6004829f860515d355e0cb85764653bc328246ec22a298cd538add0fa5b2",
    CACHE / "v32_2515_cache.npz": "24e6b59316a889d89a7b3a8ea1dd874b2a30beb4cd5dc742895e3b476e0da9e0",
    CACHE / "v91_cache/lgbm.npz": "01447e7cac1b586ca7083fa9fb1be1edb8e0657ee07f2284f4e5913d5f394e3f",
}


def check_scores(p):
    p = np.asarray(p, dtype=float)
    if (p.ndim != 2 or p.shape[1] != K or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1, atol=.0002)):
        raise ValueError("Invalid Rubin score vectors")
    return p / p.sum(axis=1, keepdims=True)


def log_loss_rows(p, y):
    return -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))


def calibrate(p, y, *, intercept=False):
    """Fit one inverse temperature, optionally with regularized class offsets."""
    lp = np.log(np.maximum(check_scores(p), 1e-12))
    # The quadratic penalty gives each offset a unit normal prior. Leave a
    # class alone if it has fewer than five reference objects in calibration.
    active = np.flatnonzero(np.bincount(y, minlength=K) >= 5) if intercept else []
    def unpack(params):
        offset = np.zeros(K)
        offset[active] = params[1:]
        return params[0], offset

    def loss(params):
        beta, offset = unpack(params)
        log_pred = log_softmax(beta * lp + offset, axis=1)
        pred = np.exp(log_pred)
        cost = -log_pred[np.arange(len(y)), y].sum() + .5 * np.dot(offset, offset)
        pred[np.arange(len(y)), y] -= 1
        grad = np.r_[np.sum(pred * lp), (pred.sum(axis=0) + offset)[active]]
        return cost, grad

    fit = minimize(loss, np.r_[1., np.zeros(len(active))], method="L-BFGS-B",
                   jac=True, bounds=[(.25, 3.)] + [(-3., 3.)] * len(active))
    if not fit.success:
        raise RuntimeError(fit.message)
    beta, offset = unpack(fit.x)
    return {"temperature": float(1 / beta), "offset": offset.tolist()}


def apply_calibration(p, fit):
    logp = np.log(np.maximum(check_scores(p), 1e-12))
    return softmax(logp / fit["temperature"] + np.asarray(fit["offset"]), axis=1)


def domain_audit(p, y):
    """Separate errors given a reference class from contamination of a selected list."""
    gal = np.asarray([domain(name) == "galactic" for name in NAMES])
    ref = gal[y]
    top = gal[p.argmax(axis=1)]
    group = p[:, gal].sum(axis=1)
    tied = np.abs(group - .5) <= .000055
    summed = np.where(tied, top, group > .5)

    def counts(selected):
        incoming = int(np.sum(~ref & selected))
        outgoing = int(np.sum(ref & ~selected))
        return dict(galactic_to_extragalactic=outgoing, extragalactic_to_galactic=incoming,
                    galactic_list=int(selected.sum()), extragalactic_list=int((~selected).sum()),
                    galactic_contamination=incoming / int(selected.sum()) if selected.any() else None,
                    extragalactic_contamination=outgoing / int((~selected).sum()) if (~selected).any() else None)

    return dict(galactic_reference=int(ref.sum()), extragalactic_reference=int((~ref).sum()),
                leading=counts(top), summed=counts(summed), tied=int(tied.sum()),
                split=int(np.sum(tied | (top != summed))))


def summarize(p, y):
    """Use all 20 scores, including classes with no examples in this subset."""
    p = check_scores(p)
    if len(y) != len(p) or not len(y):
        raise ValueError("Expected one label for each row of a nonempty cohort")
    pred = p.argmax(1)
    mx = p.max(1)
    correct = y == pred
    dist = np.zeros((len(y), int(BROAD.max()) + 1))
    for j, broad in enumerate(BROAD):
        dist[:, broad] += p[:, j]
    classes = {}
    for j, name in enumerate(NAMES):
        tp = int(np.sum((pred == j) & (y == j)))
        support, guesses = int(np.sum(y == j)), int(np.sum(pred == j))
        classes[name] = dict(support=support, predicted=guesses, correct=tp,
                             recall=tp / support if support else None,
                             precision=tp / guesses if guesses else None,
                             f1=2 * tp / (support + guesses) if support else None)
    bins = []
    for i in range(10):
        mask = np.minimum((mx * 10).astype(int), 9) == i
        if mask.any():
            bins.append(dict(min_score=i / 10, n=int(mask.sum()),
                             mean_score=float(mx[mask].mean()), correct=int(correct[mask].sum())))
    wrong = Counter((NAMES[a], NAMES[b]) for a, b in zip(y, pred) if a != b)
    return dict(n=len(y), correct=int(correct.sum()), accuracy=float(correct.mean()),
                domains=domain_audit(p, y),
                broad_marginal_correct=int(np.sum(dist.argmax(1) == BROAD[y])),
                macro_f1_supported=float(np.mean([d["f1"] for d in classes.values() if d["support"]])),
                brier=float(np.mean(np.sum((p - np.eye(K)[y]) ** 2, axis=1))),
                nll=float(log_loss_rows(p, y).mean()), high_score_n=int(np.sum(mx >= .9)),
                high_score_wrong=int(np.sum((mx >= .9) & ~correct)),
                bins=bins, classes=classes, confusions=[[*k, v] for k, v in wrong.most_common()])


def paired(baseline, candidate, y):
    old = baseline.argmax(1) == y
    new = candidate.argmax(1) == y
    wins, losses = int((new & ~old).sum()), int((old & ~new).sum())
    delta = np.column_stack((new.astype(int) - old, log_loss_rows(candidate, y) - log_loss_rows(baseline, y)))
    rng = np.random.default_rng(SEED)
    # Paired rows and fixed label counts. Interpret conditionally on this
    # sample and fitted models. Neither sky correlations nor refits enter.
    draws = np.zeros((4000, 2))
    for c in np.unique(y):
        ix = np.flatnonzero(y == c)
        draws += delta[rng.choice(ix, size=(len(draws), len(ix)))].sum(axis=1)
    ci = np.percentile(draws / len(y), [2.5, 97.5], axis=0)
    return dict(wins=wins, losses=losses, accuracy_change_95=ci[:, 0].tolist(),
                nll_change_95=ci[:, 1].tolist(),
                discordant_p=binomtest(wins, wins + losses, p=.5).pvalue if wins + losses else 1.)


def choose_forest(x, y, base, train, select):
    """Fit on train and choose mixture by selection log loss only."""
    from sklearn.ensemble import ExtraTreesClassifier
    best = (float("inf"), None, None)
    grid = []
    for leaf in (2, 8):
        for weights in (None, "balanced"):
            model = ExtraTreesClassifier(n_estimators=256, min_samples_leaf=leaf,
                                         class_weight=weights, n_jobs=1, random_state=SEED)
            model.fit(x[train], y[train])
            tree_p = np.zeros_like(base)
            tree_p[:, model.classes_] = model.predict_proba(x)
            for part in (0., .15, .30, .50, .70, .85):
                mix = (1 - part) * base + part * tree_p
                loss = float(log_loss_rows(mix[select], y[select]).mean())
                params = dict(leaf=leaf, weights=weights, fraction=part, val_select_nll=loss)
                grid.append(params)
                if loss < best[0]:
                    best = loss, (model, mix), params
    return best[1][0], best[1][1], best[2], grid


def fit_candidates(x, y, base, splits):
    """Only development rows are passed to this function. No test labels."""
    train, select, cal = (splits == s for s in ("train", "val_select", "val_cal"))
    if not (train.any() and select.any() and cal.any() and (train | select | cal).all()):
        raise ValueError("Need exactly train, val_select and val_cal splits")
    forest, mix, settings, grid = choose_forest(x, y, base, train, select)
    fits = {"temperature": calibrate(base[cal], y[cal]),
            "class_offsets": calibrate(base[cal], y[cal], intercept=True),
            "blend_temperature": calibrate(mix[cal], y[cal])}
    return forest, settings, grid, fits


def strict_subset(path, oids, splits, y):
    """Only include unchanged label and split pairs when joining historical scores."""
    with np.load(path, allow_pickle=False) as d:
        if "label_src" not in d.files or len(set(d["oids"])) != len(d["oids"]):
            raise ValueError("Expected a unique strict manifest with label sources")
        mapping = dict(zip(d["oids"], zip(d["splits"], d["labels"])))
    if any(k in mapping and mapping[k][0] != s for k, s in zip(oids, splits)):
        raise ValueError("An object changed split")
    return np.asarray([mapping.get(k) == (s, c) for k, s, c in zip(oids, splits, y)])


def run(output, strict_labels=None):
    import joblib
    import sklearn
    from scripts.train_lsst_v9_clean import load_all_features
    for path, expected in DIGESTS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unrecognized historical data or ordering in {path}")
    with np.load(ROOT / "real_rubin_v21_corpus.npz", allow_pickle=False) as d:
        y, oids, splits, tns = d["labels"], d["oids"], d["splits"], d["is_tns"].astype(bool)
        n = d["valid"].sum(1)
    if len(set(oids)) != len(oids) or (splits == "test").sum() != 321:
        raise ValueError("Unexpected historical split")
    p = {"v2.1": check_scores(np.load(ROOT / "v21_2515_cache.npz")["p_sky"]),
         "v3.2": check_scores(np.load(CACHE / "v32_2515_cache.npz")["p_v32"]),
         "v9.1": check_scores(np.load(CACHE / "v91_cache/lgbm.npz")["p_bal"])}
    base = p["v9.1"]
    features = load_all_features()
    x = features["X_tab"]
    if x.shape != (len(y), 117) or not np.isfinite(x).all() or not np.array_equal(y, features["y"]):
        raise ValueError("Historical feature mismatch")
    feature_digest = hashlib.sha256(x.tobytes()).hexdigest()
    if feature_digest != "48990e9b068a94d7db9ca896deb88983bfaf3d039dcee8652c3c825d8f7fa263":
        raise ValueError("Rebuilt 117-column feature matrix differs from the audit archive")
    if strict_labels:
        keep = strict_subset(strict_labels, oids, splits, y)
        x, y, oids, splits, n, tns = (a[keep] for a in (x, y, oids, splits, n, tns))
        p = {key: val[keep] for key, val in p.items()}
        base = p["v9.1"]
    # Do not give the new forest the two explicit Galactic location features.
    x = x[:, :115]
    test = splits == "test"
    dev = ~test
    forest, settings, grid, fits = fit_candidates(x[dev], y[dev], base[dev], splits[dev])
    for key in ("temperature", "class_offsets"):
        p[key] = apply_calibration(base, fits[key])
    q = np.zeros_like(base)
    q[:, forest.classes_] = forest.predict_proba(x)
    p["blend"] = base + settings["fraction"] * (q - base)
    p["blend_temperature"] = apply_calibration(p["blend"], fits["blend_temperature"])
    report = dict(seed=SEED, features_sha256=feature_digest, sklearn=sklearn.__version__,
                  strict_subset=bool(strict_labels),
                  numpy=np.__version__, forest=settings, selection=grid, calibration=fits,
                  splits=dict(Counter(splits.tolist())), cohorts={})
    for name, mask in {"test": test, "test_tns": test & tns, "test_4plus": test & (n > 3),
                       "test_1to3": test & (n <= 3)}.items():
        if mask.any():
            report["cohorts"][name] = {
                k: {**summarize(value[mask], y[mask]),
                    "vs_v91": paired(base[mask], value[mask], y[mask])} for k, value in p.items()}
    output.mkdir(exist_ok=False, parents=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(output / "test_scores.npz", oids=oids[test], reference=y[test],
                        tns=tns[test], inputs=n[test], **{k: v[test] for k, v in p.items()})
    joblib.dump(forest, output / "forest.joblib", compress=3)
    for k, v in report["cohorts"]["test"].items():
        print(k, v["correct"], "/", v["n"], "NLL", round(v["nll"], 4), "Brier", round(v["brier"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--strict-labels", type=Path, help="Rebuilt corpus with rechecked reference labels")
    args = parser.parse_args()
    run(args.output, args.strict_labels)
