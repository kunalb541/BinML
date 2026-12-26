"""Run the private-archive periodic trial from the repository root."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from experimental.rubin_audit.benchmark import (
    CACHE, DIGESTS, NAMES, ROOT, check_scores, log_loss_rows, paired, strict_subset, summarize,
)
from experimental.rubin_audit.periodic import (
    ARMS, CLASSES, LEAVES, SEEDS, Curve, calibrate_head, features, fit_head,
    make_simulations, mix, predict,
)

STRICT = "fc9d70a8d84666b10c85b616f9b75316878ed84b07b22461aeae44bb286cab37"
V23 = "aab6e7f9b78db1ec92a7700eac10c467ff8c9ff65812140efd06a11bf67fd77d"
EXPANSION = "1098dfc1176780431765567c04a35baa1e6b034578dd6fa74395677ad1dfda38"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_corpus(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("oids", "splits", "labels", "valid", "obs_feats", "bands", "times")}


def expansion_indices(corpus, original_ids, rows):
    index = {oid: i for i, oid in enumerate(corpus["oids"])}
    original = set(original_ids)
    out = []
    for row in rows:
        oid = row["oid"]
        i = index.get(oid)
        if (i is None or i in out or oid in original or corpus["splits"][i] != "train"
                or corpus["valid"][i].sum() < 4 or row["label"] not in CLASSES
                or NAMES[corpus["labels"][i]] != row["label"]):
            raise ValueError("Unverified expansion row")
        out.append(i)
    if not out or len(index) != len(corpus["oids"]):
        raise ValueError("Invalid expanded training set")
    return np.array(out)


def training_data(curves, labels):
    return np.array([features(c) for c in curves]), np.array([CLASSES.index(NAMES[k]) for k in labels])


def conditional(heads, beta, x):
    return softmax(beta * np.log(predict(heads, x).clip(1e-12)), axis=1)


def fit_trial(original, expanded, simulations, calibration, selection):
    # No test objects or outcome labels enter temperature fitting or arm selection.
    models = {}
    cal_x, cal_y = calibration
    x, y, p = selection
    grid = [dict(arm="frozen", weight=0., loss=float(log_loss_rows(p, y).mean()))]
    for arm in ARMS:
        real = expanded if arm.endswith("expanded") else original
        heads = [fit_head(real, simulations, arm, seed) for seed in SEEDS]
        beta = calibrate_head(predict(heads, cal_x), cal_y)
        models[arm] = (heads, beta)
        q = conditional(heads, beta, x)
        for weight in (.125, .25, .5):
            loss = log_loss_rows(mix(p, q, weight), y).mean()
            grid.append(dict(arm=arm, weight=weight, loss=float(loss)))
    return models, grid


def evaluate(p, baseline, y, tns, inputs):
    result = summarize(p, y)
    rank = np.argsort(-p.max(axis=1), kind="stable")[:74]
    result["tns_top74"] = int(tns[rank].sum())
    result["correct_tns_top74"] = int(((p.argmax(1) == y) & tns)[rank].sum())
    result["paired"] = paired(baseline, p, y)
    result["false_rrl"] = int(((p.argmax(1) == LEAVES[0]) & (y != LEAVES[0])).sum())
    result["matched_by_history"] = [int(((p.argmax(1) == y) & m).sum()) for m in (inputs < 10, inputs >= 10)]
    return result


def run(strict, expansion, output):
    import joblib
    import sklearn

    archive = ROOT / "real_rubin_v21_corpus.npz"
    extra = ROOT / "real_rubin_v23_corpus.npz"
    scores = CACHE / "v91_cache/lgbm.npz"
    pins = {"original": (archive, DIGESTS[archive]), "baseline": (scores, DIGESTS[scores]),
            "v23": (extra, V23), "strict": (strict, STRICT), "expansion": (expansion, EXPANSION)}
    for path, expected in pins.values():
        if digest(path) != expected:
            raise ValueError(f"Unrecognized data or ordering in {path}")
    data = read_corpus(archive)
    y, ids, split = (data[k] for k in ("labels", "oids", "splits"))
    n = data["valid"].sum(1)
    valid = strict_subset(strict, ids, split, y) & (n >= 4)
    relevant = valid & np.isin(y, LEAVES)
    train = relevant & (split == "train")
    cal = relevant & (split == "val_cal")
    select = valid & (split == "val_select")
    with np.load(scores) as frozen:
        p = check_scores(frozen["p_bal"])
    additional = read_corpus(extra)
    with expansion.open(newline="") as source:
        indices = expansion_indices(additional, ids, csv.DictReader(source))

    def curves(mask):
        return [Curve.from_archive(data, i) for i in np.flatnonzero(mask)]

    donors = curves(train)
    more = [Curve.from_archive(additional, i) for i in indices]
    real = training_data(donors, y[train])
    expanded = training_data(donors + more, np.r_[y[train], additional["labels"][indices]])
    output.mkdir(parents=True, exist_ok=False)
    simulations = make_simulations(donors)
    models, grid = fit_trial(real, expanded, simulations, training_data(curves(cal), y[cal]),
                             (np.array([features(c) for c in curves(select)]), y[select], p[select]))
    choice = min(grid, key=lambda row: row["loss"])
    bundle = output / "heads.joblib"
    joblib.dump(models, bundle, compress=3)
    locked = dict(grid=grid, choice=choice, seeds=SEEDS, classes=CLASSES,
                  inverse_temperature={k: v[1] for k, v in models.items()},
                  training_counts=[np.bincount(rows[1]).tolist() for rows in (real, expanded, simulations)],
                  calibration_counts=[int((cal & (y == leaf)).sum()) for leaf in LEAVES],
                  selection_count=int(select.sum()), sklearn=sklearn.__version__, numpy=np.__version__,
                  sha256={key: val for key, (_, val) in pins.items()} | {
                      path.name: digest(path) for path in [bundle, Path(__file__), Path("pipeline/generators.py"),
                                                           Path(__file__).with_name("benchmark.py"),
                                                           Path(__file__).with_name("periodic.py")]})
    lock = output / "selection.json"
    lock.write_text(json.dumps(locked, indent=2, allow_nan=False) + "\n")
    print("Selection", choice, "lock", digest(lock), flush=True)

    test = valid & (split == "test")
    with np.load(archive) as raw:
        tns = raw["is_tns"][test].astype(bool)
    x = np.array([features(c) for c in curves(test)])
    baseline = p[test]
    q = {arm: conditional(*model, x) for arm, model in models.items()}
    options = {"frozen": baseline} | {arm: mix(baseline, a, .25) for arm, a in q.items()}
    options["selected"] = (baseline if not choice["weight"] else
                           mix(baseline, q[choice["arm"]], choice["weight"]))
    report = {key: evaluate(value, baseline, y[test], tns, n[test]) for key, value in options.items()}
    np.savez_compressed(output / "predictions.npz", oid=ids[test], label=y[test], tns=tns, inputs=n[test],
                        **options, **{"head_" + key: value for key, value in q.items()})
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key, row in report.items():
        print(key, row["correct"], "false RRL", row["false_rrl"], "TNS retained", row["tns_top74"],
              "log loss", round(row["nll"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", type=Path, required=True)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.strict, args.expansion, args.output)
