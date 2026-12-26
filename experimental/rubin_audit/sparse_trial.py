"""Offline matched simulation controls for Rubin objects with 4–9 stored inputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experimental.rubin_audit.benchmark import CACHE, DIGESTS, ROOT, check_scores, log_loss_rows, strict_subset
from experimental.rubin_audit.periodic import (
    CLASSES, LEAVES, SEEDS, Curve, calibrate_head, features, fit_head, mix, predict, simulate_triplet,
)
from experimental.rubin_audit.periodic_trial import (
    EXPANSION, STRICT, V23, conditional, digest, evaluate, expansion_indices, read_corpus, training_data,
)

SIM_SEED = 20261228


def sparse(n):
    return (n >= 4) & (n <= 9)


def simulate_pairs(donors, flags, *, repeats=4, attempts=16, seed=SIM_SEED):
    """Select whole triplets, pairing each with an independent unfiltered draw.

    Only donor detections impose the absolute S/N threshold. A forced measurement
    is allowed either sign and any significance. Neither arm sees missing visits.
    """
    if len(donors) != len(flags) or repeats < 1 or attempts < 1:
        raise ValueError("Invalid schedule count or sampling budget")
    for c, det in zip(donors, flags):
        if not sparse(len(c.time)) or det.shape != c.time.shape or det.dtype != np.bool_ or not det.any():
            raise ValueError("Expected a short schedule with a boolean detection mask")

    raw_rng, candidate_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    control, selected, draws = [], [], []
    for _ in range(repeats):
        for k, (donor, det) in enumerate(zip(donors, flags)):
            for attempt in range(1, attempts + 1):
                triple = simulate_triplet(donor, candidate_rng)
                if all(np.all(abs(c.flux[det]) >= 5 * c.error[det]) for c in triple):
                    raw = simulate_triplet(donor, raw_rng)
                    control.extend(features(c) for c in raw)
                    selected.extend(features(c) for c in triple)
                    draws.append((k, attempt))
                    break
    if not draws:
        raise ValueError("No complete simulated triplets passed")
    return np.array(control), np.array(selected), np.array(draws)


def fit_sparse(real, simulations, calibration, selection):
    """Calibrate and select exclusively with the two short-history validation splits."""
    cx, cy = calibration
    sx, sy, p = selection
    grid = [dict(arm="frozen", weight=0., loss=float(log_loss_rows(p, sy).mean()))]
    models = {}
    for key in ("real", "unfiltered", "conditioned"):
        arm = "real" if key == "real" else "sim_real"
        heads = [fit_head(real, simulations.get(key), arm, seed) for seed in SEEDS]
        beta = calibrate_head(predict(heads, cx), cy)
        models[key] = heads, beta
        q = conditional(heads, beta, sx)
        for w in (.125, .25, .5):
            loss = float(log_loss_rows(mix(p, q, w), sy).mean())
            grid.append(dict(arm=key, weight=w, loss=loss))
    return models, grid


def sparse_mix(p, n, q, weight):
    """Only rows in the specialist's range may change, even by roundoff."""
    result = p.copy()
    use = sparse(n)
    result[use] = mix(p[use], q, weight)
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
            raise ValueError(f"Unrecognized training archive or score order in {path}")
    data, additional = read_corpus(archive), read_corpus(extra)
    ids, y, split = (data[k] for k in ("oids", "labels", "splits"))
    n = data["valid"].sum(1)
    valid = strict_subset(strict, ids, split, y) & (n >= 4)
    short = valid & sparse(n)
    periodic = short & np.isin(y, LEAVES)
    train = np.flatnonzero(periodic & (split == "train"))
    cal = np.flatnonzero(periodic & (split == "val_cal"))
    select = np.flatnonzero(short & (split == "val_select"))
    with expansion.open(newline="") as source:
        add = expansion_indices(additional, ids, csv.DictReader(source))
    add = add[sparse(additional["valid"][add].sum(1))]
    with np.load(scores) as frozen:
        p = check_scores(frozen["p_bal"])

    def curves(rows):
        return [Curve.from_archive(data, i) for i in rows]

    def matrix(rows):
        return np.array([features(c) for c in curves(rows)])

    donors = curves(train) + [Curve.from_archive(additional, i) for i in add]
    flags = [d["obs_feats"][i, d["valid"][i], 4].astype(bool)
             for d, rows in ((data, train), (additional, add)) for i in rows]
    real = training_data(donors, np.r_[y[train], additional["labels"][add]])
    calibration = training_data(curves(cal), y[cal])
    output.mkdir(parents=True, exist_ok=False)
    raw, accepted, draws = simulate_pairs(donors, flags)
    targets = np.tile(np.arange(len(CLASSES)), len(draws))
    examples = output / "simulations.npz"
    np.savez_compressed(examples, unfiltered=raw, conditioned=accepted, draws=draws,
                        train_oid=np.r_[ids[train], additional["oids"][add]], real=real[0], labels=real[1])
    simulations = {"unfiltered": (raw, targets), "conditioned": (accepted, targets)}
    models, grid = fit_sparse(real, simulations, calibration, (matrix(select), y[select], p[select]))
    choice = min(grid, key=lambda row: row["loss"])
    bundle = output / "heads.joblib"
    joblib.dump(models, bundle, compress=3)
    lock = output / "selection.json"
    sources = [Path(__file__).with_name(name) for name in ("periodic.py", "periodic_trial.py", "benchmark.py")]
    sources.extend([Path(__file__), Path("pipeline/generators.py"), bundle, examples])
    record = dict(choice=choice, grid=grid, classes=CLASSES, seeds=SEEDS, simulation_seed=SIM_SEED,
                  original=len(train), expansion=len(add), accepted_triplets=len(draws),
                  attempted_triplets=4 * len(donors), forced=sum(int((~flag).sum()) for flag in flags),
                  training_counts=np.bincount(real[1]).tolist(), calibration_counts=np.bincount(calibration[1]).tolist(),
                  selection_count=len(select), inverse_temperature={key: v[1] for key, v in models.items()},
                  sklearn=sklearn.__version__, numpy=np.__version__,
                  sha256={key: val for key, (_, val) in pins.items()} | {src.name: digest(src) for src in sources})
    lock.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("Selection", choice, "lock", digest(lock), flush=True)

    test = valid & (split == "test")
    with np.load(archive) as raw_archive:
        tns = raw_archive["is_tns"][test].astype(bool)
    x = matrix(np.flatnonzero(test & short))
    base, inputs, labels = p[test], n[test], y[test]
    heads = {key: conditional(*model, x) for key, model in models.items()}
    options = {"frozen": base} | {key: sparse_mix(base, inputs, q, .25) for key, q in heads.items()}
    options["selected"] = (base if not choice["weight"] else
                           sparse_mix(base, inputs, heads[choice["arm"]], choice["weight"]))
    restricted = sparse(inputs)
    report = {}
    for key, candidate in options.items():
        full = evaluate(candidate, base, labels, tns, inputs)
        early = evaluate(candidate[restricted], base[restricted], labels[restricted], tns[restricted], inputs[restricted])
        report[key] = {"full": full, "short": early}
        print(key, "correct", full["correct"], "short", early["correct"], "false RRL", full["false_rrl"],
              "TNS in first 74", full["tns_top74"], "NLL", round(full["nll"], 5))
    np.savez_compressed(output / "predictions.npz", oid=ids[test], label=labels, tns=tns, inputs=inputs, **options)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", type=Path, required=True)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.strict, args.expansion, args.output)
