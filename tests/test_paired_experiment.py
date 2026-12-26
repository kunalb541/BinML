"""Isolated checks of the synthetic research experiment."""
import json

import numpy as np
import pytest

from experimental.roman_rubin import paired as lab


def test_paired_determinism_and_split_isolation():
    for label in lab.CLASSES:
        a, seen = lab.simulate(923, "train", 0, label)
        b, seen2 = lab.simulate(923, "train", 0, label)
        other, _ = lab.simulate(923, "test", 0, label)
        assert seen == seen2
        for name in lab.SURVEYS:
            assert np.array_equal(a[name], b[name])
            assert not np.array_equal(a[name], other[name])
            assert np.all(np.diff(a[name][:, 0]) >= 0)
            assert np.all(a[name][:, 3] > 0)
            assert a[name].shape[1] == 5
            f = lab.features(a[name], name)
            assert f.shape == (len(lab.names(name)),)
            assert np.isfinite(f).all()
            assert np.allclose(f, lab.features(a[name][::-1], name))


def test_shared_process_in_both_observers():
    for label in lab.CLASSES:
        # Equal times and passbands must sample one latent trajectory, even for AGN.
        t = np.array([0., 11., 48., 48., 0.])
        y = lab.signal(np.random.default_rng(4), label, t, np.ones_like(t))
        assert y[0] == y[-1] and y[2] == y[3]


def test_reject_corrupt_photometry_and_source_alignment():
    data, _ = lab.simulate(923, "train", 1, "rr_lyrae")
    with pytest.raises(ValueError):
        lab.features(data["roman"], "rubin")
    data["roman"][:, 4] = 1
    with pytest.raises(ValueError):
        lab.features(data["roman"], "roman")
    x, _, _ = lab.sample(42, "test", 1)
    ids, m = x["roman"]
    for broken in [ids[::-1], np.repeat(ids[0], len(ids))]:
        with pytest.raises(ValueError):
            lab.aligned(dict(x, roman=(broken, m)))


def test_mixed_training_and_visibility():
    nominal, y, seen = lab.sample(3, "train", 2)
    mixed, y2, _ = lab.sample(3, "train", 2, mixed=True)
    assert np.array_equal(y, y2)
    assert not np.any(seen[y == 0])
    n = len(lab.CLASSES)
    for s in lab.SURVEYS:
        assert np.array_equal(nominal[s][1][:n], mixed[s][1][:n])
        assert not np.array_equal(nominal[s][1][n:], mixed[s][1][n:])
    for split in lab.SPLITS[1:]:
        a, *_ = lab.sample(3, split, 1)
        b, *_ = lab.sample(3, split, 1, mixed=True)
        assert all(np.array_equal(a[s][1], b[s][1]) for s in lab.SURVEYS)


def test_small_experiment_and_fallback(tmp_path):
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    d = tmp_path / "paired"
    lab.run(d, train=3, test=2, trees=3, mixed=True)
    report = json.loads((d / "report.json").read_text())
    assert report["origin"] == "synthetic_only"
    train_ids = set(np.load(d / "train.npz")["source"])
    models = joblib.load(d / "synthetic.joblib")
    for split in lab.SPLITS[1:]:
        with np.load(d / (split + ".npz")) as test:
            assert train_ids.isdisjoint(test["source"])
            for view in (*lab.SURVEYS, "joint", "mean"):
                assert np.allclose(test[view + "_prob"].sum(axis=1), 1.)
                cm = np.asarray(report[split][view]["confusion_true_by_pred"])
                assert np.all(cm.sum(axis=1) == 2)
            for s in lab.SURVEYS:
                proba = lab.predict(models, {s: (test["source"], test[s])})
                assert list(proba) == [s]
                assert np.allclose(proba[s], test[s + "_prob"])
                assert set(lab.evaluate(test["truth"], proba, 4)) == {s}
    with pytest.raises(FileExistsError):
        lab.run(d)


def test_diverse_changes_training_only():
    x, _, _ = lab.sample(17, "train", 4, mixed=True)
    xd, _, _ = lab.sample(17, "train", 4, diverse=True)
    cut = 2 * len(lab.CLASSES)
    for s in lab.SURVEYS:
        assert np.array_equal(x[s][1][:cut], xd[s][1][:cut])
        assert not np.array_equal(x[s][1][cut:], xd[s][1][cut:])
    for split in lab.SPLITS[1:]:
        for i in range(4):
            a, seen = lab.simulate(17, split, i, "single_lens")
            b, seen2 = lab.simulate(17, split, i, "single_lens", diverse=True)
            assert seen == seen2
            assert all(np.array_equal(a[s], b[s]) for s in lab.SURVEYS)
