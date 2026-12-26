"""The conditional simulator only sees short, matched training schedules."""
import numpy as np
import pytest

from experimental.rubin_audit import sparse_trial as trial


def schedule(n=5, level=20.):
    return trial.Curve(np.arange(n, dtype=float), np.arange(n) % 6, np.full(n, level), np.ones(n))


def test_whole_triplets_must_pass_on_detections_only(monkeypatch):
    # The first donor fails on just one class, so both arms drop the donor.
    # The next donor has a forced point below threshold and signed detections.
    def draw(c, rng):
        f = np.array([5., -5., 8., -8., 0.])
        if c.flux[0] < 0:
            f[0] = 4.99
        return [c, c, trial.Curve(c.time, c.band, f, c.error)]
    monkeypatch.setattr(trial, "simulate_triplet", draw)
    flag = np.array([True, True, True, True, False])
    raw, selected, draws = trial.simulate_pairs([schedule(level=-20.), schedule()], [flag, flag],
                                                repeats=2, attempts=2)
    np.testing.assert_array_equal(draws, [[1, 1], [1, 1]])
    assert raw.shape == selected.shape == (6, 34)
    np.testing.assert_array_equal(selected[:, 8], [1., 1., .8] * 2)
    with pytest.raises(ValueError, match="No complete"):
        trial.simulate_pairs([schedule()], [np.ones(5, bool)], attempts=1, repeats=1)


def test_shared_selection_reproducible_independent_and_cadence_matched():
    donors = [schedule(n, 150.) for n in (4, 9)]
    flags = [np.ones(len(c.time), bool) for c in donors]
    result = trial.simulate_pairs(donors, flags, repeats=2)
    for a, b in zip(result, trial.simulate_pairs(donors, flags, repeats=2)):
        np.testing.assert_array_equal(a, b)
    raw, selected, draws = result
    assert len(raw) == len(selected) == 3 * len(draws)
    assert np.all(selected[:, 8] == 1.)
    assert not np.array_equal(selected, raw)
    schedule_cols = [0, 1, 2, 3, 6, 14, 19, 24, 29]
    expected = np.array([trial.features(donors[k]) for k, _ in draws]).repeat(3, axis=0)
    for arm in (raw, selected):
        np.testing.assert_array_equal(arm[:, schedule_cols], expected[:, schedule_cols])
    for c, det in [(schedule(10), np.ones(10, bool)), (schedule(), np.ones(4, bool)),
                   (schedule(), np.zeros(5, bool))]:
        with pytest.raises(ValueError, match="short schedule"):
            trial.simulate_pairs([c], [det])


def test_specialist_respects_both_boundaries_and_other_winners():
    n = np.array([3, 4, 7, 9, 10, 384])
    p = np.zeros((len(n), 20))
    p[:, trial.LEAVES] = [.6, .4, 0.]
    p[2] *= .1
    p[2, 0] = .9
    result = trial.sparse_mix(p, n, np.tile([0., 1., 0.], (3, 1)), .5)
    np.testing.assert_array_equal(result[[0, 2, 4, 5]], p[[0, 2, 4, 5]])
    np.testing.assert_array_equal(result[[1, 3]].argmax(1), [trial.LEAVES[1]] * 2)
    np.testing.assert_allclose(result.sum(axis=1), 1.)
