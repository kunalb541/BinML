"""Small synthetic checks for the offline periodic audit."""
import numpy as np
import pytest

from experimental.rubin_audit.periodic import (
    LEAVES, Curve, calibrate_head, features, fit_head, make_simulations, mix, predict, simulate_triplet,
)
from experimental.rubin_audit.periodic_trial import expansion_indices


def donor():
    return Curve(np.array([0., .014, .016, 2., 20., 20.2]), np.array([1, 1, 2, 2, 1, 1]),
                 np.array([-20., -3., 7., 17., -45., 30.]), np.array([1., 2., 3., 4., 2., 1.]))


def test_matched_triplets_use_identical_rubin_schedules_and_are_repeatable():
    c = donor()
    a, b, d = simulate_triplet(c, np.random.default_rng(72))
    for s in (a, b, d):
        for key in ("time", "band", "error"):
            np.testing.assert_array_equal(getattr(s, key), getattr(c, key))
        assert np.isfinite(features(s)).all()
    assert not np.array_equal(a.flux, b.flux) and not np.array_equal(a.flux, d.flux)
    x, y = make_simulations([c], 3)
    assert len(x) == 9
    np.testing.assert_array_equal(y, [0, 1, 2] * 3)
    np.testing.assert_array_equal(x, make_simulations([c], 3)[0])
    np.testing.assert_array_equal(c.flux, [-20., -3., 7., 17., -45., 30.])


def test_features_are_finite_without_passband_pairs_and_ignore_padding():
    # Only global flux and per-visit errors are used, even if other channels are invalid.
    x = np.full((1, 5, 9), np.nan)
    x[0, :4, 0] = np.arcsinh([1., -2., 0., .5])
    x[0, :4, 3] = np.log1p(1.) / 5
    d = dict(valid=np.array([[True] * 4 + [False]]), obs_feats=x,
             times=np.array([[0., 0., 1., 1., np.nan]]), bands=np.arange(5)[None, :])
    c = Curve.from_archive(d, 0)
    np.testing.assert_allclose(c.flux, [10., -20., 0., 5.])
    assert np.isfinite(features(c)).all()
    d["valid"][0, 2] = False
    with pytest.raises(ValueError):
        Curve.from_archive(d, 0)


def test_mix_preserves_group_mass_protects_other_winners_and_forbids_a_third_class():
    p = np.zeros((3, 20))
    p[:, LEAVES] = [[.55, .35, 0], [.1, .1, .1], [.51, 0, 0]]
    p[:, 0] = [0.1, .7, .49]
    q = np.array([[.02, .97, .01], [1, 0, 0], [0., 1., 0.]])
    result = mix(p, q, .5)
    assert result[0].argmax() == LEAVES[1]
    np.testing.assert_allclose(result[:, LEAVES].sum(1), p[:, LEAVES].sum(1))
    np.testing.assert_allclose(result[:, 0], p[:, 0])
    np.testing.assert_allclose(result[1:], p[1:])
    np.testing.assert_allclose(mix(p, q, 0.), p)
    for invalid in (q * 2, q[:, 1:], np.full_like(q, np.nan)):
        with pytest.raises(ValueError):
            mix(p, invalid, .5)


def test_expansion_rejects_aliases_nontraining_rows_sparse_inputs_and_label_changes():
    first = "170591514328039882"
    second = "170591514328039883"
    d = dict(oids=np.array([first, second, "sparse", "test"]), splits=["train", "train", "train", "test"],
             valid=np.array([[1] * 4, [1] * 4, [1, 1, 0, 0], [1] * 4]), labels=[16] * 4)
    row = dict(oid=second, label="RRL")
    assert expansion_indices(d, [first], [row]).tolist() == [1]
    for wrong in ([row, row], [dict(row, label="EB")], *[[dict(row, oid=k)]
                  for k in (first, "test", "sparse", "other")]):
        with pytest.raises(ValueError):
            expansion_indices(d, [first], wrong)


def test_simulation_and_fine_tuning_share_one_update_budget():
    z = make_simulations([donor()], repeats=5)
    for arm in ("real", "sim", "sim_real"):
        head = fit_head(z, z, arm, seed=35, updates=6)
        assert head[1].t_ == 6 * 48
        p = predict([head], z[0])
        np.testing.assert_allclose(p.sum(axis=1), 1)
        assert np.isfinite(calibrate_head(p, z[1]))
