"""Retraining without host fields: what the network may see, and how labels become allowed classes."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experimental.rubin_dr4 import finetune as T
from experimental.rubin_dr4 import network as N
from pipeline.lsst.features_lsst_v2 import encode_lsst_metadata_v2, tokenize_lsst_lightcurve
from pipeline.lsst.model_lsst_v2 import build_binml_lsst_v2


def curve(n=12, seed=0, **host):
    r = np.random.default_rng(seed)
    meta = encode_lsst_metadata_v2(ra_deg=150.1, dec_deg=2.2, **host)
    return tokenize_lsst_lightcurve(mjd=np.sort(61000 + r.uniform(0, 60, n)), bands=list(r.choice(list("griz"), n)),
                                    flux=r.normal(40, 15, n), flux_err=np.full(n, 3.0), detected=np.ones(n, bool), meta_vec=meta)


def store(curves):
    return T.Store.from_padded({k: np.stack([c[k] for c in curves]) for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats")})


HOST = dict(hostgal_photoz=0.4, hostgal_photoz_err=0.05, mwebv=0.1, hostgal_nmatch=1, hostgal_snsep=0.02, hostgal_ddlr=0.04,
            hostgal_mag_g=21.0, hostgal_mag_r=20.5)


def test_every_host_field_is_blank_in_training_data():
    s = store([curve(**HOST), curve()])
    assert np.count_nonzero(curve(**HOST)["meta"]) > 8
    assert (s.meta[:, list(N.HOST_FIELDS)] == 0).all() and (s.meta[:, list(N.LONGITUDE)] == 0).all()
    np.testing.assert_array_equal(s.meta[0], s.meta[1])
    # Only Galactic latitude is left of the 15 metadata fields.
    assert set(range(15)) - set(N.HOST_FIELDS) - set(N.LONGITUDE) == {5}


def test_answers_cannot_depend_on_a_host_match():
    """The live network changed variable stars into AGN when a redshift was added. This must be impossible here."""
    torch.manual_seed(0)
    p = T.predict(build_binml_lsst_v2(), store([curve(**HOST), curve()]), [0, 1])
    np.testing.assert_array_equal(p[0], p[1])


def test_store_keeps_light_curves_of_different_length_apart():
    c = [curve(n, seed=n) for n in (3, 12, 7)]
    s = store(c)
    assert s.n.tolist() == [3, 12, 7]
    obs, t, b, v, meta, bs = s.batch(np.array([2, 0]))
    assert v.sum(1).tolist() == [7, 3] and obs.shape[1] == 7
    np.testing.assert_allclose(obs[0].numpy(), np.nan_to_num(c[2]["obs_feats"][:7]), atol=1e-6)
    np.testing.assert_allclose(t[1, :3].numpy(), c[0]["times"][:3], atol=1e-6)
    assert (obs[1, 3:] == 0).all()


def test_predictions_do_not_depend_on_batching():
    torch.manual_seed(1)
    m, s = build_binml_lsst_v2(), store([curve(n, seed=n) for n in (3, 12, 7, 20, 5)])
    np.testing.assert_allclose(T.predict(m, s, [3, 0, 4], batch=1), T.predict(m, s, range(5), batch=5)[[3, 0, 4]], atol=1e-5)


def test_labels_become_the_classes_they_allow():
    assert T.allowed("RRL").sum() == 1 and T.allowed("RRL")[T.LIVE.index("RRL")] == 1
    assert T.allowed("SLSN")[T.LIVE.index("SLSN-I")] == 1
    t, g = T.allowed("transient"), T.allowed("other star")
    assert {T.LIVE[i] for i in np.where(t)[0]} == set(T.TRANSIENT) and t[T.LIVE.index("AGN")] == 0
    assert (t * g).sum() == 0 and g[T.LIVE.index("uLens-Single")] == 0
    with pytest.raises(ValueError):
        T.allowed("not a class")


def test_partial_label_loss_is_cross_entropy_for_exact_labels():
    z = torch.randn(6, 20)
    y = torch.tensor([0, 3, 19, 7, 16, 11])
    one = torch.nn.functional.one_hot(y, 20).float()
    w = torch.ones(6)
    assert T.partial_label_loss(z, one, w).item() == pytest.approx(torch.nn.functional.cross_entropy(z, y).item(), abs=1e-5)
    # Allowing more classes can only lower the loss, and allowing all of them removes it.
    some = one.clone()
    some[:, :5] = 1
    assert T.partial_label_loss(z, some, w) <= T.partial_label_loss(z, one, w)
    assert T.partial_label_loss(z, torch.ones(6, 20), w).item() == pytest.approx(0, abs=1e-5)


def test_encoding_can_be_undone_and_redone():
    c = curve(15, seed=4)
    s = store([c])
    again = T.encode(s.photometry(0), c["meta"])
    for k in ("obs_feats", "times", "band_stats"):
        np.testing.assert_allclose(again[k], c[k], atol=2e-3)
    assert (again["bands"] == c["bands"]).all() and (again["valid"] == c["valid"]).all()


def test_dimmed_copies_have_the_right_signal_and_noise():
    r = np.random.default_rng(0)
    n = 4000
    t, b, e = np.arange(n) * 0.1, np.zeros(n, int), np.full(n, 2.0)
    f = 60 + e * r.standard_normal(n)
    det = np.ones(n, bool)
    _, _, g, _, d = T.dimmer(t, b, f, e, det, 0.25, r, False)
    assert g.mean() == pytest.approx(15, abs=0.2) and g.std() == pytest.approx(2.0, abs=0.1)
    assert (d == (np.abs(g) >= 10)).all() and len(g) == n
    kept = T.dimmer(t, b, f, e, det, 0.17, np.random.default_rng(1), True)
    assert kept[4].all() and len(kept[0]) < n
    assert T.dimmer(t, b, f, e, det, 0.02, np.random.default_rng(1), False) is None
    with pytest.raises(ValueError):
        T.dimmer(t, b, f, e, det, 1.5, r, False)


def test_windows_are_short_and_keep_enough_detections():
    r = np.random.default_rng(0)
    t = np.sort(r.uniform(0, 300, 80))
    det = r.uniform(size=80) < 0.7
    w = T.window(t, np.zeros(80, int), np.ones(80), np.ones(80), det, 20, r)
    assert np.ptp(w[0]) <= 20 and w[4].sum() >= 4 and w[4][0]
    assert T.window(t[:3], np.zeros(3, int), np.ones(3), np.ones(3), np.ones(3, bool), 20, r) is None


def test_derived_copies_share_the_weight_of_their_group():
    s = T.shares(["rrl", "rrl | derived", "eb"])
    assert s["rrl"] == s["rrl | derived"] == pytest.approx(T.SHARES["rrl"] / 2) and s["eb"] == T.SHARES["eb"]


def test_batches_are_mostly_real_and_weigh_unmatched_agn_like_matched_ones():
    s = T.shares(["agn matched", "sim SNIa", "sim KN", "sim uLens-Single"])
    real = sum(T.SHARES.values())
    assert real > 0.65 and T.SHARES["agn matched"] == T.SHARES["agn unmatched"]
    assert sum(v for k, v in s.items() if k.startswith("sim ")) == pytest.approx(T.SIM_SHARE)
    assert s["sim uLens-Single"] == pytest.approx(2 * s["sim KN"])


def test_a_short_fit_runs_and_learns():
    torch.manual_seed(2)
    c = [curve(8, seed=i) for i in range(16)]
    for x in c[8:]:
        x["obs_feats"][:, 0] *= -1
    s, y = store(c), ["AGN"] * 8 + ["RRL"] * 8
    mask = np.stack([T.allowed(k) for k in y])
    groups = {"a": (0.5, np.arange(8)), "b": (0.5, np.arange(8, 16))}
    seen = []
    m = T.fit(build_binml_lsst_v2(d_model=48, n_heads=4, n_layers=1), s, mask, np.ones(16, np.float32), groups, np.zeros(16, bool),
              steps=30, batch=16, lr=2e-3, warmup=5, log=lambda i, l: seen.append(l))
    assert seen[-1] < seen[0] and np.isfinite(T.predict(m, s, range(16))).all()
