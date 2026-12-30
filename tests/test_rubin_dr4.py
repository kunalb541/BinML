"""Small in-memory checks for the Gaia DR4 study. No network and no research datasets."""
import json

import numpy as np
import pandas as pd
import pytest

from broker.second_opinion import score as A
from broker.second_opinion import stage as M
from broker.second_opinion import trees
from broker.second_opinion.features import episodes, object_features, physics_flags
from experimental.rubin_dr4 import fit as F
from experimental.rubin_dr4 import scorecard as S
from experimental.rubin_dr4.labels import build_labels, transient_family, vsx_class


def points(oid, t, flux, err=100.0, **extra):
    n = len(t)
    d = dict(diaObjectId=oid, midpointMjdTai=np.asarray(t, float), psfFlux=np.asarray(flux, float),
             psfFluxErr=np.full(n, float(err)), band=np.array(["r"] * n), scienceFlux=np.full(n, 5000.0),
             templateFlux=np.full(n, 4000.0), reliability=np.full(n, 0.9), isDipole=np.zeros(n, bool),
             extendedness=np.full(n, 0.1), psfChi2=np.full(n, 100.0), psfNdata=np.full(n, 100.0),
             apFlux=np.asarray(flux, float), ixx=np.full(n, .2), iyy=np.full(n, .2), ixxPSF=np.full(n, .2),
             iyyPSF=np.full(n, .2), ra=np.full(n, 150.0), dec=np.full(n, 2.0), raErr=np.full(n, 1e-5), decErr=np.full(n, 1e-5))
    d.update(extra)
    return pd.DataFrame(d)


def gaia(ids, **over):
    base = dict(sep=0.1, parallax=0.0, parallax_error=0.2, pmra=0.0, pmra_error=0.2, pmdec=0.0, pmdec_error=0.2,
                phot_variable_best_class=None, classprob_dsc_combmod_quasar=0.0, ruwe=1.0, phot_g_n_obs=100.0, phot_g_mean_flux_over_error=100.0)
    d = pd.DataFrame({k: [v] * len(ids) for k, v in base.items()}, index=ids)
    for k, v in over.items():
        d[k] = v
    return d


# ---------- features ----------

def test_moving_star_and_supernova_are_told_apart_by_the_flags():
    t = np.r_[np.arange(0, 100, 5.0), np.arange(200, 330, 5.0)]  # two observing seasons
    star = points("star", t, 900.0 * np.where(np.arange(len(t)) % 2, 1, -1))
    ts = np.arange(0, 60, 3.0)
    sn = points("sn", ts, 8000 * np.exp(-0.5 * ((ts - 20) / 12) ** 2) + 600)
    f = physics_flags(object_features(pd.concat([star, sn])))
    assert f.loc["star", "flip"] and f.loc["star", "long"]
    assert not f.loc["sn", "flip"] and not f.loc["sn", "long"]


def test_features_ignore_input_order_and_bad_rows():
    t = np.arange(0, 40, 4.0)
    a = points("x", t, np.linspace(600, 5000, 10))
    b = a.sample(frac=1, random_state=3)
    bad = points("x", [5.0, 6.0], [np.nan, 1e9], err=np.nan)
    pd.testing.assert_frame_equal(object_features(a), object_features(pd.concat([b, bad])))


def test_a_single_point_gives_finite_core_features():
    f = object_features(points("one", [1.0], [900.0])).loc["one"]
    assert f.n == 1 and f.span == 0 and f.pos_span == 0 and f.episodes == 0
    assert np.isfinite(f[["snr_med", "frac_pos", "dif_sci", "peak_mag"]].astype(float)).all()


def test_episodes_need_a_long_gap_and_two_points():
    t = np.array([0, 1, 2, 100, 101, 300.0])
    assert episodes(t, np.ones(6, bool)) == 2
    assert episodes(t, np.zeros(6, bool)) == 0


# ---------- labels ----------

def test_star_flag_needs_a_close_match_and_a_significant_motion():
    g = gaia(["near", "far", "still", "plx"], pmra=[9.0, 9.0, 0.5, 0.0], sep=[.2, .9, .2, .2], parallax=[0, 0, 0, 2.0])
    assert M.star_flag(g).tolist() == [True, False, False, True]


def test_labels_drop_conflicts_and_never_call_a_known_variable_static():
    ids = ["static", "rr", "agn", "clash", "known", "sn"]
    g = gaia(ids, pmra=[9.0, 0, 0, 9.0, 9.0, 0], phot_variable_best_class=[None, "RR", "AGN", "AGN", None, None])
    o = pd.DataFrame({"tns_type": [None] * 5 + ["SN Ia"], "vsx_type": [None, "RRAB", None, None, "ROT", None]}, index=ids)
    L = build_labels(o, g)
    assert L.domain.tolist() == ["static", "variable", "agn", None, None, "transient"]
    assert L.loc["rr", "cls"] == "RRL" and bool(L.loc["clash", "conflict"])


@pytest.mark.parametrize("raw,want", [("RRAB", "RRL"), ("EA/SD", "EB"), ("RRAB|EW", None), ("EW:", None), ("", None), ("ROT", None)])
def test_vsx_types_are_mapped_only_when_unambiguous(raw, want):
    assert vsx_class(raw) == want


def test_transient_family_ignores_case_and_spacing_and_rejects_non_supernovae():
    assert transient_family(" sn  ia ") == "SNIa" and transient_family("SLSN-II") == "SLSN"
    assert transient_family("CV") is None and transient_family(None) is None


# ---------- scorecard ----------

def frame(classes, cells=None, score=0.95):
    ids = [f"o{i}" for i in range(len(classes))]
    return pd.DataFrame({"top_class": classes, "top_prob": score, "cell": cells or [f"c{i % 5}" for i in range(len(ids))]}, index=ids)


def labels_for(pred, domain, cls, star):
    return pd.DataFrame({"domain": domain, "cls": cls, "source": "x", "star": star}, index=pred.index)


def test_a_model_that_calls_moving_stars_supernovae_fails_the_gates():
    p = frame(["SNIa"] * 10 + ["RRL"] * 10)
    L = labels_for(p, ["static"] * 6 + ["transient"] * 4 + ["variable"] * 10, ["static"] * 6 + ["SNIa"] * 4 + ["RRL"] * 10, [True] * 6 + [False] * 14)
    fl = pd.DataFrame({"flip": False, "long": False}, index=p.index)
    bad = S.scorecard(p, L, fl)
    assert bad["contradictions"]["on_milky_way_star"]["rate"] == 0.6
    assert {g["gate"]: g["passed"] for g in bad["gates"]}["supernova calls on a Milky Way star"] is False
    fixed = p.copy()
    fixed.loc[L.star, "top_class"] = "Residual"
    good = {g["gate"]: g["passed"] for g in S.scorecard(fixed, L, fl)["gates"]}
    assert good["supernova calls on a Milky Way star"] and good["static stars called transients"] and good["typed transients kept as transients"]


def test_calling_everything_a_residual_cannot_pass():
    p = frame(["Residual"] * 12)
    L = labels_for(p, ["static"] * 6 + ["transient"] * 6, ["static"] * 6 + ["SNII"] * 6, [True] * 6 + [False] * 6)
    g = {x["gate"]: x["passed"] for x in S.scorecard(p, L, pd.DataFrame({"flip": False, "long": False}, index=p.index))["gates"]}
    assert g["typed transients kept as transients"] is False and g["typed transients rejected as residuals"] is False


def test_development_objects_are_left_out_except_typed_transients():
    p = frame(["RRL"] * 4 + ["SNIa"] * 2)
    L = labels_for(p, ["variable"] * 4 + ["transient"] * 2, ["RRL"] * 4 + ["SNIa"] * 2, False)
    c = S.scorecard(p, L, pd.DataFrame({"flip": False, "long": False}, index=p.index), exclude=pd.Series([True, True, False, False, True, False], index=p.index))
    assert c["references"]["variable"]["exact"]["n"] == 2 and c["references"]["transient"]["family"]["n"] == 2
    assert c["typed_transients_outside_development"] == 1


def test_interval_widens_when_errors_share_a_field():
    v = np.r_[np.zeros(50), np.ones(50)]
    spread = S.cluster_interval(v, np.arange(100))
    fields = S.cluster_interval(v, np.repeat(np.arange(4), 25))
    assert fields[1] - fields[0] > 2 * (spread[1] - spread[0])
    assert S.cluster_interval(v, np.repeat([0, 1], 50)) is None


def test_a_deep_field_is_one_cell_and_right_ascension_wraps():
    c = S.sky_cell(pd.Series([0.1, 360.1, 148.7, 151.6, 200.0]), pd.Series([0.0, 0.0, 0.8, 3.6, 2.0]))
    assert c[0] == c[1] and c[2] == c[3] == "COSMOS" and len(set(c)) == 3


def test_calibration_reports_overconfidence_with_a_sign():
    c = S.calibration(np.full(100, 0.9), np.r_[np.ones(60), np.zeros(40)])
    assert c["gap"] == pytest.approx(0.3) and c["ece"] == pytest.approx(0.3)
    rng = np.random.default_rng(1)
    p = rng.uniform(size=20000)
    assert S.calibration(p, rng.uniform(size=20000) < p)["ece"] < 0.02


# ---------- constrained stage ----------

def random_inputs(n=400, seed=0):
    r = np.random.default_rng(seed)
    return r.dirichlet(np.full(20, 0.3), n), r.uniform(size=n), r.dirichlet(np.full(6, 0.5), n), r.uniform(size=n) < 0.4


T = [M.OUT.index(c) for c in M.TRANSIENT]


def test_stage_returns_probabilities_and_adds_only_two_outputs():
    p = M.combine(*random_inputs())
    assert p.shape[1] == 22 and np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1)
    assert M.OUT[:20] == M.LIVE and set(M.OUT[20:]) == {"Other star", "Residual"}


def test_without_a_star_transients_lose_only_the_residual_probability():
    live, static, rank, star = random_inputs()
    p = M.combine(live, static, rank, star)
    np.testing.assert_allclose(p[~star][:, T], live[~star][:, T] * (1 - static[~star])[:, None], atol=1e-12)
    # and the ranking opinion cannot change that
    other = M.combine(live, static, np.roll(rank, 1, axis=1), star)
    np.testing.assert_allclose(p[~star][:, T], other[~star][:, T], atol=1e-12)


def test_a_star_is_never_extragalactic_but_can_be_microlensing():
    live = np.zeros((2, 20))
    live[0, M.LIVE.index("SNIa")] = 1.0
    live[1, M.LIVE.index("uLens-Single")] = 0.9
    live[1, M.LIVE.index("SNIa")] = 0.1
    p = M.combine(live, np.array([0.1, 0.1]), np.full((2, 6), 1 / 6), np.array([True, True]))
    assert p[:, T].sum() == 0 and (p[:, M.OUT.index("AGN")] == 0).all()
    assert M.OUT[p[1].argmax()] == "uLens-Single"


def test_neutral_opinions_leave_the_live_order_alone():
    live = random_inputs()[0]
    n = len(live)
    p = M.combine(live, np.zeros(n), np.tile([1, 1, 1, 1, 1, 0.0], (n, 1)), np.zeros(n, bool))
    np.testing.assert_allclose(p[:, :20], live, atol=1e-3)  # the 1e-4 floor lets a ranked class recover from zero


def test_the_feature_lists_hold_no_match_status_or_label_proxy():
    used = set(M.PHOTOMETRY) | set(M.GAIA)
    assert not used & set(M.EXCLUDED)
    assert not any("match" in c for c in used)


def test_gaia_values_are_blank_beyond_the_match_radius():
    g = gaia(["near", "far"], sep=[0.3, 2.0], phot_g_mean_mag=18.0, bp_rp=1.0, classprob_dsc_combmod_galaxy=0.0, parallax=2.0)
    x = M.gaia_features(g)
    assert x.loc["near"].notna().all() and x.loc["far"].isna().all()
    assert x.loc["near", "g_abs"] == pytest.approx(18 + 5 * np.log10(2) - 10)


def test_gaia_scatter_is_the_spread_of_single_measurements():
    g = gaia(["star", "no error"], sep=0.1, phot_g_mean_mag=18.0, bp_rp=1.0, classprob_dsc_combmod_galaxy=0.0, phot_g_n_obs=400.0, phot_g_mean_flux_over_error=[200.0, 0.0])
    x = M.gaia_features(g)
    assert x.loc["star", "g_scatter"] == pytest.approx(-1) and np.isnan(x.loc["no error", "g_scatter"])


def test_deferred_live_scores_become_missing_rows():
    m = M.live_matrix(pd.Series([{"SNIa": 2.0, "AGN": 2.0}, {"Flat": 0.9, "Active": 0.1}, None]))
    assert m[0].sum() == pytest.approx(1) and np.isnan(m[1:]).all()


def test_residual_head_weights_balance_domains_and_unmatched_objects():
    d = pd.Series(["static"] * 100 + ["agn"] * 200 + ["transient"] * 50)
    faint = pd.Series([False] * 100 + [True] * 30 + [False] * 170 + [True] * 50)
    w = pd.Series(F.static_weights(d, faint))
    assert w[d == "static"].sum() == pytest.approx(w[d != "static"].sum())
    assert w[d == "agn"].sum() == pytest.approx(w[d == "transient"].sum())
    assert w[(d == "agn") & faint].sum() == pytest.approx(w[(d == "agn") & ~faint].sum())


# ---------- AGN against transients ----------

def test_the_split_moves_probability_only_between_agn_and_transients():
    live, static, rank, star = random_inputs()
    star[:] = False
    n = len(live)
    t = [M.LIVE.index(c) for c in M.TRANSIENT]
    keep = [i for i in range(20) if i not in t and i not in [M.LIVE.index(c) for c in M.RANKED]]
    flat = np.tile([1, 1, 1, 1, 1, 0.0], (n, 1))
    a = M.combine(live, np.zeros(n), flat, star, agn=np.zeros(n))
    b = M.combine(live, np.zeros(n), flat, star, agn=np.ones(n))
    both = live[:, t].sum(1) + live[:, M.LIVE.index("AGN")]
    np.testing.assert_allclose(a[:, t].sum(1), both, atol=1e-3)
    np.testing.assert_allclose(b[:, t].sum(1), 0, atol=1e-9)
    np.testing.assert_allclose(a[:, keep], b[:, keep], atol=1e-9)
    ratio = a[:, t] / a[:, t].sum(1, keepdims=True)
    np.testing.assert_allclose(ratio, live[:, t] / live[:, t].sum(1, keepdims=True), atol=1e-6)


def test_blend_recovers_known_weights():
    r = np.random.default_rng(0)
    x, y = r.normal(size=20000), r.normal(size=20000)
    truth = r.uniform(size=20000) < 1 / (1 + np.exp(-(1.0 * x + 0.5 * y + 0.3)))
    c = F.fit_blend(x, y, truth, np.ones(20000))
    np.testing.assert_allclose(c, [1.0, 0.5, 0.3], atol=0.06)
    p = M.blend(x, y, c)
    assert ((p > 0) & (p < 1)).all() and abs(p.mean() - truth.mean()) < 0.01
    assert M.blend(1e9, 0, c) == 1 and M.blend(-1e9, 0, c) == pytest.approx(0)


@pytest.mark.parametrize("said, answer", [
    (dict(AGN=0.4, SNIa=0.35, SNII=0.25), "SNIa"),  # transients vote together against everything else
    (dict(AGN=0.6, SNIa=0.4), "AGN"),
    (dict(Residual=0.9, SNIa=0.1), "Residual"),
    (dict(TDE=0.4, SNIa=0.3, SNII=0.2, RRL=0.1), "SNIa"),  # supernova types vote together against other transients
    (dict(TDE=0.45, SNIa=0.25, SNII=0.15, RRL=0.15), "TDE"),
    (dict(TDE=0.3, KN=0.25, AGN=0.45), "TDE"),
    ({"uLens-Single": 0.3, "uLens-Binary": 0.25, "AGN": 0.45}, "uLens-Single"),  # so do single and binary lenses
    ({"SLSN-I": 0.35, "SNII": 0.25, "ILOT": 0.4}, "SLSN-I")])
def test_the_category_is_decided_before_the_type(said, answer):
    p = np.array([[said.get(c, 0.0) for c in M.OUT]])
    assert M.decide(p).tolist() == [answer]
    assert M.by_category(p).sum() == pytest.approx(1) and M.CATEGORY[answer] in M.CATEGORIES


def test_every_class_belongs_to_one_category():
    assert set(M.CATEGORY) == set(M.OUT) and len(M.CATEGORIES) == len(M.OUT) - 6
    assert {c for c in M.OUT if M.CATEGORY[c] == "Supernova"} == set(S.SUPERNOVA) == set(M.SUPERNOVA)
    assert set(S.TRANSIENT) == set(M.TRANSIENT) and set(M.SUPERNOVA) < set(M.TRANSIENT)


def test_confidence_sets_are_the_shortest_that_hold_the_level():
    p = np.zeros(len(M.OUT))
    p[[M.OUT.index(c) for c in ("SNIa", "SNII", "AGN", "RRL")]] = 0.5, 0.3, 0.17, 0.03
    assert M.confidence_set(p) == ["Transient", "AGN"]
    assert M.confidence_set(p, 0.75) == ["Transient"] and M.confidence_set(p, 0.99) == ["Transient", "AGN", "RRL"]


def test_agn_weights_balance_the_two_sides_and_matched_objects():
    agn = np.array([1] * 90 + [0] * 30, bool)
    faint = np.array([1] * 10 + [0] * 110, bool)
    typed = np.array([0] * 90 + [1] * 5 + [0] * 25, bool)
    w = F.agn_weights(agn, faint, typed)
    assert w[agn].sum() == pytest.approx(w[~agn].sum()) and w[faint].sum() == pytest.approx(w[agn & ~faint].sum())
    assert w[typed].sum() == pytest.approx(0.3 * w[~agn].sum()) and w.mean() == pytest.approx(1)


# ---------- trees without LightGBM ----------

@pytest.mark.parametrize("classes", [1, 3])
def test_exported_trees_match_lightgbm_exactly(classes):
    lgb = pytest.importorskip("lightgbm")
    r = np.random.default_rng(1)
    x = r.normal(size=(3000, 6))
    x[r.uniform(size=x.shape) < 0.2] = np.nan
    x[:, 5] = r.normal(size=3000)  # one column that was never missing in training
    y = (np.nan_to_num(x[:, 0]) + np.nan_to_num(x[:, 1], nan=1.0) * x[:, 5] > 0.3).astype(int)
    y = y + (classes > 1) * (np.nan_to_num(x[:, 2]) > 0.5)
    par = dict(F.BINARY, seed=1, num_threads=1, **({} if classes == 1 else dict(objective="multiclass", num_class=3)))
    b = lgb.train(par, lgb.Dataset(x, y), 25)
    test = r.normal(size=(2000, 6))
    test[r.uniform(size=test.shape) < 0.3] = np.nan
    raw = trees.predict(F.export(b), test, classes)
    np.testing.assert_allclose(raw, b.predict(test, raw_score=True, num_threads=1), atol=1e-9)
    p = trees.sigmoid(raw) if classes == 1 else trees.softmax(raw)
    np.testing.assert_allclose(p, b.predict(test, num_threads=1), atol=1e-9)


# ---------- one file, one object ----------

@pytest.fixture(scope="module")
def fitted():
    """A stage fitted on toy objects: every domain differs in a few alert-packet quantities."""
    pytest.importorskip("lightgbm")
    r = np.random.default_rng(0)
    n = 1500
    kind = r.choice(["static", "agn", "typed", "weak", "RRL", "EB", "other"], n)
    x = pd.DataFrame(r.normal(size=(n, len(M.PHOTOMETRY))), columns=list(M.PHOTOMETRY))
    for i, k in enumerate(("static", "agn", "typed", "weak", "RRL", "EB", "other")):
        x.loc[kind == k, "snr_med"] += 2 * i
    x["frac_neg"] = np.where(np.isin(kind, ["agn", "RRL", "EB"]), 0.4, 0.0)
    x["pos_span"], x["episodes_pos"], x["minor_sign"] = 5.0, 1, 0.0
    x.index = [str(i) for i in range(n)]
    labels = pd.DataFrame(dict(domain=pd.Series(kind).map(dict(static="static", agn="agn", typed="transient", RRL="variable", EB="variable", other="variable")).values,
                               cls=pd.Series(kind).map(dict(agn="AGN", typed="SNIa", RRL="RRL", EB="EB", other="other")).values,
                               weak_transient=kind == "weak", dev=r.uniform(size=n) < 0.05), index=x.index)
    gaia = pd.DataFrame({c: r.normal(size=n) for c in A.GAIA_COLUMNS}, index=x.index)
    gaia["sep"] = np.where(r.uniform(size=n) < 0.5, 0.2, np.nan)
    gaia[["parallax_error", "pmra_error", "pmdec_error"]] = 1.0
    net = r.dirichlet(np.ones(20), n)
    folds = r.integers(0, 5, n)
    return A, F.fit(x, gaia, labels, net, folds, threads=1), x, gaia, net, labels, folds


BLANK = {c: None for c in (*A.GAIA_COLUMNS, A.GAIA_TYPE)}


def alerts(n=8, **extra):
    r = np.random.default_rng(2)
    flux = 900 + 200 * r.normal(size=n)
    rows = pd.DataFrame({"r:midpointMjdTai": 61000 + np.arange(n) * 3.0, "r:band": list("grizgriz")[:n], "r:psfFlux": flux, "r:psfFluxErr": 100.0,
                         "r:scienceFlux": flux + 500, "r:templateFlux": 500.0, "r:apFlux": flux, "r:reliability": 0.9, "r:isDipole": False,
                         "r:extendedness": 0.1, "r:psfChi2": 50.0, "r:psfNdata": 45, "r:ixx": 0.2, "r:iyy": 0.2, "r:ixxPSF": 0.2, "r:iyyPSF": 0.2,
                         "r:ra": 10.0, "r:dec": -30.0, "r:raErr": 1e-5, "r:decErr": 1e-5})
    return rows.assign(**extra).to_dict("records")


def test_a_saved_stage_gives_the_same_answers(fitted, tmp_path):
    A, model, x, gaia, net, *_ = fitted
    a = A.PhysicsStage(model)
    a.save(tmp_path / "stage.json.gz")
    b = A.PhysicsStage.load(tmp_path / "stage.json.gz")
    p = a.table(net, x, gaia)
    np.testing.assert_array_equal(p, b.table(net, x, gaia))
    np.testing.assert_allclose(p.sum(1), 1)
    with pytest.raises(ValueError):
        A.PhysicsStage({**model, "version": "other"})


def test_one_object_is_scored_from_live_inputs(fitted):
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    net = {c: 0.05 for c in M.LIVE}
    r = s.score(net, alerts())
    assert r["category"] in M.CATEGORIES and sum(r["probabilities"].values()) == pytest.approx(1)
    moving = {**BLANK, **dict(sep=0.1, parallax=5.0, parallax_error=0.1, pmra=50.0, pmra_error=0.1, pmdec=1.0, pmdec_error=0.1)}
    r = s.score(net, alerts(), moving)
    assert all(r["probabilities"][c] == 0 for c in M.TRANSIENT + ("AGN",)) and r["facts"]["gaia"]["in_milky_way"]


def test_the_stage_steps_aside_when_there_is_too_little(fitted):
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    net = {c: 0.05 for c in M.LIVE}
    assert s.score(net, alerts(2)) is None and s.score(net, []) is None
    assert s.score({"Flat": 1.0}, alerts()) is None
    with pytest.raises(ValueError, match="Ask Fink again"):  # a failed request is not a quiet object
        s.score(net, None)


def test_columns_that_rubin_never_measured_may_be_absent(fitted):
    """Fink leaves out a column that is empty in every row, instead of sending nulls."""
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    net = {c: 0.05 for c in M.LIVE}
    gone = {"r:" + c for c in A.MAY_BE_ABSENT}
    absent = [{k: v for k, v in r.items() if k not in gone} for r in alerts()]
    assert len(absent[0]) == len(alerts()[0]) - 3
    assert s.score(net, absent) == s.score(net, alerts(**{c: None for c in gone})) != s.score(net, alerts())


@pytest.mark.parametrize("n, band", [(3, "g"), (3, None), (4, None), (5, "r")])
def test_short_light_curves_are_scored(fitted, n, band):
    A, model, *_ = fitted
    rows = [{**r, "r:band": band or r["r:band"]} for r in alerts(n)]
    r = A.PhysicsStage(model).score({c: 0.05 for c in M.LIVE}, rows)
    assert r["category"] in M.CATEGORIES and sum(r["probabilities"].values()) == pytest.approx(1)


def test_host_columns_in_the_rows_are_ignored(fitted):
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    net = {c: 0.05 for c in M.LIVE}
    with_host = alerts(**{"f:xm_legacydr8_zphot": 0.4, "f:xm_legacydr8_pstar": 0.0, "f:xm_tns_fullname": "AT 2026abc"})
    assert s.score(net, alerts()) == s.score(net, with_host)


def test_wrong_wiring_raises_an_error(fitted):
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    net = {c: 0.05 for c in M.LIVE}
    own = s.score(net, alerts())["probabilities"]
    for live in (own, {k: v for k, v in net.items() if k != "AGN"}, {**net, "AGN": None}, {**net, "AGN": float("nan")}):
        with pytest.raises(ValueError):
            s.score(live, alerts())
    with pytest.raises(TypeError):
        s.score("{}", alerts())
    with pytest.raises(ValueError, match="apFlux"):
        s.score(net, [{k: v for k, v in r.items() if k != "r:apFlux"} for r in alerts()])
    with pytest.raises(ValueError, match="parallax_error"):
        s.score(net, alerts(), dict(sep=0.1, parallax_mas=1.0, plx_snr=9.0))


def test_flags_and_numbers_may_arrive_as_text(fitted):
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    net = {c: 0.05 for c in M.LIVE}
    good = s.score(net, alerts(**{"r:isDipole": True}))
    assert good != s.score(net, alerts())
    assert good == s.score(net, alerts(**{"r:isDipole": "true"})) == s.score(net, alerts(**{"r:isDipole": 1}))
    text = [{k: str(v) if isinstance(v, float) else v for k, v in r.items()} for r in alerts()]
    assert s.score(net, text) == s.score(net, alerts())
    assert s.score(net, alerts(), BLANK) == s.score(net, alerts(), {**BLANK, "parallax": ""}) == s.score(net, alerts())


def test_glint_rows_are_dropped_as_in_training(fitted):
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    net = {c: 0.05 for c in M.LIVE}
    rows = [{**r, "r:glint_trail": False} for r in alerts()]
    glint = {**rows[0], "r:psfFlux": 9e5, "r:glint_trail": True}
    assert s.score(net, rows + [glint]) == s.score(net, alerts())


def test_the_stated_probability_belongs_to_the_category(fitted):
    A, model, *_ = fitted
    s = A.PhysicsStage(model)
    for net in ({c: 0.05 for c in M.LIVE}, {**{c: 0.001 for c in M.LIVE}, "SNIa": 0.5, "SNII": 0.481}):
        r = s.score(net, alerts())
        members = [c for c in M.OUT if M.CATEGORY[c] == r["category"]]
        assert r["category_prob"] == pytest.approx(sum(r["probabilities"][c] for c in members))
        assert r["best_guess"] == (max(members, key=r["probabilities"].get) if len(members) > 1 else None)


def test_facts_are_plain_measurements(fitted):
    A, model, *_ = fitted
    s, net = A.PhysicsStage(model), {c: 0.05 for c in M.LIVE}
    f = s.score(net, alerts(), {**STAR, "sep": 0.31})["facts"]
    assert (f["detections"], f["nights"], f["days"], f["share_brighter"], f["share_fainter"]) == (8, 8, 21.0, 0.875, 0.0)  # one point is below 5 sigma
    assert f["gaia"]["motion_mas_yr"] == pytest.approx(np.hypot(60, 20), abs=1e-3) and f["gaia"]["parallax_sigma"] == pytest.approx(40)
    assert f["gaia"]["matched"] and f["gaia"]["in_milky_way"] and f["gaia"]["sep_arcsec"] == 0.31
    far = s.score(net, alerts(), {**STAR, "sep": 1.4})["facts"]["gaia"]
    assert far["sep_arcsec"] == 1.4 and not far["matched"] and not far["in_milky_way"]
    assert s.score(net, alerts())["facts"]["gaia"] is None
    both = s.score(net, alerts(**{"r:psfFlux": [900, -900] * 4}))["facts"]
    assert both["both_signs"] and both["share_brighter"] == both["share_fainter"] == 0.5
    json.dumps(s.score(net, alerts(3), {**BLANK, "sep": 0.2}), allow_nan=False)  # what is unknown is null, not NaN


def light_curve(flux, science=0.0, template=0.0, **extra):
    n = len(flux)
    rows = pd.DataFrame({"r:midpointMjdTai": 61000 + np.arange(n) * 3.0, "r:band": list("griz" * n)[:n], "r:psfFlux": np.asarray(flux, float), "r:psfFluxErr": 150.0,
                         "r:scienceFlux": science + np.asarray(flux, float), "r:templateFlux": template, "r:apFlux": np.asarray(flux, float), "r:reliability": 0.95,
                         "r:isDipole": False, "r:extendedness": 0.0, "r:psfChi2": 1700.0, "r:psfNdata": 1681, "r:ixx": 0.2, "r:iyy": 0.2, "r:ixxPSF": 0.2, "r:iyyPSF": 0.2})
    return rows.assign(**extra).to_dict("records")


STAR = dict(sep=0.2, parallax=4.0, parallax_error=0.1, pmra=60.0, pmra_error=0.1, pmdec=-20.0, pmdec_error=0.1, phot_g_mean_mag=17.5, bp_rp=1.6,
            classprob_dsc_combmod_quasar=0.0, classprob_dsc_combmod_galaxy=0.0, ruwe=1.0, phot_g_n_obs=400, phot_g_mean_flux_over_error=4000.0,
            phot_variable_best_class=None)
QUASAR = dict(STAR, parallax=0.0, pmra=0.0, pmdec=0.0, phot_g_mean_mag=20.0, bp_rp=0.6, classprob_dsc_combmod_quasar=1.0)
RISING = light_curve(6000 * np.exp(-0.5 * ((np.arange(12) - 5) / 3.0) ** 2) + 900)
SHIFTED = light_curve(150 * np.array([7.8, 5.0, -7.0, 4.8, -5.2, 5.5, 5.1, -6.0, 5.3, 4.9]), science=4e5, template=4e5,
                      **{"r:isDipole": True, "r:reliability": 0.32, "r:extendedness": 0.63})  # a star that moved since the template
WAVERING = light_curve(1500 * np.sin(np.arange(20) / 2.0), science=2e4, template=2e4)


def shipped():
    return A.PhysicsStage.load()


SAYS_SNIA = {**{c: 0.02 for c in M.LIVE}, "SNIa": 0.62}


@pytest.mark.parametrize("rows, gaia, category, guess, probability, answers", [
    (RISING, None, "Supernova", "SNIa", 0.5951968, 6),
    (SHIFTED, STAR, "Residual", None, 0.5711073, 2),
    (WAVERING, QUASAR, "AGN", None, 0.8614573, 4)])  # version 3 moves the residual share of a known quasar to AGN
def test_the_shipped_model_gives_known_answers(rows, gaia, category, guess, probability, answers):
    """The live model says SNIa three times and is right once. Change these numbers only together with the model file."""
    r = shipped().score(SAYS_SNIA, rows, gaia)
    assert (r["category"], r["best_guess"], r["set_95"][0], len(r["set_95"])) == (category, guess, "Transient" if guess else category, answers)
    assert r["probabilities"][guess or category] == pytest.approx(probability, abs=1e-6)


@pytest.mark.parametrize("listed, name", M.LISTED.items())
def test_a_star_type_listed_by_gaia_names_the_answer_but_not_the_probabilities(listed, name):
    before, r = (shipped().score(SAYS_SNIA, SHIFTED, {**STAR, "phot_variable_best_class": t}) for t in (None, listed))
    assert r["category"] == r["facts"]["gaia"]["listed_type"] == name and r["category_source"] == "gaia_dr4"
    assert before["facts"]["gaia"]["listed_type"] is None and before["category_source"] == "model"
    assert r["probabilities"] == before["probabilities"] and r["set_95"] == before["set_95"]
    assert r["category_prob"] == pytest.approx(before["probabilities"][name])  # the model's own view, however low


@pytest.mark.parametrize("listed, note", [("CV", "cataclysmic variable"), ("DSCT|SXPHE", "Delta-Scuti"), ("CEP", "Cepheid")])
def test_other_star_types_in_gaia_are_a_note_and_change_nothing(listed, note):
    """Cataclysmic variables are not all dwarf novae. For the other two there are too few stars to check the name."""
    before, r = (shipped().score(SAYS_SNIA, SHIFTED, {**STAR, "phot_variable_best_class": t}) for t in (None, listed))
    assert r["facts"]["gaia"].pop("listed_type") == note and before["facts"]["gaia"].pop("listed_type") is None
    assert r == before and r["category_source"] == "model"


@pytest.mark.parametrize("over", [{"phot_variable_best_class": "AGN"}, {"phot_variable_best_class": "SOLARLIKE"}, {"phot_variable_best_class": "RR", "sep": 0.71}])
def test_other_listed_types_and_neighbours_change_nothing(over):
    """A supernova can go off in a listed AGN, and a type belongs only to the matched star."""
    a, b = (shipped().score(SAYS_SNIA, RISING, {**QUASAR, **over, "phot_variable_best_class": t}) for t in (None, over["phot_variable_best_class"]))
    assert a == b and b["facts"]["gaia"]["listed_type"] is None


def test_a_known_quasar_is_never_a_residual():
    r, unsure, star, far = (shipped().score(SAYS_SNIA, SHIFTED, g)["probabilities"] for g in (
        QUASAR, {**QUASAR, "classprob_dsc_combmod_quasar": 0.9}, {**STAR, "classprob_dsc_combmod_quasar": 1.0}, {**QUASAR, "sep": 0.71}))
    assert r["Residual"] == 0 < min(unsure["Residual"], star["Residual"], far["Residual"]) and star["AGN"] == 0
    p = np.full((1, len(M.OUT)), 1 / len(M.OUT))
    q = M.keep_quasars(p, gaia(["a"], classprob_dsc_combmod_quasar=1.0))
    assert q[0, M.OUT.index("AGN")] == pytest.approx(2 / len(M.OUT)) and q.sum() == pytest.approx(1)
    np.testing.assert_array_equal(q[0, :11], p[0, :11])  # a supernova in a quasar host stays possible


def test_height_above_the_disc_in_kpc():
    pole, centre = (192.85948, 27.12825), (266.40500, -28.93617)
    assert M.disc_height(15.5, *pole) == pytest.approx(1.0) and M.disc_height(20.5, *pole) == pytest.approx(10.0)  # 5.5 mag at 10 pc
    assert M.disc_height(20.5, *centre) < 0.01


SAYS_NOVA = {**{c: 0.0 for c in M.LIVE}, "Dwarf-Nova": 1.0}
HIGH, LOW = (150.0, 2.2), (266.4, -28.9)


def test_the_height_of_a_dwarf_nova_is_a_note_and_never_changes_the_answer():
    burst = light_curve([90, 60, 9000, 80, -40, 70, 30, -60], template=300.0, science=300.0)
    burst[2]["r:scienceFlux"] = 9300.0
    free, low, high = (shipped().score(SAYS_NOVA, burst, None, where) for where in (None, LOW, HIGH))
    kpc = [r["facts"].pop("dwarf_nova_height_kpc") for r in (free, low, high)]
    assert free == low == high and high["category"] == "Dwarf-Nova"
    assert kpc[0] is None and kpc[1] < 0.1 and kpc[2] == pytest.approx(M.disc_height(31.4 - 2.5 * np.log10(9300), *HIGH), abs=0.01)
    near = shipped().score(SAYS_NOVA, burst, {**BLANK, "sep": 0.2}, HIGH)
    assert near["facts"]["dwarf_nova_height_kpc"] is None  # Gaia sees the star, so its brightness is no puzzle


def test_a_source_that_only_fades_says_nothing_about_the_height():
    """The reference image can hold the outburst. All differences are then negative, and their size is not the peak."""
    faded = light_curve([-900, -950, -870, -910, -940, -890, -920, -900], template=1000.0, science=90.0)
    free, high = (shipped().score(SAYS_NOVA, faded, None, where) for where in (None, HIGH))
    assert free == high and high["facts"]["share_fainter"] == 1 and high["facts"]["dwarf_nova_height_kpc"] is None
    assert high["category"] == "Dwarf-Nova"


def test_the_report_judges_the_answers_that_the_broker_gives():
    listed = {**STAR, "phot_variable_best_class": "RR"}
    r = shipped().score(SAYS_SNIA, SHIFTED, listed)
    p = np.array([[r["probabilities"][c] for c in M.OUT]])
    _, called, from_catalog = M.final(p, pd.DataFrame([listed]))
    assert (M.CATEGORY[called[0]], bool(from_catalog[0])) == (r["category"], True)


def test_the_final_report_splits_labels_that_come_from_gaia():
    from experimental.rubin_dr4.final_report import report
    ix = list("abcde")
    p = np.zeros((5, len(M.OUT)))
    p[:, M.OUT.index("EB")] = 1.0
    g = gaia(ix, sep=[0.1, 0.1, 0.1, np.nan, 0.1])
    g["phot_variable_best_class"] = ["RR", "RR", None, None, "RR"]
    labels = pd.DataFrame(dict(domain="variable", cls="RRL", source=["gaia_dr4_var", "vsx", "vsx", "vsx", "vsx"], cell=ix,
                               dev=[False, False, False, False, True], weak_transient=False), index=ix)
    r = report(p, g, labels)
    assert (r["objects"], r["with_a_label"], r["labels_from_gaia"], r["answers_from_the_catalog"]) == (5, 4, 1, 3)
    rate = {k: (v["learned"]["rate"], v["final"]["rate"], v["final"]["n"]) for k, v in r["classes"]["RRL"].items()}
    assert rate == {"label from Gaia": (0, 1, 1), "label from elsewhere": (0, pytest.approx(1 / 3), 3), "label from elsewhere, no Gaia match": (0, 0, 1)}


def test_the_evaluated_part_does_not_see_the_listed_type(fitted):
    """Most reference labels are Gaia types. An evaluation that used them as input would always pass."""
    A, model, x, gaia, net, *_ = fitted
    s = A.PhysicsStage(model)
    np.testing.assert_array_equal(s.table(net, x, gaia), s.table(net, x, gaia.assign(phot_variable_best_class="RR")))


def test_a_missing_value_is_not_a_zero():
    blank, zero = ([{**r, "r:extendedness": v, "r:ixx": v, "r:iyy": v} for r in SHIFTED] for v in (None, 0.0))
    assert shipped().score(SAYS_SNIA, blank) != shipped().score(SAYS_SNIA, zero)


def test_physics_is_weighed_by_answers_on_unseen_sky():
    """With features that mean nothing the trees still learn their own training rows by heart. The live score must win."""
    pytest.importorskip("lightgbm")
    r, n = np.random.default_rng(3), 900
    x = pd.DataFrame(r.normal(size=(n, len(M.PHOTOMETRY))), columns=list(M.PHOTOMETRY)).assign(pos_span=5.0, episodes_pos=1, minor_sign=0.0)
    kind = r.choice(["static", "agn", "transient", "variable"], n)
    labels = pd.DataFrame(dict(domain=kind, cls=pd.Series(kind).map(dict(agn="AGN", transient="SNIa", variable="RRL")), weak_transient=False, dev=False))
    gaia = pd.DataFrame(r.normal(size=(n, len(A.GAIA_COLUMNS))), columns=A.GAIA_COLUMNS).assign(sep=0.2, parallax_error=1.0, pmra_error=1.0, pmdec_error=1.0)
    live = r.dirichlet(np.ones(20), n)
    live[kind == "agn", M.LIVE.index("AGN")] += 0.3
    trees, score, _ = F.fit(x, gaia, labels, live / live.sum(1, keepdims=True), r.integers(0, 5, n), threads=1)["blend"]
    assert trees < 2 < score  # near 0, against about 5 when the trees judge their own training rows


# ---------- judging on unseen sky ----------

def test_labels_of_the_judged_sky_cannot_change_its_answers(fitted):
    from experimental.rubin_dr4 import evaluate as E

    *_, x, gaia, net, labels, folds = fitted
    rows, p = E.held_out(x, gaia, labels, net, folds, 2, threads=1)
    assert set(rows) == set(np.flatnonzero(folds == 2))
    wrong = labels.copy()
    wrong.loc[folds == 2, ["domain", "cls", "weak_transient"]] = "agn", "AGN", False
    np.testing.assert_array_equal(p, E.held_out(x, gaia, wrong, net, folds, 2, threads=1)[1])


def test_blind_answers_use_nothing_from_gaia(fitted):
    from experimental.rubin_dr4 import evaluate as E

    *_, x, gaia, net, labels, folds = fitted
    rows, p = E.held_out(x, gaia, labels, net, folds, 2, threads=1, blind=True)
    assert not np.allclose(p, E.held_out(x, gaia, labels, net, folds, 2, threads=1)[1])
    unmatched = gaia.copy()
    unmatched.loc[folds == 2, "sep"] = np.nan
    np.testing.assert_array_equal(p, E.held_out(x, unmatched, labels, net, folds, 2, threads=1)[1])


def test_one_sky_cell_is_never_split_between_fitting_and_judging():
    from experimental.rubin_dr4.evaluate import sky_folds

    cell = pd.Series(np.random.default_rng(0).integers(0, 40, 900)).astype(str)
    f = pd.Series(sky_folds(cell))
    assert f.nunique() == 5 and (f.groupby(cell).nunique() == 1).all()


def test_sets_count_all_transient_classes_as_one_answer():
    from experimental.rubin_dr4.evaluate import set_quality

    sets = pd.Series([["SNIa", "SNII", "AGN"], ["AGN"], ["Transient"], ["RRL"], [], ["AGN", "RRL", "EB"]])
    q = set_quality(sets, pd.Series(["Transient", "Transient", "Transient", "EB", "AGN", None]), pd.Series(list("abcabc")))
    assert q["holds_truth"]["Transient"]["rate"] == pytest.approx(2 / 3) and q["holds_truth"]["Variable star"]["rate"] == 0
    assert q["mean_size"] == pytest.approx((2 + 1 + 1 + 1 + 3) / 5)  # every object with a set, also those without a label


def test_set_quality_resamples_sky_cells():
    from experimental.rubin_dr4.evaluate import set_quality

    hit, cell = np.random.default_rng(0).uniform(size=200) < 0.8, pd.Series(np.repeat([f"c{i}" for i in range(20)], 10))
    q = set_quality(pd.Series([["AGN"] if v else ["RRL"] for v in hit]), pd.Series(["AGN"] * 200), cell)["holds_truth"]["AGN"]
    lo, hi = q["interval_95"]
    assert lo < q["rate"] < hi and hi - lo < 0.2


def test_differences_count_an_improvement_as_positive():
    from experimental.rubin_dr4.evaluate import differences

    kinds = ["agn"] * 10 + ["variable"] * 10 + ["transient"] * 10 + [None] * 10
    labels = pd.DataFrame(dict(domain=kinds, cls=["AGN"] * 10 + ["RRL"] * 5 + ["EB"] * 5 + ["SNIa"] * 10 + [None] * 10,
                               weak_transient=[False] * 30 + [True] * 10, dev=False, cell=[f"c{i % 5}" for i in range(40)]))
    site = pd.Series(["SNIa"] * 10 + ["RRL"] * 10 + ["SNII"] * 20)
    stage = pd.Series(["AGN"] * 10 + ["Residual"] * 5 + ["EB"] * 5 + ["SNIa"] * 10 + ["Residual"] * 10)
    d = differences(site, site, stage, labels)
    assert {k: v["points"] for k, v in d.items()} == {
        "AGN found": 100, "AGN called transients": -100, "RRL found": -100, "EB found": 100, "confirmed transients kept": 0,
        "reported transients kept": -100, "reported transients kept, both sides vote as a family": -100}
    assert (d["AGN found"]["site"], d["AGN found"]["stage"]) == (0, 100)


def test_supernova_calls_are_judged_as_one_category():
    from experimental.rubin_dr4.evaluate import supernova_calls

    labels = pd.DataFrame(dict(domain=["transient"] * 3 + [None, "agn", "static", "variable", None], cls=["SNIa", "SNII", "TDE", None, "AGN", "static", "RRL", None],
                               weak_transient=[False] * 3 + [True] + [False] * 4, cell=list("abcdabcd")))
    r = supernova_calls(pd.Series(["SNII", "AGN", "SNIa", "SLSN-I", "SNIa", "SNIax", "RRL", "SNIa"]), labels)  # the type may be wrong, the category counts
    assert (r["calls"], r["calls_with_a_known_answer"]) == (6, 5)
    assert (r["confirmed_supernovae_found"]["rate"], r["confirmed_supernovae_found"]["n"], r["reported_transients_found"]["rate"]) == (0.5, 2, 1.0)
    assert {k: v["rate"] for k, v in r["of_these"].items()} == {"real transient": 0.6, "AGN": 0.2, "unchanged star": 0.2, "variable star": 0.0}


def test_only_real_transients_count_as_transients():
    from experimental.rubin_dr4.evaluate import truth

    labels = pd.DataFrame(dict(domain=["static", "agn", "variable", "variable", "transient", None, None], cls=["static", "AGN", "RRL", "other", "SNIa", None, None],
                               weak_transient=[False] * 5 + [True, False], dev=False))
    assert truth(labels).fillna("-").tolist() == ["Residual", "AGN", "RRL", "Other star", "Transient", "Transient", "-"]
    assert truth(labels.assign(dev=True)).dropna().tolist() == ["Residual", "Transient", "Transient"]


def test_difference_resamples_whole_cells():
    from experimental.rubin_dr4.evaluate import difference

    cells = pd.Series(["a"] * 50 + ["b"] * 50)
    before = pd.Series([False] * 100)
    d = difference(before, pd.Series([True] * 50 + [False] * 50), cells)
    assert d["points"] == 50 and d["interval"] == [0, 100]  # one cell gained everything, so the gain is uncertain
    assert difference(before, before, cells)["interval"] == [0, 0]


def test_more_stars_teach_only_the_ranking_of_variables(fitted):
    from experimental.rubin_dr4 import fit as F
    A, model, x, gaia, net, labels, folds = fitted
    pick = labels.cls.isin(["RRL", "EB"]).to_numpy()
    more = dict(features=x[pick].rename(index=lambda i: "new" + i), gaia=gaia[pick].rename(index=lambda i: "new" + i),
                labels=labels[pick].rename(index=lambda i: "new" + i))
    again = F.fit(x, gaia, labels, net, folds, threads=1, more=more)
    assert again["static"] == model["static"] and again["agn"] == model["agn"] and again["blend"] == model["blend"]
    assert again["rows"]["rank"] == model["rows"]["rank"] + pick.sum() and again["rank"] != model["rank"]
