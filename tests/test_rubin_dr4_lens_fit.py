"""The physical check for lens candidates: it must accept lenses and refuse what a lens cannot do."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from experimental.rubin_dr4 import lens_fit as F  # noqa: E402

T = np.sort(np.random.default_rng(3).uniform(0, 30, 40))
BAND = np.tile([1, 2, 3, 4], 10)
ERR = np.full(40, 40.0)
NOISE = 40.0 * np.random.default_rng(4).standard_normal(40)


def judge(change, reference, **k):
    f = F.fit(T + 61000, BAND, change + NOISE, ERR, np.full(6, float(reference)))
    return f, bool(F.verdict(pd.DataFrame([f]), **k)[0])


def lens(source, u_0=0.2, t_e=20.0, peak=12.0):
    u2 = u_0 ** 2 + ((T - peak) / t_e) ** 2
    return source * ((u2 + 2) / np.sqrt(u2 * (u2 + 4)) - 1)


def test_a_lens_passes_and_its_shape_is_recovered():
    f, ok = judge(lens(800.0), 1000)
    assert ok
    assert f["u_0"] == pytest.approx(0.2, abs=0.08) and f["t_e"] == pytest.approx(20, rel=0.4)
    assert f["peak_day"] + T[0] == pytest.approx(12, abs=1)


def test_the_source_cannot_be_much_brighter_than_the_reference_image():
    """On blank sky a lens would need a magnification of hundreds. (A moderately faint source is a true degeneracy.)"""
    change = lens(8000.0, u_0=0.6)
    assert judge(change, 10000)[1]
    assert not judge(change, 0)[1]


def test_a_star_that_also_fades_is_refused():
    assert not judge(600.0 * np.sin(2 * np.pi * T / 3.1), 5000)[1]


def test_constant_light_is_not_a_lens():
    assert not judge(np.zeros(40), 1000)[1]


def test_bands_that_change_differently_are_refused():
    assert not judge(lens(3000.0) * np.where(BAND < 3, 1.0, np.linspace(-1, 2, 40)), 4000)[1]


def test_an_outburst_is_refused_only_with_the_full_rule():
    change = np.where(T < 5, 0, 4000 * np.exp(-(T - 5) / 6))
    f, ok = judge(change, 1e5)
    assert not ok and f["outburst"] < f["lens"]


def test_few_points_do_not_crash():
    f = F.fit(T[:4], np.array([2, 2, 3, 3]), np.array([300., 350., 200., 180.]), ERR[:4], np.array([np.nan, np.nan, 900., 900., np.nan, np.nan]))
    assert np.isfinite([f[k] for k in F.NAMES]).all()
    F.verdict(pd.DataFrame([f, f]))


@pytest.fixture
def workers(monkeypatch):
    """The two Modal workers as plain functions, with a recorder in place of the fit. Nothing leaves this computer."""
    import importlib
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    pytest.importorskip("torch")
    plain = SimpleNamespace(function=lambda **_: lambda f: f, local_entrypoint=lambda: lambda f: f)
    monkeypatch.setitem(sys.modules, "modal", MagicMock(App=lambda _name: plain))
    monkeypatch.delitem(sys.modules, "experimental.rubin_dr4.modal_lens_fit", raising=False)
    m = importlib.import_module("experimental.rubin_dr4.modal_lens_fit")
    seen = []

    def record(t, band, diff, err, reference):
        seen.append(float(reference[2]))
        return dict.fromkeys(F.NAMES, 0.0) | dict(n=len(t), bands=1)
    monkeypatch.setattr(F, "fit", record)
    monkeypatch.setattr(m, "score", lambda tokens: {k: np.zeros(len(tokens)) for k in ("base", "full")})
    yield m, seen
    sys.modules.pop("experimental.rubin_dr4.modal_lens_fit", None)


def test_simulated_objects_with_the_same_dates_keep_their_own_reference(workers, monkeypatch):
    m, seen = workers
    from experimental.rubin_dr4 import make_shard, simulate as S
    t = 61000.0 + np.arange(6)
    pointing = S.Pointing(t, np.repeat("r", 6), np.full(6, 10.0), {"r": (60800.0, 60801.0)})
    flux = iter([1000.0, 9000.0])

    def make(_p, _rng):
        before = next(flux)
        return "uLens-Single", lambda x, _b: np.where(x < t[0], before, before + 1e5), {}
    monkeypatch.setattr(S, "load_pointings", lambda _path: (["cell_1_2"], [pointing], np.array([1.0])))
    monkeypatch.setattr(S, "alert_probability", lambda d, *_a: np.ones(len(d)))
    monkeypatch.setattr(S, "make_generator", lambda _label: make)
    monkeypatch.setattr(make_shard, "encode", lambda *_a: None)
    monkeypatch.setattr(pd, "read_parquet", lambda _path: pd.DataFrame(np.zeros((1, 6))))
    rows = m.simulated(("uLens-Single", 2, 0))
    assert [r["n"] for r in rows] == [6, 6] and seen == [1000.0, 9000.0]


def test_a_look_after_30_days_does_not_see_later_reference_images(workers, monkeypatch):
    m, seen = workers
    day = np.r_[0:4, 31:36, 61:71]
    data = pd.DataFrame(dict(diaObjectId=1, midpointMjdTai=61000.0 + day, band="r", psfFlux=500.0 + day, psfFluxErr=10.0,
                             templateFlux=np.repeat([100.0, 900.0, 1300.0], [4, 5, 10])))
    monkeypatch.setattr(pd, "read_parquet", lambda _path: data)
    m.observed(0, 1, (30, 60, 90))
    assert seen == [100.0, 900.0, 1300.0]


GOOD, BAD = 1.0, 1e4


def follow_up(looks: dict) -> dict:
    """The follow-up report. `looks` holds the number of points and the misfit of every flagged simulated object, by class."""
    from experimental.rubin_dr4.lens_fit_report import waiting
    later = lambda n, misfit: {f"{k}_{d}": v for d in (60, 90) for k, v in (("n", n), ("bands", 1), ("lens", misfit))}
    sims = pd.DataFrame([dict(kind=k, patch=f"cell_{i % 4}_1", full=9.0, n=8, **later(*x)) for k, rows in looks.items() for i, x in enumerate(rows)])
    real = pd.DataFrame([dict(id=i, full=i / 100, n=8, **later(8, GOOD)) for i in range(200)])
    return waiting(sims, real, pd.DataFrame(dict(group="agn", cell="c", dev=False), index=range(200)))


def test_objects_without_later_points_count_as_kept():
    looks = [(8, BAD), (12, BAD), (12, GOOD), (8, GOOD)]
    table = follow_up({"uLens-Single": looks, "SNIa": looks})
    for name in ("simulated lenses", "simulated, not lenses"):
        x = table[name]["90 days"]
        assert x["with_later_points"] == 2 and x["protocol"]["kept"] == 3 and x["fit_required_of_all"]["kept"] == 2
    assert table["useful"] == {"at least 80% of the lenses kept": False, "at most half of the others kept": False}


@pytest.mark.parametrize("lenses, others, shown, useful", [
    (2183, 1000, (80.0, 50.0), (False, True)),  # 79.96% of 2,730
    (2184, 1000, (80.0, 50.0), (True, True)),  # exactly 80%
    (2184, 1001, (80.0, 50.0), (True, False)),  # 50.02% of 2,001
])
def test_whole_counts_decide_and_not_the_rounded_percentages(lenses, others, shown, useful):
    looks = lambda kept, n: [(12, GOOD)] * kept + [(12, BAD)] * (n - kept)
    table = follow_up({"uLens-Single": looks(lenses, 2730), "SNIa": looks(others, 2001)})
    rows = [table[name]["90 days"]["protocol"] for name in ("simulated lenses", "simulated, not lenses")]
    assert [(x["kept"], x["n"]) for x in rows] == [(lenses, 2730), (others, 2001)]
    assert tuple(x["percent"] for x in rows) == shown
    assert tuple(table["useful"].values()) == useful
