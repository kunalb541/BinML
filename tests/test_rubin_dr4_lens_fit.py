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


def test_the_source_cannot_be_brighter_than_the_reference_image():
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
