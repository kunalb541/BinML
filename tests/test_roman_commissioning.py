"""Real Roman commissioning catalogs -> light curves (offline: the catalogs here are made up)."""
from __future__ import annotations

import io

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
import pyarrow.parquet as pq  # noqa: E402

from broker.ingest import BulgeReplayIngestor  # noqa: E402
from broker.ingest import roman_commissioning as rc  # noqa: E402

RA0, DEC0, N = 268.5, -28.7, 400
VISITS = [("F146", f"2026-09-29T20:{m:02d}:00.000") for m in range(0, 50, 5)] + [("F087", "2026-09-30T02:00:00.000")]


def catalog(band, start, seed, *, shift=0.0, scale=1.0, bright=1.0, target_ra=268.46):
    """One exposure of the same N stars, reordered, optionally offset, rescaled, with star 0 brighter."""
    sky, rng = np.random.default_rng(1), np.random.default_rng(100 + seed)
    grid = np.stack(np.meshgrid(np.arange(20), np.arange(20)), -1).reshape(-1, 2) * 3.0 + sky.uniform(-1, 1, (N, 2))
    flux = 10 ** ((31.4 - sky.uniform(17.1, 18.9, N)) / 2.5) * scale * rng.normal(1, 0.01, N)
    flux[0] *= bright
    xy = grid + shift + rng.normal(0, 0.003, (N, 2))
    order = rng.permutation(N)
    table = pa.table({
        "ra_psf": (RA0 + xy[:, 0] / 3600 / np.cos(np.radians(DEC0)))[order], "dec_psf": (DEC0 + xy[:, 1] / 3600)[order],
        "psf_flux": flux[order].astype("f4"), "psf_flux_err": (flux * 1e-3)[order].astype("f4"),
        "psf_flags": np.zeros(N, "i4"), "nn_distance": np.full(N, 2.0, "f4"),
    }).replace_schema_metadata({
        "roman.meta.exposure.start_time": start, "roman.meta.exposure.end_time": start[:17] + "30.000",
        "roman.meta.instrument.optical_element": band,
        "roman.meta.pointing.target_ra": str(target_ra), "roman.meta.pointing.target_dec": "-28.65"})
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def test_match_agrees_with_brute_force():
    rng = np.random.default_rng(3)
    ref, xy = rng.uniform(-5, 5, (500, 2)), rng.uniform(-5, 5, (900, 2))
    d = np.hypot(*(ref[:, None] - xy[None]).transpose(2, 0, 1))
    want = np.where(d.min(1) < 0.4, d.argmin(1), -1)
    assert (want >= 0).any() and (want < 0).any()
    np.testing.assert_array_equal(rc._match(ref, xy, 0.4), want)
    assert (rc._match(ref, np.empty((0, 2)), 0.4) == -1).all()


def test_light_curves_remove_pointing_and_flux_scale_but_keep_a_real_change():
    exps = [rc.read_catalog(catalog(b, t, i, shift=0.1 * (i % 3), scale=1 + 0.05 * (i % 2), bright=2.0 if i == 4 else 1.0))
            for i, (b, t) in enumerate(VISITS)]
    lc = rc.build_light_curves(exps[::-1])                       # order of arrival does not matter
    assert lc["mag"].shape == (11, N) and np.isfinite(lc["mag"]).all()
    assert (np.diff(lc["mjd"]) > 0).all()
    assert lc["mjd"][0] == pytest.approx(61312 + (20 * 3600 + 15) / 86400, abs=1e-8)   # mid-exposure
    dm = lc["mag"][:10] - lc["base"]
    star = np.argmin(dm[4])
    assert dm[4, star] == pytest.approx(-2.5 * np.log10(2), abs=0.05)
    assert np.abs(np.delete(dm, star, axis=1)).max() < 0.08
    assert np.median(lc["err"]) > 5e-3                           # measured scatter, not the quoted 0.001


def test_flagged_and_negative_sources_are_dropped():
    t = pq.read_table(io.BytesIO(catalog(*VISITS[0], 0)))
    flags, flux = np.zeros(N, "i4"), t["psf_flux"].to_numpy().copy()
    flags[:10], flux[10:15], flux[15] = 1, -5.0, np.nan
    meta = t.schema.metadata
    t = t.set_column(4, "psf_flags", pa.array(flags)).set_column(2, "psf_flux", pa.array(flux)).replace_schema_metadata(meta)
    buf = io.BytesIO()
    pq.write_table(t, buf)
    assert len(rc.read_catalog(buf.getvalue())["psf_flux"]) == N - 16


def _serve(monkeypatch, bad_pointing=False):
    names = {}
    for i, (b, t) in enumerate(VISITS):
        names[f"{rc.VISIT_PREFIX}001002{1 + 6 * i:03d}_0001_wfi01_{b.lower()}_cat.parquet"] = catalog(
            b, t, i, target_ra=267.0 if bad_pointing and i == 2 else 268.46)
    noise = [f"{rc.VISIT_PREFIX}001002002_0001_wfi01_f146_cat.parquet",     # another field
             f"{rc.VISIT_PREFIX}001002001_0001_wfi02_f146_cat.parquet",     # another detector
             f"{rc.VISIT_PREFIX}001002001_0001_wfi01_f062_cat.parquet",     # a band BinML does not read
             f"{rc.VISIT_PREFIX}001002001_0001_wfi01_f146_segm.asdf"]
    calls = []

    def get(url):
        calls.append(url)
        key = url[len(rc.MAST_BUCKET_URL):]
        if not key.startswith("?"):
            return names[key]
        page = list(names)[:5] if "continuation-token" not in key else list(names)[5:] + noise
        more = "" if "continuation-token" in key else "<NextContinuationToken>t</NextContinuationToken>"
        body = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in page)
        return f'<R xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{body}{more}</R>'.encode()

    monkeypatch.setattr(rc, "_get", get)
    return names, calls


def test_replay_source_serves_real_stars_and_caches(monkeypatch, tmp_path):
    names, calls = _serve(monkeypatch)
    assert rc.list_catalogs(1, 1) == list(names)
    cache = str(tmp_path / "replay.parquet")
    ing = BulgeReplayIngestor("commissioning", n_events=25, seed=5, cache_path=cache)
    assert ing.n_monitored == 25 and ing.season_start_mjd == rc.START_MJD
    chunks = ing.fetch_window(0.0, 2.0)
    assert len(chunks) == 25 and ing.fetch_window(2.0, 4.0) == []
    for c in chunks:
        assert c.sim_truth is None and c.oid.startswith("ROMAN-1054-")
        assert {b: len(v[0]) for b, v in c.bands.items()} == {"F146": 10, "F087": 1}
        assert c.m_base_ref == pytest.approx(np.median(c.bands["F146"][1]), abs=1e-3)
    calls.clear()
    again = BulgeReplayIngestor("commissioning", n_events=25, seed=5, cache_path=cache)
    assert calls == [] and [c.oid for c in again.fetch_window(0.0, 2.0)] == [c.oid for c in chunks]


def test_mixed_pointings_and_bad_arguments_are_refused(monkeypatch, tmp_path):
    _serve(monkeypatch, bad_pointing=True)
    with pytest.raises(RuntimeError, match="pointing"):
        rc.load_light_curves(str(tmp_path / "x.parquet"))
    with pytest.raises(ValueError):
        rc.list_catalogs(7, 1)
