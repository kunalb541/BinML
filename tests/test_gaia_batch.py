"""Offline TAP tests for the bounded catalog repair pass."""
import asyncio
from urllib.parse import parse_qs

import httpx
import pytest

from broker.catalogs import GAIA_TAP_URL
from broker.gaia_batch import _COLUMNS, query_gaia_batch

SID = 3835945178796313729  # not exactly representable in binary64


def _source(sid=SID, ra=0, dec=0):
    return [sid, ra, dec, 16.402134, 0.59, 0.025291, 0.455, 2.833,
            -1.398, -2.464, 0.99, 0.999, 0, 0, "VARIABLE"]


def _run(coords, payload, status=200):
    requests = []

    def handle(request):
        requests.append(request)
        if isinstance(payload, Exception):
            raise payload
        return httpx.Response(status, json=payload)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await query_gaia_batch(client, coords, timeout_s=6.0)

    results = asyncio.run(run())
    assert len(requests) == 1
    req = requests[0]
    assert req.method == "POST" and str(req.url) == GAIA_TAP_URL
    assert req.extensions["timeout"]["read"] == 6.0
    params = parse_qs(req.content.decode())
    query = params["QUERY"][0]
    assert query.startswith("SELECT TOP 101 source_id, ra, dec, phot_g_mean_mag")
    assert "FROM gaiadr3.gaia_source" in query and params["MAXREC"] == ["101"]
    assert query.count(" OR ") == len(coords) - 1
    assert query.count("CONTAINS(") == len(coords)
    return results


def test_nearest_overlap_order_and_exact_source_ids():
    points = [(359.9999, 0), (42, 0), (0.0006, 0), (359.9999, 0)]
    rows = [_source(SID+1, 0.0006), _source(SID+2, 0.0005),
            _source(str(SID+3), 0.0004), _source()]
    result = _run(points, {"metadata": [{"name": c} for c in _COLUMNS], "data": rows})
    west, empty, east, duplicate = result
    assert west == duplicate
    assert west["raw"] == {"source_id": str(SID), "n_within_radius": 3}
    assert west["sep_arcsec"] == .36 and west["matched"] and west["is_var"]
    assert west["parallax_mas"] == .0253 and west["g_mag"] == 16.402
    assert east["match_name"] == f"Gaia DR3 {SID+1}" and east["sep_arcsec"] == 0
    assert empty == {"catalog": "GAIA_DR3", "matched": False, "status": "ok", "raw": {"count": 0}}


def test_polar_separation_nulls_and_empty_results():
    source = [str(SID), 180, 89.9999] + [None] * 12
    match, = _run([(0, 89.9999)], {"data": [source]})
    assert match["sep_arcsec"] == .72 and match["raw"]["source_id"] == str(SID)
    assert match["mag_g"] is None
    assert all(not r["matched"] and r["status"] == "ok" for r in _run([(0, 0)]*10, {"data": []}))


@pytest.mark.parametrize("payload,status", [
    (httpx.ReadTimeout("timeout"), 200), ({"data": []}, 503), ({"data": []}, 206),
    ({"data": [], "QUERY_STATUS": "OVERFLOW"}, 200), ({"data": [], "overflow": True}, 200),
    ({"data": [], "error": "bad query"}, 200), ({"data": [], "metadata": []}, 200),
    ({"data": [_source(SID+n) for n in range(101)]}, 200),
    ({}, 200), ({"data": {}}, 200), ({"data": [_source(), []]}, 200),
    ({"data": [_source(ra=12)]}, 200), ({"data": [_source(ra="NaN")]}, 200),
    ({"data": [_source(float(SID))]}, 200), ({"data": [_source(), _source()]}, 200),
    ({"data": [_source()[:3]+["inf"]+_source()[4:]]}, 200),
])
def test_errors_never_become_nonmatches(payload, status):
    result = _run([(0, 0), (6, 9)], payload, status)
    assert len(result) == 2
    assert all(r["status"] == "error" and r["raw"]["error"] for r in result)


@pytest.mark.parametrize("coords", [[], [(1, 2)]*11, [(1, 91)], [(-1, 0)], [(float('inf'), 1)]])
def test_reject_invalid_batch_before_http(coords):
    with pytest.raises(ValueError):
        asyncio.run(query_gaia_batch(None, coords))
