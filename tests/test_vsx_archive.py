"""Offline VizieR tile parsing and positive-only VSX recovery."""
import asyncio
import json

import httpx
import pytest

from broker.vsx_archive import fetch_tile, match_tile


_HEADER = (
    "#Title: AAVSO International Variable Star Index VSX (Watson+, 2006-)\n"
    "#Title: Variable Star indeX, Version 2026-10-18 (\\originalcolumnnames)\n"
    "#Column\tOID\t(I7)\tInternal identifier\n"
    "OID\tName\tRAJ2000\tDEJ2000\tType\tPeriod\tl_Period\tu_Period\n"
    " \t \tdeg\tdeg\t \td\t \t\n"
    "--------\t------------------------------\t---------\t---------\t------------------------------\t-------------------\t-\t-\n"
)
_STAR = " 143101\tFASTT 451        \t150.52728\t +1.37576\tRRAB  \t0.728920000000 \t \t \n"


def _fetch(text, *, status=200, headers=None):
    def respond(request):
        assert request.method == "GET"
        assert request.url.host == "vizier.cfa.harvard.edu"
        assert request.url.path == "/viz-bin/asu-tsv"
        assert dict(request.url.params) == {
            "-c": "151.0000000 +1.0000000", "-c.rs": "5400", "-out.max": "3001",
            "-source": "B/vsx/vsx", "-out": "OID,Name,RAJ2000,DEJ2000,Type,Period,l_Period,u_Period",
        }
        assert request.extensions["timeout"]["read"] == 12.0
        if isinstance(text, Exception):
            raise text
        return httpx.Response(status, content=text, headers=headers)

    async def call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await fetch_tile(client, 151., 1.)

    return asyncio.run(call())


def test_vsx_tile_returns_nearest_positive_from_padded_tsv():
    farther = _STAR.replace("143101", "143102").replace("1.37576", "1.37625")
    tile = json.loads(json.dumps(_fetch(_HEADER + farther + _STAR)))
    row = match_tile(tile, 150.52727884668784, 1.3757057040356528)
    assert row["matched"] and row["status"] == "ok" and row["catalog"] == "VSX"
    assert row["archive_version"] == "2026-10-18" and row["provider"] == "VizieR VSX"
    assert row["match_name"] == "FASTT 451" and row["otype"] == "RRAB" and row["raw"]["oid"] == "143101"
    assert row["period_days"] == .72892 and row["sep_arcsec"] == .196
    assert row["count"] == row["raw"]["n_within_radius"] == 2
    assert match_tile(tile, 150.52728, 1.37576 + 5.01/3600 + .001) is None
    assert match_tile(None, 150, 1) is None


@pytest.mark.parametrize("period", ["\t\t", "2.34\t>\t ", "2.34\t \t:", "0\t \t "])
def test_flagged_or_missing_period_is_not_a_measurement(period):
    star = _STAR.replace("0.728920000000 \t \t ", period)
    hit = match_tile(_fetch(_HEADER + star), 150.52728, 1.37576)
    assert hit["period_days"] is None


def test_wrapped_right_ascension_and_strict_radius():
    tile = _fetch(_HEADER + _STAR.replace("150.52728", "359.9999").replace("+1.37576", "0.0"))
    assert match_tile(tile, .0001, 0)["sep_arcsec"] == .72
    assert match_tile(tile, 359.9999, 5.0 / 3600)["sep_arcsec"] == 5.0
    assert match_tile(tile, 359.9999, 5.01 / 3600) is None
    assert match_tile(tile, float("nan"), 0) is None
    assert match_tile({"version": "2026-10-18", "rows": [["bad"]]}, 1, 2) is None


@pytest.mark.parametrize("body", [
    httpx.ReadTimeout("timeout"), "", "<VOTABLE></VOTABLE>\n",
    _HEADER + _STAR + "#INFO Error: invalid query\n",
    _HEADER + _STAR + "#INFO\tQUERY_STATUS=OVERFLOW\n",
    _HEADER + _STAR + "#WARNING Truncated output\n",
    _HEADER.replace("2026-10-18", "invalid") + _STAR,
    _HEADER.replace("DEJ2000", "wrong_column") + _STAR,
    _HEADER + _STAR[:-1], _HEADER + _STAR + "143101\tFASTT 451\n",
    _HEADER + _STAR.replace("150.52728", "NaN"),
    _HEADER + _STAR.replace("1.37576", "91.00"),
    _HEADER + _STAR.replace("0.728920000000", "inf"),
])
def test_invalid_or_incomplete_tiles_are_discarded(body):
    assert _fetch(body) is None


def test_vsx_http_boundaries_and_row_sentinel():
    assert _fetch(_HEADER + _STAR, status=503) is None
    assert _fetch(_HEADER + _STAR, status=206) is None
    assert _fetch(_HEADER + _STAR, headers={"Content-Range": "bytes 0-80/1024"}) is None
    assert len(_fetch(_HEADER + _STAR * 3000)["rows"]) == 3000
    assert _fetch(_HEADER + _STAR * 3001) is None
