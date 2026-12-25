"""Only complete, validated catalog replies can be cached as negative results."""
import asyncio
import json

import httpx
import pytest

from broker.catalogs import CatalogMatcher, SIMBAD_TAP_URLS, summarize_xmatch


GAIA_ID = 6143016306220417319
GAIA = [GAIA_ID, 0, -20, 14.5, None, -0.42, -1.03, None, None, None, None,
        0.999, 0.001, None, "VARIABLE", 0]
SIMBAD = ["V* TEST", "RR*", 0, -20, 0]
VSX = {"Name": "V* TEST", "RA2000": "0.0", "Declination2000": "-20.0",
       "VariabilityType": "RRAB", "Period": "0.5053", "MaxMag": "14.6 V"}


def query(name, payload, *, status=200, ra=0.0, dec=-20.0):
    def handler(request):
        if callable(payload):
            return payload(request)
        # Deliberately include non-standard JSON NaN/Infinity from upstream.
        return httpx.Response(status, content=json.dumps(payload).encode())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await getattr(CatalogMatcher(), "query_" + name)(client, ra, dec)

    result = asyncio.run(run())
    json.dumps(result, allow_nan=False)
    return result


def assert_retry(match):
    assert match["status"] == "error" and not match["matched"]
    assert summarize_xmatch([match]) == "XMATCH_PARTIAL"


@pytest.mark.parametrize("root", [[], {}, {"VSXObject": []}])
def test_empty_vsx_still_means_no_match(root):
    result = query("vsx", {"VSXObjects": root})
    assert result["status"] == "ok" and not result["matched"]
    assert result["raw"]["count"] == 0


def test_vsx_partial_body_never_means_no_match():
    def handler(request):
        return httpx.Response(200, headers={"Content-Range": "bytes 0-10/80"}, json={"VSXObjects": []})
    assert_retry(query("vsx", handler))


@pytest.mark.parametrize("payload", [
    {}, None, {"VSXObjects": None}, {"VSXObjects": "temporarily unavailable"},
    {"VSXObjects": {"Error": "quota exceeded", "VSXObject": []}},
    {"VSXObjects": {"VSXObject": []}, "error": "bad request"},
    {"VSXObjects": [VSX]}, {"VSXObjects": {"unrecognized": []}},
    {"VSXObjects": {"VSXObject": None}}, {"VSXObjects": {"VSXObject": {}}},
    {"VSXObjects": {"VSXObject": "bad"}}, {"VSXObjects": {"VSXObject": [None]}},
    {"VSXObjects": {"VSXObject": [VSX, {"Name": "missing coordinates"}]}},
])
def test_malformed_vsx_is_retryable(payload):
    assert_retry(query("vsx", payload))


@pytest.mark.parametrize("key,value", [
    ("RA2000", "nan"), ("RA2000", float("nan")), ("RA2000", False),
    ("RA2000", 361), ("Declination2000", -91), ("Declination2000", float("inf")),
    ("Name", " "), ("Name", None),
])
def test_bad_vsx_row_cannot_turn_into_an_exact_match_or_a_negative(key, value):
    row = {**VSX, key: value}
    assert_retry(query("vsx", {"VSXObjects": {"VSXObject": row}}))


def test_vsx_uses_nearest_inside_cone_across_ra_zero():
    rows = [
        dict(VSX, Name="distant", RA2000=10), dict(VSX, Name="farther", RA2000=0.001),
        dict(VSX, RA2000=359.9999),
    ]
    result = query("vsx", {"VSXObjects": {"VSXObject": rows}})
    assert result["matched"] and result["match_name"] == VSX["Name"]
    assert result["raw"]["n_within_radius"] == 2
    assert result["period_days"] == 0.5053 and result["sep_arcsec"] == 0.338
    assert result["raw"]["max_mag"] == "14.6 V"
    outside = query("vsx", {"VSXObjects": {"VSXObject": rows[:1]}})
    assert outside["status"] == "ok" and not outside["matched"]


@pytest.mark.parametrize("period", ["nan", "Infinity", 0, -1, True, None, "unknown"])
def test_vsx_missing_or_nonfinite_period_does_not_erase_identification(period):
    result = query("vsx", {"VSXObjects": {"VSXObject": dict(VSX, Period=period)}})
    assert result["matched"] and result["period_days"] is None


@pytest.mark.parametrize("name", ["gaia_dr3", "simbad"])
def test_tap_empty_result_and_invalid_replies(name):
    result = query(name, {"data": [], "QUERY_STATUS": "OK"})
    assert result["status"] == "ok" and not result["matched"]
    for payload in [
        {"data": None}, {"data": [None]}, {"data": [], "QUERY_STATUS": "OVERFLOW"},
        {"data": [], "overflow": True}, {"data": [], "errors": ["no service"]},
        {"data": [], "metadata": [{"name": "wrong_projection"}]},
    ]:
        assert_retry(query(name, payload))
    assert_retry(query(name, {"data": []}, status=206))


@pytest.mark.parametrize("name,row,bad_columns", [
    ("simbad", SIMBAD, [(0, None), (0, " "), (1, []), (2, "nan"), (2, 360.1), (3, -91),
                       (4, "nan"), (4, -0.001), (2, 12)]),
    ("gaia_dr3", GAIA, [(0, float(GAIA_ID)), (0, 0), (0, "unknown"), (1, "nan"), (2, -91),
                        (1, 0.1), (3, float("inf")), (5, True), (14, {}), (15, "nan"), (15, 1)]),
])
def test_tap_bad_identity_coordinates_or_measurements_never_produce_matches(name, row, bad_columns):
    for index, value in bad_columns:
        bad = list(row)
        bad[index] = value
        assert_retry(query(name, {"data": [bad]}))
    assert_retry(query(name, {"data": [row, row]}))
    assert_retry(query(name, {"data": [row, []]}))


def test_gaia_keeps_exact_id_and_negative_parallax_and_recomputes_nearest():
    farther = [str(GAIA_ID + 1), 359.9995, *GAIA[2:-1], None]
    result = query("gaia_dr3", {"data": [farther, GAIA]})
    assert result["matched"] and result["raw"]["source_id"] == str(GAIA_ID)
    assert result["parallax_mas"] == -0.42 and result["is_var"] is True
    assert result["raw"]["n_within_radius"] == 2 and result["sep_arcsec"] == 0


def test_bad_simbad_reply_tries_next_mirror_and_recomputes_distance():
    def handler(request):
        if str(request.url) == SIMBAD_TAP_URLS[0]:
            return httpx.Response(200, json={"data": [], "status": "ERROR"})
        return httpx.Response(200, json={
            "metadata": [{"name": name} for name in ("MAIN_ID", "otype", "ra", "dec", "dist_deg")],
            "data": [["farther", None, 0.001, -20, None], SIMBAD],
        })
    result = query("simbad", handler)
    assert result["matched"] and result["match_name"] == SIMBAD[0]
    assert result["raw"]["mirror"] == SIMBAD_TAP_URLS[1]


@pytest.mark.parametrize("ra,dec", [(float("nan"), 0), (0, float("inf")), (0, 91), (True, 0), (-1, 0)])
def test_invalid_target_rejected_before_http(ra, dec):
    with pytest.raises(ValueError):
        query("vsx", {"VSXObjects": []}, ra=ra, dec=dec)
