"""Offline tests for the TNS spatial index and Rubin observation timeline."""
from contextlib import closing
import math
import sqlite3

import pytest

from broker.tns_match import detection_timing, match_position


@pytest.fixture
def catalog():
    with closing(sqlite3.connect(":memory:")) as con:
        con.row_factory = sqlite3.Row
        con.executescript("""
            CREATE TABLE tns_objects (
                objid INTEGER PRIMARY KEY, name_prefix TEXT, name TEXT, ra REAL,
                declination REAL, type TEXT, discoverydate TEXT, time_received TEXT,
                lastmodified TEXT, reporting_group TEXT, source_group TEXT, discovery_ads_bibcode TEXT,
                class_ads_bibcodes TEXT
            );
            CREATE VIRTUAL TABLE tns_sky USING rtree(objid, ra_min, ra_max, dec_min, dec_max);
        """)
        yield con


def _add(con, oid, ra, dec):
    con.execute("""INSERT INTO tns_objects VALUES (?, 'AT', ?, ?, ?, NULL, ?, NULL, ?,
                  'Reported by', 'Source group', 'Discovery ref', 'Class refs')""",
                (oid, f"2026{oid}", ra, dec, "2026-01-01", "2026-01-03"))
    con.execute("INSERT INTO tns_sky VALUES (?, ?, ?, ?, ?)", (oid, ra, ra, dec, dec))


def test_seam_keeps_exact_distance_and_separate_dates(catalog):
    _add(catalog, 1, 359.9999, 0)
    # Inside the bounding rectangle but outside the cone.
    _add(catalog, 2, 0.00035, 0.00025)
    before = catalog.total_changes
    assert match_position(catalog, 0.0001, 0) == {
        "objid": 1, "name_prefix": "AT", "name": "20261", "type": None,
        "discoverydate": "2026-01-01", "time_received": None, "lastmodified": "2026-01-03",
        "reporting_group": "Reported by", "source_group": "Source group",
        "discovery_ads_bibcode": "Discovery ref", "class_ads_bibcodes": "Class refs",
        "candidate_count": 1, "separation_arcsec": 0.72, "ambiguous": False,
    }
    assert match_position(catalog, 0.0001, 0, radius_arcsec=0.71999) is None
    assert catalog.total_changes == before


@pytest.mark.parametrize("sign", [-1, 1])
def test_poles_and_tangent_of_high_latitude_cone(catalog, sign):
    _add(catalog, 1, 180, sign * 89.9999)
    result = match_position(catalog, 0.0, sign * 89.9999)
    assert result["separation_arcsec"] == pytest.approx(0.72)
    assert match_position(catalog, 35, sign * 90)["objid"] == 1
    # A planar radius/cos(dec) approximation misses this direction.
    _add(catalog, 2, 42, sign * 89.99977)
    assert match_position(catalog, 0, sign * 89.99965)["objid"] == 2


def test_boundary_inclusive_and_distinct_ambiguous_nearest(catalog):
    _add(catalog, 5, 0, 0)
    assert match_position(catalog, 360 - 1 / 3600, 0)["separation_arcsec"] == 1
    _add(catalog, 6, 359.99995, 0)
    _add(catalog, 4, 359.99995, 0)
    result = match_position(catalog, 359.99995, 0)
    assert result["objid"] == 4 and result["candidate_count"] == 3
    assert result["ambiguous"] and result["separation_arcsec"] == 0
    assert match_position(catalog, 360, 0)["objid"] == 5


@pytest.mark.parametrize(("ra", "dec", "radius"), [
    (0, math.nan, 1), (None, 0, 1), (False, 0, 1), (-1, 0, 1), (361, 0, 1),
    (0, -91, 1), (0, 91, 1), (0, 0, math.inf), (0, 0, -1), (0, 0, True),
])
def test_invalid_queries_do_not_match(catalog, ra, dec, radius):
    _add(catalog, 1, 0, 0)
    assert match_position(catalog, ra, dec, radius_arcsec=radius) is None


def _phot():
    return {"mjd": [60001, 59998, 60000], "detected": [True, False, True],
            "flux_fluxcal": [50.0, 999.0, -30.0], "flux_err_fluxcal": [0.2, 0.5, 0.3]}


@pytest.mark.parametrize("received", ["2023-02-25 23:59:23", "2023-02-25T23:59:23.00Z",
                                      "2023-02-26T05:29:23+05:30"])
def test_signed_detections_exclude_forced_photometry_and_use_tai(received):
    assert detection_timing(_phot(), received) == {
        "first_detection_mjd": 60000, "first_detection_utc": "2023-02-24T23:59:23Z",
        "days_before_report": 1,
    }


def test_signed_report_delta_and_fractional_seconds():
    phot = _phot()
    phot["mjd"][-1] += 37 / 86400
    result = detection_timing(phot, "2023-02-24 23:59:59.5")
    assert result["first_detection_utc"] == "2023-02-25T00:00:00Z"
    assert result["days_before_report"] == pytest.approx(-0.5 / 86400, abs=1e-9)


@pytest.mark.parametrize("received", [None, "", "2023-02-25", "2023-02-29 15:00:00",
                                      "2023-02-25T00:00:00+00:99", "bad", 60000])
def test_missing_or_imprecise_receipt_keeps_observation_only(received):
    result = detection_timing(_phot(), received)
    assert result["first_detection_mjd"] == 60000
    assert result["days_before_report"] is None


@pytest.mark.parametrize("fields", [
    {"detected": [False] * 3}, {"detected": [True]}, {"detected": ["True", False, True]},
    {"mjd": [math.nan, 60000, 60001]}, {"flux_fluxcal": None},
    {"flux_err_fluxcal": [1, 1, 0]}, {"point_dia_object_id": ["123", None, "124"]},
])
def test_unusable_or_mixed_detections_do_not_support_timing(fields):
    assert not any(detection_timing(dict(_phot(), **fields), "2023-02-25 00:00:00").values())


def test_unknown_leap_second_range_preserves_mjd_only():
    result = detection_timing(dict(_phot(), mjd=[63001, 63000, 63002]), "2031-02-25 10:00:00")
    assert result == dict(first_detection_mjd=63001, first_detection_utc=None, days_before_report=None)
