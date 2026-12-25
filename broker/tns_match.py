"""Read-only positional candidates and observation times for a staged TNS catalog."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import re
import sqlite3

from .db import angular_sep_deg


_CANDIDATES = """
    SELECT t.objid, t.name_prefix, t.name, t.ra, t.declination, t.type,
           t.discoverydate, t.time_received, t.lastmodified, t.reporting_group,
           t.source_group, t.discovery_ads_bibcode, t.class_ads_bibcodes
    FROM tns_sky AS s CROSS JOIN tns_objects AS t ON t.objid=s.objid
    WHERE s.ra_min <= ? AND s.ra_max >= ? AND s.dec_min <= ? AND s.dec_max >= ?
"""
_EPS_ARCSEC = 1e-9


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and -math.inf < value < math.inf


def _position(ra, dec):
    return _number(ra) and _number(dec) and 0 <= ra <= 360 and -90 <= dec <= 90


def _ra_ranges(ra, dec, radius):
    """Longitude extent of a spherical cap in degrees, split at RA 0."""
    if abs(dec) + radius >= 90:
        return [(0.0, 360.0)]
    ratio = math.sin(math.radians(radius)) / math.cos(math.radians(dec))
    width = math.degrees(math.asin(min(1.0, ratio)))
    lo, hi = ra - width, ra + width
    if lo <= 0:
        return [(lo + 360, 360.0), (0.0, hi)]
    if hi >= 360:
        return [(lo, 360.0), (0.0, hi - 360)]
    return [(lo, hi)]


def match_position(con: sqlite3.Connection, ra, dec, *, radius_arcsec=1.0) -> dict | None:
    """Return the nearest candidate and the number of distinct objects in the cone.

    The RTree uses outward-rounded bounds. Intersect the search box, then use
    the original coordinates for the exact great-circle test and ranking.
    An ambiguous nearest candidate must not be treated as an identification.
    """
    if not (_position(ra, dec) and _number(radius_arcsec) and 0 < radius_arcsec <= 180 * 3600):
        return None
    radius = (radius_arcsec + _EPS_ARCSEC) / 3600
    count, nearest = 0, None
    for lo, hi in _ra_ranges(ra % 360, dec, radius):
        for row in con.execute(_CANDIDATES, (hi, lo, dec + radius, dec - radius)):
            x, y = row["ra"], row["declination"]
            if not _position(x, y):
                continue
            separation = angular_sep_deg(ra, dec, x, y) * 3600
            if separation > radius_arcsec + _EPS_ARCSEC:
                continue
            count += 1
            key = separation, row["objid"]
            if nearest is None or key < nearest[0]:
                nearest = key, row
    if nearest is None:
        return None
    (separation, _), row = nearest
    result = {key: row[key] for key in row.keys() if key not in ("ra", "declination")}
    result.update(separation_arcsec=round(separation, 6), candidate_count=count, ambiguous=count > 1)
    return result


_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)
# IERS leap-second list updated 2026-07-06. Recheck before extending this range.
_UTC_START = datetime(2017, 1, 1, tzinfo=timezone.utc)
_UTC_END = datetime(2027, 6, 28, tzinfo=timezone.utc)
_TAI_MINUS_UTC = 37
_TIMESTAMP = re.compile(r"(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:[0-5]\d)?")


def _tns_utc(value):
    # Plain TNS timestamps are in UTC. A date alone gives
    # insufficient information to assign the event to midnight.
    match = _TIMESTAMP.fullmatch(value.strip()) if isinstance(value, str) else None
    if not match:
        return None
    stamp, fraction, zone = match.groups()
    micros = (fraction or "")[:6].ljust(6, "0")
    offset = "+00:00" if zone in (None, "Z") else zone
    try:
        return datetime.fromisoformat(f"{stamp}.{micros}{offset}").astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def _observed_utc(mjd):
    if not _number(mjd) or not 40000 <= mjd <= 90000:
        return None
    observed = _EPOCH + timedelta(days=mjd, seconds=-_TAI_MINUS_UTC)
    return observed if _UTC_START <= observed < _UTC_END else None


def rubin_mjd_to_utc(mjd) -> str | None:
    """Convert a Rubin midpointMjdTai to UTC only within the verified range."""
    observed = _observed_utc(mjd)
    return observed.isoformat().replace("+00:00", "Z") if observed else None


def tns_timestamp(value) -> tuple[str | None, float | None]:
    """Return a normalized UTC timestamp and its coordinate on Rubin's MJD TAI axis."""
    stamp = _tns_utc(value)
    if stamp is None:
        return None, None
    mjd = None
    if _UTC_START <= stamp < _UTC_END:
        mjd = ((stamp - _EPOCH).total_seconds() + _TAI_MINUS_UTC) / 86400
    return stamp.isoformat().replace("+00:00", "Z"), mjd


def detection_timing(phot, time_received) -> dict:
    """Compare earliest stored Rubin detection (MJD TAI) to TNS receipt (UTC).

    A negative interval means the stored detection occurred after receipt.
    This does not date a classification, broker arrival or discovery.
    """
    result = dict(first_detection_mjd=None, first_detection_utc=None, days_before_report=None)
    if not isinstance(phot, dict):
        return result
    columns = [phot.get(key) for key in ("mjd", "detected", "flux_fluxcal", "flux_err_fluxcal")]
    if not all(isinstance(col, list) and len(col) == len(columns[0]) for col in columns):
        return result
    ids = phot.get("point_dia_object_id")
    if ids is not None and (not isinstance(ids, list) or len(ids) != len(columns[0])
                            or len({str(oid) for oid in ids if oid is not None}) > 1):
        return result

    earliest = None
    for mjd, detected, flux, error in zip(*columns):
        if detected is False:
            continue
        # Retain signed difference flux. Never infer a detection from flux or
        # skip a malformed detection that might have been the earliest one.
        if (detected is not True or not _number(mjd) or not 40000 <= mjd <= 90000
                or not _number(flux) or not _number(error) or error <= 0):
            return result
        if earliest is None or mjd < earliest:
            earliest = float(mjd)
    if earliest is None:
        return result

    result["first_detection_mjd"] = earliest
    observed = _observed_utc(earliest)
    if observed is None:
        return result
    result["first_detection_utc"] = observed.isoformat().replace("+00:00", "Z")
    received = _tns_utc(time_received)
    if received and _UTC_START <= received < _UTC_END:
        result["days_before_report"] = round((received - observed).total_seconds() / 86400, 9)
    return result
