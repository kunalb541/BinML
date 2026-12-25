"""Recover missing point IDs without replacing or rescoring legacy ANTARES observations."""
from __future__ import annotations

import math

from pipeline.lsst.features_lsst import NJY_TO_FLUXCAL

from ..lsst_db import _detections
from .antares_lsst import _check_history, _exact_rubin_id, _mixed_snapshot


def _identifier(value):
    ident = _exact_rubin_id(value)
    if not ident or ident.startswith("0") or str(value) != ident:
        raise ValueError("Expected an exact decimal Rubin identifier")
    return ident


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Invalid Rubin measurement")
    return float(value)


def _key(mjd, band, flux, error):
    if band not in ("u", "g", "r", "i", "z", "y") or _number(error) <= 0:
        raise ValueError("Invalid band or uncertainty")
    # Preserve even the sign of a very small flux rounded to negative zero.
    return _number(mjd), band, _number(flux).hex(), error


def _index(lid, oid, loc, alerts):
    props = loc["internal_properties"]
    ids = props["survey"]["lsst"]["dia_object_id"]
    if (not isinstance(lid, str) or not lid or loc["id"] != lid or loc.get("locus_id", lid) != lid
            or not isinstance(ids, list) or not 1 <= len(ids) <= 12 or not isinstance(alerts, list)
            or oid not in [_identifier(value) for value in ids]):
        raise ValueError("Mismatched ANTARES locus or object")
    snapshot = _mixed_snapshot(props)
    groups = _check_history(alerts, props, snapshot["latest"], set(snapshot["ids"]))
    latest = _number(props["newest_alert_observation_time"])
    for row in alerts:
        epoch = _number(row["mjd"])
        if (row.get("locus_id", lid) != lid or epoch > latest
                or (row["id"] == snapshot["newest"] and epoch != latest)):
            raise ValueError("Inconsistent ANTARES snapshot")

    # Use the same artifact cuts and four-place FLUXCAL storage precision as
    # tokenize_antares_v2_lsst_locus. Never deduplicate on rounded time.
    points, target_count = {}, 0
    for owner, rows in groups.items():
        for row in rows:
            p = row["properties"]
            sid = _identifier(p["lsst_diaSource_diaSourceId"])
            mjd = _number(p["lsst_diaSource_midpointMjdTai"])
            band = p["lsst_diaSource_band"]
            if (p["ant_survey"] != 4 or _identifier(p["lsst_diaSource_diaObjectId"]) != owner
                    or _identifier(p.get("lsst_diaObject_diaObjectId", owner)) != owner
                    or mjd != row["mjd"] or mjd != p.get("ant_mjd", mjd)
                    or band != p.get("ant_passband", band)):
                raise ValueError("Conflicting Rubin observation")
            flags = [p.get("lsst_diaSource_" + name, False) for name in
                     ("glint_trail", "pixelFlags_offimage", "pixelFlags_saturated")]
            if not all(isinstance(flag, bool) for flag in flags):
                raise ValueError("Malformed Rubin artifact flags")
            if any(flags):
                continue
            flux = _number(p["lsst_diaSource_psfFlux"])
            error = _number(p["lsst_diaSource_psfFluxErr"])
            if abs(flux) > 1e12 or not 1e-9 <= error <= 1e15:
                raise ValueError("Out-of-range Rubin observation")
            key = _key(mjd, band, round(flux * NJY_TO_FLUXCAL, 4), round(error * NJY_TO_FLUXCAL, 4))
            # Even a sibling with a different raw flux can collide at storage precision.
            points[key] = None if key in points else (owner, sid)
            target_count += owner == oid
    return points, target_count


def recover_ids(lid: str, oid: str, phot: dict, loc: dict, alerts: list) -> dict:
    """Return a copy with exact IDs in the original order, or reject the whole history.

    The caller has validated the direct locus and alert envelopes. Require a
    bijection with *all* usable detections of this ID across the complete locus.
    """
    try:
        if not isinstance(oid, str) or _identifier(oid) != oid or not isinstance(phot, dict):
            raise ValueError("Invalid stored Rubin object")
        points, count = _index(lid, oid, loc, alerts)
        if (not count or len(phot["mjd"]) != count or not isinstance(phot["detected"], list)
                or len(phot["detected"]) != count or not all(d is True for d in phot["detected"])):
            raise ValueError("Incomplete stored Rubin history")
        sources = []
        for key, old_oid, old_sid in _detections(phot):
            match = points.pop(_key(*key), None)
            if (not match or match[0] != oid or (old_oid is not None and _identifier(old_oid) != oid)
                    or (old_sid is not None and _identifier(old_sid) != match[1])):
                raise ValueError("Missing, ambiguous or mismatched Rubin detection")
            sources.append(match[1])
        return dict(phot, point_dia_object_id=[oid] * count, dia_source_id=sources)
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed ANTARES history") from exc
