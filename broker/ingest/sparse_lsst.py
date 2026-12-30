"""Histories of Rubin objects with one to three alerts, up to 100 objects in one Fink request.

ANTARES lists the objects. Asking it for every history needs two requests per object. Four of five
objects have at most three alerts, so their points come from Fink instead. Both services relay the
same Rubin alerts: a history counts only if it has as many alerts as ANTARES reports, with the same
newest alert. Every other object is read from ANTARES as before.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Sequence

import httpx

from .antares_lsst import _check_history, _crossing, _exact_rubin_id, _object_count, _valid_float
from .fink_lsst import FINK_LSST_API_BASE, _fink_object_id, _safe_json_list

log = logging.getLogger(__name__)
MAX_ALERTS = 3
BATCH = 100  # Largest number of objects that Fink accepts in one request.
REST = 600.0  # After a failure all objects are read from ANTARES for ten minutes, without waiting for Fink on every page.
_rests_until = 0.0
_COLUMNS = ("diaObjectId", "diaSourceId", "midpointMjdTai", "band", "psfFlux", "psfFluxErr", "ra", "dec",
            "reliability", "ssObjectId", "glint_trail", "pixelFlags_offimage", "pixelFlags_saturated")
# Catalogs that the reader of ANTARES matches uses. Others add nothing to a stored object.
_USED_CATALOGS = ("tns", "vsx", "gaia", "simbad", "sdss_gals", "legacy", "glade", "ned", "milliquas")


def has_used_catalog(locus: Dict[str, Any]) -> bool:
    """False only if the search row lists its catalogs and none of them is used."""
    names = locus.get("catalogs")
    return not isinstance(names, list) or any(used in str(name).lower() for name in names for used in _USED_CATALOGS)


def _alert(row: Dict[str, Any]) -> Dict[str, Any]:
    """One Fink row in the shape of an ANTARES alert."""
    props = {"lsst_diaSource_" + key: row["r:" + key] for key in _COLUMNS if row.get("r:" + key) is not None}
    if str(props.get("lsst_diaSource_ssObjectId", "0")) == "0":
        props.pop("lsst_diaSource_ssObjectId", None)
    epoch = props.get("lsst_diaSource_midpointMjdTai")
    return dict(id=f"lsst:{props.get('lsst_diaSource_diaSourceId')}", mjd=epoch,
                properties=dict(props, ant_survey=4, ant_mjd=epoch))


def fetch_sparse_histories(loci: Sequence[Dict[str, Any]], client: httpx.Client,
                           api_base: str = FINK_LSST_API_BASE) -> Dict[str, List[Dict[str, Any]]]:
    """Checked histories by locus ID. Objects that are missing here must be read from ANTARES."""
    global _rests_until
    if time.monotonic() < _rests_until:
        return {}
    wanted = {}
    for locus in loci:
        props = locus.get("properties") or {}
        survey = props.get("survey") or {}
        lsst = survey.get("lsst") if isinstance(survey, dict) else None
        ids = lsst.get("dia_object_id") if isinstance(lsst, dict) else None
        if (type(props.get("num_alerts")) is int and 1 <= props["num_alerts"] <= MAX_ALERTS
                and isinstance(ids, list) and len(ids) == 1 and _object_count(props) == 1 and not _crossing(props)
                and (oid := _exact_rubin_id(ids[0]))):
            wanted[oid] = locus
    ready = {}
    todo = list(wanted)
    for start in range(0, len(todo), BATCH):
        try:
            reply = client.post(f"{api_base.rstrip('/')}/api/v1/sources", json={
                "diaObjectId": ",".join(todo[start:start + BATCH]),
                "columns": ",".join("r:" + key for key in _COLUMNS), "output-format": "json"})
            reply.raise_for_status()
            rows = _safe_json_list(reply, strict=True)
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("Fink batch unavailable (%s), reading these objects from ANTARES", type(exc).__name__)
            _rests_until = time.monotonic() + REST
            break
        groups: Dict[str, list] = {}
        for row in rows:
            groups.setdefault(_fink_object_id(row), []).append(_alert(row))
        for oid in todo[start:start + BATCH]:
            locus = wanted[oid]
            props = locus["properties"]
            try:
                latest = _valid_float(props.get("newest_alert_observation_time"), 40000, 90000)
                # Oldest first, as ANTARES sends them.
                rows = sorted(groups.get(oid, []), key=lambda alert: (float(alert["mjd"]), alert["id"]))
                alerts = _check_history(rows, props, latest, {oid})[oid]
            except (KeyError, TypeError, ValueError):
                continue
            ready[str(locus.get("locus_id") or locus.get("id"))] = alerts
    return ready
