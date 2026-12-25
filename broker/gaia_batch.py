"""One ESA Gaia DR3 TAP request for a small group of deferred lookups."""
from __future__ import annotations

import math
from typing import Sequence

import httpx

from .catalogs import GAIA_TAP_URL, gaia_match
from .db import angular_sep_deg

# Same projection and order as query_gaia_dr3, except that a source can belong
# to multiple cones so we compute its distance to each target locally.
_COLUMNS = (
    "source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "parallax",
    "parallax_over_error", "pm", "pmra", "pmdec", "ruwe",
    "classprob_dsc_combmod_star", "classprob_dsc_combmod_galaxy",
    "classprob_dsc_combmod_quasar", "phot_variable_flag",
)
_RADIUS = 3.0  # arcseconds
_LIMIT = 100


def _point(ra, dec):
    if isinstance(ra, bool) or isinstance(dec, bool):
        raise ValueError("Invalid Gaia coordinates")
    ra, dec = float(ra), float(dec)
    if not (0 <= ra <= 360 and -90 <= dec <= 90):
        raise ValueError("Invalid Gaia coordinates")
    return ra % 360, dec


def _query(targets):
    cones = [
        f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.12f}, {dec:.12f}, 0.000833333334))"
        for ra, dec in targets
    ]
    # Fetch a sentinel row to detect truncation even if TAP omits overflow flags.
    return (f"SELECT TOP {_LIMIT + 1} {', '.join(_COLUMNS)} FROM gaiadr3.gaia_source WHERE "
            + " OR ".join(cones))


def _matches(payload, targets):
    rows = payload.get("data")
    if (not isinstance(rows, list) or len(rows) > _LIMIT or payload.get("overflow")
            or payload.get("error") or payload.get("errors")
            or any(str(payload.get(key, "OK")).upper() != "OK"
                   for key in ("status", "QUERY_STATUS", "query_status"))):
        raise ValueError("Incomplete Gaia TAP result")
    if "metadata" in payload and tuple(c["name"].lower() for c in payload["metadata"]) != _COLUMNS:
        raise ValueError("Unexpected Gaia TAP projection")
    candidates = [[] for _ in targets]
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != len(_COLUMNS):
            raise ValueError("Invalid Gaia row")
        # Never round-trip a 64-bit source identifier through floating point.
        sid = str(row[0])
        if not sid.isascii() or not sid.isdecimal() or not 0 < int(sid) < 2**63 or int(sid) in seen:
            raise ValueError("Invalid or duplicate Gaia source ID")
        seen.add(int(sid))
        pos = _point(row[1], row[2])
        if any(v is not None and (isinstance(v, bool) or not math.isfinite(float(v))) for v in row[3:-1]):
            raise ValueError("Invalid Gaia numeric field")
        if row[-1] is not None and not isinstance(row[-1], str):
            raise ValueError("Invalid Gaia variability flag")
        distances = [angular_sep_deg(*target, *pos) * 3600 for target in targets]
        if min(distances) > _RADIUS + 1e-7:
            raise ValueError("Gaia source outside all requested cones")
        for group, sep in zip(candidates, distances):
            if sep <= _RADIUS + 1e-9:
                group.append((sep, int(sid), row))

    results = []
    for group in candidates:
        if group:
            sep, _, row = min(group)
            results.append(gaia_match(row + [None], sep, min(3, len(group))))
        else:
            results.append({"catalog": "GAIA_DR3", "matched": False, "status": "ok", "raw": {"count": 0}})
    return results


async def query_gaia_batch(client: httpx.AsyncClient, coords: Sequence[tuple[float, float]],
                           timeout_s: float = 8.0) -> list[dict]:
    """Return one ordered result per target. Incomplete replies leave the entire group retryable."""
    if not 1 <= len(coords) <= 10:
        raise ValueError("Gaia retry batch must contain 1–10 coordinates")
    targets = [_point(*pair) for pair in coords]
    try:
        response = await client.post(
            GAIA_TAP_URL, timeout=timeout_s,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json",
                  "MAXREC": str(_LIMIT + 1), "QUERY": _query(targets)},
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError("Incomplete Gaia TAP response")
        return _matches(response.json(), targets)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        return [{"catalog": "GAIA_DR3", "matched": False, "status": "error",
                 "raw": {"error": str(exc) or type(exc).__name__}} for _ in targets]
