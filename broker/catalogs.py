"""Live astronomical catalog cross-matching (SIMBAD TAP, AAVSO VSX, ESA Gaia DR3 TAP).

Adapted from ``kunalb541/Brahmaand`` (``src/data/cds.ts`` & ``src/data/vsx.ts``), with
strict timeouts, rate-limiting, graceful error handling, and SQLite caching so each
alerted Roman candidate is queried only once.

Cost: $0/month (uses public IVOA TAP / REST services only for alerted stars, never
mirroring terabytes of catalogs onto Lightsail).
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from .db import angular_sep_deg

SIMBAD_TAP_URLS = (
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.idia.ac.za/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
)
SIMBAD_TAP_URL = SIMBAD_TAP_URLS[0]
VSX_API_URL = "https://vsx.aavso.org/index.php"
GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"

# Keep the existing provider return types. A scheduled request can collect
# safe diagnostics without attaching private job URLs to catalog matches.
_FAILURE = ContextVar("catalog_failure", default=None)


@contextmanager
def capture_failure():
    detail = {}
    token = _FAILURE.set(detail)
    try:
        yield detail
    finally:
        _FAILURE.reset(token)


def record_failure(exc=None, *, response=None, reason="invalid_response"):
    detail = _FAILURE.get()
    if detail is None:
        return
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
    if response is not None:
        if response.status_code >= 400:
            reason = f"http_{response.status_code}"
        if "Retry-After" in response.headers:
            # Same bounded delta-seconds / HTTP-date policy as the live poller.
            from .ingest.fink_lsst import _retry_after
            detail["delay"] = _retry_after(response.headers["Retry-After"], time.time())
    elif isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
        reason = "timeout"
    elif isinstance(exc, httpx.HTTPError):
        reason = "network"
    detail["reason"] = reason


# Known variable object-type tokens in legacy & modern SIMBAD otype strings
_VAR_OTYPE_TOKENS = (
    "V*", "RR*", "RRLyr", "Cep", "LP*", "LPV", "Mi*", "Mira", "SR*", "EB*", "EclBin",
    "EllipVar", "CV*", "CataclyV", "DN*", "DwarfNova", "Nova", "Be*", "Er*", "Flare*",
    "Puls", "Ecl", "Mir", "BY*", "RS*", "dS*", "gD*", "Rot", "SX*",
)


def summarize_xmatch(matches: List[Dict[str, Any]]) -> str:
    """Produce a concise triage badge string from SIMBAD / VSX / Gaia match rows."""
    by_cat = {m["catalog"]: m for m in matches}
    vsx = by_cat.get("VSX")
    if vsx and vsx.get("matched"):
        vtype = vsx.get("otype") or "Var"
        per = vsx.get("period_days")
        if per is not None:
            return f"VSX:{vtype} (P={per:.2f}d)"
        return f"VSX:{vtype}"

    simbad = by_cat.get("SIMBAD")
    if simbad and simbad.get("matched"):
        otype = str(simbad.get("otype") or "")
        sep = simbad.get("sep_arcsec")
        if sep is not None and sep <= 2.5:
            if any(tok in otype for tok in _VAR_OTYPE_TOKENS):
                return f"SIMBAD_VAR:{otype}"
            return f"SIMBAD:{otype or 'Star'} ({sep:.1f}\")"
        return f"SIMBAD_NEAR:{otype or 'Obj'} ({sep:.1f}\")" if sep is not None else "SIMBAD_NEAR"

    gaia = by_cat.get("GAIA_DR3")
    if gaia and gaia.get("matched"):
        g = gaia.get("mag_g")
        return f"GAIA_DR3 (G={g:.1f})" if g is not None else "GAIA_DR3"

    if any(m.get("status") == "error" for m in matches):
        return "XMATCH_PARTIAL"
    return "UNCATALOGUED"


def gaia_match(row, sep, count):
    """Map the same DR3 columns from the ESA query and ANTARES into model inputs."""
    (src_id, _, _, mag_g, bp_rp, plx, plx_snr, pm, pmra, pmdec,
     ruwe, p_star, p_gal, p_qso, var_flag, _) = row
    return {
        "catalog": "GAIA_DR3",
        "matched": True,
        "match_name": f"Gaia DR3 {src_id}",
        "otype": "QSO" if (p_qso is not None and float(p_qso) > 0.7) else ("Galaxy" if (p_gal is not None and float(p_gal) > 0.7) else "Star"),
        "sep_arcsec": round(sep, 3),
        "mag_g": None if mag_g is None else round(float(mag_g), 3),
        "g_mag": None if mag_g is None else round(float(mag_g), 3),
        "bp_rp": None if bp_rp is None else round(float(bp_rp), 3),
        "parallax_mas": None if plx is None else round(float(plx), 4),
        "plx_snr": None if plx_snr is None else round(float(plx_snr), 3),
        "pm": None if pm is None else round(float(pm), 3),
        "pmra": None if pmra is None else round(float(pmra), 3),
        "pmdec": None if pmdec is None else round(float(pmdec), 3),
        "ruwe": None if ruwe is None else round(float(ruwe), 3),
        "p_star": None if p_star is None else round(float(p_star), 4),
        "p_gal": None if p_gal is None else round(float(p_gal), 4),
        "p_qso": None if p_qso is None else round(float(p_qso), 4),
        "is_var": str(var_flag or "").strip().upper() == "VARIABLE",
        "status": "ok",
        "raw": {"source_id": str(src_id), "n_within_radius": count},
    }


_SIMBAD_COLUMNS = ("main_id", "otype", "ra", "dec")
_GAIA_COLUMNS = (
    "source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "parallax",
    "parallax_over_error", "pm", "pmra", "pmdec", "ruwe",
    "classprob_dsc_combmod_star", "classprob_dsc_combmod_galaxy",
    "classprob_dsc_combmod_quasar", "phot_variable_flag",
)


def _finite(value):
    number = float(value)
    if isinstance(value, bool) or not math.isfinite(number):
        raise ValueError("Invalid catalog numeric field")
    return number


def _position(ra, dec):
    # Check before haversine clamping, which can turn NaN into a zero distance.
    ra, dec = _finite(ra), _finite(dec)
    if not (0 <= ra <= 360 and -90 <= dec <= 90):
        raise ValueError("Invalid catalog position")
    return ra % 360, dec


def _check_status(payload):
    if not isinstance(payload, dict):
        raise ValueError("Expected a catalog result object")
    for key, value in payload.items():
        field = key.lower()
        if ((field in ("error", "errors", "overflow", "truncated") and value)
                or (field in ("query_status", "status") and str(value).upper() != "OK")):
            raise ValueError("Incomplete catalog result")


def _catalog_payload(response):
    response.raise_for_status()
    if response.status_code != 200 or "content-range" in response.headers:
        raise ValueError("Incomplete catalog response")
    payload = response.json()
    _check_status(payload)
    return payload


def _tap_candidates(response, columns, ra, dec, radius):
    """Validate the requested projection and recompute the nearest neighbor locally."""
    payload = _catalog_payload(response)
    if "metadata" in payload:
        names = tuple(c["name"].lower() for c in payload["metadata"])
        if names != columns + ("dist_deg",):
            raise ValueError("Unexpected catalog columns")
    rows = payload.get("data")
    simbad = columns == _SIMBAD_COLUMNS
    if not isinstance(rows, list) or len(rows) > (5 if simbad else 3):
        raise ValueError("Invalid TAP result length")
    candidates = []
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns) + 1:
            raise ValueError("Invalid TAP row")
        if simbad:
            if not isinstance(row[0], str) or not row[0].strip():
                raise ValueError("Missing SIMBAD name")
            if row[1] is not None and not isinstance(row[1], str):
                raise ValueError("Invalid SIMBAD type")
            key = row[0].strip()
            pos = _position(row[2], row[3])
        else:
            # Keep Gaia's full 64-bit identifier out of binary floating point.
            sid = str(row[0])
            if not sid.isascii() or not sid.isdecimal() or not 0 < int(sid) < 2**63:
                raise ValueError("Invalid Gaia source ID")
            key = int(sid)
            pos = _position(row[1], row[2])
            for value in row[3:-2]:
                if value is not None:
                    _finite(value)
            if row[-2] is not None and not isinstance(row[-2], str):
                raise ValueError("Invalid Gaia variability flag")
        if key in seen:
            raise ValueError("Duplicate catalog source")
        seen.add(key)
        sep = angular_sep_deg(ra, dec, *pos) * 3600
        if sep > radius + 1e-8 or (row[-1] is not None and not 0 <= _finite(row[-1]) * 3600 <= radius + 1e-6):
            raise ValueError("Catalog source outside requested cone")
        candidates.append((sep, row))
    return sorted(candidates, key=lambda candidate: candidate[0])


def _vsx_objects(payload):
    root = payload.get("VSXObjects")
    if root == {} or root == []:
        return []
    _check_status(root)
    objects = root.get("VSXObject")
    if isinstance(objects, dict):
        objects = [objects]
    if not isinstance(objects, list):
        raise ValueError("Invalid VSX object list")
    return objects


class CatalogMatcher:
    """Async rate-limited cross-matcher against SIMBAD, AAVSO VSX, and Gaia DR3.

    Maintains a process-wide semaphore lazily bound to the active asyncio event loop so
    concurrent HTTP callers cannot bypass ``max_concurrent`` and trigger upstream IP bans.
    """

    def __init__(self, timeout_s: float = 8.0, max_concurrent: int = 3):
        self._batch_outages = {}
        self.timeout_s = float(timeout_s)
        self.max_concurrent = max(1, int(max_concurrent))
        self._sem_loop: Optional[asyncio.AbstractEventLoop] = None
        self._sem: Optional[asyncio.Semaphore] = None

    def _shared_sem(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem = asyncio.Semaphore(self.max_concurrent)
            self._sem_loop = loop
        return self._sem

    @staticmethod
    def _validate_coords(ra_deg: float, dec_deg: float, radius_arcsec: float) -> None:
        _position(ra_deg, dec_deg)
        if _finite(radius_arcsec) <= 0.0:
            raise ValueError("Invalid search radius")

    async def query_simbad(
        self, client: httpx.AsyncClient, ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0,
        sem: Optional[asyncio.Semaphore] = None,
    ) -> Dict[str, Any]:
        self._validate_coords(ra_deg, dec_deg, radius_arcsec)
        sr_deg = radius_arcsec / 3600.0
        adql = (
            f"SELECT TOP 5 {', '.join(_SIMBAD_COLUMNS)}, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_deg:.12f}, {dec_deg:.12f})) AS dist_deg "
            "FROM basic "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.12f}, {dec_deg:.12f}, {sr_deg:.12f})) "
            "ORDER BY dist_deg ASC"
        )
        last_exc: Optional[Exception] = None
        for tap_url in SIMBAD_TAP_URLS:
            try:
                if sem is not None:
                    async with sem:
                        resp = await client.post(
                            tap_url,
                            data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                            timeout=self.timeout_s,
                        )
                else:
                    resp = await client.post(
                        tap_url,
                        data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                        timeout=self.timeout_s,
                    )
                rows = _tap_candidates(resp, _SIMBAD_COLUMNS, ra_deg, dec_deg, radius_arcsec)
                if not rows:
                    return {"catalog": "SIMBAD", "matched": False, "status": "ok", "raw": {"count": 0, "mirror": tap_url}}
                sep, (main_id, otype, ra_m, dec_m, _) = rows[0]
                return {
                    "catalog": "SIMBAD",
                    "matched": True,
                    "match_name": str(main_id).strip(),
                    "otype": str(otype).strip() if otype else None,
                    "sep_arcsec": round(sep, 3),
                    "status": "ok",
                    "raw": {"ra": ra_m, "dec": dec_m, "n_within_radius": len(rows), "mirror": tap_url},
                }
            except Exception as exc:
                last_exc = exc
                continue
        return {"catalog": "SIMBAD", "matched": False, "status": "error", "raw": {"error": str(last_exc)}}

    async def query_vsx(
        self, client: httpx.AsyncClient, ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0,
        sem: Optional[asyncio.Semaphore] = None,
    ) -> Dict[str, Any]:
        self._validate_coords(ra_deg, dec_deg, radius_arcsec)
        radius_deg = radius_arcsec / 3600.0
        params = {
            "view": "api.list",
            "ra": f"{ra_deg:.12f}",
            "dec": f"{dec_deg:.12f}",
            "radius": f"{radius_deg:.12f}",
            "format": "json",
        }
        try:
            if sem is not None:
                async with sem:
                    resp = await client.get(VSX_API_URL, params=params, timeout=self.timeout_s)
            else:
                resp = await client.get(VSX_API_URL, params=params, timeout=self.timeout_s)
            objs = _vsx_objects(_catalog_payload(resp))
            candidates = []
            for obj in objs:
                # A malformed row could be the nearest source. Keep this lookup
                # retryable instead of silently declaring the cone empty.
                if not isinstance(obj, dict) or not isinstance(obj.get("Name"), str) or not obj["Name"].strip():
                    raise ValueError("Invalid VSX object")
                pos = _position(obj["RA2000"], obj["Declination2000"])
                sep = angular_sep_deg(ra_deg, dec_deg, *pos) * 3600.0
                if sep <= radius_arcsec + 1e-9:
                    candidates.append((sep, obj))
            if not candidates:
                return {"catalog": "VSX", "matched": False, "status": "ok", "raw": {"count": 0}}

            best_sep, best = min(candidates, key=lambda item: item[0])
            period = None
            if best.get("Period") not in (None, ""):
                try:
                    value = _finite(best["Period"])
                    period = value if value > 0 else None
                except (TypeError, ValueError, OverflowError):
                    pass  # An optional period may be missing or annotated.
            for key in ("OID", "MaxMag", "MinMag", "VariabilityType"):
                value = best.get(key)
                if value is not None and not isinstance(value, str):
                    _finite(value)
            return {
                "catalog": "VSX",
                "matched": True,
                "match_name": best["Name"].strip(),
                "otype": str(best.get("VariabilityType") or "").strip() or None,
                "sep_arcsec": round(best_sep, 3),
                "period_days": period,
                "status": "ok",
                "raw": {
                    "oid": best.get("OID"),
                    "max_mag": best.get("MaxMag"),
                    "min_mag": best.get("MinMag"),
                    "n_within_radius": len(candidates),
                },
            }
        except Exception as exc:
            record_failure(exc)
            return {"catalog": "VSX", "matched": False, "status": "error", "raw": {"error": str(exc)}}

    async def query_gaia_dr3(
        self, client: httpx.AsyncClient, ra_deg: float, dec_deg: float, radius_arcsec: float = 3.0,
        sem: Optional[asyncio.Semaphore] = None,
    ) -> Dict[str, Any]:
        self._validate_coords(ra_deg, dec_deg, radius_arcsec)
        sr_deg = radius_arcsec / 3600.0
        adql = (
            f"SELECT TOP 3 {', '.join(_GAIA_COLUMNS)}, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_deg:.12f}, {dec_deg:.12f})) AS dist_deg "
            "FROM gaiadr3.gaia_source "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.12f}, {dec_deg:.12f}, {sr_deg:.12f})) "
            "ORDER BY dist_deg ASC"
        )
        try:
            if sem is not None:
                async with sem:
                    resp = await client.post(
                        GAIA_TAP_URL,
                        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                        timeout=self.timeout_s,
                    )
            else:
                resp = await client.post(
                    GAIA_TAP_URL,
                    data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                    timeout=self.timeout_s,
                )
            rows = _tap_candidates(resp, _GAIA_COLUMNS, ra_deg, dec_deg, radius_arcsec)
            if not rows:
                return {"catalog": "GAIA_DR3", "matched": False, "status": "ok", "raw": {"count": 0}}
            sep, row = rows[0]
            return gaia_match(row, sep, len(rows))
        except Exception as exc:
            return {"catalog": "GAIA_DR3", "matched": False, "status": "error", "raw": {"error": str(exc)}}

    async def crossmatch_batch(self, coords: List[Tuple[float, float]]):
        """Pool connections and bound retries independently for each catalog per batch."""
        sem = self._shared_sem()
        headers = {"User-Agent": "BinML-Roman-Broker/1.0 (https://roman.bramhaand.com)"}

        async def column(name, query, threshold, concurrency):
            # Avoid spending every cycle on a completely unavailable service.
            # Explicit interactive crossmatches are independent of this schedule.
            streak, resume_at = self._batch_outages.get(name, (0, 0))
            if time.monotonic() < resume_at:
                return [dict(catalog=name, status="error", matched=False,
                             raw={"deferred": True, "error": "Catalog cooling down"}) for _ in coords]
            failures = 0
            limit = asyncio.Semaphore(concurrency)

            async def lookup(ra, dec):
                nonlocal failures
                async with limit:
                    if failures >= threshold:
                        return {"catalog": name, "status": "error", "matched": False,
                                "raw": {"deferred": True, "error": "Catalog unavailable this batch"}}
                    try:
                        result = await query(client, ra, dec, sem=sem)
                    except Exception as exc:
                        result = {"catalog": name, "status": "error", "matched": False,
                                  "raw": {"error": str(exc)}}
                    failures = failures + 1 if result.get("status") == "error" else 0
                    return result

            results = await asyncio.gather(*(lookup(*pair) for pair in coords))
            if results and all(r.get("status") == "error" for r in results):
                streak += 1
                pause = 0 if streak < 2 else min(900, 120 * 2 ** min(3, streak - 2))
                self._batch_outages[name] = (streak, time.monotonic() + pause)
            else:
                self._batch_outages.pop(name, None)
            return results

        async with httpx.AsyncClient(headers=headers, follow_redirects=False) as client:
            columns = await asyncio.gather(
                # One failed SIMBAD lookup already tried all three mirrors.
                column("SIMBAD", self.query_simbad, 1, 1),
                column("VSX", self.query_vsx, 2, 1),
                column("GAIA_DR3", self.query_gaia_dr3, 4, self.max_concurrent),
            )
        return [(list(row), summarize_xmatch(list(row))) for row in zip(*columns)]

    async def crossmatch_all(self, ra_deg: float, dec_deg: float) -> Tuple[List[Dict[str, Any]], str]:
        """Query SIMBAD, AAVSO VSX, and Gaia DR3 concurrently using the shared rate-limit semaphore."""
        sem = self._shared_sem()
        headers = {"User-Agent": "BinML-Roman-Broker/1.0 (https://roman.bramhaand.com)"}
        async with httpx.AsyncClient(headers=headers, follow_redirects=False) as client:
            matches = list(await asyncio.gather(
                self.query_simbad(client, ra_deg, dec_deg, sem=sem),
                self.query_vsx(client, ra_deg, dec_deg, sem=sem),
                self.query_gaia_dr3(client, ra_deg, dec_deg, sem=sem),
            ))
        return matches, summarize_xmatch(matches)
