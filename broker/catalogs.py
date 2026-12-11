"""Live astronomical catalog cross-matching (SIMBAD TAP, AAVSO VSX, ESA Gaia DR3 TAP).

Adapted from ``kunalb541/Brahmaand`` (``src/data/cds.ts`` & ``src/data/vsx.ts``), with
strict timeouts, rate-limiting, graceful error handling, and SQLite caching so each
alerted Roman candidate is queried only once.

Cost: $0/month (uses public IVOA TAP / REST services only for alerted stars, never
mirroring terabytes of catalogs onto Lightsail).
"""
from __future__ import annotations

import asyncio
import math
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


class CatalogMatcher:
    """Async rate-limited cross-matcher against SIMBAD, AAVSO VSX, and Gaia DR3.

    Maintains a process-wide semaphore lazily bound to the active asyncio event loop so
    concurrent HTTP callers cannot bypass ``max_concurrent`` and trigger upstream IP bans.
    """

    def __init__(self, timeout_s: float = 8.0, max_concurrent: int = 3):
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
        if not (math.isfinite(ra_deg) and math.isfinite(dec_deg) and math.isfinite(radius_arcsec)):
            raise ValueError("coordinates and radius must be finite")
        if not (-90.0 <= dec_deg <= 90.0) or radius_arcsec <= 0.0:
            raise ValueError(f"invalid sky cone: ra={ra_deg}, dec={dec_deg}, r={radius_arcsec}")

    async def query_simbad(
        self, client: httpx.AsyncClient, ra_deg: float, dec_deg: float, radius_arcsec: float = 5.0,
        sem: Optional[asyncio.Semaphore] = None,
    ) -> Dict[str, Any]:
        self._validate_coords(ra_deg, dec_deg, radius_arcsec)
        sr_deg = radius_arcsec / 3600.0
        adql = (
            "SELECT TOP 5 main_id, otype, ra, dec, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_deg:.7f}, {dec_deg:.7f})) AS dist_deg "
            "FROM basic "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {sr_deg:.7f})) "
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
                resp.raise_for_status()
                payload = resp.json()
                rows = payload.get("data") or []
                if not rows:
                    return {"catalog": "SIMBAD", "matched": False, "status": "ok", "raw": {"count": 0, "mirror": tap_url}}
                main_id, otype, ra_m, dec_m, dist_deg = rows[0]
                sep = float(dist_deg) * 3600.0 if dist_deg is not None else (
                    angular_sep_deg(ra_deg, dec_deg, float(ra_m), float(dec_m)) * 3600.0
                )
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
            "ra": f"{ra_deg:.6f}",
            "dec": f"{dec_deg:.6f}",
            "radius": f"{radius_deg:.6f}",
            "format": "json",
        }
        try:
            if sem is not None:
                async with sem:
                    resp = await client.get(VSX_API_URL, params=params, timeout=self.timeout_s)
            else:
                resp = await client.get(VSX_API_URL, params=params, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            vsx_root = data.get("VSXObjects") if isinstance(data, dict) else None
            objs = vsx_root.get("VSXObject") if isinstance(vsx_root, dict) else []
            if isinstance(objs, dict):
                objs = [objs]
            if not isinstance(objs, list) or not objs:
                return {"catalog": "VSX", "matched": False, "status": "ok", "raw": {"count": 0}}

            best = None
            best_sep = 1e9
            for obj in objs:
                if not isinstance(obj, dict):
                    continue
                try:
                    ra_v = float(obj.get("RA2000"))
                    dec_v = float(obj.get("Declination2000"))
                except (TypeError, ValueError):
                    continue
                sep = angular_sep_deg(ra_deg, dec_deg, ra_v, dec_v) * 3600.0
                if sep <= radius_arcsec and sep < best_sep:
                    best_sep = sep
                    best = obj
            if best is None:
                return {"catalog": "VSX", "matched": False, "status": "ok", "raw": {"count": 0}}

            period = None
            if best.get("Period") not in (None, ""):
                try:
                    period = float(best["Period"])
                except ValueError:
                    period = None
            return {
                "catalog": "VSX",
                "matched": True,
                "match_name": str(best.get("Name", "")).strip() or None,
                "otype": str(best.get("VariabilityType", "")).strip() or None,
                "sep_arcsec": round(best_sep, 3),
                "period_days": period,
                "status": "ok",
                "raw": {
                    "oid": best.get("OID"),
                    "max_mag": best.get("MaxMag"),
                    "min_mag": best.get("MinMag"),
                    "n_within_radius": len(objs),
                },
            }
        except Exception as exc:
            return {"catalog": "VSX", "matched": False, "status": "error", "raw": {"error": str(exc)}}

    async def query_gaia_dr3(
        self, client: httpx.AsyncClient, ra_deg: float, dec_deg: float, radius_arcsec: float = 3.0,
        sem: Optional[asyncio.Semaphore] = None,
    ) -> Dict[str, Any]:
        self._validate_coords(ra_deg, dec_deg, radius_arcsec)
        sr_deg = radius_arcsec / 3600.0
        adql = (
            "SELECT TOP 3 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, parallax_over_error, pm, pmra, pmdec, "
            "ruwe, classprob_dsc_combmod_star, classprob_dsc_combmod_galaxy, classprob_dsc_combmod_quasar, phot_variable_flag, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_deg:.7f}, {dec_deg:.7f})) AS dist_deg "
            "FROM gaiadr3.gaia_source "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {sr_deg:.7f})) "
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
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("data") or []
            if not rows:
                return {"catalog": "GAIA_DR3", "matched": False, "status": "ok", "raw": {"count": 0}}
            (
                src_id, ra_g, dec_g, mag_g, bp_rp, plx, plx_snr, pm, pmra, pmdec,
                ruwe, p_star, p_gal, p_qso, var_flag, dist_deg,
            ) = rows[0]
            sep = float(dist_deg) * 3600.0 if dist_deg is not None else (
                angular_sep_deg(ra_deg, dec_deg, float(ra_g), float(dec_g)) * 3600.0
            )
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
                "raw": {"source_id": str(src_id), "n_within_radius": len(rows)},
            }
        except Exception as exc:
            return {"catalog": "GAIA_DR3", "matched": False, "status": "error", "raw": {"error": str(exc)}}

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
