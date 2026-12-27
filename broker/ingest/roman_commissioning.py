"""Real Roman bulge light curves from the public commissioning data at MAST.

Program 1054 ("CAR-910 Early GBTDS observations") watched six bulge fields for about eight hours
on 2026-09-29/30: 35 F146 exposures per field over 5.4 h, then five each in F087 and F213. STScI
publishes one source catalog per exposure and detector (Level 4 ``*_cat.parquet``), with PSF flux
in nJy. This module matches one detector's catalogs into light curves, without any image download.

Limits of these data:
  - Commissioning data, not survey quality. The program's 2026-09-15 visits are left out: their
    fluxes disagree with the later ones by 0.3 to 0.9 mag.
  - The catalogs reach only about F146 = 19.
  - The catalogs' own flux errors are far smaller than the measured scatter, so each star's
    scatter is used as its error when it is larger.
  - 5.4 hours is a very short part of BinML's 72-day window. No class but Flat means much here.
"""
from __future__ import annotations

import io
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

MAST_BUCKET_URL = "https://stpubdata.s3.us-east-1.amazonaws.com/"
VISIT_PREFIX = "roman/public/1054/L4/r0105402002"   # the visits of 2026-09-29/30
N_FIELDS = 6
START_MJD = 61312.0                                 # 2026-09-29 00:00 UTC
AB_ZERO_NJY = 31.4
MATCH_ARCSEC = 0.05
_BANDS = ("F146", "F087", "F213")
_NAME = re.compile(r"r\d{16}(\d{3})_\d{4}_wfi(\d{2})_(f\d{3})_cat\.parquet$")
_COLUMNS = ["ra_psf", "dec_psf", "psf_flux", "psf_flux_err", "psf_flags", "nn_distance"]


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=90) as response:
        return response.read()


def list_catalogs(field: int = 1, detector: int = 1) -> List[str]:
    """Keys of the F146, F087 and F213 catalogs of one field (1 to 6) and detector (1 to 18)."""
    if not 1 <= field <= N_FIELDS or not 1 <= detector <= 18:
        raise ValueError(f"field must be 1-{N_FIELDS} and detector 1-18, got {field} and {detector}")
    keys: List[str] = []
    token = ""
    while True:
        query = {"list-type": "2", "prefix": VISIT_PREFIX}
        if token:
            query["continuation-token"] = token
        root = ET.fromstring(_get(MAST_BUCKET_URL + "?" + urllib.parse.urlencode(query)))
        for node in root.iterfind(".//{*}Key"):
            m = _NAME.search(node.text or "")
            # Every pass visits the six fields in the same order.
            if (m and int(m.group(2)) == detector and m.group(3).upper() in _BANDS
                    and (int(m.group(1)) - 1) % N_FIELDS == field - 1):
                keys.append(node.text)
        token = root.findtext("{*}NextContinuationToken") or ""
        if not token:
            return keys


def read_catalog(data: bytes) -> Dict[str, Any]:
    """One exposure's usable stars, with its band, mid-exposure MJD (UTC) and pointing."""
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(data), columns=_COLUMNS)
    meta = {k.decode(): v.decode() for k, v in (table.schema.metadata or {}).items()}
    start, end = (datetime.fromisoformat(meta[f"roman.meta.exposure.{k}_time"]) for k in ("start", "end"))
    mid = start + (end - start) / 2
    col = {c: table[c].to_numpy() for c in _COLUMNS}
    ok = np.isfinite(col["ra_psf"]) & np.isfinite(col["dec_psf"]) & (col["psf_flux"] > 0) & (col["psf_flags"] == 0)
    return {
        "band": meta["roman.meta.instrument.optical_element"],
        "mjd": (mid - datetime(1858, 11, 17)).total_seconds() / 86400.0,
        "target": (float(meta["roman.meta.pointing.target_ra"]), float(meta["roman.meta.pointing.target_dec"])),
        **{c: v[ok].astype(np.float64) for c, v in col.items() if c != "psf_flags"},
    }


def _match(ref: np.ndarray, xy: np.ndarray, radius: float) -> np.ndarray:
    """Index in ``xy`` of the nearest source within ``radius`` of each ``ref`` position, else -1."""
    best = np.full(len(ref), -1)
    dist = np.full(len(ref), radius)
    if not len(xy):
        return best
    low = np.minimum(ref.min(0), xy.min(0)) - 2 * radius
    span = int((max(ref[:, 1].max(), xy[:, 1].max()) - low[1]) / radius) + 4
    a, b = np.floor((ref - low) / radius).astype(np.int64), np.floor((xy - low) / radius).astype(np.int64)
    key = b[:, 0] * span + b[:, 1]
    order = np.argsort(key, kind="stable")
    key = key[order]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            want = (a[:, 0] + dx) * span + a[:, 1] + dy
            pos, stop = np.searchsorted(key, want), np.searchsorted(key, want, side="right")
            while True:                              # every source that shares the cell
                has = np.flatnonzero(pos < stop)
                if not len(has):
                    break
                cand = order[pos[has]]
                d = np.hypot(*(xy[cand] - ref[has]).T)
                closer = d < dist[has]
                best[has[closer]], dist[has[closer]] = cand[closer], d[closer]
                pos[has] += 1
    return best


def build_light_curves(exposures: Sequence[Dict[str, Any]], min_fraction: float = 0.8) -> Dict[str, Any]:
    """Match exposures of one field and detector into light curves of the well-observed stars.

    The F146 exposure with the most stars is the reference. Every exposure is shifted onto it, and
    F146 exposures are also scaled to it, both by the median over its bright isolated stars.
    """
    f146 = [e for e in exposures if e["band"] == "F146"]
    if not f146:
        raise ValueError("no F146 exposure to build light curves from")
    ref = max(f146, key=lambda e: len(e["ra_psf"]))
    ra0, dec0 = float(np.median(ref["ra_psf"])), float(np.median(ref["dec_psf"]))

    def plane(e):
        return np.c_[(e["ra_psf"] - ra0) * np.cos(np.radians(dec0)), e["dec_psf"] - dec0] * 3600.0

    ref_xy = plane(ref)
    ref_mag = AB_ZERO_NJY - 2.5 * np.log10(ref["psf_flux"])
    good = (ref["nn_distance"] > 0.5) & (ref_mag > 17.0) & (ref_mag < 19.0)
    exposures = sorted(exposures, key=lambda e: e["mjd"])
    mag = np.full((len(exposures), len(ref_xy)), np.nan)
    err = mag.copy()
    for i, e in enumerate(exposures):
        xy = plane(e)
        j = _match(ref_xy[good], xy, 0.3)
        if (j >= 0).any():
            xy = xy - np.median(xy[j[j >= 0]] - ref_xy[good][j >= 0], axis=0)
        j = _match(ref_xy, xy, MATCH_ARCSEC)
        hit = j >= 0
        flux = e["psf_flux"][j[hit]]
        mag[i, hit] = AB_ZERO_NJY - 2.5 * np.log10(flux)
        err[i, hit] = 1.0857362 * e["psf_flux_err"][j[hit]] / flux
        if e["band"] == "F146" and (hit & good).any():
            mag[i] -= np.nanmedian((mag[i] - ref_mag)[good])
    band = np.array([e["band"] for e in exposures])
    keep = np.isfinite(mag[band == "F146"]).mean(0) >= min_fraction
    f = mag[band == "F146"][:, keep]
    base = np.nanmedian(f, axis=0) if keep.any() else np.empty(0)
    scatter = 1.4826 * np.nanmedian(np.abs(f - base), axis=0) if keep.any() else np.empty(0)
    return {"mjd": np.array([e["mjd"] for e in exposures]), "band": band, "mag": mag[:, keep],
            "err": np.fmax(err[:, keep], scatter), "base": base, "scatter": scatter,
            "ra": ref["ra_psf"][keep], "dec": ref["dec_psf"][keep]}


def load_light_curves(cache_path: str, field: int = 1, detector: int = 1):
    """Light curves of one field and detector as a table, downloaded once and then cached."""
    import pandas as pd

    root, ext = os.path.splitext(cache_path)
    path = f"{root}_1054_f{int(field)}_wfi{int(detector):02d}{ext or '.parquet'}"
    if os.path.isfile(path):
        return pd.read_parquet(path)
    keys = list_catalogs(field, detector)
    if not keys:
        raise RuntimeError("MAST lists no catalog for this field and detector")
    with ThreadPoolExecutor(8) as pool:
        exposures = list(pool.map(lambda k: read_catalog(_get(MAST_BUCKET_URL + k)), keys))
    pointing = np.array([e["target"] for e in exposures])
    if np.ptp(pointing, axis=0).max() > 0.05:
        raise RuntimeError("the visits selected do not share one pointing")
    lc = build_light_curves(exposures)
    epoch, star = np.nonzero(np.isfinite(lc["mag"]))
    df = pd.DataFrame({
        "oid": [f"ROMAN-1054-{r:.6f}{d:+.6f}" for r, d in zip(lc["ra"][star], lc["dec"][star])],
        "ra": lc["ra"][star], "dec": lc["dec"][star], "m_base": lc["base"][star],
        "band": lc["band"][epoch], "mjd": lc["mjd"][epoch],
        "mag": lc["mag"][epoch, star], "mag_err": lc["err"][epoch, star],
    })
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    return df


def commissioning_events(cache_path: str, n_events: int, seed: int) -> Tuple[List[Dict[str, Any]], float]:
    """A random sample of real stars in the replay's event layout, and the MJD of its day 0.

    The baseline is the star's median over the same hours, so an event longer than the run is
    absorbed into it. No star has a known class: these events carry no truth label.
    """
    df = load_light_curves(cache_path)
    oids = np.sort(df["oid"].unique())
    picked = np.random.default_rng(seed).choice(oids, min(int(n_events), len(oids)), replace=False)
    events = []
    for oid, star in df[df["oid"].isin(picked)].groupby("oid", sort=True):
        first = star.iloc[0]
        events.append({
            "oid": oid, "name": oid, "ra_deg": float(first["ra"]), "dec_deg": float(first["dec"]),
            "field": "ROMAN-1054-F1", "m_base_ref": round(float(first["m_base"]), 4),
            "baseline_source": "commissioning_run_median", "t_start_mjd": START_MJD, "sim_truth": None,
            "bands": {b: (g["mjd"].to_numpy() - START_MJD, g["mag"].to_numpy(), g["mag_err"].to_numpy())
                      for b, g in star.sort_values("mjd").groupby("band")},
        })
    return events, START_MJD
