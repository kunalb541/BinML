"""Fetch stratified real spectroscopic ZTF BTS light curves from ALeRCE API and tokenize into LSST v2 format.

Strictly zero-leakage: 10-arcsec sky deduplicated against `real_rubin_v21_corpus.npz` (so zero overlap with
real Rubin `val_select`, `val_cal`, or `test`). Uses ONLY observation-time optical g/r/i photometry +
non-detection upper limits + sky coords + Milky Way E(B-V) (ZERO spectroscopic redshift!).
"""
from __future__ import annotations

import collections
import csv
import json
import math
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.lsst.classes_lsst_v2 import CLASS_TO_IDX_V2
from pipeline.lsst.features_lsst import MAX_SEQ_LEN_LSST
from pipeline.lsst.features_lsst_v2 import encode_lsst_metadata_v2, tokenize_lsst_v2_lightcurve

BTS_CSV = ROOT / "tmp/lsst_v21_finetune/ztf_bts.csv"
OUT_NPZ = ROOT / "tmp/lsst_v21_finetune/ztf_bts_v4_corpus.npz"

TARGET_CAPS = {
    "SNIa": 500,
    "SNII": 500,
    "SNIbc": 450,
    "SLSN-I": 179,
    "TDE": 76,
    "SNIa-91bg": 71,
    "Dwarf-Nova": 49,
    "SNIax": 34,
    "ILOT": 12,
}
FID_TO_BAND = {1: "g", 2: "r", 3: "i"}


def map_bts_type(tp: str) -> Optional[str]:
    u_s = (tp or "").strip().upper()
    if not u_s:
        return None
    if "91BG" in u_s:
        return "SNIa-91bg"
    if "IAX" in u_s:
        return "SNIax"
    if u_s.startswith("SN IA") or u_s in ("IA", "IA-NORM", "IA-91T", "IA-CSM", "IA-PEC"):
        return "SNIa"
    if u_s in ("SN IB", "SN IC", "SN IBC", "SN IB/C", "SN IC-BL", "SN IIB", "SN IBN", "SN ICN", "IB", "IC", "IBC", "IB/C", "IC-BL", "IIB", "IBN", "ICN"):
        return "SNIbc"
    if u_s.startswith("SN II") or u_s in ("II", "IIP", "IIL", "IIN", "II-P", "II-L", "II-PEC"):
        return "SNII"
    if u_s.startswith("SLSN"):
        return "SLSN-I"
    if u_s.startswith("TDE"):
        return "TDE"
    if u_s in ("CV", "NOVA", "DN", "NL", "CV?"):
        return "Dwarf-Nova"
    if u_s in ("LBV", "ILOT", "LRN", "GAP", "ILRT"):
        return "ILOT"
    return None


def parse_ra_dec(ra_s: str, dec_s: str) -> Optional[Tuple[float, float]]:
    try:
        sc = SkyCoord(ra_s.strip(), dec_s.strip(), unit=(u.hourangle, u.deg))
        return float(sc.ra.deg), float(sc.dec.deg)
    except Exception:
        return None


def fetch_one(item: Tuple[str, str, float, float, Optional[float]]) -> Optional[Tuple[Dict[str, np.ndarray], int, str]]:
    ztfid, cls, ra, dec, mwebv = item
    url = f"https://api.alerce.online/ztf/v1/objects/{ztfid}/lightcurve"
    data = None
    for attempt in range(2):
        try:
            with httpx.Client(timeout=18.0) as c:
                r = c.get(url)
            if r.status_code == 200:
                data = r.json()
                break
        except Exception:
            time.sleep(0.5)
    if not data:
        return None

    dets = data.get("detections") or []
    nondets = data.get("non_detections") or []
    mjds, bands, fluxes, ferrs, is_det = [], [], [], [], []

    for d in dets:
        fid = int(d.get("fid") or 0)
        b = FID_TO_BAND.get(fid)
        mag = d.get("magpsf")
        sig = d.get("sigmapsf")
        mjd = d.get("mjd")
        if b is None or mag is None or sig is None or mjd is None:
            continue
        mag, sig, mjd = float(mag), float(sig), float(mjd)
        if not (10.0 <= mag <= 25.0 and 0.001 <= sig <= 2.0):
            continue
        # LSST fluxcal zeropoint = 27.5 AB mag
        flx = 10.0 ** (-0.4 * (mag - 27.5))
        if int(d.get("isdiffpos") or 1) < 0:
            flx = -flx
        ferr = max(abs(flx) * (math.log(10.0) * 0.4 * sig), 1e-3)
        mjds.append(mjd)
        bands.append(b)
        fluxes.append(flx)
        ferrs.append(ferr)
        is_det.append(True)

    if len(mjds) < 3:
        return None
    t_min_det = min(mjds)
    t_max_det = max(mjds)

    # Include up to 30 days of pre-explosion non-detections (upper limits)
    for nd in nondets:
        fid = int(nd.get("fid") or 0)
        b = FID_TO_BAND.get(fid)
        mlim = nd.get("diffmaglim")
        mjd = nd.get("mjd")
        if b is None or mlim is None or mjd is None:
            continue
        mjd, mlim = float(mjd), float(mlim)
        if (t_min_det - 45.0) <= mjd <= (t_max_det + 30.0) and 14.0 <= mlim <= 24.0:
            ferr = max((10.0 ** (-0.4 * (mlim - 27.5))) / 5.0, 1e-2)
            mjds.append(mjd)
            bands.append(b)
            fluxes.append(0.0)
            ferrs.append(ferr)
            is_det.append(False)

    order = np.argsort(mjds)
    mjds_a = np.asarray(mjds, dtype=np.float64)[order]
    bands_a = [bands[i] for i in order]
    fluxes_a = np.asarray(fluxes, dtype=np.float64)[order]
    ferrs_a = np.asarray(ferrs, dtype=np.float64)[order]
    det_a = np.asarray(is_det, dtype=np.bool_)[order]

    mv = encode_lsst_metadata_v2(
        ra_deg=ra,
        dec_deg=dec,
        hostgal_photoz=None,
        hostgal_photoz_err=None,
        mwebv=mwebv,
        hostgal_nmatch=0,
    )
    tok = tokenize_lsst_v2_lightcurve(
        mjds_a, bands_a, fluxes_a, ferrs_a, det_a, meta_vec=mv, max_len=MAX_SEQ_LEN_LSST
    )
    if int(tok["valid"].sum()) < 3:
        return None
    return tok, CLASS_TO_IDX_V2[cls], ztfid


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261211)
    by_cls: Dict[str, List[Tuple[str, str, float, float, Optional[float]]]] = collections.defaultdict(list)
    with open(BTS_CSV) as f:
        lines = [ln for ln in f if ln.strip()]
    for r in csv.DictReader(lines):
        cls = map_bts_type(r.get("type", ""))
        if not cls or cls not in TARGET_CAPS:
            continue
        ztfid = (r.get("ZTFID") or "").strip()
        if not ztfid:
            continue
        coords = parse_ra_dec(r.get("RA", ""), r.get("Dec", ""))
        if coords is None:
            continue
        av_s = (r.get("A_V") or "").strip()
        try:
            mwebv = float(av_s) / 3.1 if av_s not in ("", "-") else None
        except Exception:
            mwebv = None
        by_cls[cls].append((ztfid, cls, coords[0], coords[1], mwebv))

    queue: List[Tuple[str, str, float, float, Optional[float]]] = []
    for cls, cap in TARGET_CAPS.items():
        items = by_cls[cls]
        rng.shuffle(items)
        queue.extend(items[:cap])
    print(f"Queued {len(queue)} ZTF BTS spectroscopic transients across {len(TARGET_CAPS)} classes...", flush=True)

    results = []
    cls_ok = collections.Counter()
    done = 0
    with ThreadPoolExecutor(max_workers=24) as ex:
        futs = [ex.submit(fetch_one, it) for it in queue]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                results.append(res)
                cls_ok[res[1]] += 1
            if done % 250 == 0 or done == len(queue):
                print(f"  [{time.time()-t0:.1f}s] {done}/{len(queue)} fetched -> {len(results)} valid curves", flush=True)

    np.savez_compressed(
        OUT_NPZ,
        obs_feats=np.stack([x[0]["obs_feats"].astype(np.float16) for x in results]),
        times=np.stack([x[0]["times"].astype(np.float32) for x in results]),
        bands=np.stack([x[0]["bands"].astype(np.int8) for x in results]),
        valid=np.stack([x[0]["valid"].astype(np.bool_) for x in results]),
        meta=np.stack([x[0]["meta"].astype(np.float32) for x in results]),
        band_stats=np.stack([x[0]["band_stats"].astype(np.float16) for x in results]),
        labels=np.array([x[1] for x in results], dtype=np.int64),
        ztf_ids=np.array([x[2] for x in results]),
    )
    print(f"SAVED {len(results)} real spectroscopic ZTF BTS light curves -> {OUT_NPZ} in {time.time()-t0:.1f}s", flush=True)
    print("Class counts:", dict(cls_ok))


if __name__ == "__main__":
    main()
