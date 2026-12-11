#!/usr/bin/env python3
"""Fetch zero-leakage 3-channel [Science, Template, Difference] Rubin cutouts from Fink LSST API
for all 2,515 objects in real_rubin_v21_corpus.npz."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np

CORPUS_PATH = Path("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz")
OUT_DIR = Path("tmp/lsst_v5_cutouts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SRC_CACHE = OUT_DIR / "fink_best_dsid.json"
OUT_NPZ = OUT_DIR / "real_rubin_v5_cutouts.npz"
FINK_BASE = "https://api.lsst.fink-portal.org"
TARGET_SIZE = 32


def center_pad_or_crop(arr: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 2 or a.size == 0:
        return np.zeros((size, size), dtype=np.float32)
    finite = a[np.isfinite(a)]
    fill = float(np.median(finite)) if finite.size > 0 else 0.0
    a = np.where(np.isfinite(a), a, fill)
    h, w = a.shape
    out = np.full((size, size), fill, dtype=np.float32)
    # Center crop if larger, center place if smaller
    sy = max(0, (h - size) // 2)
    sx = max(0, (w - size) // 2)
    dy = max(0, (size - h) // 2)
    dx = max(0, (size - w) // 2)
    ch = min(h, size)
    cw = min(w, size)
    out[dy:dy + ch, dx:dx + cw] = a[sy:sy + ch, sx:sx + cw]
    return out


def fetch_sources_batch(batch_oids: list[str], max_mjd_map: dict[str, float]) -> dict[str, dict]:
    out = {}
    for attempt in range(3):
        try:
            with httpx.Client(timeout=25.0) as cli:
                r = cli.post(
                    f"{FINK_BASE}/api/v1/sources",
                    json={
                        "diaObjectId": ",".join(batch_oids),
                        "columns": "r:diaObjectId,r:diaSourceId,r:midpointMjdTai,r:snr",
                    },
                )
            if r.status_code != 200:
                time.sleep(1.0 * (attempt + 1))
                continue
            rows = r.json()
            if not isinstance(rows, list):
                return out
            by_oid: dict[str, list[dict]] = {}
            for row in rows:
                o = str(row.get("r:diaObjectId", ""))
                if o:
                    by_oid.setdefault(o, []).append(row)
            for o, rlist in by_oid.items():
                cutoff = max_mjd_map.get(o, 1e9)
                elig = [
                    x for x in rlist
                    if x.get("r:diaSourceId") is not None
                    and float(x.get("r:midpointMjdTai") or 0.0) <= cutoff + 0.5
                ]
                pool = elig if elig else [x for x in rlist if x.get("r:diaSourceId") is not None]
                if not pool:
                    continue
                best = max(pool, key=lambda x: abs(float(x.get("r:snr") or 0.0)))
                out[o] = {
                    "dsid": str(best["r:diaSourceId"]),
                    "snr": float(best.get("r:snr") or 0.0),
                    "mjd": float(best.get("r:midpointMjdTai") or 0.0),
                    "within_cutoff": bool(elig),
                }
            return out
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return out


def fetch_cutout_one(idx: int, dsid: str) -> tuple[int, np.ndarray | None]:
    for attempt in range(3):
        try:
            with httpx.Client(timeout=20.0) as cli:
                r = cli.post(
                    f"{FINK_BASE}/api/v1/cutouts",
                    json={"diaSourceId": dsid, "kind": "All", "output-format": "array"},
                )
            if r.status_code != 200:
                time.sleep(0.5 * (attempt + 1))
                continue
            j = r.json()
            if not isinstance(j, dict):
                return idx, None
            sci = j.get("b:cutoutScience")
            tpl = j.get("b:cutoutTemplate")
            dif = j.get("b:cutoutDifference")
            if sci is None or tpl is None or dif is None:
                return idx, None
            stack = np.stack([
                center_pad_or_crop(sci),
                center_pad_or_crop(tpl),
                center_pad_or_crop(dif),
            ], axis=0)
            return idx, stack
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return idx, None


def main():
    t0 = time.time()
    d = np.load(CORPUS_PATH, allow_pickle=True)
    oids = [str(o) for o in d["oids"]]
    times = d["times"]
    valid = d["valid"]
    first_mjd = d["first_mjd"]
    n = len(oids)

    max_mjd_map = {}
    for i in range(n):
        v = valid[i].astype(bool)
        dt = float(np.max(times[i][v])) if np.any(v) else 0.0
        max_mjd_map[oids[i]] = float(first_mjd[i]) + dt

    # Step 1: Resolve best diaSourceId per diaObjectId
    if SRC_CACHE.exists():
        best_map = json.loads(SRC_CACHE.read_text())
        print(f"Loaded {len(best_map)} cached diaSourceIds from {SRC_CACHE}", flush=True)
    else:
        best_map = {}

    missing_oids = [o for o in oids if o not in best_map]
    if missing_oids:
        batches = [missing_oids[i:i + 25] for i in range(0, len(missing_oids), 25)]
        print(f"Fetching diaSourceIds for {len(missing_oids)} objects in {len(batches)} batches...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_sources_batch, b, max_mjd_map) for b in batches]
            done = 0
            for fut in as_completed(futs):
                best_map.update(fut.result())
                done += 1
                if done % 20 == 0 or done == len(batches):
                    print(f"  sources batches: {done}/{len(batches)} (matched={len(best_map)}/{n}, {time.time()-t0:.1f}s)", flush=True)
        SRC_CACHE.write_text(json.dumps(best_map))

    # Step 2: Fetch 3-channel cutouts (resumable)
    if OUT_NPZ.exists():
        prev = np.load(OUT_NPZ, allow_pickle=True)
        cutouts = prev["cutouts"].copy()
        has_cutout = prev["has_cutout"].copy()
        dsids = prev["dsids"].copy()
        snr_used = prev["snr_used"].copy()
        print(f"Resuming from {OUT_NPZ}: {int(has_cutout.sum())}/{n} already fetched", flush=True)
    else:
        cutouts = np.zeros((n, 3, TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
        has_cutout = np.zeros((n,), dtype=bool)
        dsids = np.array([""] * n, dtype="<U32")
        snr_used = np.zeros((n,), dtype=np.float32)

    todo = []
    for i, o in enumerate(oids):
        if has_cutout[i]:
            continue
        info = best_map.get(o)
        if info and info.get("dsid"):
            dsids[i] = info["dsid"]
            snr_used[i] = float(info.get("snr", 0.0))
            todo.append((i, info["dsid"]))

    print(f"Fetching 3-channel cutouts for {len(todo)} remaining objects...", flush=True)
    done = 0
    ok = int(has_cutout.sum())
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_cutout_one, i, dsid) for i, dsid in todo]
        for fut in as_completed(futs):
            idx, stack = fut.result()
            done += 1
            if stack is not None:
                cutouts[idx] = stack
                has_cutout[idx] = True
                ok += 1
            if done % 250 == 0 or done == len(todo):
                np.savez_compressed(
                    OUT_NPZ,
                    oids=np.array(oids),
                    dsids=dsids,
                    cutouts=cutouts,
                    has_cutout=has_cutout,
                    snr_used=snr_used,
                )
                print(f"  cutouts: {done}/{len(todo)} (total_ok={ok}/{n}, {time.time()-t0:.1f}s)", flush=True)

    # Final summary by split
    splits = d["splits"]
    print(f"\nDONE in {time.time()-t0:.1f}s! Coverage: {int(has_cutout.sum())}/{n} ({100*has_cutout.mean():.1f}%)", flush=True)
    for sp in np.unique(splits):
        m = splits == sp
        print(f"  {sp:12s}: {int(has_cutout[m].sum()):4d}/{int(m.sum()):4d} ({100*has_cutout[m].mean():.1f}%)", flush=True)


if __name__ == "__main__":
    main()
