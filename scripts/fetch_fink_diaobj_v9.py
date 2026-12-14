#!/usr/bin/env python3
"""
Fetch native Vera C. Rubin Science Pipelines `diaObject` 6-band summary statistics
from Fink `/api/v1/objects` for all 2,515 objects in `real_rubin_v21_corpus.npz`.

Strictly zero-leakage pure physics:
  - `r:{u,g,r,i,z,y}_psfFluxMean / Sigma / Max / Min / MaxSlope / ErrMean / Ndata`
  - `r:{u,g,r,i,z,y}_scienceFluxMean` (total quiescent + transient flux -> 25th-mag colors!)
  - `r:{u,g,r,i,z,y}_fpFluxMean`
  - Derived host/quiescent template flux = `scienceFluxMean - psfFluxMean` in all 6 bands!
"""
from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np
import requests

BANDS = ("u", "g", "r", "i", "z", "y")
KEEP_SUFFIXES = (
    "psfFluxMean", "psfFluxSigma", "psfFluxMax", "psfFluxMin",
    "psfFluxMaxSlope", "psfFluxErrMean", "psfFluxNdata",
    "scienceFluxMean", "scienceFluxMeanErr", "fpFluxMean",
)
KEEP_COLS = [f"r:{b}_{s}" for b in BANDS for s in KEEP_SUFFIXES]


def fetch_batch(batch_oids: list[str]) -> dict[str, dict]:
    url = "https://api.lsst.fink-portal.org/api/v1/objects"
    payload = {
        "diaObjectId": ",".join(batch_oids),
        "columns": "r:diaObjectId," + ",".join(KEEP_COLS),
        "output-format": "json",
    }
    for attempt in range(3):
        try:
            r = requests.post(url, json=payload, timeout=25)
            if r.status_code == 200:
                rows = r.json()
                out = {}
                for row in rows:
                    oid = str(row.get("r:diaObjectId", ""))
                    if not oid:
                        continue
                    clean = {}
                    for k in KEEP_COLS:
                        v = row.get(k)
                        if v is not None:
                            try:
                                fv = float(v)
                                if np.isfinite(fv):
                                    clean[k[2:]] = fv  # strip 'r:'
                            except Exception:
                                pass
                    out[oid] = clean
                return out
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return {}


def main():
    t0 = time.time()
    corpus = np.load("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz", allow_pickle=True)
    oids = [str(o) for o in corpus["oids"]]
    out_p = Path("tmp/lsst_v5_cutouts/fink_diaobj_v9_2515.json")
    existing = json.loads(out_p.read_text()) if out_p.exists() else {}
    todo = [o for o in oids if o not in existing]
    print(f"Fetching Fink /objects diaObject summaries: todo={len(todo)}/{len(oids)}", flush=True)

    bs = 50
    batches = [todo[i : i + bs] for i in range(0, len(todo), bs)]
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_batch, b) for b in batches]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            existing.update(res)
            done += 1
            if done % 10 == 0 or done == len(batches):
                print(f"  batches {done}/{len(batches)} -> total={len(existing)}/{len(oids)} ({time.time()-t0:.1f}s)", flush=True)

    out_p.write_text(json.dumps(existing))
    n_ok = sum(1 for o in oids if o in existing and len(existing[o]) > 0)
    print(f"Done: {n_ok}/{len(oids)} non-empty diaObject summaries saved to {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
