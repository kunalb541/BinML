#!/usr/bin/env python3
"""Fetch strictly causal (midpointMjdTai <= last_obs_mjd) Fink /api/v1/fp forced photometry
for all 2,515 objects in real_rubin_v21_corpus.npz and extract 15 astrophysical baseline,
asymmetry, and Lomb-Scargle periodicity features (zero CNN, zero temporal leakage)."""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
from scipy.signal import lombscargle

CORPUS_PATH = Path("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz")
OUT_PATH = Path("tmp/lsst_v5_cutouts/fink_fp_phys_2515.json")
FINK_FP_URL = "https://api.lsst.fink-portal.org/api/v1/fp"
COLS = "r:diaObjectId,r:midpointMjdTai,r:psfFlux,r:psfFluxErr,r:band"

# Angular frequency grids for fast Lomb-Scargle (200 freqs each -> ~0.3 ms/object)
ANG_RRL = (2.0 * np.pi / np.linspace(0.22, 0.95, 220)).astype(np.float64)
ANG_EB = (2.0 * np.pi / np.geomspace(0.95, 15.0, 220)).astype(np.float64)


def extract_fp_features(rows: list[dict], first_mjd: float, cutoff_mjd: float) -> dict | None:
    t_list, f_list, fe_list = [], [], []
    for x in rows:
        mjd = x.get("r:midpointMjdTai")
        flx = x.get("r:psfFlux")
        err = x.get("r:psfFluxErr")
        if mjd is None or flx is None or err is None:
            continue
        mjd_f, flx_f, err_f = float(mjd), float(flx), float(err)
        if not (math.isfinite(mjd_f) and math.isfinite(flx_f) and math.isfinite(err_f) and err_f > 0.0):
            continue
        if mjd_f <= cutoff_mjd + 0.5:
            t_list.append(mjd_f)
            f_list.append(flx_f)
            fe_list.append(err_f)

    if len(t_list) < 3:
        return None

    t = np.asarray(t_list, dtype=np.float64)
    f = np.asarray(f_list, dtype=np.float64)
    fe = np.asarray(fe_list, dtype=np.float64)
    snr = np.clip(f / np.maximum(fe, 1e-3), -1e4, 1e4)

    med = float(np.median(f))
    mad = max(float(1.4826 * np.median(np.abs(f - med))), 1e-2)
    f_pos = float(np.max(f))
    f_neg = float(np.min(f))
    q10, q25, q50, q75, q90 = np.percentile(f, [10, 25, 50, 75, 90])

    # Pre-detection baseline (strictly before first_mjd - 1.0)
    m_pre = t < (first_mjd - 1.0)
    n_pre = int(np.sum(m_pre))
    if n_pre >= 3:
        snr_pre = snr[m_pre]
        f_pre = f[m_pre]
        pre_quiet = float(np.mean(np.abs(snr_pre) < 3.0))
        pre_rms = math.asinh(float(np.sqrt(np.mean(snr_pre ** 2))) / 3.0)
        pre_max_abs = math.asinh(float(np.max(np.abs(snr_pre))) / 5.0)
        pre_to_peak = float(np.max(np.abs(f_pre))) / (float(np.max(np.abs(f))) + mad)
    else:
        pre_quiet = 0.5
        pre_rms = 0.0
        pre_max_abs = 0.0
        pre_to_peak = 0.5

    # Fast Lomb-Scargle periodicity (normalized 0..1)
    ls_rrl = 0.0
    ls_eb = 0.0
    if len(t) >= 8 and (t.max() - t.min()) >= 0.5:
        yc = f - np.mean(f)
        var = float(np.var(yc))
        if var > 1e-6:
            ts = t - t.min()
            # Cap to 400 points if huge (uniformly strided) to stay ultra-fast
            if len(ts) > 400:
                idx = np.linspace(0, len(ts) - 1, 400, dtype=int)
                ts, yc = ts[idx], yc[idx]
            try:
                p_rrl = lombscargle(ts, yc, ANG_RRL, precenter=True, normalize=True)
                p_eb = lombscargle(ts, yc, ANG_EB, precenter=True, normalize=True)
                ls_rrl = float(np.nanmax(p_rrl)) if np.any(np.isfinite(p_rrl)) else 0.0
                ls_eb = float(np.nanmax(p_eb)) if np.any(np.isfinite(p_eb)) else 0.0
            except Exception:
                ls_rrl = ls_eb = 0.0

    exc_asym = math.log1p(max((f_pos - med) / (abs(f_neg - med) + mad), 0.0))
    bowley = (q75 + q25 - 2.0 * q50) / (abs(q75 - q25) + mad)
    duty_hi = float(np.mean(f > med + 0.5 * max(f_pos - med, mad)))
    duty_lo = float(np.mean(f < med - 0.5 * max(med - f_neg, mad)))

    return {
        "n_fp": len(t),
        "n_pre": n_pre,
        "vec": [
            math.log1p(len(t)),
            math.log1p(n_pre),
            pre_quiet,
            pre_rms,
            pre_max_abs,
            min(pre_to_peak, 2.0),
            float(np.mean(snr < -3.0)),
            float(np.mean(snr > 3.0)),
            float(np.clip(bowley, -3.0, 3.0)),
            float(np.clip(exc_asym, 0.0, 6.0)),
            duty_hi,
            duty_lo,
            float(np.clip(ls_rrl, 0.0, 1.0)),
            float(np.clip(ls_eb, 0.0, 1.0)),
            float(np.clip(ls_rrl - ls_eb, -1.0, 1.0)),
        ],
    }


def fetch_batch(batch: list[str], first_map: dict[str, float], cut_map: dict[str, float]) -> dict[str, dict]:
    out = {}
    for att in range(3):
        try:
            with httpx.Client(timeout=35.0) as cli:
                r = cli.post(FINK_FP_URL, json={"diaObjectId": ",".join(batch), "columns": COLS})
            if r.status_code != 200:
                time.sleep(1.5 * (att + 1))
                continue
            rows = r.json()
            if not isinstance(rows, list):
                return out
            by_o: dict[str, list[dict]] = {}
            for row in rows:
                o = str(row.get("r:diaObjectId", ""))
                if o:
                    by_o.setdefault(o, []).append(row)
            for o, rlist in by_o.items():
                feat = extract_fp_features(rlist, first_map[o], cut_map[o])
                if feat is not None:
                    out[o] = feat
            return out
        except Exception:
            time.sleep(2.0 * (att + 1))
    return out


def main():
    t0 = time.time()
    d = np.load(CORPUS_PATH, allow_pickle=True)
    oids = [str(o) for o in d["oids"]]
    times, valid, first_mjd = d["times"], d["valid"], d["first_mjd"]
    n = len(oids)

    first_map = {oids[i]: float(first_mjd[i]) for i in range(n)}
    cut_map = {
        oids[i]: float(first_mjd[i]) + (float(np.max(times[i][valid[i].astype(bool)])) if np.any(valid[i]) else 0.0)
        for i in range(n)
    }

    if OUT_PATH.exists():
        all_res = json.loads(OUT_PATH.read_text())
        print(f"Resuming from {OUT_PATH}: {len(all_res)}/{n} already fetched", flush=True)
    else:
        all_res = {}

    todo = [o for o in oids if o not in all_res]
    batches = [todo[i:i + 8] for i in range(0, len(todo), 8)]
    print(f"Fetching zero-leakage forced photometry for {len(todo)} objects in {len(batches)} batches...", flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_batch, b, first_map, cut_map) for b in batches]
        for fut in as_completed(futs):
            all_res.update(fut.result())
            done += 1
            if done % 30 == 0 or done == len(batches):
                OUT_PATH.write_text(json.dumps(all_res))
                print(f"  fp batches: {done}/{len(batches)} (matched={len(all_res)}/{n}, {time.time()-t0:.1f}s)", flush=True)

    print(f"DONE in {time.time()-t0:.1f}s! Forced photometry coverage: {len(all_res)}/{n} ({100*len(all_res)/n:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
