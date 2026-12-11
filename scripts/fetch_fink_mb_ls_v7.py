#!/usr/bin/env python3
"""Fetch strictly causal Fink /api/v1/fp forced photometry for all 2,515 objects and compute
TRUE Multi-Band Lomb-Scargle (per-band centered/normalized joint periodogram), harmonic ratio
P(2f)/P(f), phase-folded skewness (RRL sawtooth vs EB symmetric dips), and outburst FWHM
(zero label leakage, zero CNN)."""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
from scipy.signal import lombscargle

CORPUS_PATH = Path("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz")
OUT_PATH = Path("tmp/lsst_v5_cutouts/fink_mb_ls_v7_2515.json")
FINK_FP_URL = "https://api.lsst.fink-portal.org/api/v1/fp"
COLS = "r:diaObjectId,r:midpointMjdTai,r:psfFlux,r:psfFluxErr,r:band"

FREQS_RRL = np.linspace(1.0 / 0.95, 1.0 / 0.22, 240)
FREQS_EB = np.geomspace(1.0 / 15.0, 1.0 / 0.95, 240)
ANG_RRL = (2.0 * np.pi * FREQS_RRL).astype(np.float64)
ANG_EB = (2.0 * np.pi * FREQS_EB).astype(np.float64)


def multiband_ls(t_by_band: dict[str, tuple[np.ndarray, np.ndarray]], ang_grid: np.ndarray) -> np.ndarray:
    acc = np.zeros_like(ang_grid, dtype=np.float64)
    w_tot = 0.0
    for b, (tb, fb) in t_by_band.items():
        if len(tb) < 6 or (tb.max() - tb.min()) < 0.4:
            continue
        yc = fb - np.mean(fb)
        sd = float(np.std(yc))
        if sd < 1e-5:
            continue
        yn = yc / sd
        ts = tb - tb.min()
        if len(ts) > 250:
            idx = np.linspace(0, len(ts) - 1, 250, dtype=int)
            ts, yn = ts[idx], yn[idx]
        try:
            pw = lombscargle(ts, yn, ang_grid, precenter=True, normalize=True)
            pw = np.where(np.isfinite(pw), pw, 0.0)
            w = float(len(ts))
            acc += w * pw
            w_tot += w
        except Exception:
            continue
    return (acc / w_tot) if w_tot > 0.0 else acc


def extract_v7_fp(rows: list[dict], first_mjd: float, cutoff_mjd: float) -> dict | None:
    by_b: dict[str, list[tuple[float, float, float]]] = {}
    all_t, all_f, all_fe = [], [], []
    for x in rows:
        mjd, flx, err, bnd = x.get("r:midpointMjdTai"), x.get("r:psfFlux"), x.get("r:psfFluxErr"), x.get("r:band")
        if mjd is None or flx is None or err is None or not bnd:
            continue
        m_f, f_f, e_f = float(mjd), float(flx), float(err)
        if not (math.isfinite(m_f) and math.isfinite(f_f) and math.isfinite(e_f) and e_f > 0.0):
            continue
        if m_f <= cutoff_mjd + 0.5:
            b = str(bnd).strip().lower()
            by_b.setdefault(b, []).append((m_f, f_f, e_f))
            all_t.append(m_f)
            all_f.append(f_f)
            all_fe.append(e_f)

    if len(all_t) < 4:
        return None

    t = np.asarray(all_t, dtype=np.float64)
    f = np.asarray(all_f, dtype=np.float64)
    fe = np.asarray(all_fe, dtype=np.float64)
    t_by_band = {
        b: (np.asarray([r[0] for r in v], dtype=np.float64), np.asarray([r[1] for r in v], dtype=np.float64))
        for b, v in by_b.items()
    }

    pw_rrl = multiband_ls(t_by_band, ANG_RRL)
    pw_eb = multiband_ls(t_by_band, ANG_EB)
    i_rrl = int(np.argmax(pw_rrl))
    i_eb = int(np.argmax(pw_eb))
    p_mb_rrl = float(pw_rrl[i_rrl])
    p_mb_eb = float(pw_eb[i_eb])

    # Best period & harmonic ratio P(2f)/P(f) — EBs have strong 2f harmonic (double eclipse per orbit)!
    if p_mb_rrl >= p_mb_eb:
        best_f = float(FREQS_RRL[i_rrl])
        best_p = p_mb_rrl
    else:
        best_f = float(FREQS_EB[i_eb])
        best_p = p_mb_eb

    harm_ang = np.asarray([2.0 * np.pi * best_f, 2.0 * np.pi * (2.0 * best_f), 2.0 * np.pi * (0.5 * best_f)], dtype=np.float64)
    pw_h = multiband_ls(t_by_band, harm_ang)
    p_f1 = max(float(pw_h[0]), 1e-4)
    harm_2f_ratio = float(np.clip(pw_h[1] / p_f1, 0.0, 3.0))
    harm_half_ratio = float(np.clip(pw_h[2] / p_f1, 0.0, 3.0))

    # Dominant band phase-folded rise-vs-fall asymmetry (RRL: sharp rise <0.25 phase; EB: symmetric ~0.5!)
    dom_b = max(t_by_band.keys(), key=lambda k: len(t_by_band[k][0]))
    tb, fb = t_by_band[dom_b]
    phase = ((tb - tb.min()) * best_f) % 1.0
    # Shift phase so minimum flux is at phase=0
    ph_min = float(phase[int(np.argmin(fb))])
    ph_max = float(phase[int(np.argmax(fb))])
    rise_phase = (ph_max - ph_min) % 1.0  # RRL ~0.15-0.30, EB ~0.25 or 0.50
    med_b = float(np.median(fb))
    mad_b = max(float(1.4826 * np.median(np.abs(fb - med_b))), 1e-2)
    dom_skew = float(np.clip((np.percentile(fb, 90) + np.percentile(fb, 10) - 2.0 * med_b) / (np.percentile(fb, 90) - np.percentile(fb, 10) + mad_b), -3.0, 3.0))

    # Outburst / transient width (FWHM days above half-peak in dominant band)
    ord_b = np.argsort(tb)
    tb_s, fb_s = tb[ord_b], fb[ord_b]
    fp_b = float(np.max(fb_s))
    above_half = fb_s > (med_b + 0.5 * max(fp_b - med_b, mad_b))
    fwhm_days = float(tb_s[above_half][-1] - tb_s[above_half][0]) if np.sum(above_half) >= 2 else 0.0
    # Post-peak slope (15..45d after peak — separates SNII plateau from SNIa/SNIbc!)
    t_pk = float(tb_s[int(np.argmax(fb_s))])
    m_post = (tb_s >= t_pk + 5.0) & (tb_s <= t_pk + 45.0)
    if np.sum(m_post) >= 3:
        dt_p = tb_s[m_post] - t_pk
        df_p = (fb_s[m_post] - fp_b) / (abs(fp_b - med_b) + mad_b)
        post_slope = float(np.clip(np.polyfit(dt_p, df_p, 1)[0] * 30.0, -5.0, 5.0))
    else:
        post_slope = 0.0

    # Peak color g - r & r - i (in magnitudes from positive peak fluxes per band)
    def _band_pk_mag(bname):
        if bname not in t_by_band:
            return None
        pk = float(np.max(t_by_band[bname][1]))
        return (27.5 - 2.5 * math.log10(pk * 10 ** ((27.5 - 31.4) / 2.5))) if pk > 10.0 else None

    mg, mr, mi = _band_pk_mag("g"), _band_pk_mag("r"), _band_pk_mag("i")
    gr_pk = float(np.clip(mg - mr, -3.0, 4.0)) if (mg is not None and mr is not None) else 0.0
    ri_pk = float(np.clip(mr - mi, -3.0, 4.0)) if (mr is not None and mi is not None) else 0.0
    has_gr = 1.0 if (mg is not None and mr is not None) else 0.0

    return {
        "vec": [
            float(np.clip(p_mb_rrl, 0.0, 1.0)),
            float(np.clip(p_mb_eb, 0.0, 1.0)),
            float(np.clip(p_mb_rrl - p_mb_eb, -1.0, 1.0)),
            math.log10(max(1.0 / max(best_f, 1e-4), 0.1)),
            harm_2f_ratio,
            harm_half_ratio,
            rise_phase,
            dom_skew,
            math.log1p(max(fwhm_days, 0.0)),
            post_slope,
            gr_pk,
            ri_pk,
            has_gr,
        ]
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
            by_o: dict[str, list[dict]] = {}
            for row in r.json():
                o = str(row.get("r:diaObjectId", ""))
                if o:
                    by_o.setdefault(o, []).append(row)
            for o, rlist in by_o.items():
                res = extract_v7_fp(rlist, first_map[o], cut_map[o])
                if res is not None:
                    out[o] = res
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
    batches = [oids[i:i + 8] for i in range(0, n, 8)]
    all_res = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_batch, b, first_map, cut_map) for b in batches]
        done = 0
        for fut in as_completed(futs):
            all_res.update(fut.result())
            done += 1
            if done % 40 == 0 or done == len(batches):
                print(f"  mb-ls batches: {done}/{len(batches)} (matched={len(all_res)}/{n}, {time.time()-t0:.1f}s)", flush=True)
    OUT_PATH.write_text(json.dumps(all_res))
    print(f"DONE in {time.time()-t0:.1f}s! MB-LS coverage: {len(all_res)}/{n}")


if __name__ == "__main__":
    main()
