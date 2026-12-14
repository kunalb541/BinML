#!/usr/bin/env python3
"""Fetch strictly leak-free physical host (Legacy DR8 photo-z/pstar, MANGROVE lum_dist)
and native Rubin PSF-shape/dipole measurements from Fink /api/v1/sources for all 2,515 objects.
NOTE: Explicitly EXCLUDES all label catalogs (VSX, Milliquas, GCVS, SIMBAD, TNS, Fink ML classifiers)
to guarantee 100% zero label leakage on RealTest and FutureTNS."""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np

CORPUS_PATH = Path("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz")
OUT_PATH = Path("tmp/lsst_v5_cutouts/fink_v7_host_shape_2515.json")
FINK_URL = "https://api.lsst.fink-portal.org/api/v1/sources"
COLS = ",".join([
    "r:diaObjectId", "r:midpointMjdTai", "r:band",
    "r:psfFlux", "r:psfFluxErr", "r:templateFlux", "r:templateFluxErr",
    "r:scienceFlux", "r:scienceFluxErr",
    "r:ixx", "r:iyy", "r:ixxPSF", "r:iyyPSF",
    "r:psfChi2", "r:psfNdata", "r:isDipole", "r:dipoleChi2",
    "f:xm_legacydr8_zphot", "f:xm_legacydr8_e_zphot", "f:xm_legacydr8_fqual", "f:xm_legacydr8_pstar",
    "f:xm_mangrove_ang_dist", "f:xm_mangrove_lum_dist",
])


def _f(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def fetch_batch(batch: list[str], cut_map: dict[str, float]) -> dict[str, dict]:
    out = {}
    for att in range(3):
        try:
            with httpx.Client(timeout=30.0) as cli:
                r = cli.post(FINK_URL, json={"diaObjectId": ",".join(batch), "columns": COLS})
            if r.status_code != 200:
                time.sleep(1.2 * (att + 1))
                continue
            by_o: dict[str, list[dict]] = {}
            for row in r.json():
                o = str(row.get("r:diaObjectId", ""))
                if o:
                    by_o.setdefault(o, []).append(row)
            for o, rlist in by_o.items():
                cut = cut_map.get(o, 1e9)
                elig = [x for x in rlist if (_f(x.get("r:midpointMjdTai")) or 0.0) <= cut + 0.5]
                pool = elig if elig else rlist
                if not pool:
                    continue

                # Physical host properties (time-invariant sky context from Legacy DR8 & MANGROVE)
                zphots = [_f(x.get("f:xm_legacydr8_zphot")) for x in pool]
                zphots = [v for v in zphots if v is not None and 0.0 < v < 5.0]
                ezphots = [_f(x.get("f:xm_legacydr8_e_zphot")) for x in pool]
                ezphots = [v for v in ezphots if v is not None and v >= 0.0]
                pstars = [_f(x.get("f:xm_legacydr8_pstar")) for x in pool]
                pstars = [v for v in pstars if v is not None and 0.0 <= v <= 1.0]
                fquals = [_f(x.get("f:xm_legacydr8_fqual")) for x in pool]
                fquals = [v for v in fquals if v is not None]
                m_ang = [_f(x.get("f:xm_mangrove_ang_dist")) for x in pool]
                m_ang = [v for v in m_ang if v is not None and v >= 0.0]
                m_dl = [_f(x.get("f:xm_mangrove_lum_dist")) for x in pool]
                m_dl = [v for v in m_dl if v is not None and v > 0.0]

                # Native Rubin PSF shape / second-moment / reduced chi2 / dipole / template SNR
                size_ratios, rchi2s, dip_flags, tpl_snrs, sci_snrs = [], [], [], [], []
                peak_r_nJy = None
                for x in pool:
                    ixx, iyy = _f(x.get("r:ixx")), _f(x.get("r:iyy"))
                    ixxp, iyyp = _f(x.get("r:ixxPSF")), _f(x.get("r:iyyPSF"))
                    if ixx is not None and iyy is not None and ixxp is not None and iyyp is not None:
                        den = ixxp + iyyp
                        if den > 0.1 and (ixx + iyy) > 0.0:
                            size_ratios.append((ixx + iyy) / den)
                    chi2, nd = _f(x.get("r:psfChi2")), _f(x.get("r:psfNdata"))
                    if chi2 is not None and nd is not None and nd > 5.0 and chi2 >= 0.0:
                        rchi2s.append(chi2 / nd)
                    dip = x.get("r:isDipole")
                    if dip is not None:
                        dip_flags.append(1.0 if bool(dip) else 0.0)
                    tf, tfe = _f(x.get("r:templateFlux")), _f(x.get("r:templateFluxErr"))
                    if tf is not None and tfe is not None and tfe > 0.0:
                        tpl_snrs.append(tf / tfe)
                    sf, sfe = _f(x.get("r:scienceFlux")), _f(x.get("r:scienceFluxErr"))
                    if sf is not None and sfe is not None and sfe > 0.0:
                        sci_snrs.append(sf / sfe)
                    pf = _f(x.get("r:psfFlux"))
                    if pf is not None and pf > 0.0:
                        if peak_r_nJy is None or pf > peak_r_nJy:
                            peak_r_nJy = pf

                out[o] = {
                    "dr8_zphot": float(np.median(zphots)) if zphots else None,
                    "dr8_ezphot": float(np.median(ezphots)) if ezphots else None,
                    "dr8_pstar": float(np.median(pstars)) if pstars else None,
                    "dr8_fqual": float(np.median(fquals)) if fquals else None,
                    "mangrove_ang": float(np.min(m_ang)) if m_ang else None,
                    "mangrove_dl": float(np.min(m_dl)) if m_dl else None,
                    "size_ratio_med": float(np.median(size_ratios)) if size_ratios else None,
                    "psf_rchi2_med": float(np.median(rchi2s)) if rchi2s else None,
                    "dipole_frac": float(np.mean(dip_flags)) if dip_flags else None,
                    "tpl_snr_med": float(np.median(tpl_snrs)) if tpl_snrs else None,
                    "sci_snr_med": float(np.median(sci_snrs)) if sci_snrs else None,
                    "peak_flux_nJy": peak_r_nJy,
                }
            return out
        except Exception:
            time.sleep(1.5 * (att + 1))
    return out


def main():
    t0 = time.time()
    d = np.load(CORPUS_PATH, allow_pickle=True)
    oids = [str(o) for o in d["oids"]]
    times, valid, first_mjd = d["times"], d["valid"], d["first_mjd"]
    n = len(oids)
    cut_map = {
        oids[i]: float(first_mjd[i]) + (float(np.max(times[i][valid[i].astype(bool)])) if np.any(valid[i]) else 0.0)
        for i in range(n)
    }

    batches = [oids[i:i + 25] for i in range(0, n, 25)]
    all_res = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_batch, b, cut_map) for b in batches]
        done = 0
        for fut in as_completed(futs):
            all_res.update(fut.result())
            done += 1
            if done % 25 == 0 or done == len(batches):
                print(f"  {done}/{len(batches)} batches (matched={len(all_res)}/{n}, {time.time()-t0:.1f}s)", flush=True)

    OUT_PATH.write_text(json.dumps(all_res))
    n_dr8_z = sum(1 for v in all_res.values() if v.get("dr8_zphot") is not None)
    n_dr8_p = sum(1 for v in all_res.values() if v.get("dr8_pstar") is not None)
    n_mg = sum(1 for v in all_res.values() if v.get("mangrove_dl") is not None)
    n_sz = sum(1 for v in all_res.values() if v.get("size_ratio_med") is not None)
    print(f"DONE in {time.time()-t0:.1f}s! total={len(all_res)} | DR8 z_phot={n_dr8_z} | DR8 pstar={n_dr8_p} | MANGROVE={n_mg} | PSF_size={n_sz}")


if __name__ == "__main__":
    main()
