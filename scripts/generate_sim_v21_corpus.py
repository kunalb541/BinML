"""Generate diverse randomized 6-band Vera C. Rubin simulated curves from `broker/lsst_simulator.py` for v2.1 augmentation.

Uses strictly disjoint seeds (`100_000..105_999`, never colliding with preview/test seeds `<= 1000`),
varying physical parameters (amplitudes, timescales, redshifts, periods, cadences, 1-3 observing seasons)
across all 15 LSST simulator templates (`agn`, `slsn`, `pisn`, `tde`, `dwarf_nova`, `ulens_long`,
`cepheid`, `rrl`, `eb`, `snia`, `snii`, `kn`, `ulens_single`, `ulens_binary`, `mdwarf_flare`).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broker.lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
from pipeline.lsst.classes_lsst_v2 import CLASS_TO_IDX_V2
from pipeline.lsst.features_lsst import MAX_SEQ_LEN_LSST
from pipeline.lsst.features_lsst_v2 import (
    META_DIM_LSST_V2,
    encode_lsst_metadata_v2,
    tokenize_lsst_v2_lightcurve,
)

OUT_NPZ = ROOT / "tmp/lsst_v21_finetune/sim_rubin_v21_corpus.npz"


def sample_params(preset_key: str, rng: np.random.Generator) -> Dict[str, Any]:
    spec = LSST_SIM_PRESETS[preset_key]
    p: Dict[str, Any] = dict(spec["defaults"])
    for f in spec["fields"]:
        k = f["key"]
        lo, hi = float(f["min"]), float(f["max"])
        if k == "n_seasons":
            p[k] = int(rng.choice([1, 2, 3], p=[0.45, 0.30, 0.25]))
        elif lo > 0 and hi / lo >= 8.0:
            p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            p[k] = float(rng.uniform(lo, hi))
    return p


def main(n_per_preset: int = 400) -> None:
    t0 = time.time()
    presets = [k for k, v in LSST_SIM_PRESETS.items() if v["expected_class"] in CLASS_TO_IDX_V2]
    n_tot = len(presets) * n_per_preset

    obs_feats = np.zeros((n_tot, MAX_SEQ_LEN_LSST, 9), dtype=np.float32)
    times = np.zeros((n_tot, MAX_SEQ_LEN_LSST), dtype=np.float32)
    bands = np.zeros((n_tot, MAX_SEQ_LEN_LSST), dtype=np.int16)
    valid = np.zeros((n_tot, MAX_SEQ_LEN_LSST), dtype=np.bool_)
    band_stats = np.zeros((n_tot, 30), dtype=np.float32)
    meta_arr = np.zeros((n_tot, META_DIM_LSST_V2), dtype=np.float32)
    labels = np.zeros((n_tot,), dtype=np.int16)

    rng = np.random.default_rng(20261211)
    idx = 0
    for pi, pkey in enumerate(presets):
        expected_cls = LSST_SIM_PRESETS[pkey]["expected_class"]
        lbl_id = int(CLASS_TO_IDX_V2[expected_cls])
        for j in range(n_per_preset):
            seed = 100_000 + pi * 10_000 + j
            params = sample_params(pkey, rng)
            sim = simulate_lsst_event(pkey, params=params, seed=seed)
            m = sim["meta"]
            is_gal = bool(m.get("is_galactic"))
            hr = m.get("hostgal_mag_r")
            hgr = m.get("hostgal_gr")
            mv = encode_lsst_metadata_v2(
                hostgal_photoz=None if is_gal else m.get("hostgal_photoz"),
                hostgal_photoz_err=None if is_gal else m.get("hostgal_photoz_err"),
                mwebv=m.get("mwebv"),
                ra_deg=m.get("ra"),
                dec_deg=m.get("dec"),
                hostgal_nmatch=0 if is_gal else 1,
                hostgal_snsep=None if is_gal else m.get("hostgal_snsep"),
                hostgal_mag_r=None if is_gal else hr,
                hostgal_mag_g=None if (is_gal or hr is None or hgr is None) else (float(hr) + float(hgr)),
            )
            tok = tokenize_lsst_v2_lightcurve(
                mjd=sim["mjd"],
                bands=sim["bands"],
                flux=sim["flux"],
                flux_err=sim["flux_err"],
                detected=sim["detected"],
                meta_vec=mv,
                max_len=MAX_SEQ_LEN_LSST,
            )
            obs_feats[idx] = tok["obs_feats"]
            times[idx] = tok["times"]
            bands[idx] = tok["bands"]
            valid[idx] = tok["valid"]
            band_stats[idx] = tok["band_stats"]
            meta_arr[idx] = tok["meta"]
            labels[idx] = lbl_id
            idx += 1
        print(f"  Simulated {n_per_preset:4d} x {pkey:14s} -> {expected_cls:14s} [{time.time()-t0:.1f}s]", flush=True)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        obs_feats=obs_feats,
        times=times,
        bands=bands,
        valid=valid,
        band_stats=band_stats,
        meta=meta_arr,
        labels=labels,
    )
    print(f"Saved {n_tot} simulated Rubin light curves -> {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(1000)
