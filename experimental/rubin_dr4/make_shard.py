"""Simulate one shard and encode it exactly like a real object.

    python -m experimental.rubin_dr4.make_shard --visits visits.parquet --patches patches.parquet \
        --shard 0 --shards 16 --scale 2 --seed 11 --workers 2 --out shard_0000.npz

The same seed, shard and shard count always give the same light curves.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experimental.rubin_dr4 import simulate as S
from pipeline.lsst.features_lsst import nJy_to_fluxcal, tokenize_lsst_lightcurve
from pipeline.lsst.features_lsst_v2 import _ra_dec_to_galactic_deg

META_DIM = 15
ABS_B = 5


def encode(curve, abs_b_deg: float) -> dict:
    """Live encoding of one simulated object. The only metadata a new alert always has is its latitude."""
    t, band, flux, err, seen = curve
    f, e = nJy_to_fluxcal(np.asarray(flux, float), np.asarray(err, float))
    meta = np.zeros(META_DIM, np.float32)
    meta[ABS_B] = abs_b_deg / 90.0
    return tokenize_lsst_lightcurve(mjd=t, bands=list(band), flux=f, flux_err=e, detected=seen, meta_vec=meta)


def run_class(job) -> tuple[list, list, int]:
    label, count, seed, visits, patches, days = job
    import pandas as pd

    names, pointings, weight = S.load_pointings(visits)
    pos = pd.read_parquet(patches).reindex(names)
    lat = np.array([abs(_ra_dec_to_galactic_deg(r, d)[1]) for r, d in zip(pos.ra, pos.dec)])
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    rows, tries = S.simulate(label, count, pointings, weight, rng, days=days)
    tokens = [encode(curve, lat[info["pointing"]]) for _, curve, info in rows]
    return tokens, [dict(label=name, **{k: _plain(v) for k, v in info.items()}) for name, _, info in rows], tries


def _plain(v):
    return v.item() if hasattr(v, "item") else v


def make(visits: str, patches: str, shard: int, shards: int, scale: float, seed: int, workers: int, out: str, classes=None, days=None) -> dict:
    if not 0 <= shard < shards:
        raise ValueError("shard must be in [0, shards)")
    t0 = time.time()
    labels = list(classes or S.COUNTS)
    order = list(S.COUNTS)
    jobs = [(c, math.ceil(S.COUNTS[c] * scale / shards), (seed, shards, shard, order.index(c)), visits, patches, days) for c in labels]
    jobs.sort(key=lambda j: j[0] not in S.SLOW)  # spectral templates first, so that no worker is left waiting for them
    if workers > 1:
        if set(labels) & set(S.TEMPLATED):
            S.Supernovae().prefetch()
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(run_class, jobs))
    else:
        done = [run_class(j) for j in jobs]
    tokens = [t for d in done for t in d[0]]
    info = [i for d in done for i in d[1]]
    n = np.array([int(t["valid"].sum()) for t in tokens])
    cut = lambda k: np.concatenate([t[k][:c] for t, c in zip(tokens, n)])
    np.savez_compressed(out, obs=cut("obs_feats").astype(np.float32), t=cut("times").astype(np.float32), b=cut("bands").astype(np.int8), n=n,
                        meta=np.stack([t["meta"] for t in tokens]).astype(np.float32),
                        bs=np.stack([t["band_stats"] for t in tokens]).astype(np.float32),
                        label=np.array([i["label"] for i in info]), info=np.array([json.dumps(i) for i in info]))
    report = dict(shard=shard, objects=len(n), points=int(n.sum()), seconds=round(time.time() - t0),
                  efficiency={j[0]: round(len(d[0]) / max(d[2], 1), 3) for j, d in zip(jobs, done)},
                  short=[j[0] for j, d in zip(jobs, done) if len(d[0]) < j[1]])
    Path(str(out) + ".json").write_text(json.dumps(report))
    return report


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--visits", required=True)
    a.add_argument("--patches", required=True)
    a.add_argument("--shard", type=int, required=True)
    a.add_argument("--shards", type=int, required=True)
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--seed", type=int, default=11)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--classes", nargs="*")
    a.add_argument("--days", type=float, help="keep only this long after the first detection, detections only")
    a.add_argument("--out", required=True)
    print(json.dumps(make(**vars(a.parse_args()))))
