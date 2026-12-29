"""Simulate, score and fit on Modal, CPU only. The question and the rule are in `lens_fit_protocol.md`.

    modal run experimental/rubin_dr4/modal_lens_fit.py --job JOB_DIR --onnx LIVE_ONNX_DIR --lens LENS_OUT_DIR --out result.pkl

With --wait it also looks again after 60 and 90 days.

JOB_DIR holds `real_cut.parquet` (first 30 days of real objects, `real_cut_90.parquet` for 90), `cut_visits.parquet` (visits of the same sky cells) and `hosts.parquet`
(reference flux per band of real transients).
"""
from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path("/root/repo")
MANY = {"uLens-Single": 2400, "uLens-Binary": 1200, "SNIa": 1200, "SNIa-91bg": 300, "SNII": 1200, "SNIbc": 900, "SLSN-I": 500, "TDE": 700,
        "KN": 200, "PISN": 200, "SNIax": 300, "CART": 200, "ILOT": 200, "M-dwarf": 200, "Dwarf-Nova": 1000, "AGN": 1000, "RRL": 700,
        "Delta-Scuti": 500, "Cepheid": 300, "EB": 1000}
GALACTIC_OR_AGN = ("M-dwarf", "Dwarf-Nova", "Cepheid", "RRL", "Delta-Scuti", "EB", "AGN", "uLens-Single", "uLens-Binary")
CHUNK = 50
app = modal.App("rubin-dr4-lens-fit")
volume = modal.Volume.from_name("rubin-dr4-lens-fit", create_if_missing=True)
code = dict(ignore=["**/__pycache__"], copy=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("gcc", "g++")
    .pip_install("torch>=2.3", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy>=1.26", "scipy>=1.12", "astropy>=6.0", "pyarrow>=15", "pandas>=2.2", "httpx>=0.27", "onnx>=1.16", "onnxruntime>=1.18", "sncosmo>=2.10")
    .pip_install("VBBinaryLensing")
    .add_local_dir(str(ROOT / "pipeline"), "/root/repo/pipeline", **code)
    .add_local_dir(str(ROOT / "experimental" / "rubin_dr4"), "/root/repo/experimental/rubin_dr4", **code)
    .env({"PYTHONPATH": "/root/repo", "OMP_NUM_THREADS": "1"})
    .run_commands("cd /root/repo && python -c 'from experimental.rubin_dr4.simulate import Supernovae; print(Supernovae().prefetch())'")
)


def networks(memo={}):
    import torch

    from experimental.rubin_dr4.network import rebuild
    if not memo:
        torch.set_num_threads(1)
        weights = torch.load("/data/full.pt")
        for m in (1, 2, 3):
            memo["base", m], memo["full", m] = rebuild(f"/data/live_s{m}.onnx"), rebuild(f"/data/live_s{m}.onnx")
            memo["full", m].load_state_dict(weights[m])
            memo["full", m].eval()
    return memo


def score(tokens) -> dict:
    """Mean lens log-odds of the three live and the three retrained networks. No metadata, as in the second test."""
    import numpy as np
    import torch

    from experimental.rubin_dr4 import finetune as T
    from experimental.rubin_dr4.modal_lens import odds
    n = np.array([int(k["valid"].sum()) for k in tokens])
    join = lambda name: np.concatenate([k[name][:c] for k, c in zip(tokens, n)])
    store = T.Store(join("obs_feats").astype(np.float32), join("times").astype(np.float32), join("bands").astype(np.int8), n,
                    np.zeros((len(n), 15), np.float32), np.stack([k["band_stats"] for k in tokens]).astype(np.float32))
    out = {}
    with torch.no_grad():
        batch = store.batch(np.arange(len(n)))
        for kind in ("base", "full"):
            out[kind] = np.mean([odds(networks()[kind, m](*batch).float()).numpy() for m in (1, 2, 3)], 0)
    return out


def later(F, t, band, d, e, reference, days) -> dict:
    """The fit of the first `days[0]`, plus the number of points and the misfit of the lens at every later look.

    `reference(k)` gives the flux of the reference image from the points `k` of that look, so no look sees later data."""
    out = {}
    for limit in days:
        k = t <= t[0] + limit
        f = F.fit(t[k], band[k], d[k], e[k], reference(k))
        out.update(f if limit == days[0] else {f"{name}_{limit}": f[name] for name in ("n", "bands", "lens", "constant", "line", "outburst")})
    return out


@app.function(image=image, volumes={"/data": volume}, cpu=1.0, memory=3072, timeout=900, max_containers=40, retries=1)
def simulated(job, days: tuple = (30,)) -> list:
    import numpy as np
    import pandas as pd

    from experimental.rubin_dr4 import lens_fit as F
    from experimental.rubin_dr4 import make_shard as M
    from experimental.rubin_dr4 import simulate as S

    label, count, seed = job
    names, pointings, weight = S.load_pointings("/data/cut_visits.parquet")
    hosts = pd.read_parquet("/data/hosts.parquet").to_numpy(float)
    rng = np.random.default_rng(np.random.SeedSequence([2712, seed]))
    seen, plain = {}, S.observe

    def observe(p, flux, rng, **k):
        """The simulator's photometry, plus the reference flux that it subtracted."""
        state = rng.bit_generator.state
        before = np.full(6, np.nan)
        for b in np.unique(p.band):
            before[S.BANDS.index(b)] = np.mean(flux(p.template_epochs(b, rng), b))
        rng.bit_generator.state = state
        curve = plain(p, flux, rng, **k)
        if curve is not None:
            seen[id(curve)] = curve, before  # two objects of one pointing can share all their dates
        return curve
    S.observe = observe
    try:
        rows, _ = S.simulate(label, count, pointings, weight, rng, days=max(days))
    finally:
        S.observe = plain
    def early(curve):
        k = curve[0] <= curve[0][0] + days[0]
        return tuple(a[k] for a in curve)
    rows = [r for r in rows if (n := early(r[1])[0]).size >= 4 and np.unique(np.floor(n - 0.5)).size >= 2]
    if not rows:
        return []
    tokens = [M.encode(early(curve), 0.0) for _, curve, _ in rows]
    z, out = score(tokens), []
    for k, (name, curve, info) in enumerate(rows):
        (t, band, d, e, _), before = curve, seen[id(curve)][1]
        if label not in GALACTIC_OR_AGN:
            before = before + hosts[rng.integers(len(hosts))]
        f = later(F, t, np.array([S.BANDS.index(b) for b in band]), d, e, lambda _k: before, days)
        out.append(dict(kind=name, patch=names[info["pointing"]], base=float(z["base"][k]), full=float(z["full"][k]),
                        true_t_e=info.get("t_e"), true_u_0=info.get("u0"), **f))
    return out


@app.function(image=image, volumes={"/data": volume}, cpu=1.0, memory=3072, timeout=900, max_containers=40, retries=1)
def observed(part: int, parts: int, days: tuple = (30,), table: str = "real_cut.parquet") -> list:
    import numpy as np
    import pandas as pd

    from experimental.rubin_dr4 import lens_fit as F
    from pipeline.lsst.features_lsst import nJy_to_fluxcal, tokenize_lsst_lightcurve
    d = pd.read_parquet(f"/data/{table}")
    ids = np.sort(d.diaObjectId.unique())[part::parts]
    tokens, fits = [], []
    for o, g in d[d.diaObjectId.isin(set(ids))].groupby("diaObjectId"):
        g = g.sort_values("midpointMjdTai")
        t, b = g.midpointMjdTai.to_numpy(), g.band.to_numpy(str)
        v, e = nJy_to_fluxcal(g.psfFlux.to_numpy(), g.psfFluxErr.to_numpy())
        first = t <= t[0] + days[0]
        tokens.append(tokenize_lsst_lightcurve(t[first], b[first], v[first], e[first], detected=np.ones(first.sum(), bool), meta_vec=np.zeros(15, np.float32)))
        k = np.array(["ugrizy".index(x) for x in b])
        template = g.templateFlux.to_numpy()

        def reference(seen):
            return np.array([np.median(template[seen & (k == j)]) if (seen & (k == j)).any() else np.nan for j in range(6)])
        fits.append(dict(id=o, **later(F, t, k, g.psfFlux.to_numpy(), g.psfFluxErr.to_numpy(), reference, days)))
    z = score(tokens)
    return [dict(f, base=float(a), full=float(b)) for f, a, b in zip(fits, z["base"], z["full"])]


@app.local_entrypoint()
def main(job: str, onnx: str, lens: str, out: str, pilot: bool = False, upload: bool = True,
         wait: bool = False):
    import io
    import pickle
    import time

    import pandas as pd
    if upload:
        import torch
        weights = io.BytesIO()
        torch.save({m: {k: torch.from_numpy(v) for k, v in pickle.loads((Path(lens) / f"lens_s{m}.pkl").read_bytes())["state"].items()} for m in (1, 2, 3)}, weights)
        weights.seek(0)
        with volume.batch_upload(force=True) as up:
            up.put_file(weights, "/full.pt")
            for m in (1, 2, 3):
                up.put_file(str(Path(onnx) / f"lsst_v2_s{m}.onnx"), f"/live_s{m}.onnx")
            for f in ("real_cut.parquet", "cut_visits.parquet", "hosts.parquet") + (("real_cut_90.parquet",) if wait else ()):
                up.put_file(str(Path(job) / f), "/" + f)
    jobs = [(c, min(CHUNK, n - i), 1000 * k + i // CHUNK) for k, (c, n) in enumerate(MANY.items()) for i in range(0, n, CHUNK)]
    parts = 80
    todo = list(range(parts))
    if pilot:
        jobs, todo = [("uLens-Single", 10, 0), ("SNIa", 10, 2000)], [0]
    t0 = time.time()
    days = (30, 60, 90) if wait else (30,)
    table = "real_cut_90.parquet" if wait else "real_cut.parquet"
    jobs = [((c, n, s + (500000 if wait else 0)), days) for c, n, s in jobs]  # new random numbers for the second question
    real = observed.starmap([(k, parts, days, table) for k in todo], order_outputs=False)
    sims = simulated.starmap(jobs, order_outputs=False)
    result = dict(sims=pd.DataFrame([r for x in sims for r in x]), real=pd.DataFrame([r for x in real for r in x]))
    Path(out).write_bytes(pickle.dumps(result))
    print({k: len(v) for k, v in result.items()}, round(time.time() - t0), "s")
