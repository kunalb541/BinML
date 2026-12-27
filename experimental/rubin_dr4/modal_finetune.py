"""Cloud runner for `finetune.py`. Trains one network per (fold, ensemble member) and returns its predictions.

    modal run experimental/rubin_dr4/modal_finetune.py --job JOB_DIR --out OUT_DIR --plan pilot|cv1|cv|base|final [--links ~/links.json]

JOB_DIR holds `job.npz` and `base_s{1,2,3}.pt`. Only public photometry and class labels are uploaded.
Folds are groups of sky cells. Fold -1 trains on everything (the version to export).

`--links` adds simulated shards from S3 (see `cloud.py`). The container reads them through expiring links and
never holds AWS keys. `--sims new` then leaves out the ELAsTiCC simulations, `--sims both` keeps them.

Finished results in OUT_DIR are kept, so a second start only repeats what failed. Use another --tag for other settings.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path("/root/repo")
app = modal.App("rubin-dr4-finetune")
volume = modal.Volume.from_name("rubin-dr4-finetune", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3", "numpy>=1.26", "scipy>=1.12", "astropy>=6.0", "pyarrow>=15", "pandas>=2.2", "httpx>=0.27",
                 "onnx>=1.16", "onnxruntime>=1.18")
    .add_local_dir(str(ROOT / "pipeline"), remote_path="/root/repo/pipeline", ignore=["**/__pycache__"])
    .add_local_dir(str(ROOT / "experimental" / "rubin_dr4"), remote_path="/root/repo/experimental/rubin_dr4", ignore=["**/__pycache__"])
)


@app.function(image=image, gpu="A10", volumes={"/data": volume}, timeout=1200, max_containers=8, retries=0)
def train(cfg: dict) -> dict:
    import sys
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/repo")
    import numpy as np
    import torch

    from experimental.rubin_dr4 import finetune as T
    from pipeline.lsst.model_lsst_v2 import build_binml_lsst_v2

    t0 = time.time()
    d = np.load(f"/data/job_{cfg['job']}.npz")
    store = T.Store(d["obs"], d["t"], d["b"], d["n"], d["meta"], d["bs"])
    group = np.array([str(n) for n in d["names"]])[d["group"]]
    fold, mask, weight, style = d["fold"].astype(int), d["mask"], d["weight"], np.where(d["sim"], T.SURVEY, T.REAL)
    label = np.array([], dtype=str)
    if cfg.get("links"):
        with ThreadPoolExecutor(8) as pool:
            shards = list(pool.map(T.read_shard, cfg["links"]))
        store = T.Store.join([store] + [T.Store(s["obs"], s["t"], s["b"], s["n"], s["meta"], s["bs"]) for s in shards])
        label = np.concatenate([s["label"] for s in shards])
        fold = np.concatenate([fold] + [np.full(len(s["label"]), k % 5) for k, s in enumerate(shards)])
        mask = np.concatenate([mask] + [np.stack([T.allowed(c) for c in s["label"]]) for s in shards])
        weight = np.concatenate([weight, np.ones(len(label), weight.dtype)])
        style = np.concatenate([style, np.full(len(label), T.RUBIN)])
        if cfg["sims"] == "new":
            group[np.char.startswith(group, "sim ")] = ""
        group = np.concatenate([group.astype("U40"), np.char.add("rubin ", label)])
    use = (fold != cfg["fold"]) & (fold != -2)  # fold -2 is never trained on
    share = T.shares([n for n in np.unique(group) if n])
    groups = {n: (w, np.flatnonzero(use & (group == n))) for n, w in share.items()}
    model = build_binml_lsst_v2()
    model.load_state_dict(torch.load(f"/data/base_s{cfg['member']}.pt"))
    seen = []
    t1 = time.time()
    if cfg["steps"]:
        model = T.fit(model, store, mask, weight, groups, style, steps=cfg["steps"],
                      seed=100 * cfg["member"] + cfg["fold"], device="cuda", amp=True,
                      log=lambda s, l: (seen.append((s, round(l, 4))), print(s, round(l, 4), flush=True)))
    t2 = time.time()
    rows = np.arange(len(fold)) if not cfg["steps"] else np.where((fold == cfg["fold"]) | (fold == -2))[0]
    p = T.predict(model, store, rows, "cuda")
    state = io.BytesIO()
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, state)
    cfg = {k: v for k, v in cfg.items() if k != "links"}
    return dict(cfg=cfg, label=label, job_rows=len(d["n"]), rows=rows, p=p.astype(np.float32), loss=seen, state=state.getvalue(),
                seconds=dict(load=round(t1 - t0), train=round(t2 - t1), total=round(time.time() - t0)))


PLANS = {"pilot": [(0, 1)], "cv": [(k, m) for m in (1, 2, 3) for k in range(5)], "cv1": [(k, 1) for k in range(5)],
         "base": [(-3, m) for m in (1, 2, 3)], "final": [(-1, m) for m in (1, 2, 3)]}


def result_file(folder: Path, tag: str, cfg: dict) -> Path:
    return folder / f"{tag}_f{cfg['fold']}_s{cfg['member']}.pkl"


def unfinished(folder: Path, tag: str, plan: str, steps: int, sims: str, job: str, shards: list) -> list:
    """Settings of every network of the plan that has no result yet. A result with other settings is never replaced."""
    import pickle

    todo = []
    for k, m in PLANS[plan]:
        cfg = dict(fold=k, member=m, steps=0 if plan == "base" else steps,  # "base" scores every row with the live weights
                   sims=sims if shards else "old", job=job, run=sorted({x["run"] for x in shards}), shards=len(shards))
        f = result_file(folder, tag, cfg)
        if not f.exists():
            todo.append(cfg)
        elif pickle.loads(f.read_bytes())["cfg"] != cfg:
            raise SystemExit(f"{f} was made with other settings. Use another --tag")
    return todo


@app.local_entrypoint()
def main(job: str, out: str, plan: str = "pilot", steps: int = 1500, tag: str = "a", upload: bool = True,
         links: str = "", sims: str = "new"):
    import hashlib
    import json
    import pickle

    if sims not in ("new", "both"):
        raise SystemExit("--sims must be new or both")
    shards = json.loads(Path(links).expanduser().read_text()) if links else []
    if links and not shards:
        raise SystemExit(f"{links} holds no links")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((Path(job) / "job.npz").read_bytes()).hexdigest()[:12]
    todo = unfinished(folder, tag, plan, steps, sims, key, shards)
    if upload and todo:
        with volume.batch_upload(force=True) as up:
            up.put_file(str(Path(job) / "job.npz"), f"/job_{key}.npz")  # a second run with other data cannot replace it
            for f in ("base_s1.pt", "base_s2.pt", "base_s3.pt"):
                up.put_file(str(Path(job) / f), "/" + f)
        print("uploaded")
    failed = 0
    for r in train.map([{**c, "links": [x["url"] for x in shards]} for c in todo], order_outputs=False, return_exceptions=True):
        if isinstance(r, BaseException):
            failed += 1
            print("failed:", type(r).__name__, flush=True)  # the message could hold a link
            continue
        result_file(folder, tag, r["cfg"]).write_bytes(pickle.dumps(r))
        print(r["cfg"], r["seconds"], "loss", [l for _, l in r["loss"][:1] + r["loss"][-1:]], flush=True)
    if failed:
        raise SystemExit(f"{failed} of {len(todo)} failed. Start the same command again to repeat only these")
