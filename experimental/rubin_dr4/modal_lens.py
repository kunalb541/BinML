"""Teach the live networks to spot lenses in the first month, from a million simulated events and many real objects.

    modal run experimental/rubin_dr4/modal_lens.py --job JOB_DIR --onnx LIVE_ONNX_DIR --links ~/links.json --out OUT_DIR

The test and its rule are in `real_stars_protocol.md`. JOB_DIR holds `real.npz`, which has the
arrays of a simulated shard plus `use` per object: 0 trains, 1 sets the cut, 2 is sealed. Simulated shards come through
expiring links (`cloud.py`). Runs whose name ends in "sealed" are only scored, never trained on.

One GPU per network. Each returns the lens log-odds of the unchanged network ("base"), of a linear part on top of it
("top") and of a full fine-tune ("full"), for all real objects and all sealed simulated ones.
"""
from __future__ import annotations

import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path("/root/repo")
LENS = ("uLens-Single", "uLens-Binary")
app = modal.App("rubin-dr4-lens")
volume = modal.Volume.from_name("rubin-dr4-finetune", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3", "numpy>=1.26", "scipy>=1.12", "astropy>=6.0", "pyarrow>=15", "pandas>=2.2", "httpx>=0.27",
                 "onnx>=1.16", "onnxruntime>=1.18")
    .add_local_dir(str(ROOT / "pipeline"), remote_path="/root/repo/pipeline", ignore=["**/__pycache__"])
    .add_local_dir(str(ROOT / "experimental" / "rubin_dr4"), remote_path="/root/repo/experimental/rubin_dr4", ignore=["**/__pycache__"])
)


def odds(z):
    """Lens against everything else, as a logit."""
    from experimental.rubin_dr4.finetune import LIVE
    lens = [LIVE.index(c) for c in LENS]
    return z[:, lens].logsumexp(-1) - z[:, [k for k in range(len(LIVE)) if k not in lens]].logsumexp(-1)


def draw(rng, lens, other, real, group, n):
    """A third simulated lenses, a third other simulations, a third real objects with every kind of real object equal."""
    kinds = [real[group[real] == g] for g in sorted(set(group[real]))]
    return [rng.choice(lens, n // 3), rng.choice(other, n // 3)] + [rng.choice(k, n // 3 // len(kinds) + 1) for k in kinds]


@app.function(image=image, gpu="A10", volumes={"/data": volume}, timeout=2400, max_containers=3, retries=0, memory=32768)
def train(cfg: dict) -> dict:
    import sys
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/root/repo")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from experimental.rubin_dr4 import finetune as T
    from experimental.rubin_dr4.network import rebuild

    t0 = time.time()
    with ThreadPoolExecutor(12) as pool:
        shards = list(pool.map(T.read_shard, cfg["links"]))
    real = dict(np.load(f"/data/lens_{cfg['job']}.npz"))
    parts = [real] + shards
    store = T.Store.join([T.Store(s["obs"], s["t"], s["b"], s["n"], np.zeros_like(s["meta"]), s["bs"]) for s in parts])
    n = np.array([len(s["n"]) for s in parts])
    label = np.concatenate([np.full(n[0], "real")] + [s["label"].astype("U16") for s in shards])
    use = np.concatenate([real["use"]] + [np.full(k, 2 if held else 0) for k, held in zip(n[1:], cfg["held"])])
    group = np.concatenate([real["group"].astype("U16"), label[n[0]:]])
    is_lens = np.isin(label, LENS)
    fit = [np.flatnonzero((use == 0) & m) for m in (is_lens, ~is_lens & (label != "real"), label == "real")]
    score = np.flatnonzero((label == "real") | (use == 2))
    print("loaded", len(use), [len(f) for f in fit], round(time.time() - t0), flush=True)

    def network():
        return rebuild(f"/data/lens_live_s{cfg['member']}.onnx").cuda()

    @torch.no_grad()
    def run(net, rows, embed=False):
        net.eval()
        order = rows[np.argsort(store.n[rows], kind="stable")]
        z, h = np.zeros(len(use), np.float32), np.zeros((len(use), net.classifier.in_features), np.float16) if embed else None
        for i in range(0, len(order), 1024):
            ix = order[i:i + 1024]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = net(*store.batch(ix, "cuda"), return_embed=embed)
            z[ix] = odds((a[0] if embed else a).float()).cpu().numpy()
            if embed:
                h[ix] = a[1].float().cpu().numpy()
        return z, h

    rng = np.random.default_rng(cfg["member"])
    torch.manual_seed(cfg["member"])
    net = network()
    base, h = run(net, np.arange(len(use)), embed=True)
    out = dict(base=base[score])
    H, Z, Y = torch.from_numpy(h).cuda(), torch.from_numpy(base).cuda(), torch.from_numpy(is_lens.astype(np.float32)).cuda()
    w = torch.zeros(H.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros((), device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=2e-3, weight_decay=0)
    for _ in range(6000):
        ix = torch.from_numpy(np.concatenate(draw(rng, *fit, group, 3072))).cuda()
        loss = F.binary_cross_entropy_with_logits(Z[ix] + H[ix].float() @ w + b, Y[ix]) + 1e-4 * w.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out["top"] = np.concatenate([(Z[i] + H[i].float() @ w + b).cpu().numpy() for i in torch.from_numpy(score).cuda().split(100000)])
    print("top", round(float(loss.detach()), 4), round(time.time() - t0), flush=True)
    del H

    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-4, weight_decay=0.02)
    steps, seen, limit = cfg["steps"], [], time.time() + cfg["minutes"] * 60
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-4, total_steps=steps, pct_start=0.05)
    for step in range(steps):
        ix = np.concatenate(draw(rng, *fit, group, cfg["batch"]))
        ix = ix[np.argsort(store.n[ix], kind="stable")]  # pieces of similar length waste no time on padding
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for piece in np.array_split(ix, 6):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(*store.batch(piece, "cuda"))
            part = F.binary_cross_entropy_with_logits(odds(z.float()), Y[torch.from_numpy(piece).cuda()], reduction="sum") / len(ix)
            part.backward()
            loss += part.detach()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if step % 250 == 0 or step == steps - 1:
            seen.append((step, round(float(loss), 4)))
            print(seen[-1], round(time.time() - t0), flush=True)
        if time.time() > limit:  # a half-finished schedule is not a result
            raise RuntimeError("The time limit came first. Use fewer steps")
    out["full"] = run(net, score)[0][score]
    state = {k: v.cpu().numpy() for k, v in net.state_dict().items()}
    return dict(member=cfg["member"], scores=out, label=label[score], real=int(n[0]), loss=seen, seconds=round(time.time() - t0),
                shards=n[1:], held=cfg["held"], top=(w.detach().cpu().numpy(), float(b.detach())), state=state,
                info=np.concatenate([s["info"] for s, k in zip(shards, cfg["held"]) if k]))


@app.local_entrypoint()
def main(job: str, onnx: str, links: str, out: str, steps: int = 5000, batch: int = 768, minutes: int = 25, members: str = "1,2,3"):
    import hashlib
    import json
    import pickle

    shards = json.loads(Path(links).expanduser().read_text())
    held = [x["run"].endswith("sealed") for x in shards]
    if not any(held) or all(held):
        raise SystemExit("Give links of an open and of a sealed run")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((Path(job) / "real.npz").read_bytes()).hexdigest()[:12]
    with volume.batch_upload(force=True) as up:
        up.put_file(str(Path(job) / "real.npz"), f"/lens_{key}.npz")
        for m in members.split(","):
            up.put_file(str(Path(onnx) / f"lsst_v2_s{m}.onnx"), f"/lens_live_s{m}.onnx")
    todo = [dict(member=int(m), job=key, steps=steps, batch=batch, minutes=minutes, links=[x["url"] for x in shards], held=held) for m in members.split(",")]
    failed = 0
    for r in train.map(todo, order_outputs=False, return_exceptions=True):
        if isinstance(r, BaseException):
            failed += 1
            print("failed:", type(r).__name__, flush=True)  # the message could hold a link
            continue
        (folder / f"lens_s{r['member']}.pkl").write_bytes(pickle.dumps(r))
        print(r["member"], r["seconds"], "s, loss", r["loss"][:1] + r["loss"][-1:], flush=True)
    if failed:
        raise SystemExit(f"{failed} failed")
