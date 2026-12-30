"""Cloud runner for `hard_classes_protocol.md`: compare techniques for variable stars and supernova types.

    modal run experimental/rubin_dr4/modal_hard_classes.py --stars STARS_DIR --links ~/links.json --out OUT_DIR [--only stars|types]

STARS_DIR holds `table.parquet` (one row per labelled object of the open cells), `real.npz` (first-month light curves, same order as its
`row` column) and `seen.npy` (encoded fluxes of confirmed transients the live networks were trained on). The volume holds the
supernova job of `modal_finetune.py`. Finished results in OUT_DIR are kept, and `--links` is only
needed once, because the simulations stay on the volume.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path("/root/repo")
app = modal.App("rubin-dr4-hard-classes")
volume = modal.Volume.from_name("rubin-dr4-finetune")
base = (modal.Image.debian_slim(python_version="3.11").apt_install("libgomp1")
        .pip_install("torch>=2.3", "numpy>=1.26", "scipy>=1.12", "astropy>=6.0", "pyarrow>=15", "pandas>=2.2", "httpx>=0.27",
                     "lightgbm>=4.3", "catboost>=1.2", "xgboost>=2.0", "scikit-learn>=1.4"))
image = base
for part in ("pipeline", "broker/second_opinion", "experimental/rubin_dr4"):
    image = image.add_local_dir(str(ROOT / part), remote_path=f"/root/repo/{part}", ignore=["**/__pycache__", "**/*.gz"])
RANK = ("AGN", "RRL", "EB", "Delta-Scuti", "Dwarf-Nova", "other")
FAMILY = {"Ia": ("SNIa", "SNIa-91bg", "SNIax"), "II": ("SNII",), "Ibc": ("SNIbc",), "SLSN": ("SLSN-I",), "TDE": ("TDE",)}
VARIANTS = {"earlier recipe": dict(sims="old"), "corrected simulations": dict(sims="new"),
            "corrected simulations, more ZTF": dict(sims="new", more={"ztf": 3.0, "typed": 2.0}), "types only": dict(sims="new", types=True)}


def _paths():
    import sys
    sys.path.insert(0, "/root/repo")


def _live(member: int):
    import torch
    from pipeline.lsst.model_lsst_v2 import build_binml_lsst_v2
    model = build_binml_lsst_v2()
    model.load_state_dict(torch.load(f"/data/base_s{member}.pt"))
    return model


def _summary(store, rows, members=(1, 2, 3)):
    """Internal summary and class probabilities of the unchanged live networks."""
    import numpy as np
    import torch
    emb, prob = [], []
    order = rows[np.argsort(store.n[rows], kind="stable")]
    back = np.argsort(np.argsort(store.n[rows], kind="stable"))
    for m in members:
        model = _live(m).cuda().eval()
        e, p = [], []
        with torch.no_grad():
            for i in range(0, len(order), 256):
                logits, z = model(*store.batch(order[i:i + 256], "cuda"), return_embed=True)
                e.append(z.float().cpu().numpy())
                p.append(torch.softmax(logits.float(), -1).cpu().numpy())
        emb.append(np.concatenate(e)[back])
        prob.append(np.concatenate(p)[back])
    return np.concatenate(emb, 1).astype("float32"), np.stack(prob).astype("float32")


# ---------- part 1: variable stars ----------

@app.function(image=image, gpu="A10", volumes={"/data": volume}, timeout=1200, max_containers=8)
def star_network(files: dict, fold: int, steps: int) -> dict:
    """fold -1: summaries of the live networks. Otherwise a live network retrained on the real stars of the other folds."""
    _paths()
    import io
    import math

    import numpy as np
    import pandas as pd
    import torch
    from experimental.rubin_dr4 import finetune as T
    from pipeline.lsst.model_lsst_v2 import apply_lsst_v2_train_augmentations
    t0 = time.time()
    d = np.load(io.BytesIO(files["real"]))
    table = pd.read_parquet(io.BytesIO(files["table"]))
    store = T.Store(d["obs"], d["t"], d["b"], d["n"], d["meta"], d["bs"])
    q = table[table.row >= 0]
    if fold < 0:
        e, p = _summary(store, q.row.to_numpy())
        return dict(fold=fold, id=list(q.index), emb=e, p=p, seconds=round(time.time() - t0))
    y = q.y.to_numpy()
    fit_, test = np.flatnonzero(q.fold != fold), np.flatnonzero(q.fold == fold)
    torch.manual_seed(fold)
    rng = np.random.default_rng(fold)
    model = _live(1 + fold % 3).cuda().train()
    head = torch.nn.Linear(128, len(RANK)).cuda()
    params = [dict(params=model.parameters(), lr=1e-4), dict(params=head.parameters(), lr=1e-3)]
    opt = torch.optim.AdamW(params, weight_decay=0.02)
    start = [g["lr"] for g in opt.param_groups]
    by = [fit_[y[fit_] == k] for k in range(len(RANK))]
    share = np.sqrt([max(len(b), 1) for b in by]) * [len(b) > 0 for b in by]
    share = share / share.sum()
    row = q.row.to_numpy()
    for s in range(steps):
        for g, lr in zip(opt.param_groups, start):
            g["lr"] = lr * max(min(1, (s + 1) / 60) * 0.5 * (1 + math.cos(math.pi * s / steps)), 0.01)
        idx = np.concatenate([rng.choice(by[k], c) for k, c in enumerate(rng.multinomial(128, share)) if c])
        x = apply_lsst_v2_train_augmentations(*store.batch(row[idx], "cuda"), **T.REAL_AUGMENT, **T.NO_META_DROP)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, z = model(*x, return_embed=True)
            loss = torch.nn.functional.cross_entropy(head(z).float(), torch.from_numpy(y[idx]).cuda(), label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    p = np.zeros((len(test), len(RANK)), "float32")
    with torch.no_grad():
        for i in range(0, len(test), 256):
            _, z = model(*store.batch(row[test[i:i + 256]], "cuda"), return_embed=True)
            p[i:i + 256] = torch.softmax(head(z).float(), -1).cpu().numpy()
    return dict(fold=fold, id=list(q.index[test]), p=p, loss=float(loss.detach().cpu()), seconds=round(time.time() - t0))


@app.function(image=image, cpu=8, memory=16384, timeout=1200, max_containers=10)
def star_trees(files: dict, live: dict, fold: int, gaia: bool) -> dict:
    """All tree techniques on one fold, with Gaia visible or hidden."""
    _paths()
    import io

    import catboost
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import xgboost
    from sklearn.decomposition import PCA
    from sklearn.ensemble import ExtraTreesClassifier

    from broker.second_opinion import stage as M
    from experimental.rubin_dr4 import fit as F
    t0 = time.time()
    q = pd.read_parquet(io.BytesIO(files["table"]))
    k = len(RANK)
    photo, near, extra = list(M.PHOTOMETRY), list(M.GAIA), [c for c in q if c.startswith("x_")]
    z = PCA(24, random_state=0).fit_transform(live["emb"])
    logp = np.log(live["p"].mean(0) + 1e-4)
    net = pd.DataFrame(np.column_stack([z, logp]), index=live["id"], columns=[f"net{i}" for i in range(z.shape[1] + logp.shape[1])]).reindex(q.index)
    match = q.matched.to_numpy(bool)
    a = (q.fold != fold).to_numpy()
    pick = q[a & q.new.to_numpy(bool)].sample(frac=1, random_state=1)
    pick = set(pick.index[pick.groupby("y").cumcount() < F.MORE_PER_CLASS])
    a = a & (~q.new.to_numpy(bool) | q.index.isin(pick))
    if gaia:
        a = a & match  # as `rank_gaia` in fit.py
    test = ((q.fold == fold) & (q.row >= 0)).to_numpy()
    y = q.y.to_numpy()
    cols = photo + near if gaia else photo
    n = np.bincount(y[a], minlength=k)
    boost = np.array([F.EXTRA_WEIGHT.get(c, 1.0) for c in RANK])
    usual, equal = np.sqrt(n.max() / np.maximum(n, 1)) * boost, n.max() / np.maximum(n, 1)
    par = {**F.MULTI, "seed": 1, "num_threads": 8}

    def trees(columns, w=usual, frame=q, rounds=200):
        return lgb.train(par, lgb.Dataset(frame.loc[a, columns].astype(float), y[a], weight=w[y[a]]), rounds).predict(frame.loc[test, columns].astype(float))

    out = {"current": trees(cols), "balance": trees(cols, equal)}
    if gaia:
        out["more Gaia columns"] = trees(cols + extra)
    both = pd.concat([q, net], axis=1)
    out["network summary"] = trees(cols + list(net), frame=both)
    x, v, w = q.loc[a, cols].astype(float), q.loc[test, cols].astype(float), usual[y[a]]
    out["CatBoost"] = catboost.CatBoostClassifier(iterations=500, depth=6, learning_rate=0.06, loss_function="MultiClass", random_seed=1, verbose=0,
                                                  thread_count=8, classes_count=k).fit(x, y[a], sample_weight=w).predict_proba(v)
    out["XGBoost"] = xgboost.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.06, subsample=0.8, colsample_bytree=0.5, reg_lambda=5,
                                           n_jobs=8, random_state=1).fit(x, y[a], sample_weight=w).predict_proba(v)
    mid = x.median().fillna(0.0)
    out["extra trees"] = ExtraTreesClassifier(600, min_samples_leaf=3, max_features=0.4, n_jobs=8, random_state=1).fit(
        x.fillna(mid), y[a], sample_weight=w).predict_proba(v.fillna(mid))
    out["mean of four learners"] = np.mean([out[c] for c in ("current", "CatBoost", "XGBoost", "extra trees")], axis=0)
    return dict(fold=fold, gaia=gaia, id=list(q.index[test]), p={c: np.asarray(p, "float32") for c, p in out.items()}, trained=n.tolist(), seconds=round(time.time() - t0))


# ---------- part 2: supernova types ----------

@app.function(image=image, volumes={"/data": volume}, timeout=900, memory=16384, cpu=4)
def fetch(urls: list) -> dict:
    """Copy the simulated shards to the volume in five files, one per fold, because the links stop working after minutes."""
    _paths()
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from experimental.rubin_dr4 import finetune as T
    t0 = time.time()
    Path("/data/hard").mkdir(exist_ok=True)
    total = Counter()
    for k in range(5):
        with ThreadPoolExecutor(8) as pool:
            shards = list(pool.map(T.read_shard, urls[k::5]))
        one = {c: np.concatenate([s[c] for s in shards]) for c in ("obs", "t", "b", "n", "meta", "bs", "label")}
        np.savez(f"/data/hard/{k}.npz", **one)
        total.update(one["label"].tolist())
    volume.commit()
    return dict(classes=dict(total), seconds=round(time.time() - t0))


def _types_data(cfg: dict):
    """Store and row lists. Two copies of every ZTF transient follow the job: "ztf short" has at most 8 detections in 30 days,
    "ztf faint" is that copy at the brightness and with the noise of a randomly drawn confirmed Rubin transient."""
    import numpy as np
    from experimental.rubin_dr4 import finetune as T
    d = np.load("/data/job.npz")
    store = T.Store(d["obs"], d["t"], d["b"], d["n"], d["meta"], d["bs"])
    group = np.array([str(x) for x in d["names"]])[d["group"]].astype("U40")
    fold, mask, weight = d["fold"].astype(int), d["mask"], d["weight"]
    style = np.where(d["sim"], T.SURVEY, T.REAL)
    rng = np.random.default_rng(5)
    rubin = [(np.max(np.abs(f[det])), e[det]) for f, e, det in (store.photometry(i)[2:] for i in np.flatnonzero(group == "typed")) if det.any()]
    short, parent, kind = [], [], []
    for i in np.flatnonzero(group == "ztf"):
        t, b, f, e, det = store.photometry(i)
        k = np.flatnonzero(det)
        k = k[t[k] <= t[k[0]] + 30] if len(k) else k
        if len(k) < 3:
            continue
        k = np.sort(np.r_[k[0], rng.choice(k[1:], min(7, len(k) - 1), replace=False)])
        short.append(T.encode((t[k] - t[k[0]], b[k], f[k], e[k], det[k]), d["meta"][i]))
        parent.append(i)
        kind.append("ztf short")
        for _ in range(12):
            peak, noise = rubin[rng.integers(len(rubin))]
            e2 = rng.choice(noise, len(k))
            f2 = f[k] * peak / np.max(np.abs(f[k])) + e2 * rng.standard_normal(len(k))
            see = np.abs(f2) >= 5 * e2
            if see.sum() >= 3:
                short.append(T.encode((t[k][see] - t[k][see][0], b[k][see], f2[see], e2[see], see[see]), d["meta"][i]))
                parent.append(i)
                kind.append("ztf faint")
                break
    parent = np.array(parent)
    parts, label = [store, T.Store.from_padded({c: np.stack([s[c] for s in short]) for c in ("obs_feats", "times", "bands", "valid", "band_stats")}
                                               | {"meta": d["meta"][parent]})], []
    fold, mask, weight = np.r_[fold, fold[parent]], np.r_[mask, mask[parent]], np.r_[weight, weight[parent]]
    group, style = np.r_[group, np.array(kind)], np.r_[style, style[parent]]
    if cfg["sims"] == "new":
        shards = [T.read_shard(str(f)) for f in sorted(Path("/data/hard").glob("*.npz"))]
        parts += [T.Store(s["obs"], s["t"], s["b"], s["n"], s["meta"], s["bs"]) for s in shards]
        label = np.concatenate([s["label"] for s in shards]).astype(str)
        fold = np.r_[fold, np.concatenate([np.full(len(s["label"]), k % 5) for k, s in enumerate(shards)])]
        mask = np.r_[mask, np.stack([T.allowed(c) for c in label])]
        weight, style = np.r_[weight, np.ones(len(label), weight.dtype)], np.r_[style, np.full(len(label), T.RUBIN)]
        group[np.char.startswith(group, "sim ")] = ""
        group = np.r_[group, np.char.add("rubin ", label)]
    return T.Store.join(parts), group, fold, mask, weight, style


def _family(mask):
    """Index of the type a row belongs to, -1 for anything that is not one known type."""
    import numpy as np
    from experimental.rubin_dr4.finetune import LIVE
    y = np.full(len(mask), -1)
    for i, names in enumerate(FAMILY.values()):
        inside = np.isin(np.arange(len(LIVE)), [LIVE.index(c) for c in names])
        y[(mask[:, inside].sum(1) > 0) & (mask[:, ~inside].sum(1) == 0)] = i
    return y


@app.function(image=image, gpu="A10", volumes={"/data": volume}, timeout=1500, max_containers=8, memory=16384)
def type_network(cfg: dict) -> dict:
    _paths()
    import numpy as np
    from experimental.rubin_dr4 import finetune as T
    t0 = time.time()
    store, group, fold, mask, weight, style = _types_data(cfg)
    y, k = _family(mask), cfg["fold"]
    typed, ztf = group == "typed", np.isin(group, ("ztf short", "ztf faint"))
    use = (fold != k) & (fold != -2) & ~ztf
    t1 = time.time()
    scored = np.flatnonzero((typed | ztf | (group == "ztf")) & (fold == k) & (y >= 0))
    if cfg["name"] == "live":  # summaries for the trees: every typed transient, real and simulated
        sim = np.flatnonzero(np.char.startswith(group, "rubin ") & (y >= 0))
        sim = np.random.default_rng(0).permutation(sim)[:20000]
        rows = np.r_[np.flatnonzero(np.isin(group, ("typed", "typed | derived", "ztf", "ztf short", "ztf faint")) & (y >= 0)), sim]
        e, p = _summary(store, rows, members=(1,))
        flux = [store.obs[store.start[i]:store.start[i + 1], 0].astype("float32") if group[i] == "typed" else None for i in rows]
        return dict(cfg=cfg, rows=rows, emb=e, p=p[0], y=y[rows], fold=fold[rows], group=group[rows], n=store.n[rows], bs=store.bs[rows],
                    flux=flux, seconds=round(time.time() - t0))
    if cfg.get("types"):  # every type equally often, half real and half simulated
        real = np.isin(group, ("typed", "typed | derived", "ztf", "ztf | derived", "ztf faint"))
        use = (fold != k) & (fold != -2)
        groups = {f"{i}{r}": (1.0, np.flatnonzero(use & (y == i) & (real if r else np.char.startswith(group, "rubin ")))) for i in range(len(FAMILY)) for r in (0, 1)}
    else:
        share = T.shares([n for n in np.unique(group) if n and n not in ("ztf short", "ztf faint")])
        more = cfg.get("more", {})
        groups = {n: (w * more.get(n.split(" | ")[0], 1.0), np.flatnonzero(use & (group == n))) for n, w in share.items()}
    model = T.fit(_live(1), store, mask, weight, groups, style, steps=cfg["steps"], seed=100 + k, device="cuda", amp=True)
    p = T.predict(model, store, scored, "cuda")
    return dict(cfg=cfg, rows=scored, p=p, y=y[scored], group=group[scored], sizes={n: len(g[1]) for n, g in groups.items()},
                seconds=dict(load=round(t1 - t0), total=round(time.time() - t0)))


@app.local_entrypoint()
def main(stars: str = "", links: str = "", out: str = "", only: str = "", steps: int = 1200):
    out_, waiting = Path(out).expanduser(), []
    out_.mkdir(parents=True, exist_ok=True)

    def keep(name, value):
        (out_ / f"{name}.pkl").write_bytes(pickle.dumps(value))
        print(name, value.get("seconds"), flush=True)

    if only in ("", "stars"):
        folder = Path(stars).expanduser()
        files = {"table": (folder / "table.parquet").read_bytes(), "real": (folder / "real.npz").read_bytes()}
        waiting += [(f"star_net_{k}", star_network.spawn(files, k, 1500)) for k in range(5) if not (out_ / f"star_net_{k}.pkl").exists()]
        if not (out_ / "star_live.pkl").exists():
            keep("star_live", star_network.remote(files, -1, 0))
        live = pickle.loads((out_ / "star_live.pkl").read_bytes())
        waiting += [(f"star_trees_{k}_{int(g)}", star_trees.spawn({"table": files["table"]}, live, k, g))
                    for k in range(5) for g in (True, False) if not (out_ / f"star_trees_{k}_{int(g)}.pkl").exists()]
    if only in ("", "types"):
        if links:
            keep("fetch", fetch.remote([x["url"] for x in json.loads(Path(links).expanduser().read_text())]))
        jobs = [dict(name="live", fold=0, sims="new")] + [dict(name=n, fold=k, steps=steps, **v) for n, v in VARIANTS.items() for k in range(5)]
        for c in jobs:
            name = "types_" + c["name"].replace(",", "").replace(" ", "_") + ("" if c["name"] == "live" else f"_{c['fold']}")
            if not (out_ / f"{name}.pkl").exists():
                waiting.append((name, type_network.spawn(c)))
    for name, call in waiting:
        try:
            keep(name, call.get())
        except Exception as error:  # the others still count, a second start repeats only what failed
            print("FAILED", name, repr(error)[:400], flush=True)
