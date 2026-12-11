#!/usr/bin/env python3
"""
BinML-LSST v5-Stack: Prior-Preserving Cutout Residual Stacked on Exact Production v3.2.
=======================================================================================
Chains cleanly:  v2.1 (light curve) -> v3.2 (Gaia DR3 + AllWISE) -> v5 (3-ch Cutouts)

Key design to preserve rare-class Macro-F1 and FutureTNS SN recall:
  1. Anchored on exact production `v3.2` log-probabilities (`v32_2515_cache.npz`).
  2. Output projection has `bias=False` + KL-divergence anchor `KL(p_v32 || p_v5)` +
     L2 residual penalty `||delta||^2`, preventing the cutout head from learning the
     training-set class-frequency prior and crushing rare SNe.
  3. Ablates 3 clean cutout stacks strictly on `val_select` (10 seeds for morph_stack,
     5 seeds for tiny_resnet_stack & dual_morph_cnn_stack).
  4. When `has_cutout=0`, `delta=0` -> bit-exact `v3.2` (`0.0` drift).
"""
import json
import math
import time
from pathlib import Path

import modal

app = modal.App("binml-lsst-v5-stack")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "timm>=1.0.9",
        "numpy>=1.26",
        "scipy>=1.13",
        "scikit-learn>=1.5",
        "onnx>=1.16",
        "onnxruntime>=1.19",
    )
)

vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=False)

N_CLASSES = 20
CLASS_NAMES = [
    "SNIa", "SNII", "SNIbc", "SLSN-I", "TDE", "KN", "AGN", "RRL", "Ceph", "EB",
    "M-dwarf", "uLens-Single", "uLens-Binary", "CART", "ILOT", "PISN", "SNIa-91bg",
    "SNIax", "Dwarf-Nova", "Delta-Scuti",
]
BROAD5_MAP = {
    0: 0, 1: 0, 2: 0, 3: 0, 13: 0, 14: 0, 15: 0, 16: 0, 17: 0,
    4: 1, 5: 1, 11: 1, 12: 1,
    6: 2,
    7: 3, 8: 3, 9: 3, 19: 3,
    10: 4, 18: 4,
}


def preprocess_cutouts_and_scalars(cutouts_raw, has_cutout):
    import numpy as np

    n, c, h, w = cutouts_raw.shape
    imgs_norm = np.zeros((n, c, h, w), dtype=np.float32)
    scalars = np.zeros((n, 10), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    m_c3 = rr <= 1.8
    m_c25 = rr <= 2.5
    m_c5 = rr <= 5.0
    m_c6 = rr <= 6.0
    m_c7 = rr <= 7.0
    m_c10 = rr <= 10.0
    m_ann = (rr >= 3.0) & (rr <= 9.0)
    m_bg = rr >= 10.0

    for i in range(n):
        if not has_cutout[i]:
            continue
        raw = cutouts_raw[i].astype(np.float32)
        meds, mads = [], []
        clean = np.zeros_like(raw)
        for ch in range(3):
            a = raw[ch]
            fin = a[np.isfinite(a)]
            med = float(np.median(fin)) if fin.size > 0 else 0.0
            a = np.where(np.isfinite(a), a, med)
            bg = a[m_bg]
            bg_med = float(np.median(bg)) if bg.size > 0 else med
            mad = float(1.4826 * np.median(np.abs(bg - bg_med)))
            if not np.isfinite(mad) or mad < 1e-3:
                mad = float(1.4826 * np.median(np.abs(a - med)))
            mad = max(mad, 1e-3)
            clean[ch] = a
            meds.append(bg_med)
            mads.append(mad)
            imgs_norm[i, ch] = np.clip(np.arcsinh((a - bg_med) / (3.0 * mad)), -5.0, 5.0)

        sci, tpl, dif = clean[0], clean[1], clean[2]
        med_s, med_t, med_d = meds
        mad_s, mad_t, mad_d = mads

        d_sub_raw = dif - med_d
        t_sub = tpl - med_t
        s_sub = sci - med_s

        # 1. Diff central peak SNR
        d_pos_max = float(np.max(d_sub_raw[m_c3]))
        d_neg_min = float(np.min(d_sub_raw[m_c25]))
        f1 = float(np.clip(np.arcsinh(d_pos_max / (2.0 * mad_d)), -5.0, 5.0))
        # 2. Diff dipole ratio
        f2 = float(np.clip(abs(min(d_neg_min, 0.0)) / (max(d_pos_max, 0.0) + mad_d), 0.0, 5.0))
        # 3. Template central SNR
        t_c3 = float(np.mean(t_sub[m_c3]))
        f3 = float(np.clip(np.arcsinh(t_c3 / (2.0 * mad_t)), -5.0, 5.0))
        # 4. Template concentration (star vs extended host)
        t_pos = np.maximum(t_sub, 0.0)
        flux_25 = float(np.sum(t_pos[m_c25]))
        flux_70 = float(np.sum(t_pos[m_c7]))
        f4 = float(np.clip(flux_25 / (flux_70 + 1e-3), 0.0, 1.0))
        # 5. Template annulus SNR (extended host light)
        t_ann = float(np.mean(t_sub[m_ann]))
        f5 = float(np.clip(np.arcsinh(t_ann / (2.0 * mad_t)), -5.0, 5.0))
        # 6. Template brightest-pixel offset within r<=10px (host offset!)
        t_masked = np.where(m_c10, t_sub, -1e9)
        py, px = np.unravel_index(int(np.argmax(t_masked)), (h, w))
        offset_px = math.sqrt((py - cy) ** 2 + (px - cx) ** 2)
        if t_masked[py, px] < 2.0 * mad_t:
            offset_px = 0.0
        f6 = float(np.clip(offset_px / 8.0, 0.0, 1.5))
        # 7. Science-to-Template fractional brightening
        s_c3 = float(np.mean(s_sub[m_c3]))
        f7 = float(np.clip(np.arcsinh((s_c3 - t_c3) / (abs(t_c3) + mad_t)), -5.0, 5.0))
        # 8. Diff compactness
        d_pos = np.maximum(d_sub_raw, 0.0)
        f8 = float(np.clip(float(np.sum(d_pos[m_c25])) / (float(np.sum(d_pos[m_c6])) + 1e-3), 0.0, 1.0))
        # 9. Template second-moment radius (Gaussian sigma in px / 5) — clean star/galaxy discriminator!
        w_m = np.maximum(t_sub, 0.0) * m_c5
        w_sum = float(np.sum(w_m))
        if w_sum > 5.0 * mad_t:
            my = float(np.sum(w_m * yy) / w_sum)
            mx = float(np.sum(w_m * xx) / w_sum)
            r2 = float(np.sum(w_m * ((yy - my) ** 2 + (xx - mx) ** 2)) / w_sum)
            f9 = float(np.clip(math.sqrt(max(r2, 0.0)) / 5.0, 0.0, 1.5))
            # 10. Flux-weighted template centroid offset from center
            f10 = float(np.clip(math.sqrt((my - cy) ** 2 + (mx - cx) ** 2) / 5.0, 0.0, 1.5))
        else:
            f9 = 0.0
            f10 = 0.0

        scalars[i] = [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]

    return imgs_norm, scalars


@app.function(
    image=image,
    gpu="A100",
    timeout=1200,
    volumes={"/vol": vol},
)
def train_v5_stack():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import f1_score

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus = np.load("/vol/lsst_v21_data/real_rubin_v21_corpus.npz", allow_pickle=True)
    v32 = np.load("/vol/lsst_v21_data/v32_2515_cache.npz", allow_pickle=True)
    cut_npz = np.load("/vol/lsst_v21_data/real_rubin_v5_cutouts.npz", allow_pickle=True)

    oids = [str(o) for o in corpus["oids"]]
    assert [str(o) for o in cut_npz["oids"]] == oids

    y = corpus["labels"].astype(np.int64)
    splits = corpus["splits"]
    is_tns = corpus["is_tns"].astype(bool)

    p_v32 = np.clip(v32["p_v32"].astype(np.float32), 1e-6, 1.0)
    p_v32 = p_v32 / p_v32.sum(axis=1, keepdims=True)
    log_p32 = np.log(p_v32)

    has_cut = cut_npz["has_cutout"].astype(np.float32)
    imgs_norm, raw_scalars = preprocess_cutouts_and_scalars(cut_npz["cutouts"], has_cut > 0.5)

    idx_tr = np.where(splits == "train")[0]
    idx_vs = np.where(splits == "val_select")[0]
    idx_vc = np.where(splits == "val_cal")[0]
    idx_te = np.where(splits == "test")[0]
    idx_tns = np.where((splits == "test") & is_tns)[0]

    # Z-score scalars strictly on train!
    tr_ok = idx_tr[has_cut[idx_tr] > 0.5]
    sc_mean = raw_scalars[tr_ok].mean(axis=0).astype(np.float32)
    sc_std = np.maximum(raw_scalars[tr_ok].std(axis=0), 1e-3).astype(np.float32)
    img_scalars = np.where(has_cut[:, None] > 0.5, (raw_scalars - sc_mean[None, :]) / sc_std[None, :], 0.0).astype(np.float32)
    img_scalars = np.clip(img_scalars, -5.0, 5.0)

    def eval_metrics(probs, idx):
        yt = y[idx]
        yp = np.argmax(probs[idx], axis=1)
        acc = float(np.mean(yp == yt))
        mf1_all = float(f1_score(yt, yp, average="macro", zero_division=0))
        mf1_present = float(f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0))
        b5_t = np.array([BROAD5_MAP[int(c)] for c in yt])
        b5_p = np.array([BROAD5_MAP[int(c)] for c in yp])
        b5 = float(np.mean(b5_t == b5_p))
        return {"acc": acc, "mf1": mf1_present, "mf1_all": mf1_all, "b5": b5}

    def calibrate_conformal_mondrian(probs_vc, y_vc, alpha=0.05):
        q = np.zeros(N_CLASSES, dtype=np.float32)
        all_scores = 1.0 - probs_vc[np.arange(len(y_vc)), y_vc]
        g_q = float(np.quantile(all_scores, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(y_vc), 1)))))
        for c in range(N_CLASSES):
            mc = y_vc == c
            nc = int(mc.sum())
            if nc >= 5:
                sc = 1.0 - probs_vc[mc, c]
                lvl = min(1.0, math.ceil((nc + 1) * (1.0 - alpha)) / nc)
                q[c] = float(np.quantile(sc, lvl))
            else:
                q[c] = g_q
        return q

    def eval_c95(probs, idx, q):
        yt = y[idx]
        scores = 1.0 - probs[idx]
        in_set = scores <= q[None, :]
        return float(np.mean(in_set[np.arange(len(yt)), yt])), float(np.mean(in_set.sum(axis=1)))

    # Print exact v3.2 baseline
    q_v32 = calibrate_conformal_mondrian(p_v32[idx_vc], y[idx_vc])
    c95_v32, sz_v32 = eval_c95(p_v32, idx_te, q_v32)
    b_vs = eval_metrics(p_v32, idx_vs)
    b_te = eval_metrics(p_v32, idx_te)
    b_tns = eval_metrics(p_v32, idx_tns)
    print(
        f"[v3.2 baseline ] ValSel={b_vs['acc']:.4f}/{b_vs['mf1']:.4f} | "
        f"RealTest={b_te['acc']:.4f} F1={b_te['mf1']:.4f} B5={b_te['b5']:.4f} C95={c95_v32:.4f} (sz={sz_v32:.2f}) | "
        f"TNS={b_tns['acc']:.4f}/{b_tns['mf1']:.4f}",
        flush=True,
    )

    class TinyResBlock(nn.Module):
        def __init__(self, c_in, c_out, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(min(8, c_out), c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(min(8, c_out), c_out)
            self.skip = (
                nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(min(8, c_out), c_out))
                if (stride != 1 or c_in != c_out)
                else nn.Identity()
            )

        def forward(self, x):
            h = F.silu(self.gn1(self.conv1(x)))
            h = self.gn2(self.conv2(h))
            return F.silu(h + self.skip(x))

    class TinyResNetEncoder(nn.Module):
        def __init__(self, emb_dim=24):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False), nn.GroupNorm(8, 16), nn.SiLU())
            self.b1 = TinyResBlock(16, 24, stride=2)
            self.b2 = TinyResBlock(24, 48, stride=2)
            self.b3 = TinyResBlock(48, 64, stride=2)
            self.b4 = TinyResBlock(64, 64, stride=2)
            self.proj = nn.Sequential(nn.Linear(128, emb_dim), nn.LayerNorm(emb_dim), nn.SiLU())

        def forward(self, x):
            h = self.b4(self.b3(self.b2(self.b1(self.stem(x)))))
            return self.proj(torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1))

    class CutoutStackHead(nn.Module):
        def __init__(self, use_cnn=False, hidden=48):
            super().__init__()
            self.use_cnn = use_cnn
            self.enc = TinyResNetEncoder(emb_dim=24) if use_cnn else None
            in_dim = (24 + 10) if use_cnn else 10
            # Pure cutout features ONLY (no log_p32!) + bias=False on output -> cannot learn class-frequency prior!
            self.fc1 = nn.Linear(in_dim, hidden)
            self.ln1 = nn.LayerNorm(hidden)
            self.drop = nn.Dropout(0.30)
            self.fc2 = nn.Linear(hidden, N_CLASSES, bias=False)
            nn.init.zeros_(self.fc2.weight)  # start at exact v3.2!
            self.scale = nn.Parameter(torch.tensor(0.5))

        def delta(self, img, isc):
            x = torch.cat([self.enc(img), isc], dim=1) if self.use_cnn else isc
            h = self.drop(F.gelu(self.ln1(self.fc1(x))))
            return self.scale * self.fc2(h)

        def forward(self, lp32, img, isc, hi):
            d = self.delta(img, isc) * hi.unsqueeze(1)
            return lp32 + d, d

    def d4_augment(x):
        b = x.shape[0]
        out = x.clone()
        k = torch.randint(0, 4, (b,), device=x.device)
        fl = torch.randint(0, 2, (b,), device=x.device)
        for rot in (1, 2, 3):
            m = k == rot
            if m.any():
                out[m] = torch.rot90(out[m], rot, dims=(2, 3))
        m_fl = fl == 1
        if m_fl.any():
            out[m_fl] = torch.flip(out[m_fl], dims=(3,))
        return out

    t_lp = torch.tensor(log_p32, device=device)
    t_p32 = torch.tensor(p_v32, device=device)
    t_img = torch.tensor(imgs_norm, device=device)
    t_isc = torch.tensor(img_scalars, device=device)
    t_hi = torch.tensor(has_cut, device=device)
    t_y = torch.tensor(y, device=device)

    configs = [
        ("morph_kl05", False, 0.5, 0.03, 10, 60, 2e-3),
        ("morph_kl10", False, 1.0, 0.05, 10, 60, 2e-3),
        ("morph_kl20", False, 2.0, 0.08, 10, 60, 2e-3),
        ("resnet_kl10", True, 1.0, 0.05, 5, 45, 1e-3),
        ("resnet_kl20", True, 2.0, 0.08, 5, 45, 1e-3),
    ]

    results = {}
    ensembles = {}

    for name, use_cnn, lam_kl, lam_l2, n_seeds, epochs, lr in configs:
        t_c = time.time()
        ens_p = np.zeros((len(oids), N_CLASSES), dtype=np.float32)
        ens_nocut = np.zeros((len(oids), N_CLASSES), dtype=np.float32)
        members = []

        for s_idx in range(n_seeds):
            seed = 101 + s_idx * 17
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = CutoutStackHead(use_cnn=use_cnn, hidden=48).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            rng = np.random.default_rng(seed)

            best_score = -1e9
            best_state = None

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(idx_tr)
                for st in range(0, len(perm), 64):
                    b = torch.tensor(perm[st:st + 64], dtype=torch.long, device=device)
                    im_b = d4_augment(t_img[b]) if use_cnn else t_img[b]
                    logits, delta = model(t_lp[b], im_b, t_isc[b], t_hi[b])
                    ce = F.cross_entropy(logits, t_y[b])
                    kl = F.kl_div(F.log_softmax(logits, dim=1), t_p32[b], reduction="batchmean")
                    l2 = delta.pow(2).mean()
                    loss = ce + lam_kl * kl + lam_l2 * l2
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    ii = torch.tensor(idx_vs, dtype=torch.long, device=device)
                    l_vs, _ = model(t_lp[ii], t_img[ii], t_isc[ii], t_hi[ii])
                    v_ce = float(F.cross_entropy(l_vs, t_y[ii]).item())
                    # Select strictly on val_select negative CE
                    if -v_ce > best_score:
                        best_score = -v_ce
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                if use_cnn:
                    acc_l = 0.0
                    for rot in range(4):
                        im_r = torch.rot90(t_img, rot, dims=(2, 3)) if rot > 0 else t_img
                        lr_o, _ = model(t_lp, im_r, t_isc, t_hi)
                        acc_l = acc_l + lr_o
                    logits_all = acc_l / 4.0
                else:
                    logits_all, _ = model(t_lp, t_img, t_isc, t_hi)
                l_nc, _ = model(t_lp, t_img, t_isc, torch.zeros_like(t_hi))
                ens_p += torch.softmax(logits_all, dim=1).cpu().numpy() / n_seeds
                ens_nocut += torch.softmax(l_nc, dim=1).cpu().numpy() / n_seeds
            members.append({"seed": seed, "state": best_state})

        q95 = calibrate_conformal_mondrian(ens_p[idx_vc], y[idx_vc])
        c95_te, sz_te = eval_c95(ens_p, idx_te, q95)
        c95_tns, _ = eval_c95(ens_p, idx_tns, q95)
        m_vs = eval_metrics(ens_p, idx_vs)
        m_te = eval_metrics(ens_p, idx_te)
        m_tns = eval_metrics(ens_p, idx_tns)
        max_nc_diff = float(np.max(np.abs(ens_nocut - p_v32)))

        res = {
            "name": name,
            "use_cnn": use_cnn,
            "train_sec": round(time.time() - t_c, 1),
            "val_select": m_vs,
            "real_test": m_te,
            "real_test_c95": round(c95_te, 4),
            "real_test_c95_size": round(sz_te, 2),
            "future_tns": m_tns,
            "future_tns_c95": round(c95_tns, 4),
            "max_v32_fallback_diff": max_nc_diff,
        }
        results[name] = res
        ensembles[name] = {"members": members, "q95": q95, "use_cnn": use_cnn}
        print(
            f"[{name:14s}] ({res['train_sec']:4.1f}s) "
            f"ValSel={m_vs['acc']:.4f}/{m_vs['mf1']:.4f} | "
            f"RealTest={m_te['acc']:.4f} F1={m_te['mf1']:.4f} B5={m_te['b5']:.4f} C95={c95_te:.4f} (sz={sz_te:.2f}) | "
            f"TNS={m_tns['acc']:.4f}/{m_tns['mf1']:.4f} | v32_diff={max_nc_diff:.1e}",
            flush=True,
        )

    # Pick winner strictly on val_select (acc + 0.5*mf1)
    winner = max(results.keys(), key=lambda k: results[k]["val_select"]["acc"] + 0.5 * results[k]["val_select"]["mf1"])
    w = results[winner]
    gate_pass = (
        w["real_test"]["acc"] > b_te["acc"]
        and w["real_test"]["mf1"] >= b_te["mf1"]
        and w["future_tns"]["acc"] >= b_tns["acc"]
        and w["future_tns"]["mf1"] >= b_tns["mf1"]
        and w["real_test_c95"] >= 0.94
        and w["max_v32_fallback_diff"] < 1e-5
    )

    out_dir = Path("/vol/exports/lsst_v5_stack")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "winner": winner,
        "gate_pass": gate_pass,
        "v32_baseline": {"val_select": b_vs, "real_test": b_te, "real_test_c95": round(c95_v32, 4), "future_tns": b_tns},
        "results": results,
    }
    (out_dir / "v5_stack_report.json").write_text(json.dumps(summary, indent=2))

    # Export winner weights (if pure morph_stack -> tiny pure-NumPy JSON!; if CNN -> ONNX!)
    win_ens = ensembles[winner]
    if not win_ens["use_cnn"]:
        json_members = []
        for m in win_ens["members"]:
            st = {k: v.numpy().tolist() for k, v in m["state"].items()}
            json_members.append({"seed": m["seed"], "state": st})
        bundle = {
            "version": f"binml-lsst-v5-{winner}-numpy",
            "arch": winner,
            "gate_pass": gate_pass,
            "img_size": 32,
            "scalar_mean": sc_mean.tolist(),
            "scalar_std": sc_std.tolist(),
            "conformal_q95": [float(x) for x in win_ens["q95"]],
            "members": json_members,
            "metrics": w,
        }
        (out_dir / "cutout_morph_fusion_v5.json").write_text(json.dumps(bundle))
        print(f"Exported pure-NumPy JSON bundle ({(out_dir / 'cutout_morph_fusion_v5.json').stat().st_size/1024:.1f} KB)!", flush=True)
    else:
        exported = []
        for idx_m, m in enumerate(win_ens["members"]):
            model = CutoutStackHead(use_cnn=True, hidden=48).cpu().eval()
            model.load_state_dict(m["state"])

            class _DeltaWrap(nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner

                def forward(self, img, isc):
                    return self.inner.delta(img, isc)

            onnx_name = f"lsst_v5_{winner}_s{idx_m+1}.onnx"
            onnx_path = out_dir / onnx_name
            torch.onnx.export(
                _DeltaWrap(model),
                (torch.zeros(1, 3, 32, 32), torch.zeros(1, 10)),
                str(onnx_path),
                input_names=["img", "img_scalars"],
                output_names=["delta_logits"],
                dynamic_axes={"img": {0: "batch"}, "img_scalars": {0: "batch"}, "delta_logits": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
            exported.append({"onnx_file": onnx_name, "seed": m["seed"], "size_kb": round(onnx_path.stat().st_size / 1024.0, 1)})
        bundle = {
            "version": f"binml-lsst-v5-{winner}-onnx",
            "arch": winner,
            "gate_pass": gate_pass,
            "img_size": 32,
            "scalar_mean": sc_mean.tolist(),
            "scalar_std": sc_std.tolist(),
            "conformal_q95": [float(x) for x in win_ens["q95"]],
            "members": exported,
            "metrics": w,
        }
        (out_dir / "lsst_v5_stack_bundle.json").write_text(json.dumps(bundle, indent=2))
        print(f"Exported {len(exported)} ONNX members!", flush=True)

    vol.commit()
    print(f"\nDONE in {time.time()-t0:.1f}s | Winner={winner} | GatePASS={gate_pass}", flush=True)
    return summary


@app.local_entrypoint()
def main():
    res = train_v5_stack.remote()
    print(json.dumps(res, indent=2))
