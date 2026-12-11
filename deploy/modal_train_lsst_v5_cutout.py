#!/usr/bin/env python3
"""
BinML-LSST v5: Multimodal 3-Channel Cutout + Light Curve + Gaia DR3 + AllWISE Classifier.
=========================================================================================
Zero-leakage ablation & training on Modal A100 using the EXACT untouched splits from
real_rubin_v21_corpus.npz (train=1440, val_select=377, val_cal=377, test=321, future_tns=41).

Architectures ablated strictly on val_select (5 seeds each):
  1. MorphScalarsV5 : 8 rotation-invariant physics cutout morphology features + v3.2 catalogs
  2. TinyResNetV5   : Lightweight 4-block ResNet (~0.35M params, <2 MB ONNX) + 8 scalars + v3.2 catalogs
  3. ConvNeXtAttoV5 : Brahmasifier-inspired timm ConvNeXt-Atto (~3.4M params) + 8 scalars + v3.2 catalogs

Strict Modality-Dropout Invariant:
  Every residual branch is gated by its binary presence mask (has_gaia, has_wise, has_cutout),
  so missing cutouts degrade smoothly to v3.2 and missing all context degrades identically to v2.1+FixConf
  (0 regression on ELAsTiCC 155k = 87.5%, Mira OOD = 0.861, Simulator = 16/16).
"""
import json
import math
import os
import time
from pathlib import Path

import modal

app = modal.App("binml-lsst-v5-cutout")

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
    0: 0, 1: 0, 2: 0, 3: 0, 13: 0, 14: 0, 15: 0, 16: 0, 17: 0,  # SN
    4: 1, 5: 1, 11: 1, 12: 1,  # Fast/Exotic/uLens
    6: 2,  # AGN
    7: 3, 8: 3, 9: 3, 19: 3,  # Periodic Variable
    10: 4, 18: 4,  # Galactic Eruptive/Flare
}


def build_gaia_wise_features(oids, gaia_map, wise_map, gaia_max_sep=2.0, wise_max_sep=3.0):
    import numpy as np

    n = len(oids)
    g_feats = np.zeros((n, 14), dtype=np.float32)
    w_feats = np.zeros((n, 9), dtype=np.float32)
    has_g = np.zeros((n,), dtype=np.float32)
    has_w = np.zeros((n,), dtype=np.float32)

    for i, oid in enumerate(oids):
        g = gaia_map.get(str(i)) or gaia_map.get(str(oid))
        g_matched = False
        g_mag_val = 21.0
        if isinstance(g, dict):
            sep = g.get("sep_arcsec")
            if sep is not None and np.isfinite(sep) and 0.0 <= float(sep) <= gaia_max_sep:
                g_matched = True
                has_g[i] = 1.0
                g_mag = float(g.get("g_mag") or 21.0)
                g_mag_val = g_mag
                bp_rp = g.get("bp_rp")
                bp_rp_ok = bp_rp is not None and np.isfinite(bp_rp)
                plx_snr = float(g.get("plx_snr") or 0.0)
                pm = float(g.get("pm") or 0.0)
                ruwe = float(g.get("ruwe") or 1.0)
                p_star = float(np.clip(g.get("p_star") or 0.0, 0.0, 1.0))
                p_gal = float(np.clip(g.get("p_gal") or 0.0, 0.0, 1.0))
                p_qso = float(np.clip(g.get("p_qso") or 0.0, 0.0, 1.0))
                is_var = 1.0 if g.get("is_var") else 0.0
                g_feats[i] = [
                    1.0,
                    float(sep) / gaia_max_sep,
                    np.clip((g_mag - 18.0) / 3.0, -3.0, 3.0),
                    1.0 if bp_rp_ok else 0.0,
                    np.clip((float(bp_rp) - 1.0) / 1.5, -3.0, 3.0) if bp_rp_ok else 0.0,
                    np.clip(np.arcsinh(plx_snr / 2.0), -4.0, 4.0),
                    np.clip(np.log1p(max(pm, 0.0)) / 3.0, 0.0, 4.0),
                    np.clip(np.log(max(ruwe, 0.5)), -1.0, 3.0),
                    p_star,
                    p_gal,
                    p_qso,
                    is_var,
                    1.0 if (g_mag < 19.5 and p_star > 0.5) else 0.0,
                    1.0 if (p_qso > 0.5 or p_gal > 0.5) else 0.0,
                ]

        w = wise_map.get(str(i)) or wise_map.get(str(oid))
        if isinstance(w, dict):
            sep = w.get("sep_arcsec")
            if sep is not None and np.isfinite(sep) and 0.0 <= float(sep) <= wise_max_sep:
                has_w[i] = 1.0
                w1 = w.get("w1")
                w2 = w.get("w2")
                w3 = w.get("w3")
                w1_ok = w1 is not None and np.isfinite(w1)
                w2_ok = w2 is not None and np.isfinite(w2)
                w3_ok = w3 is not None and np.isfinite(w3)
                w1v = float(w1) if w1_ok else 16.5
                w2v = float(w2) if w2_ok else 16.0
                w3v = float(w3) if w3_ok else 12.0
                w12 = (w1v - w2v) if (w1_ok and w2_ok) else 0.0
                w23 = (w2v - w3v) if (w2_ok and w3_ok) else 0.0
                ext = float(w.get("ext_flg") or 0.0)
                g_w1 = np.clip((g_mag_val - w1v - 2.5) / 2.0, -3.0, 3.0) if (g_matched and w1_ok) else 0.0
                w_feats[i] = [
                    1.0,
                    float(sep) / wise_max_sep,
                    np.clip((w1v - 15.0) / 2.5, -3.0, 3.0) if w1_ok else 0.0,
                    np.clip(w12, -2.0, 3.0),
                    np.clip(w23 / 3.0, -2.0, 3.0),
                    1.0 if (w1_ok and w2_ok and w12 > 0.5) else 0.0,
                    1.0 if ext >= 1.0 else 0.0,
                    g_w1,
                    1.0 if (w1_ok and w2_ok) else 0.0,
                ]

    return g_feats, w_feats, has_g, has_w


def preprocess_cutouts_and_scalars(cutouts_raw, has_cutout):
    """
    Pure-NumPy physics-aware preprocessing for (N, 3, 32, 32) [Science, Template, Difference]:
      - Returns:
          imgs_norm: (N, 3, 32, 32) float32 arcsinh-normalized stamps in [-5, 5]
          scalars:   (N, 8) float32 rotation-invariant morphology & PSF features
    """
    import numpy as np

    n, c, h, w = cutouts_raw.shape
    imgs_norm = np.zeros((n, c, h, w), dtype=np.float32)
    scalars = np.zeros((n, 8), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    m_c3 = rr <= 1.8
    m_c25 = rr <= 2.5
    m_c6 = rr <= 6.0
    m_c7 = rr <= 7.0
    m_c10 = rr <= 10.0
    m_ann = (rr >= 3.0) & (rr <= 9.0)
    m_bg = rr >= 10.0

    for i in range(n):
        if not has_cutout[i]:
            continue
        raw = cutouts_raw[i].astype(np.float32)
        meds = []
        mads = []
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

        # 1. Diff central peak SNR
        d_c = dif[m_c3] - med_d
        d_pos_max = float(np.max(d_c))
        d_neg_min = float(np.min(dif[m_c25] - med_d))
        f1 = float(np.clip(np.arcsinh(d_pos_max / (2.0 * mad_d)), -5.0, 5.0))

        # 2. Diff dipole ratio (|neg| / (|pos| + mad))
        f2 = float(np.clip(abs(min(d_neg_min, 0.0)) / (max(d_pos_max, 0.0) + mad_d), 0.0, 5.0))

        # 3. Template central SNR
        t_sub = tpl - med_t
        t_c3 = float(np.mean(t_sub[m_c3]))
        f3 = float(np.clip(np.arcsinh(t_c3 / (2.0 * mad_t)), -5.0, 5.0))

        # 4. Template concentration (point source vs extended host)
        t_pos = np.maximum(t_sub, 0.0)
        flux_25 = float(np.sum(t_pos[m_c25]))
        flux_70 = float(np.sum(t_pos[m_c7]))
        f4 = float(np.clip(flux_25 / (flux_70 + 1e-3), 0.0, 1.0))

        # 5. Template annulus SNR (extended host light surrounding transient)
        t_ann = float(np.mean(t_sub[m_ann]))
        f5 = float(np.clip(np.arcsinh(t_ann / (2.0 * mad_t)), -5.0, 5.0))

        # 6. Template brightest-pixel offset from center within r<=10px (host offset!)
        t_masked = np.where(m_c10, t_sub, -1e9)
        py, px = np.unravel_index(int(np.argmax(t_masked)), (h, w))
        offset_px = math.sqrt((py - cy) ** 2 + (px - cx) ** 2)
        # Only meaningful if template has real signal (>2*mad)
        if t_masked[py, px] < 2.0 * mad_t:
            offset_px = 0.0
        f6 = float(np.clip(offset_px / 8.0, 0.0, 1.5))

        # 7. Science-to-Template fractional brightening
        s_c3 = float(np.mean((sci - med_s)[m_c3]))
        f7 = float(np.clip(np.arcsinh((s_c3 - t_c3) / (abs(t_c3) + mad_t)), -5.0, 5.0))

        # 8. Diff compactness (PSF vs extended residual)
        d_sub = np.maximum(dif - med_d, 0.0)
        f8 = float(np.clip(float(np.sum(d_sub[m_c25])) / (float(np.sum(d_sub[m_c6])) + 1e-3), 0.0, 1.0))

        scalars[i] = [f1, f2, f3, f4, f5, f6, f7, f8]

    return imgs_norm, scalars


@app.function(
    image=image,
    gpu="A100",
    timeout=1800,
    volumes={"/vol": vol},
)
def train_and_ablate_v5():
    import numpy as np
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import f1_score

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    # 1. Load untouched real_rubin_v21_corpus + v2.1 cache + Gaia/AllWISE + v5 cutouts
    corpus = np.load("/vol/lsst_v21_data/real_rubin_v21_corpus.npz", allow_pickle=True)
    v21 = np.load("/vol/lsst_v21_data/v21_2515_cache.npz", allow_pickle=True)
    cut_npz = np.load("/vol/lsst_v21_data/real_rubin_v5_cutouts.npz", allow_pickle=True)
    gaia_map = json.loads(Path("/vol/lsst_v21_data/gaia_dr3_xmatch_2515.json").read_text())
    wise_map = json.loads(Path("/vol/lsst_v21_data/allwise_xmatch_2515.json").read_text())

    oids = [str(o) for o in corpus["oids"]]
    assert [str(o) for o in cut_npz["oids"]] == oids, "OID order mismatch!"

    y = corpus["labels"].astype(np.int64)
    splits = corpus["splits"]
    is_tns = corpus["is_tns"].astype(bool)
    n_obs = corpus["n_obs"].astype(np.float32)
    meta = corpus["meta"].astype(np.float32)
    abs_sin_b = np.abs(meta[:, 2]) if meta.shape[1] >= 3 else np.zeros(len(oids), dtype=np.float32)

    p_sky = np.clip(v21["p_sky"].astype(np.float32), 1e-6, 1.0)
    p_sky = p_sky / p_sky.sum(axis=1, keepdims=True)
    log_p = np.log(p_sky)
    jsd = v21["jsd"].astype(np.float32)
    maha = v21["maha_norm"].astype(np.float32)

    # LC context vector (same 4 scalars as v3.2: jsd, maha_norm, abs_sin_b, log1p(n_obs)/4)
    lc_ctx = np.stack([
        np.clip(jsd, 0.0, 2.0),
        np.clip(maha, 0.0, 5.0),
        np.clip(abs_sin_b, 0.0, 1.0),
        np.clip(np.log1p(n_obs) / 4.0, 0.0, 2.0),
    ], axis=1).astype(np.float32)

    g_feats, w_feats, has_g, has_w = build_gaia_wise_features(oids, gaia_map, wise_map)
    assert has_g.sum() > 900, f"Gaia match bug: only {has_g.sum()}"
    assert has_w.sum() > 1500, f"AllWISE match bug: only {has_w.sum()}"
    has_cut = cut_npz["has_cutout"].astype(np.float32)
    imgs_norm, img_scalars = preprocess_cutouts_and_scalars(cut_npz["cutouts"], has_cut > 0.5)

    idx_tr = np.where(splits == "train")[0]
    idx_vs = np.where(splits == "val_select")[0]
    idx_vc = np.where(splits == "val_cal")[0]
    idx_te = np.where(splits == "test")[0]
    idx_tns = np.where((splits == "test") & is_tns)[0]
    # Also check future_tns if present as separate split or subset
    if np.any(splits == "future_tns"):
        idx_tns = np.where(splits == "future_tns")[0]
    elif len(idx_tns) == 0:
        idx_tns = np.where(is_tns & (splits != "train"))[0]

    print(
        f"Splits: train={len(idx_tr)}, val_select={len(idx_vs)}, val_cal={len(idx_vc)}, "
        f"test={len(idx_te)}, tns={len(idx_tns)} | gaia={int(has_g.sum())}/{len(oids)}, "
        f"wise={int(has_w.sum())}/{len(oids)}, cutouts={int(has_cut.sum())}/{len(oids)} "
        f"({100*has_cut.mean():.1f}%)",
        flush=True,
    )

    # Helper metrics
    def eval_metrics(probs, idx):
        yt = y[idx]
        yp = np.argmax(probs[idx], axis=1)
        acc = float(np.mean(yp == yt))
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        b5_t = np.array([BROAD5_MAP[int(c)] for c in yt])
        b5_p = np.array([BROAD5_MAP[int(c)] for c in yp])
        b5 = float(np.mean(b5_t == b5_p))
        return {"acc": acc, "mf1": mf1, "b5": b5}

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
        cov = float(np.mean(in_set[np.arange(len(yt)), yt]))
        avg_sz = float(np.mean(in_set.sum(axis=1)))
        return cov, avg_sz

    # Define cutout encoders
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
        def __init__(self, emb_dim=32):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 24, 3, stride=1, padding=1, bias=False),
                nn.GroupNorm(8, 24),
                nn.SiLU(),
            )
            self.b1 = TinyResBlock(24, 32, stride=2)   # 16x16
            self.b2 = TinyResBlock(32, 64, stride=2)   # 8x8
            self.b3 = TinyResBlock(64, 96, stride=2)   # 4x4
            self.b4 = TinyResBlock(96, 96, stride=2)   # 2x2
            self.proj = nn.Sequential(
                nn.Linear(192, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.SiLU(),
            )

        def forward(self, x):
            h = self.b4(self.b3(self.b2(self.b1(self.stem(x)))))
            avg_p = h.mean(dim=(2, 3))
            max_p = h.amax(dim=(2, 3))
            return self.proj(torch.cat([avg_p, max_p], dim=1))

    class ConvNeXtAttoEncoder(nn.Module):
        def __init__(self, emb_dim=32):
            super().__init__()
            self.net = timm.create_model("convnext_atto", pretrained=False, in_chans=3, num_classes=0)
            feat_dim = self.net.num_features
            self.proj = nn.Sequential(
                nn.Linear(feat_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.SiLU(),
            )

        def forward(self, x):
            return self.proj(self.net(x))

    class MultimodalFusionV5(nn.Module):
        def __init__(self, arch="tiny_resnet", emb_dim=32, hidden=64):
            super().__init__()
            self.arch = arch
            # Factored Gaia branch (14 + 20 + 4 = 38)
            self.gaia_net = nn.Sequential(
                nn.Linear(14 + N_CLASSES + 4, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, N_CLASSES),
            )
            # Factored AllWISE branch (9 + 20 + 4 = 33)
            self.wise_net = nn.Sequential(
                nn.Linear(9 + N_CLASSES + 4, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, N_CLASSES),
            )
            # Cutout encoder + Factored Cutout branch
            if arch == "cat_only":
                self.img_enc = None
                self.img_net = None
            elif arch == "morph_only":
                self.img_enc = None
                img_in = 8 + N_CLASSES + 4
                self.img_net = nn.Sequential(
                    nn.Linear(img_in, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(0.30),
                    nn.Linear(hidden, N_CLASSES),
                )
            elif arch == "tiny_resnet":
                self.img_enc = TinyResNetEncoder(emb_dim=emb_dim)
                img_in = emb_dim + 8 + N_CLASSES + 4
                self.img_net = nn.Sequential(
                    nn.Linear(img_in, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(0.30),
                    nn.Linear(hidden, N_CLASSES),
                )
            elif arch == "convnext_atto":
                self.img_enc = ConvNeXtAttoEncoder(emb_dim=emb_dim)
                img_in = emb_dim + 8 + N_CLASSES + 4
                self.img_net = nn.Sequential(
                    nn.Linear(img_in, hidden),
                    nn.LayerNorm(hidden),
                    nn.GELU(),
                    nn.Dropout(0.30),
                    nn.Linear(hidden, N_CLASSES),
                )
            else:
                raise ValueError(arch)

            # Learnable residual gates initialized conservatively
            self.alpha_g = nn.Parameter(torch.tensor(0.8))
            self.alpha_w = nn.Parameter(torch.tensor(0.8))
            self.alpha_i = nn.Parameter(torch.tensor(0.35))

        def forward(self, lp, lc, gf, wf, hg, hw, img, isc, hi):
            dg = self.gaia_net(torch.cat([gf, lp, lc], dim=1)) * hg.unsqueeze(1)
            dw = self.wise_net(torch.cat([wf, lp, lc], dim=1)) * hw.unsqueeze(1)
            if self.img_net is None:
                return lp + self.alpha_g * dg + self.alpha_w * dw
            if self.img_enc is not None:
                emb = self.img_enc(img)
                di = self.img_net(torch.cat([emb, isc, lp, lc], dim=1)) * hi.unsqueeze(1)
            else:
                di = self.img_net(torch.cat([isc, lp, lc], dim=1)) * hi.unsqueeze(1)
            return lp + self.alpha_g * dg + self.alpha_w * dw + self.alpha_i * di

    def d4_augment(x):
        # Random exact D4 dihedral transform per batch item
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

    # Prepare GPU tensors
    t_lp = torch.tensor(log_p, device=device)
    t_lc = torch.tensor(lc_ctx, device=device)
    t_gf = torch.tensor(g_feats, device=device)
    t_wf = torch.tensor(w_feats, device=device)
    t_hg = torch.tensor(has_g, device=device)
    t_hw = torch.tensor(has_w, device=device)
    t_img = torch.tensor(imgs_norm, device=device)
    t_isc = torch.tensor(img_scalars, device=device)
    t_hi = torch.tensor(has_cut, device=device)
    t_y = torch.tensor(y, device=device)

    # Mild inverse-sqrt class weights on train to boost macro-F1 without hurting accuracy
    counts = np.bincount(y[idx_tr], minlength=N_CLASSES).astype(np.float32)
    cw = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** 0.25, 1.0)
    cw = cw / cw.mean()
    t_cw = torch.tensor(cw, dtype=torch.float32, device=device)

    def predict_tta(model, idx, use_tta=True, mask_img=False, mask_cat=False):
        model.eval()
        ii = torch.tensor(idx, dtype=torch.long, device=device)
        hg = torch.zeros_like(t_hg[ii]) if mask_cat else t_hg[ii]
        hw = torch.zeros_like(t_hw[ii]) if mask_cat else t_hw[ii]
        hi = torch.zeros_like(t_hi[ii]) if mask_img else t_hi[ii]
        with torch.no_grad():
            if not use_tta or model.img_enc is None or mask_img:
                logits = model(t_lp[ii], t_lc[ii], t_gf[ii], t_wf[ii], hg, hw, t_img[ii], t_isc[ii], hi)
                return logits.cpu().numpy()
            # 4-view D4 TTA (0, 90, 180, 270 deg)
            acc_l = 0.0
            for rot in range(4):
                im_r = torch.rot90(t_img[ii], rot, dims=(2, 3)) if rot > 0 else t_img[ii]
                acc_l = acc_l + model(t_lp[ii], t_lc[ii], t_gf[ii], t_wf[ii], hg, hw, im_r, t_isc[ii], hi)
            return (acc_l / 4.0).cpu().numpy()

    def fit_temperature(logits_vs, y_vs):
        lt = torch.tensor(logits_vs, dtype=torch.float32, device=device)
        yt = torch.tensor(y_vs, dtype=torch.long, device=device)
        log_t = nn.Parameter(torch.zeros(1, device=device))
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lt / torch.exp(log_t).clamp(0.3, 5.0), yt)
            loss.backward()
            return loss

        opt.step(closure)
        return float(torch.exp(log_t).clamp(0.3, 5.0).item())

    # Baseline v2.1 check
    m_v21_vs = eval_metrics(p_sky, idx_vs)
    m_v21_te = eval_metrics(p_sky, idx_te)
    print(f"Baseline v2.1: ValSelect Acc={m_v21_vs['acc']:.4f} F1={m_v21_vs['mf1']:.4f} | "
          f"RealTest Acc={m_v21_te['acc']:.4f} F1={m_v21_te['mf1']:.4f}", flush=True)

    # Run 5-seed ablations for each architecture
    results = {}
    saved_ensembles = {}
    SEEDS = [11, 22, 33, 44, 55]

    for arch in ["cat_only", "morph_only", "tiny_resnet", "convnext_atto"]:
        t_a = time.time()
        epochs = 55 if arch in ("cat_only", "morph_only") else 45
        lr = 2e-3 if arch in ("cat_only", "morph_only") else (1.2e-3 if arch == "tiny_resnet" else 6e-4)
        wd = 2e-2 if arch != "convnext_atto" else 5e-2
        bs = 64

        ens_probs_1v = np.zeros((len(oids), N_CLASSES), dtype=np.float32)
        ens_probs_4v = np.zeros((len(oids), N_CLASSES), dtype=np.float32)
        ens_probs_nocut = np.zeros((len(oids), N_CLASSES), dtype=np.float32)
        ens_probs_nocat_nocut = np.zeros((len(oids), N_CLASSES), dtype=np.float32)
        members = []

        for seed in SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = MultimodalFusionV5(arch=arch, emb_dim=32, hidden=64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_loss = 1e9
            best_state = None
            rng = np.random.default_rng(seed)

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(idx_tr)
                for st in range(0, len(perm), bs):
                    b = torch.tensor(perm[st:st + bs], dtype=torch.long, device=device)
                    # Independent modality dropout so missing cutouts/catalogs degrade cleanly
                    drop_g = (torch.rand(len(b), device=device) > 0.25).float()
                    drop_w = (torch.rand(len(b), device=device) > 0.25).float()
                    drop_i = (torch.rand(len(b), device=device) > 0.35).float()
                    im_b = d4_augment(t_img[b]) if model.img_enc is not None else t_img[b]
                    logits = model(
                        t_lp[b], t_lc[b], t_gf[b], t_wf[b],
                        t_hg[b] * drop_g, t_hw[b] * drop_w,
                        im_b, t_isc[b], t_hi[b] * drop_i,
                    )
                    loss = F.cross_entropy(logits, t_y[b])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                # Evaluate on val_select
                l_vs = predict_tta(model, idx_vs, use_tta=False)
                vloss = float(F.cross_entropy(torch.tensor(l_vs), torch.tensor(y[idx_vs])).item())
                if vloss < best_loss:
                    best_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            all_idx = np.arange(len(oids))
            l_1v = predict_tta(model, all_idx, use_tta=False)
            l_4v = predict_tta(model, all_idx, use_tta=True)
            l_nc = predict_tta(model, all_idx, use_tta=False, mask_img=True)
            l_none = predict_tta(model, all_idx, use_tta=False, mask_img=True, mask_cat=True)

            temp = fit_temperature(l_4v[idx_vs], y[idx_vs])
            p_1v = torch.softmax(torch.tensor(l_1v / temp), dim=1).numpy()
            p_4v = torch.softmax(torch.tensor(l_4v / temp), dim=1).numpy()
            p_nc = torch.softmax(torch.tensor(l_nc / temp), dim=1).numpy()
            p_none = torch.softmax(torch.tensor(l_none), dim=1).numpy()

            ens_probs_1v += p_1v / len(SEEDS)
            ens_probs_4v += p_4v / len(SEEDS)
            ens_probs_nocut += p_nc / len(SEEDS)
            ens_probs_nocat_nocut += p_none / len(SEEDS)
            members.append({"seed": seed, "val_loss": best_loss, "temp": temp, "state": best_state})

        q95 = calibrate_conformal_mondrian(ens_probs_4v[idx_vc], y[idx_vc], alpha=0.05)
        c95_te, sz_te = eval_c95(ens_probs_4v, idx_te, q95)
        c95_tns, sz_tns = eval_c95(ens_probs_4v, idx_tns, q95)

        m_vs_1v = eval_metrics(ens_probs_1v, idx_vs)
        m_vs_4v = eval_metrics(ens_probs_4v, idx_vs)
        m_te_1v = eval_metrics(ens_probs_1v, idx_te)
        m_te_4v = eval_metrics(ens_probs_4v, idx_te)
        m_tns_4v = eval_metrics(ens_probs_4v, idx_tns)
        m_te_nc = eval_metrics(ens_probs_nocut, idx_te)
        max_fallback_diff = float(np.max(np.abs(ens_probs_nocat_nocut - p_sky)))

        n_params = sum(p.numel() for p in MultimodalFusionV5(arch=arch).parameters())
        res = {
            "arch": arch,
            "n_params": n_params,
            "train_sec": round(time.time() - t_a, 1),
            "val_select_1v": m_vs_1v,
            "val_select_4v": m_vs_4v,
            "real_test_1v": m_te_1v,
            "real_test_4v": m_te_4v,
            "real_test_c95": round(c95_te, 4),
            "real_test_c95_size": round(sz_te, 2),
            "future_tns_4v": m_tns_4v,
            "future_tns_c95": round(c95_tns, 4),
            "nocut_fallback_real_test": m_te_nc,
            "max_v21_fallback_diff": max_fallback_diff,
        }
        results[arch] = res
        saved_ensembles[arch] = {"members": members, "q95": q95, "probs_4v": ens_probs_4v}
        print(
            f"[{arch:14s}] ({n_params/1e6:.2f}M, {res['train_sec']}s) "
            f"ValSel 4v={m_vs_4v['acc']:.4f}/{m_vs_4v['mf1']:.4f} | "
            f"RealTest 4v={m_te_4v['acc']:.4f} F1={m_te_4v['mf1']:.4f} B5={m_te_4v['b5']:.4f} C95={c95_te:.4f} | "
            f"TNS={m_tns_4v['acc']:.4f}/{m_tns_4v['mf1']:.4f} | "
            f"NoCut={m_te_nc['acc']:.4f} | v21_diff={max_fallback_diff:.2e}",
            flush=True,
        )

    # Select winner STRICTLY on val_select (acc + 0.5*mf1 composite)
    winner_arch = max(
        results.keys(),
        key=lambda a: results[a]["val_select_4v"]["acc"] + 0.5 * results[a]["val_select_4v"]["mf1"],
    )
    w_res = results[winner_arch]
    gate_pass = (
        w_res["real_test_4v"]["acc"] > 0.7819
        and w_res["real_test_4v"]["mf1"] > 0.3374
        and w_res["real_test_c95"] >= 0.94
        and w_res["future_tns_4v"]["acc"] >= 0.4878
        and w_res["max_v21_fallback_diff"] < 1e-5
    )

    print("\n=== SUMMARY ===", flush=True)
    print(f"Winner (selected strictly on val_select): {winner_arch}", flush=True)
    print(f"Promotion Gate PASS: {gate_pass}", flush=True)

    # Save report & export winner weights to /vol/exports/lsst_v5_cutout_onnx/
    out_dir = Path("/vol/exports/lsst_v5_cutout_onnx")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "winner_arch": winner_arch,
        "gate_pass": gate_pass,
        "v32_baseline": {"real_test_acc": 0.7819, "real_test_mf1": 0.3374, "future_tns_acc": 0.4878, "future_tns_mf1": 0.2040},
        "results": results,
    }
    (out_dir / "v5_ablation_report.json").write_text(json.dumps(summary, indent=2))

    # Export winner ONNX models (one per seed) + bundle metadata
    win_ens = saved_ensembles[winner_arch]
    exported_members = []
    for idx_m, m in enumerate(win_ens["members"]):
        model = MultimodalFusionV5(arch=winner_arch, emb_dim=32, hidden=64).cpu().eval()
        model.load_state_dict(m["state"])
        onnx_name = f"lsst_v5_{winner_arch}_s{idx_m+1}.onnx"
        onnx_path = out_dir / onnx_name
        dummy = (
            torch.zeros(1, N_CLASSES),
            torch.zeros(1, 4),
            torch.zeros(1, 14),
            torch.zeros(1, 9),
            torch.ones(1),
            torch.ones(1),
            torch.zeros(1, 3, 32, 32),
            torch.zeros(1, 8),
            torch.ones(1),
        )
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["log_p", "lc_ctx", "gaia", "wise", "has_gaia", "has_wise", "img", "img_scalars", "has_img"],
            output_names=["logits"],
            dynamic_axes={k: {0: "batch"} for k in ["log_p", "lc_ctx", "gaia", "wise", "has_gaia", "has_wise", "img", "img_scalars", "has_img", "logits"]},
            opset_version=17,
            dynamo=False,
        )
        exported_members.append({
            "onnx_file": onnx_name,
            "seed": m["seed"],
            "temp": m["temp"],
            "val_loss": m["val_loss"],
            "size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        })

    bundle = {
        "version": f"binml-lsst-v5-{winner_arch}-onnx",
        "arch": winner_arch,
        "gate_pass": gate_pass,
        "gaia_max_sep": 2.0,
        "wise_max_sep": 3.0,
        "img_size": 32,
        "conformal_q95": [float(x) for x in win_ens["q95"]],
        "members": exported_members,
        "metrics": w_res,
    }
    (out_dir / "lsst_v5_bundle.json").write_text(json.dumps(bundle, indent=2))
    vol.commit()
    print(f"Exported {len(exported_members)} ONNX members to {out_dir} in {time.time()-t0:.1f}s total!", flush=True)
    return summary


@app.local_entrypoint()
def main():
    res = train_and_ablate_v5.remote()
    print(json.dumps(res, indent=2))
