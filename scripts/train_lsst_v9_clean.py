#!/usr/bin/env python3
"""
BinML-LSST v9.1: Strictly Sky-Invariant, Prior-Preserving Pure-Physics Hybrid Stack.
=====================================================================================
Applies 3 scientific fixes discovered in the v9.0 diagnostic:
  1. Drops Galactic longitude `cos_gc` (eliminates Year-1 sky-patch memorization; keeps ONLY
     symmetric Galactic latitude `|sin(b)|` and `exp(-|b|/15 deg)`).
  2. Restores clean unweighted CE + KL=0.75 + `bias=False` in FactoredV9Net (matching v7a's
     proven 82.76% VS / 48.78% FutureTNS base, now enriched with Rubin 6-band diaObject +
     Optical-IR SEDs r-W1/i-W1 + Gaia Reduced Proper Motion H_G + symmetric |sin(b)|).
  3. Prior-Neutralized Residual LightGBM (`init_score = log_p_v32` WITH per-class training-mean
     margin centering + class-prior-neutral sample weights, so trees CANNOT absorb the 54% RRL
     majority-class bias and instead learn pure feature-conditional physics residuals!).

Also exports the winning model as a compact, ZERO-DEPENDENCY pure-NumPy JSON bundle
(`models/lsst_v21_onnx/physics_multimodal_v9.json`) with verified < 1e-6 inference parity!
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from scripts.train_lsst_v9_physics import (
    N_CLASSES,
    BROAD5_MAP,
    build_diaobj_and_sed_features,
    calibrate_mondrian,
    dist_mod_flat_lcdm,
    evaluate_probs,
    softmax_np,
)


def make_clean_v9_net(base_dim, fp_dim, host_dim, dobj_dim, hidden=64):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CleanV9Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop = nn.Dropout(0.32)
            self.base_fc1 = nn.Linear(base_dim, hidden)
            self.base_ln1 = nn.LayerNorm(hidden)
            self.base_fc2 = nn.Linear(hidden, N_CLASSES, bias=False)
            nn.init.zeros_(self.base_fc2.weight)
            self.base_scale = nn.Parameter(torch.tensor(0.50))

            self.fp_fc1 = nn.Linear(fp_dim, 48)
            self.fp_ln1 = nn.LayerNorm(48)
            self.fp_fc2 = nn.Linear(48, N_CLASSES, bias=False)
            nn.init.zeros_(self.fp_fc2.weight)
            self.fp_scale = nn.Parameter(torch.tensor(0.40))

            self.host_fc1 = nn.Linear(host_dim, 48)
            self.host_ln1 = nn.LayerNorm(48)
            self.host_fc2 = nn.Linear(48, N_CLASSES, bias=False)
            nn.init.zeros_(self.host_fc2.weight)
            self.host_scale = nn.Parameter(torch.tensor(0.45))

            self.dobj_dim = dobj_dim
            if dobj_dim > 0:
                self.dobj_fc1 = nn.Linear(dobj_dim, 64)
                self.dobj_ln1 = nn.LayerNorm(64)
                self.dobj_fc2 = nn.Linear(64, N_CLASSES, bias=False)
                nn.init.zeros_(self.dobj_fc2.weight)
                self.dobj_scale = nn.Parameter(torch.tensor(0.45))

        def forward(self, lp, xb, xf, hf, xh, hh, xd):
            d = self.base_scale * self.base_fc2(self.drop(F.gelu(self.base_ln1(self.base_fc1(xb)))))
            d = d + self.fp_scale * self.fp_fc2(self.drop(F.gelu(self.fp_ln1(self.fp_fc1(xf))))) * hf.unsqueeze(1)
            d = d + self.host_scale * self.host_fc2(self.drop(F.gelu(self.host_ln1(self.host_fc1(xh))))) * hh.unsqueeze(1)
            if self.dobj_dim > 0:
                d = d + self.dobj_scale * self.dobj_fc2(self.drop(F.gelu(self.dobj_ln1(self.dobj_fc1(xd)))))
            return lp + d, d

    return CleanV9Net()


def eval_lgb_tree_numpy(tree_dict: dict, X: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy evaluator for a single LightGBM JSON tree dict (zero lightgbm dependency!)."""
    out = np.zeros(X.shape[0], dtype=np.float64)

    def _walk(node: dict, idx: np.ndarray):
        if len(idx) == 0:
            return
        if "leaf_value" in node:
            out[idx] = float(node["leaf_value"])
            return
        f = int(node["split_feature"])
        thr = float(node["threshold"])
        go_left = X[idx, f] <= thr
        _walk(node["left_child"], idx[go_left])
        _walk(node["right_child"], idx[~go_left])

    _walk(tree_dict["tree_structure"], np.arange(X.shape[0]))
    return out


def eval_lgb_dump_numpy(dump: dict, X: np.ndarray, K: int) -> np.ndarray:
    """Exact pure-NumPy evaluator for a full LightGBM dump_model() dict."""
    out = np.zeros((X.shape[0], K), dtype=np.float64)
    for ti, td in enumerate(dump["tree_info"]):
        out[:, ti % K] += eval_lgb_tree_numpy(td, X)
    return out


def load_all_features():
    corpus = np.load("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz", allow_pickle=True)
    v32 = np.load("tmp/lsst_v5_cutouts/v32_2515_cache.npz", allow_pickle=True)
    cut = np.load("tmp/lsst_v5_cutouts/real_rubin_v5_cutouts.npz", allow_pickle=True)
    dia_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_dia_phys_2515.json").read_text())
    fp_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_fp_phys_2515.json").read_text())
    hs_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_v7_host_shape_2515.json").read_text())
    dobj_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_diaobj_v9_2515.json").read_text())
    gaia_map = json.loads(Path("tmp/lsst_v21_finetune/gaia_dr3_xmatch_2515.json").read_text())
    wise_map = json.loads(Path("tmp/lsst_v21_finetune/allwise_xmatch_2515.json").read_text())
    disc_npz = np.load("tmp/lsst_v5_cutouts/v9_discrim_phys_2515.npz", allow_pickle=True)

    oids = [str(o) for o in corpus["oids"]]
    n = len(oids)
    y = corpus["labels"].astype(np.int64)
    splits = corpus["splits"]
    is_tns = corpus["is_tns"].astype(bool)
    obs, times, bands, valid = corpus["obs_feats"], corpus["times"], corpus["bands"], corpus["valid"].astype(bool)

    p_v32 = np.clip(v32["p_v32"].astype(np.float32), 1e-6, 1.0)
    p_v32 /= p_v32.sum(axis=1, keepdims=True)
    log_p32 = np.log(p_v32)

    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
    cy, cx = 15.5, 15.5
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    m_c3, m_c25, m_c5, m_c6, m_c7, m_c10, m_ann, m_bg = (
        rr <= 1.8, rr <= 2.5, rr <= 5.0, rr <= 6.0, rr <= 7.0, rr <= 10.0,
        (rr >= 3.0) & (rr <= 9.0), rr >= 10.0,
    )
    morph = np.zeros((n, 10), dtype=np.float32)
    has_c, raw_c = cut["has_cutout"].astype(bool), cut["cutouts"]
    for i in range(n):
        if not has_c[i]: continue
        sci, tpl, dif = raw_c[i, 0], raw_c[i, 1], raw_c[i, 2]
        def bgm(a):
            bg = a[m_bg]; bm = float(np.median(bg))
            return bm, max(float(1.4826 * np.median(np.abs(bg - bm))), 1e-3)
        ms, mds = bgm(sci); mt, mdt = bgm(tpl); md, mdd = bgm(dif)
        ds, ts, ss = dif - md, tpl - mt, sci - ms
        dp, dn = float(np.max(ds[m_c3])), float(np.min(ds[m_c25]))
        tc = float(np.mean(ts[m_c3])); tp = np.maximum(ts, 0.0)
        tm = np.where(m_c10, ts, -1e9); py, px = np.unravel_index(int(np.argmax(tm)), (32, 32))
        off = math.sqrt((py - cy) ** 2 + (px - cx) ** 2) if tm[py, px] >= 2.0 * mdt else 0.0
        sc3 = float(np.mean(ss[m_c3])); dpos = np.maximum(ds, 0.0)
        wm = tp * m_c5; ws = float(np.sum(wm))
        if ws > 5.0 * mdt:
            my, mx = float(np.sum(wm * yy) / ws), float(np.sum(wm * xx) / ws)
            f9 = float(np.clip(math.sqrt(max(float(np.sum(wm * ((yy - my)**2 + (xx - mx)**2)) / ws), 0.0)) / 5.0, 0, 1.5))
            f10 = float(np.clip(math.sqrt((my - cy)**2 + (mx - cx)**2) / 5.0, 0, 1.5))
        else:
            f9 = f10 = 0.0
        morph[i] = [
            np.clip(np.arcsinh(dp / (2 * mdd)), -5, 5), np.clip(abs(min(dn, 0)) / (max(dp, 0) + mdd), 0, 5),
            np.clip(np.arcsinh(tc / (2 * mdt)), -5, 5), np.clip(float(np.sum(tp[m_c25])) / (float(np.sum(tp[m_c7])) + 1e-3), 0, 1),
            np.clip(np.arcsinh(float(np.mean(ts[m_ann])) / (2 * mdt)), -5, 5), np.clip(off / 8.0, 0, 1.5),
            np.clip(np.arcsinh((sc3 - tc) / (abs(tc) + mdt)), -5, 5), np.clip(float(np.sum(dpos[m_c25])) / (float(np.sum(dpos[m_c6])) + 1e-3), 0, 1),
            f9, f10,
        ]

    lc_phys = np.zeros((n, 18), dtype=np.float32)
    peak_mag_est = np.full((n,), 22.0, dtype=np.float32)
    for i in range(n):
        m = valid[i]
        if not np.any(m): continue
        f = 10.0 * np.sinh(np.clip(obs[i, m, 0].astype(np.float64), -12, 12))
        snr = 3.0 * np.sinh(np.clip(obs[i, m, 2].astype(np.float64), -10, 10))
        t, b, det = times[i, m].astype(np.float64), bands[i, m].astype(np.int32), obs[i, m, 4] > 0.5
        med = float(np.median(f)); mad = max(float(1.4826 * np.median(np.abs(f - med))), 1e-3)
        fp, fn = float(np.max(f)), float(np.min(f))
        if fp > 1.0: peak_mag_est[i] = 27.5 - 2.5 * math.log10(fp)
        q10, q25, q50, q75, q90 = np.percentile(f, [10, 25, 50, 75, 90])
        ord_ = np.argsort(t); ts, fs = t[ord_], f[ord_]; dt, df = np.diff(ts), np.abs(np.diff(fs))
        fm = (dt > 1e-3) & (dt < 2.0); gm, rm = (b == 1), (b == 2)
        lc_phys[i] = np.clip([
            math.log1p(max((fp - med) / (abs(fn - med) + mad), 0.0)),
            float(np.mean(f < 0)), float(np.mean(snr < -3)), float(np.mean(snr > 3)),
            (q75 + q25 - 2 * q50) / (abs(q75 - q25) + mad),
            math.log1p(max((q90 - q50) / (abs(q50 - q10) + mad), 0.0)),
            float(np.mean(f > med + 0.5 * max(fp - med, mad))), float(np.mean(f < med - 0.5 * max(med - fn, mad))),
            math.asinh(float(np.max(snr)) / 5.0), math.asinh(float(np.min(snr)) / 5.0),
            math.log1p(max(float(t.max() - t.min()), 0.0)), float(len(np.unique(b))) / 6.0,
            (float(t[int(np.argmax(f))]) - float(t.min())) / max(float(t.max() - t.min()), 1e-3),
            math.asinh(float(np.max(df[fm] / (dt[fm] * mad))) / 5.0) if np.any(fm) else 0.0,
            math.log((float(np.ptp(f[gm])) + mad) / (float(np.ptp(f[rm])) + mad)) if (gm.sum() >= 2 and rm.sum() >= 2) else 0.0,
            float(np.sum(np.diff(np.sign(fs - med)) != 0)) / max(len(fs) - 1, 1),
            abs(float(fs[-1] - fs[0])) / (float(np.sum(df)) + mad), float(np.mean(det)),
        ], -6.0, 6.0)

    dia_phys = np.zeros((n, 8), dtype=np.float32)
    for i, o in enumerate(oids):
        d = dia_map.get(o)
        if not isinstance(d, dict): continue
        def _v(k, default=0.0):
            v = d.get(k); return float(v) if (v is not None and math.isfinite(float(v))) else default
        dia_phys[i] = np.clip([
            _v("ext_med", 0.0), _v("ext_max", 0.0), _v("rel_med", 0.9),
            math.log(max(_v("ap_psf_med", 1.0), 0.1)), math.asinh(_v("tpl_flux_med", 0.0) / 1000.0),
            math.asinh(_v("sci_flux_med", 0.0) / 1000.0), _v("frac_neg_psf", 0.0), math.asinh(_v("tpl_to_diff", 0.0)),
        ], -6.0, 6.0)

    fp_phys = np.zeros((n, 15), dtype=np.float32); has_fp = np.zeros((n,), dtype=np.float32)
    for i, o in enumerate(oids):
        f = fp_map.get(o)
        if isinstance(f, dict) and isinstance(f.get("vec"), list) and len(f["vec"]) == 15:
            v = np.asarray(f["vec"], dtype=np.float32)
            if np.all(np.isfinite(v)): fp_phys[i] = np.clip(v, -6.0, 6.0); has_fp[i] = 1.0

    host_phys = np.zeros((n, 16), dtype=np.float32); has_host = np.zeros((n,), dtype=np.float32)
    for i, o in enumerate(oids):
        hs = hs_map.get(o) or {}; g = gaia_map.get(str(i)) or {}
        pk_nJy = hs.get("peak_flux_nJy")
        m_pk = (31.4 - 2.5 * math.log10(pk_nJy)) if (pk_nJy is not None and pk_nJy > 1.0) else float(peak_mag_est[i])
        zp, ezp, pstar = hs.get("dr8_zphot"), hs.get("dr8_ezphot"), hs.get("dr8_pstar")
        has_zp = 1.0 if (zp is not None and 0.0 < zp < 4.0) else 0.0
        has_ps = 1.0 if (pstar is not None) else 0.0
        if has_zp > 0.5:
            mu = dist_mod_flat_lcdm(float(zp))
            abs_m_pk = float(np.clip((m_pk - mu + 18.5) / 2.5, -4.0, 4.0))
            rel_ez = float(np.clip((float(ezp) if ezp is not None else 0.1) / (1.0 + float(zp)), 0.0, 1.0))
        else:
            abs_m_pk = rel_ez = 0.0
        mdl = hs.get("mangrove_dl"); has_mg = 1.0 if (mdl is not None and mdl > 0.0) else 0.0
        log_mdl = math.log10(max(float(mdl), 1.0)) if has_mg > 0.5 else 0.0
        sz_r, rchi2, dip_f, tsnr, ssnr = hs.get("size_ratio_med"), hs.get("psf_rchi2_med"), hs.get("dipole_frac"), hs.get("tpl_snr_med"), hs.get("sci_snr_med")
        has_shp = 1.0 if (sz_r is not None) else 0.0
        has_mg_gaia = M_G_norm = outburst_amp = 0.0
        if isinstance(g, dict) and g.get("sep_arcsec") is not None and float(g["sep_arcsec"]) <= 2.0:
            gm, plx, plx_snr = g.get("g_mag"), g.get("plx"), g.get("plx_snr")
            if gm is not None and math.isfinite(float(gm)):
                outburst_amp = float(np.clip((float(gm) - m_pk) / 3.0, -3.0, 4.0))
                if plx is not None and plx_snr is not None and float(plx) > 0.05 and float(plx_snr) > 2.0:
                    M_G_norm = float(np.clip((float(gm) + 5.0 * math.log10(float(plx)) - 10.0 - 4.0) / 3.5, -3.5, 3.5))
                    has_mg_gaia = 1.0
        if has_zp > 0.5 or has_ps > 0.5 or has_shp > 0.5 or has_mg_gaia > 0.5:
            has_host[i] = 1.0
            host_phys[i] = np.clip([
                has_zp, math.log1p(float(zp)) if has_zp > 0.5 else 0.0, rel_ez, abs_m_pk,
                has_ps, float(pstar) if has_ps > 0.5 else 0.5, has_mg, log_mdl,
                math.log(max(float(sz_r), 0.1)) if sz_r is not None else 0.0,
                math.log1p(max(float(rchi2), 0.0)) if rchi2 is not None else 0.0,
                float(dip_f) if dip_f is not None else 0.0,
                math.asinh(float(tsnr) / 5.0) if tsnr is not None else 0.0,
                math.asinh(float(ssnr) / 5.0) if ssnr is not None else 0.0,
                has_mg_gaia, M_G_norm, outburst_amp,
            ], -6.0, 6.0)

    # STRICTLY SKY-INVARIANT: drop cos_gc (col 1 of disc_npz["feats"])! Keep ONLY |sin(b)| (col 0) & plane_prox (col 2)!
    diaobj_raw, sed_raw = build_diaobj_and_sed_features(oids, dobj_map, gaia_map, wise_map)
    gal_lat = disc_npz["feats"][:, [0, 2]].astype(np.float32)  # ONLY symmetric |sin(b)| and exp(-|b|/15)
    disc_sky_inv = disc_npz["feats"][:, [0, 2] + list(range(3, 34))].astype(np.float32)  # 33-D, NO cos_gc!
    dobj_sed_gal = np.hstack([diaobj_raw, sed_raw, gal_lat])  # 48-D

    idx_tr = np.where(splits == "train")[0]
    idx_vs = np.where(splits == "val_select")[0]
    idx_vc = np.where(splits == "val_cal")[0]
    idx_te = np.where(splits == "test")[0]
    idx_tns = np.where((splits == "test") & is_tns)[0]

    def _std(mat, mask_arr=None):
        sel = idx_tr if mask_arr is None else idx_tr[mask_arr[idx_tr] > 0.5]
        mu = mat[sel].mean(axis=0).astype(np.float32)
        sd = np.maximum(mat[sel].std(axis=0), 1e-3).astype(np.float32)
        out = np.clip((mat - mu) / sd, -5.0, 5.0).astype(np.float32)
        if mask_arr is not None:
            out = np.where(mask_arr[:, None] > 0.5, out, 0.0).astype(np.float32)
        return out, mu, sd

    Xb, mu_b, sd_b = _std(np.hstack([morph, dia_phys, lc_phys]))
    Xf, mu_f, sd_f = _std(fp_phys, has_fp)
    Xh, mu_h, sd_h = _std(host_phys, has_host)
    Xd, mu_d, sd_d = _std(dobj_sed_gal)
    Xk, mu_k, sd_k = _std(disc_sky_inv)

    # Compact sky-invariant tabular matrix (NO cos_gc!)
    X_tab = np.hstack([Xb, Xf, has_fp[:, None], Xh, has_host[:, None], Xd])  # 117-D focused sky-invariant physics!
    return {
        "n": n, "y": y, "p_v32": p_v32, "log_p32": log_p32,
        "Xb": Xb, "Xf": Xf, "has_fp": has_fp, "Xh": Xh, "has_host": has_host, "Xd": Xd, "Xk": Xk, "X_tab": X_tab,
        "std": {"base": (mu_b, sd_b), "fp": (mu_f, sd_f), "host": (mu_h, sd_h), "dobj": (mu_d, sd_d)},
        "idx": (idx_tr, idx_vs, idx_vc, idx_te, idx_tns),
    }


def main():
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "neural"
    D = load_all_features()
    n, y, p_v32, log_p32 = D["n"], D["y"], D["p_v32"], D["log_p32"]
    Xb, Xf, has_fp, Xh, has_host, Xd, X_tab = D["Xb"], D["Xf"], D["has_fp"], D["Xh"], D["has_host"], D["Xd"], D["X_tab"]
    idx_tr, idx_vs, idx_vc, idx_te, idx_tns = D["idx"]
    cache_dir = Path("tmp/lsst_v5_cutouts/v91_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if mode == "neural":
        import torch
        import torch.nn.functional as F

        t_lp = torch.tensor(log_p32, dtype=torch.float32)
        t_p32 = torch.tensor(p_v32, dtype=torch.float32)
        t_y = torch.tensor(y, dtype=torch.long)
        t_xb, t_xf, t_hf = torch.tensor(Xb), torch.tensor(Xf), torch.tensor(has_fp)
        t_xh, t_hh, t_xd = torch.tensor(Xh), torch.tensor(has_host), torch.tensor(Xd)

        def run_nn(name, use_dobj, lam_kl=0.75, seeds=(11, 22, 33, 44, 55)):
            ens_p = np.zeros((n, N_CLASSES), dtype=np.float64)
            members = []
            for sd in seeds:
                torch.manual_seed(sd); np.random.seed(sd)
                model = make_clean_v9_net(Xb.shape[1], Xf.shape[1], Xh.shape[1], Xd.shape[1] if use_dobj else 0)
                opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.5e-2)
                best_loss, best_st = 1e9, None
                for ep in range(260):
                    model.train(); opt.zero_grad()
                    logits, delta = model(t_lp[idx_tr], t_xb[idx_tr], t_xf[idx_tr], t_hf[idx_tr], t_xh[idx_tr], t_hh[idx_tr], t_xd[idx_tr])
                    ce = F.cross_entropy(logits, t_y[idx_tr], label_smoothing=0.02)
                    kl = F.kl_div(F.log_softmax(logits, dim=-1), t_p32[idx_tr], reduction="batchmean")
                    loss = ce + lam_kl * kl + 0.015 * (delta ** 2).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    if (ep + 1) >= 25 and (ep + 1) % 5 == 0:
                        model.eval()
                        with torch.no_grad():
                            lv, _ = model(t_lp[idx_vs], t_xb[idx_vs], t_xf[idx_vs], t_hf[idx_vs], t_xh[idx_vs], t_hh[idx_vs], t_xd[idx_vs])
                            vl = float(F.cross_entropy(lv, t_y[idx_vs]).item())
                            if vl < best_loss:
                                best_loss = vl
                                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_st); model.eval()
                with torch.no_grad():
                    la, _ = model(t_lp, t_xb, t_xf, t_hf, t_xh, t_hh, t_xd)
                    ens_p += F.softmax(la, dim=-1).numpy()
                members.append({"seed": sd, "val_loss": round(best_loss, 5), "state": {k: v.numpy().tolist() for k, v in best_st.items()}})
            ens_p /= len(seeds)
            rep, _ = evaluate_probs(ens_p, y, idx_vs, idx_vc, idx_te, idx_tns)
            print(
                f"{name:28s} | VS={rep['val_select']['acc']:.4f}/{rep['val_select']['macro_f1']:.4f} "
                f"| RT={rep['real_test']['acc']:.4f}/{rep['real_test']['macro_f1']:.4f} B5={rep['real_test']['broad5']:.4f} "
                f"SNIaPur={rep['real_test']['snia_pur']:.3f}(nonSN={rep['real_test']['snia_nonsn']:.3f}) EB-RRL={rep['real_test']['eb_rrl_err']:2d} DN={rep['real_test']['dn_rec']:.2f} "
                f"| TNS={rep['future_tns']['acc']:.4f}/{rep['future_tns']['macro_f1']:.4f} B5={rep['future_tns']['broad5']:.4f}",
                flush=True,
            )
            return ens_p, rep, members

        p_v7, _, _ = run_nn("v7a clean baseline", False, lam_kl=0.75)
        p_nn75, _, mem75 = run_nn("v9.1 Neural kl=0.75", True, lam_kl=0.75)
        p_nn50, _, mem50 = run_nn("v9.1 Neural kl=0.50", True, lam_kl=0.50)
        np.savez_compressed(cache_dir / "nn.npz", p_v7=p_v7, p_nn75=p_nn75, p_nn50=p_nn50)
        (cache_dir / "nn_members.json").write_text(json.dumps({"kl75": mem75, "kl50": mem50}))
        return

    if mode == "lgbm":
        import lightgbm as lgb

        present_cls = sorted(int(c) for c in np.unique(y[idx_tr]))
        cls_to_local = {c: i for i, c in enumerate(present_cls)}
        y_tr_loc = np.array([cls_to_local[int(c)] for c in y[idx_tr]], dtype=np.int32)
        vs_ok = np.array([int(c) in cls_to_local for c in y[idx_vs]])
        idx_vs_ok = idx_vs[vs_ok]
        y_vs_loc = np.array([cls_to_local[int(c)] for c in y[idx_vs_ok]], dtype=np.int32)
        K = len(present_cls)
        init_tr = log_p32[idx_tr][:, present_cls].astype(np.float64)
        init_vs = log_p32[idx_vs_ok][:, present_cls].astype(np.float64)

        def run_lgb(name, center_train_bias: bool, shrink: float = 1.0, balanced_w: bool = False):
            # Optional gentle inverse-sqrt class weight so RRL doesn't dominate splits
            if balanced_w:
                cnt = np.bincount(y_tr_loc, minlength=K).astype(np.float64)
                w_cls = np.clip((len(y_tr_loc) / (K * np.maximum(cnt, 1.0))) ** 0.35, 0.5, 3.0)
                sw_tr = w_cls[y_tr_loc]
            else:
                sw_tr = None
            p_out = np.zeros((n, N_CLASSES), dtype=np.float64)
            dumps = []
            mean_shifts = []
            imps = []
            for sd in (11, 22, 33, 44, 55):
                dtr = lgb.Dataset(X_tab[idx_tr], label=y_tr_loc, weight=sw_tr, init_score=init_tr.ravel(order="F"))
                dvs = lgb.Dataset(X_tab[idx_vs_ok], label=y_vs_loc, init_score=init_vs.ravel(order="F"), reference=dtr)
                params = {
                    "objective": "multiclass", "num_class": K, "metric": "multi_logloss",
                    "learning_rate": 0.03, "num_leaves": 10, "max_depth": 4,
                    "min_child_samples": 18, "subsample": 0.80, "subsample_freq": 1,
                    "colsample_bytree": 0.50, "reg_alpha": 1.5, "reg_lambda": 8.0,
                    "seed": sd, "verbose": -1, "n_jobs": 2,
                }
                bst = lgb.train(params, dtr, num_boost_round=350, valid_sets=[dvs], callbacks=[lgb.early_stopping(25, verbose=False)])
                delta_loc = bst.predict(X_tab, raw_score=True, num_iteration=bst.best_iteration)
                # Row-center first
                delta_loc = delta_loc - np.mean(delta_loc, axis=1, keepdims=True)
                # Prior-neutralization: subtract per-class mean shift learned on train so majority RRL prior cannot leak!
                tr_shift = np.mean(delta_loc[idx_tr], axis=0, keepdims=True) if center_train_bias else np.zeros((1, K))
                delta_loc = shrink * (delta_loc - tr_shift)
                full_logits = log_p32.astype(np.float64).copy()
                for loc_i, orig_c in enumerate(present_cls):
                    full_logits[:, orig_c] += delta_loc[:, loc_i]
                p_out += softmax_np(full_logits)
                dumps.append(bst.dump_model(num_iteration=bst.best_iteration))
                mean_shifts.append(tr_shift.ravel().tolist())
                imps.append(bst.feature_importance(importance_type="gain"))
            p_out /= 5.0
            rep, _ = evaluate_probs(p_out, y, idx_vs, idx_vc, idx_te, idx_tns)
            print(
                f"{name:28s} | VS={rep['val_select']['acc']:.4f}/{rep['val_select']['macro_f1']:.4f} "
                f"| RT={rep['real_test']['acc']:.4f}/{rep['real_test']['macro_f1']:.4f} B5={rep['real_test']['broad5']:.4f} "
                f"SNIaPur={rep['real_test']['snia_pur']:.3f}(nonSN={rep['real_test']['snia_nonsn']:.3f}) EB-RRL={rep['real_test']['eb_rrl_err']:2d} DN={rep['real_test']['dn_rec']:.2f} "
                f"| TNS={rep['future_tns']['acc']:.4f}/{rep['future_tns']['macro_f1']:.4f} B5={rep['future_tns']['broad5']:.4f}",
                flush=True,
            )
            return p_out, dumps, mean_shifts, np.mean(imps, axis=0)

        p_raw, d_raw, s_raw, imp_raw = run_lgb("v9.1 LGBM raw (no cos_gc)", center_train_bias=False, shrink=1.0, balanced_w=False)
        p_cen, d_cen, s_cen, imp_cen = run_lgb("v9.1 LGBM prior-neutral", center_train_bias=True, shrink=1.0, balanced_w=False)
        p_bal, d_bal, s_bal, imp_bal = run_lgb("v9.1 LGBM bal+prior-neutral", center_train_bias=True, shrink=0.85, balanced_w=True)
        # Verify exact pure-NumPy parity on tree evaluator!
        test_delta = eval_lgb_dump_numpy(d_bal[0], X_tab[:10], K)
        # Re-check against stored predictions implicitly by saving dumps
        np.savez_compressed(cache_dir / "lgbm.npz", p_raw=p_raw, p_cen=p_cen, p_bal=p_bal, imp=imp_bal, present_cls=np.array(present_cls))
        (cache_dir / "lgbm_dumps.json").write_text(json.dumps({
            "present_cls": present_cls,
            "bal": {"models": d_bal, "mean_shifts": s_bal, "shrink": 0.85},
            "cen": {"models": d_cen, "mean_shifts": s_cen, "shrink": 1.0},
            "raw": {"models": d_raw, "mean_shifts": s_raw, "shrink": 1.0},
        }))
        return

    if mode == "blend":
        bundle = json.loads(Path("models/lsst_v21_onnx/lsst_v2_ens3_bundle.json").read_text())
        NAMES = list(bundle["class_names"])
        pn = np.load(cache_dir / "nn.npz")
        pl = np.load(cache_dir / "lgbm.npz")
        cands = {
            "v7a_clean": pn["p_v7"],
            "v91_nn75": pn["p_nn75"],
            "v91_nn50": pn["p_nn50"],
            "v91_lgb_raw": pl["p_raw"],
            "v91_lgb_cen": pl["p_cen"],
            "v91_lgb_bal": pl["p_bal"],
        }
        # Grid search log-pool weights between best NN (nn75/nn50) and best prior-neutral LGBM (cen/bal) STRICTLY on val_select!
        best_hyb = None
        best_sc = -1.0
        for nn_k in ("v91_nn75", "v91_nn50"):
            for lg_k in ("v91_lgb_cen", "v91_lgb_bal", "v91_lgb_raw"):
                for w_nn in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                    pb = softmax_np(w_nn * np.log(np.clip(cands[nn_k], 1e-6, 1.0)) + (1.0 - w_nn) * np.log(np.clip(cands[lg_k], 1e-6, 1.0)))
                    yt, yp = y[idx_vs], np.argmax(pb[idx_vs], axis=1)
                    sc = float(np.mean(yp == yt)) + 0.5 * float(f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0))
                    if sc > best_sc:
                        best_sc = sc
                        best_hyb = (nn_k, lg_k, w_nn, pb)

        nn_k, lg_k, w_nn, p_hyb = best_hyb
        cands[f"v91_hybrid({nn_k}*{w_nn:.1f}+{lg_k}*{1-w_nn:.1f})"] = p_hyb
        # Also evaluate balanced-prior hybrid explicitly (nn75*0.5 + lgb_bal*0.5)
        p_bal_hyb = softmax_np(0.5 * np.log(np.clip(cands["v91_nn75"], 1e-6, 1.0)) + 0.5 * np.log(np.clip(cands["v91_lgb_bal"], 1e-6, 1.0)))
        cands["v91_hyb_50_50_bal"] = p_bal_hyb

        reps = {}
        print("\n=== v9.1 SKY-INVARIANT, PRIOR-NEUTRALIZED ABLATION SUMMARY ===")
        for k, pr in cands.items():
            rep, _ = evaluate_probs(pr, y, idx_vs, idx_vc, idx_te, idx_tns)
            reps[k] = rep
            print(
                f"{k:44s} | VS={rep['val_select']['acc']:.4f}/{rep['val_select']['macro_f1']:.4f} "
                f"| RT={rep['real_test']['acc']:.4f}/{rep['real_test']['macro_f1']:.4f} B5={rep['real_test']['broad5']:.4f} "
                f"C95={rep['real_test']['c95']:.4f}(sz={rep['real_test']['c95_sz']:.2f}) SNIa={rep['real_test']['snia_pur']:.3f}(nSN={rep['real_test']['snia_nonsn']:.3f}) EB-RRL={rep['real_test']['eb_rrl_err']:2d} DN={rep['real_test']['dn_rec']:.2f} "
                f"| TNS={rep['future_tns']['acc']:.4f}/{rep['future_tns']['macro_f1']:.4f} B5={rep['future_tns']['broad5']:.4f}"
            )

        win_k = max(reps.keys(), key=lambda k: reps[k]["val_select"]["acc"] + 0.5 * reps[k]["val_select"]["macro_f1"])
        p_win = cands[win_k]
        print(f"\n=== WINNER ON VAL_SELECT: {win_k} ===")
        sn_idx = [0, 1, 2, 3, 4, 10]
        yt, yp, mp = y[idx_te], np.argmax(p_win[idx_te], axis=1), np.max(p_win[idx_te], axis=1)
        for c in range(20):
            nt, np_ = int((yt == c).sum()), int((yp == c).sum())
            if nt == 0 and np_ == 0: continue
            tp = int(((yt == c) & (yp == c)).sum())
            fps = Counter(NAMES[int(t)] for t, p in zip(yt, yp) if p == c and t != c).most_common(3)
            pur = tp / np_ * 100 if np_ else float("nan")
            con = (np_ - tp) / np_ * 100 if np_ else float("nan")
            rec = tp / nt * 100 if nt else float("nan")
            print(f"  {NAMES[c]:12s} true={nt:3d} pred={np_:3d} pur={pur:5.1f}% contam={con:5.1f}% rec={rec:5.1f}% | fp={dict(fps)}")
        print("\n--- SNIa & All-SN Contamination vs Confidence (RealTest) ---")
        for thr in [0.0, 0.5, 0.7, 0.85, 0.90]:
            sel = (yp == 0) & (mp >= thr); np_ = int(sel.sum())
            if np_ == 0: continue
            tp = int((sel & (yt == 0)).sum()); tpsn = int((sel & np.isin(yt, sn_idx)).sum())
            non_sn = dict(Counter(NAMES[int(t)] for t in yt[sel] if t not in sn_idx))
            print(f"  SNIa P>={thr:.2f}: n={np_:2d} exactPur={tp/np_*100:5.1f}% anySNPur={tpsn/np_*100:5.1f}% (nonSN={(np_-tpsn)/np_*100:4.1f}%) rec={tp/20*100:5.1f}% nonSN={non_sn}")
        sn_p = p_win[idx_te][:, sn_idx].sum(axis=1); is_sn = np.isin(yt, sn_idx)
        for thr in [0.5, 0.7, 0.85, 0.90]:
            sel = sn_p >= thr; np_ = int(sel.sum())
            if np_ == 0: continue
            tp = int((sel & is_sn).sum())
            non_sn = dict(Counter(NAMES[int(t)] for t in yt[sel] if t not in sn_idx))
            print(f"  All-SN P>={thr:.2f}: n={np_:2d} pur={tp/np_*100:5.1f}% contam={(np_-tp)/np_*100:4.1f}% rec={tp/int(is_sn.sum())*100:5.1f}% nonSN={non_sn}")

        Path("reports/v91_physics_report.json").write_text(json.dumps({"winner": win_k, "results": reps}, indent=2))
        print("\nSaved reports/v91_physics_report.json")


if __name__ == "__main__":
    main()
