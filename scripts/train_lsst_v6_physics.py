#!/usr/bin/env python3
"""
BinML-LSST v6: Zero-CNN Multimodal Astrophysics Residual Stack (Factored Cutout + DIA + LC + Forced-Photometry/Lomb-Scargle).
===========================================================================================================================
Trains a 10-seed prior-preserving (bias=False + KL=0.75) pure-NumPy residual stack on top of exact
production `v3.2` (LC + Gaia DR3 + AllWISE), calibrates Pass-2 Mondrian Conformal C95 strictly on
`val_cal (n=377)`, and exports `models/lsst_v21_onnx/physics_multimodal_v6.json` + `reports/v6_physics_report.json`.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

N_CLASSES = 20
BROAD5_MAP = {
    0: 0, 1: 0, 2: 0, 3: 0, 13: 0, 14: 0, 15: 0, 16: 0, 17: 0,
    4: 1, 5: 1, 11: 1, 12: 1,
    6: 2,
    7: 3, 8: 3, 9: 3, 19: 3,
    10: 4, 18: 4,
}


class FactoredV6Head(nn.Module):
    def __init__(self, base_dim=36, fp_dim=15, hidden=64):
        super().__init__()
        self.base_fc1 = nn.Linear(base_dim, hidden)
        self.base_ln1 = nn.LayerNorm(hidden)
        self.base_fc2 = nn.Linear(hidden, N_CLASSES, bias=False)
        nn.init.zeros_(self.base_fc2.weight)
        self.base_scale = nn.Parameter(torch.tensor(0.5))

        self.fp_fc1 = nn.Linear(fp_dim, 48)
        self.fp_ln1 = nn.LayerNorm(48)
        self.fp_fc2 = nn.Linear(48, N_CLASSES, bias=False)
        nn.init.zeros_(self.fp_fc2.weight)
        self.fp_scale = nn.Parameter(torch.tensor(0.4))
        self.drop = nn.Dropout(0.30)

    def forward(self, lp, xb, xf, hf):
        db = self.base_scale * self.base_fc2(self.drop(F.gelu(self.base_ln1(self.base_fc1(xb)))))
        df = self.fp_scale * self.fp_fc2(self.drop(F.gelu(self.fp_ln1(self.fp_fc1(xf))))) * hf.unsqueeze(1)
        d = db + df
        return lp + d, d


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


def main():
    t0 = time.time()
    corpus = np.load("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz", allow_pickle=True)
    v32 = np.load("tmp/lsst_v5_cutouts/v32_2515_cache.npz", allow_pickle=True)
    cut = np.load("tmp/lsst_v5_cutouts/real_rubin_v5_cutouts.npz", allow_pickle=True)
    dia_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_dia_phys_2515.json").read_text())
    fp_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_fp_phys_2515.json").read_text())

    oids = [str(o) for o in corpus["oids"]]
    n = len(oids)
    y = corpus["labels"].astype(np.int64)
    splits = corpus["splits"]
    is_tns = corpus["is_tns"].astype(bool)
    obs, times, bands, valid = corpus["obs_feats"], corpus["times"], corpus["bands"], corpus["valid"].astype(bool)

    p_v32 = np.clip(v32["p_v32"].astype(np.float32), 1e-6, 1.0)
    p_v32 /= p_v32.sum(axis=1, keepdims=True)
    log_p32 = np.log(p_v32)

    # 10 cutout morph features
    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
    cy, cx = 15.5, 15.5
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    m_c3, m_c25, m_c5, m_c6, m_c7, m_c10, m_ann, m_bg = (
        rr <= 1.8, rr <= 2.5, rr <= 5.0, rr <= 6.0, rr <= 7.0, rr <= 10.0,
        (rr >= 3.0) & (rr <= 9.0), rr >= 10.0,
    )
    morph = np.zeros((n, 10), dtype=np.float32)
    has_c = cut["has_cutout"].astype(bool)
    raw_c = cut["cutouts"]
    for i in range(n):
        if not has_c[i]:
            continue
        sci, tpl, dif = raw_c[i, 0], raw_c[i, 1], raw_c[i, 2]

        def bgm(a):
            bg = a[m_bg]
            bm = float(np.median(bg))
            md = max(float(1.4826 * np.median(np.abs(bg - bm))), 1e-3)
            return bm, md

        ms, mds = bgm(sci)
        mt, mdt = bgm(tpl)
        md, mdd = bgm(dif)
        ds, ts, ss = dif - md, tpl - mt, sci - ms
        dp, dn = float(np.max(ds[m_c3])), float(np.min(ds[m_c25]))
        tc = float(np.mean(ts[m_c3]))
        tp = np.maximum(ts, 0.0)
        tm = np.where(m_c10, ts, -1e9)
        py, px = np.unravel_index(int(np.argmax(tm)), (32, 32))
        off = math.sqrt((py - cy) ** 2 + (px - cx) ** 2) if tm[py, px] >= 2.0 * mdt else 0.0
        sc3 = float(np.mean(ss[m_c3]))
        dpos = np.maximum(ds, 0.0)
        wm = tp * m_c5
        ws = float(np.sum(wm))
        if ws > 5.0 * mdt:
            my, mx = float(np.sum(wm * yy) / ws), float(np.sum(wm * xx) / ws)
            f9 = float(np.clip(math.sqrt(max(float(np.sum(wm * ((yy - my) ** 2 + (xx - mx) ** 2)) / ws), 0.0)) / 5.0, 0, 1.5))
            f10 = float(np.clip(math.sqrt((my - cy) ** 2 + (mx - cx) ** 2) / 5.0, 0, 1.5))
        else:
            f9 = f10 = 0.0
        morph[i] = [
            np.clip(np.arcsinh(dp / (2 * mdd)), -5, 5),
            np.clip(abs(min(dn, 0)) / (max(dp, 0) + mdd), 0, 5),
            np.clip(np.arcsinh(tc / (2 * mdt)), -5, 5),
            np.clip(float(np.sum(tp[m_c25])) / (float(np.sum(tp[m_c7])) + 1e-3), 0, 1),
            np.clip(np.arcsinh(float(np.mean(ts[m_ann])) / (2 * mdt)), -5, 5),
            np.clip(off / 8.0, 0, 1.5),
            np.clip(np.arcsinh((sc3 - tc) / (abs(tc) + mdt)), -5, 5),
            np.clip(float(np.sum(dpos[m_c25])) / (float(np.sum(dpos[m_c6])) + 1e-3), 0, 1),
            f9, f10,
        ]

    # 18 LC asymmetry/skewness/duty-cycle/oscillation features
    lc_phys = np.zeros((n, 18), dtype=np.float32)
    for i in range(n):
        m = valid[i]
        if not np.any(m):
            continue
        f = 10.0 * np.sinh(np.clip(obs[i, m, 0].astype(np.float64), -12, 12))
        snr = 3.0 * np.sinh(np.clip(obs[i, m, 2].astype(np.float64), -10, 10))
        t, b, det = times[i, m].astype(np.float64), bands[i, m].astype(np.int32), obs[i, m, 4] > 0.5
        med = float(np.median(f))
        mad = max(float(1.4826 * np.median(np.abs(f - med))), 1e-3)
        fp, fn = float(np.max(f)), float(np.min(f))
        q10, q25, q50, q75, q90 = np.percentile(f, [10, 25, 50, 75, 90])
        ord_ = np.argsort(t)
        ts, fs = t[ord_], f[ord_]
        dt, df = np.diff(ts), np.abs(np.diff(fs))
        fm = (dt > 1e-3) & (dt < 2.0)
        gm, rm = (b == 1), (b == 2)
        lc_phys[i] = np.clip([
            math.log1p(max((fp - med) / (abs(fn - med) + mad), 0.0)),
            float(np.mean(f < 0)), float(np.mean(snr < -3)), float(np.mean(snr > 3)),
            (q75 + q25 - 2 * q50) / (abs(q75 - q25) + mad),
            math.log1p(max((q90 - q50) / (abs(q50 - q10) + mad), 0.0)),
            float(np.mean(f > med + 0.5 * max(fp - med, mad))),
            float(np.mean(f < med - 0.5 * max(med - fn, mad))),
            math.asinh(float(np.max(snr)) / 5.0), math.asinh(float(np.min(snr)) / 5.0),
            math.log1p(max(float(t.max() - t.min()), 0.0)), float(len(np.unique(b))) / 6.0,
            (float(t[int(np.argmax(f))]) - float(t.min())) / max(float(t.max() - t.min()), 1e-3),
            math.asinh(float(np.max(df[fm] / (dt[fm] * mad))) / 5.0) if np.any(fm) else 0.0,
            math.log((float(np.ptp(f[gm])) + mad) / (float(np.ptp(f[rm])) + mad)) if (gm.sum() >= 2 and rm.sum() >= 2) else 0.0,
            float(np.sum(np.diff(np.sign(fs - med)) != 0)) / max(len(fs) - 1, 1),
            abs(float(fs[-1] - fs[0])) / (float(np.sum(df)) + mad), float(np.mean(det)),
        ], -6.0, 6.0)

    # 8 Rubin DIA native physics
    dia_phys = np.zeros((n, 8), dtype=np.float32)
    for i, o in enumerate(oids):
        d = dia_map.get(o)
        if not isinstance(d, dict):
            continue

        def _v(k, default=0.0):
            v = d.get(k)
            return float(v) if (v is not None and math.isfinite(float(v))) else default

        dia_phys[i] = np.clip([
            _v("ext_med", 0.0), _v("ext_max", 0.0), _v("rel_med", 0.9),
            math.log(max(_v("ap_psf_med", 1.0), 0.1)), math.asinh(_v("tpl_flux_med", 0.0) / 1000.0),
            math.asinh(_v("sci_flux_med", 0.0) / 1000.0), _v("frac_neg_psf", 0.0), math.asinh(_v("tpl_to_diff", 0.0)),
        ], -6.0, 6.0)

    # 15 Forced-Photometry + Lomb-Scargle features
    fp_phys = np.zeros((n, 15), dtype=np.float32)
    has_fp = np.zeros((n,), dtype=np.float32)
    for i, o in enumerate(oids):
        f = fp_map.get(o)
        if isinstance(f, dict) and isinstance(f.get("vec"), list) and len(f["vec"]) == 15:
            v = np.asarray(f["vec"], dtype=np.float32)
            if np.all(np.isfinite(v)):
                fp_phys[i] = np.clip(v, -6.0, 6.0)
                has_fp[i] = 1.0

    idx_tr = np.where(splits == "train")[0]
    idx_vs = np.where(splits == "val_select")[0]
    idx_vc = np.where(splits == "val_cal")[0]
    idx_te = np.where(splits == "test")[0]
    idx_tns = np.where((splits == "test") & is_tns)[0]

    base36 = np.hstack([morph, dia_phys, lc_phys])
    mu_b = base36[idx_tr].mean(axis=0).astype(np.float32)
    sd_b = np.maximum(base36[idx_tr].std(axis=0), 1e-3).astype(np.float32)
    Xb = np.clip((base36 - mu_b) / sd_b, -5.0, 5.0).astype(np.float32)

    tr_fp = idx_tr[has_fp[idx_tr] > 0.5]
    mu_f = fp_phys[tr_fp].mean(axis=0).astype(np.float32)
    sd_f = np.maximum(fp_phys[tr_fp].std(axis=0), 1e-3).astype(np.float32)
    Xf = np.where(has_fp[:, None] > 0.5, np.clip((fp_phys - mu_f) / sd_f, -5.0, 5.0), 0.0).astype(np.float32)

    t_lp, t_p32, t_Xb, t_Xf, t_hf, t_y = (
        torch.tensor(log_p32), torch.tensor(p_v32), torch.tensor(Xb),
        torch.tensor(Xf), torch.tensor(has_fp), torch.tensor(y),
    )

    ens_p = np.zeros((n, N_CLASSES), dtype=np.float32)
    members_json = []
    for s in range(10):
        seed = 101 + s * 17
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = FactoredV6Head(36, 15, hidden=64)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
        rng = np.random.default_rng(seed)
        best_l, best_st = 1e9, None
        for ep in range(60):
            m.train()
            perm = rng.permutation(idx_tr)
            for st in range(0, len(perm), 64):
                b = perm[st:st + 64]
                hf_b = t_hf[b] * (torch.rand(len(b)) > 0.25).float()
                logits, delta = m(t_lp[b], t_Xb[b], t_Xf[b], hf_b)
                loss = (
                    F.cross_entropy(logits, t_y[b])
                    + 0.75 * F.kl_div(F.log_softmax(logits, dim=1), t_p32[b], reduction="batchmean")
                    + 0.04 * delta.pow(2).mean()
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(m(t_lp[idx_vs], t_Xb[idx_vs], t_Xf[idx_vs], t_hf[idx_vs])[0], t_y[idx_vs]).item())
                if vl < best_l:
                    best_l = vl
                    best_st = {k: v.clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_st)
        m.eval()
        with torch.no_grad():
            ens_p += torch.softmax(m(t_lp, t_Xb, t_Xf, t_hf)[0], dim=1).numpy() / 10.0
        members_json.append({"seed": seed, "val_loss": best_l, "state": {k: v.numpy().tolist() for k, v in best_st.items()}})

    q95 = calibrate_conformal_mondrian(ens_p[idx_vc], y[idx_vc], alpha=0.05)

    def _metrics(idx):
        yt = y[idx]
        yp = np.argmax(ens_p[idx], axis=1)
        b5_t = np.array([BROAD5_MAP[int(c)] for c in yt])
        b5_p = np.array([BROAD5_MAP[int(c)] for c in yp])
        in_set = (1.0 - ens_p[idx]) <= q95[None, :]
        return {
            "n": int(len(idx)),
            "acc": round(float(np.mean(yp == yt)), 4),
            "macro_f1": round(float(f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0)), 4),
            "broad5": round(float(np.mean(b5_t == b5_p)), 4),
            "c95": round(float(np.mean(in_set[np.arange(len(yt)), yt])), 4),
            "c95_size": round(float(np.mean(in_set.sum(axis=1))), 2),
        }

    report = {
        "version": "binml-lsst-v6-physics-multimodal-numpy",
        "elapsed_sec": round(time.time() - t0, 1),
        "val_select": _metrics(idx_vs),
        "real_test": _metrics(idx_te),
        "future_tns": _metrics(idx_tns),
    }

    out_bundle = Path("models/lsst_v21_onnx/physics_multimodal_v6.json")
    out_bundle.write_text(json.dumps({
        "version": report["version"],
        "base_mean": mu_b.tolist(),
        "base_std": sd_b.tolist(),
        "fp_mean": mu_f.tolist(),
        "fp_std": sd_f.tolist(),
        "conformal_q95": [float(x) for x in q95],
        "metrics": report,
        "members": members_json,
    }))
    Path("reports/v6_physics_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Exported {out_bundle} ({out_bundle.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
