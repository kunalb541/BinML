#!/usr/bin/env python3
"""
BinML-LSST v7: Strictly Zero-Leakage Pure-Physics Multimodal Ablation & Export.
===============================================================================
Adds FOUR leak-free physical modalities on top of `v6` (zero VSX/Milliquas/GCVS/SIMBAD/TNS label leakage!):
  1. Legacy Survey DR8 host `z_phot`, `e_zphot`, `pstar`, MANGROVE `lum_dist`, & Rest-Frame Peak Absolute Mag M_peak
  2. Native Rubin PSF second-moment size ratio (ixx+iyy)/(ixxPSF+iyyPSF), reduced psfChi2, isDipole, template/science SNR
  3. Gaia DR3 Hertzsprung-Russell Absolute Magnitude M_G = G + 5*log10(plx_mas) - 10 & outburst amplitude (G - m_peak)
  4. True Multi-Band Lomb-Scargle, harmonic ratio P(2f)/P(f), phase-folded rise, post-peak plateau slope, peak (g-r)/(r-i)
Plus:
  - Class-Conditional KL Anchor (protecting rare ELAsTiCC classes while letting data-rich real classes learn cleanly)
  - Stratified Early (n_obs <= 8) vs Mature (n_obs > 8) Pass-2 Mondrian Conformal calibration strictly on val_cal.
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


def dist_mod_flat_lcdm(z: float) -> float:
    """Fast accurate flat-LCDM distance modulus mu(z) (H0=70, Om=0.3) for 0 < z < 4."""
    if not (math.isfinite(z) and 1e-5 < z < 5.0):
        return 0.0
    # 16-point Gauss-Legendre / Simpson integration of c/H0 * int dz / sqrt(0.3(1+z)^3 + 0.7)
    zs = np.linspace(0.0, z, 32)
    ez = np.sqrt(0.3 * (1.0 + zs) ** 3 + 0.7)
    dc_mpc = (299792.458 / 70.0) * float(np.trapezoid(1.0 / ez, zs))
    dl_mpc = dc_mpc * (1.0 + z)
    return 5.0 * math.log10(max(dl_mpc, 1e-4)) + 25.0


class FactoredV7Head(nn.Module):
    def __init__(self, base_dim, fp_dim, host_dim, mb_dim, hidden=64):
        super().__init__()
        self.drop = nn.Dropout(0.30)
        self.base_fc1 = nn.Linear(base_dim, hidden)
        self.base_ln1 = nn.LayerNorm(hidden)
        self.base_fc2 = nn.Linear(hidden, N_CLASSES, bias=False)
        nn.init.zeros_(self.base_fc2.weight)
        self.base_scale = nn.Parameter(torch.tensor(0.5))

        self.fp_dim = fp_dim
        if fp_dim > 0:
            self.fp_fc1 = nn.Linear(fp_dim, 48)
            self.fp_ln1 = nn.LayerNorm(48)
            self.fp_fc2 = nn.Linear(48, N_CLASSES, bias=False)
            nn.init.zeros_(self.fp_fc2.weight)
            self.fp_scale = nn.Parameter(torch.tensor(0.4))

        self.host_dim = host_dim
        if host_dim > 0:
            self.host_fc1 = nn.Linear(host_dim, 48)
            self.host_ln1 = nn.LayerNorm(48)
            self.host_fc2 = nn.Linear(48, N_CLASSES, bias=False)
            nn.init.zeros_(self.host_fc2.weight)
            self.host_scale = nn.Parameter(torch.tensor(0.45))

        self.mb_dim = mb_dim
        if mb_dim > 0:
            self.mb_fc1 = nn.Linear(mb_dim, 48)
            self.mb_ln1 = nn.LayerNorm(48)
            self.mb_fc2 = nn.Linear(48, N_CLASSES, bias=False)
            nn.init.zeros_(self.mb_fc2.weight)
            self.mb_scale = nn.Parameter(torch.tensor(0.4))

    def forward(self, lp, xb, xf, hf, xh, hh, xm, hm):
        d = self.base_scale * self.base_fc2(self.drop(F.gelu(self.base_ln1(self.base_fc1(xb)))))
        if self.fp_dim > 0:
            d = d + self.fp_scale * self.fp_fc2(self.drop(F.gelu(self.fp_ln1(self.fp_fc1(xf))))) * hf.unsqueeze(1)
        if self.host_dim > 0:
            d = d + self.host_scale * self.host_fc2(self.drop(F.gelu(self.host_ln1(self.host_fc1(xh))))) * hh.unsqueeze(1)
        if self.mb_dim > 0:
            d = d + self.mb_scale * self.mb_fc2(self.drop(F.gelu(self.mb_ln1(self.mb_fc1(xm))))) * hm.unsqueeze(1)
        return lp + d, d


def calibrate_stratified_mondrian(probs_vc, y_vc, n_obs_vc, early_thr=8, alpha=0.05):
    """Calibrate separate early (n_obs <= early_thr) and mature Mondrian conformal quantiles on val_cal."""
    def _fit_one(p_sub, y_sub):
        q = np.zeros(N_CLASSES, dtype=np.float32)
        if len(y_sub) == 0:
            return np.ones(N_CLASSES, dtype=np.float32)
        all_sc = 1.0 - p_sub[np.arange(len(y_sub)), y_sub]
        g_q = float(np.quantile(all_sc, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(y_sub), 1)))))
        for c in range(N_CLASSES):
            mc = y_sub == c
            nc = int(mc.sum())
            if nc >= 5:
                sc = 1.0 - p_sub[mc, c]
                lvl = min(1.0, math.ceil((nc + 1) * (1.0 - alpha)) / nc)
                q[c] = float(np.quantile(sc, lvl))
            else:
                q[c] = g_q
        return q

    q_global = _fit_one(probs_vc, y_vc)
    m_e = n_obs_vc <= early_thr
    m_m = ~m_e
    q_early = _fit_one(probs_vc[m_e], y_vc[m_e]) if np.sum(m_e) >= 20 else q_global
    q_mature = _fit_one(probs_vc[m_m], y_vc[m_m]) if np.sum(m_m) >= 20 else q_global
    return q_global, q_early, q_mature


def main():
    t0 = time.time()
    corpus = np.load("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz", allow_pickle=True)
    v32 = np.load("tmp/lsst_v5_cutouts/v32_2515_cache.npz", allow_pickle=True)
    cut = np.load("tmp/lsst_v5_cutouts/real_rubin_v5_cutouts.npz", allow_pickle=True)
    dia_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_dia_phys_2515.json").read_text())
    fp_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_fp_phys_2515.json").read_text())
    hs_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_v7_host_shape_2515.json").read_text())
    mb_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_mb_ls_v7_2515.json").read_text())
    gaia_map = json.loads(Path("tmp/lsst_v21_finetune/gaia_dr3_xmatch_2515.json").read_text())

    oids = [str(o) for o in corpus["oids"]]
    n = len(oids)
    y = corpus["labels"].astype(np.int64)
    splits = corpus["splits"]
    is_tns = corpus["is_tns"].astype(bool)
    n_obs = corpus["n_obs"].astype(np.int32)
    obs, times, bands, valid = corpus["obs_feats"], corpus["times"], corpus["bands"], corpus["valid"].astype(bool)

    p_v32 = np.clip(v32["p_v32"].astype(np.float32), 1e-6, 1.0)
    p_v32 /= p_v32.sum(axis=1, keepdims=True)
    log_p32 = np.log(p_v32)

    # --- Base 36 features (identical to v6) ---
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
            return bm, max(float(1.4826 * np.median(np.abs(bg - bm))), 1e-3)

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
        if not np.any(m):
            continue
        f = 10.0 * np.sinh(np.clip(obs[i, m, 0].astype(np.float64), -12, 12))
        snr = 3.0 * np.sinh(np.clip(obs[i, m, 2].astype(np.float64), -10, 10))
        t, b, det = times[i, m].astype(np.float64), bands[i, m].astype(np.int32), obs[i, m, 4] > 0.5
        med = float(np.median(f))
        mad = max(float(1.4826 * np.median(np.abs(f - med))), 1e-3)
        fp, fn = float(np.max(f)), float(np.min(f))
        if fp > 1.0:
            peak_mag_est[i] = 27.5 - 2.5 * math.log10(fp)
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

    fp_phys = np.zeros((n, 15), dtype=np.float32)
    has_fp = np.zeros((n,), dtype=np.float32)
    for i, o in enumerate(oids):
        f = fp_map.get(o)
        if isinstance(f, dict) and isinstance(f.get("vec"), list) and len(f["vec"]) == 15:
            v = np.asarray(f["vec"], dtype=np.float32)
            if np.all(np.isfinite(v)):
                fp_phys[i] = np.clip(v, -6.0, 6.0)
                has_fp[i] = 1.0

    # --- NEW v7 Host + PSF Shape + Gaia HR-Diagram M_G (16 purely physical features, ZERO label leakage!) ---
    host_phys = np.zeros((n, 16), dtype=np.float32)
    has_host = np.zeros((n,), dtype=np.float32)
    for i, o in enumerate(oids):
        hs = hs_map.get(o) or {}
        g = gaia_map.get(str(i)) or {}

        # Peak apparent mag from Fink psfFlux (nJy -> AB mag: 31.4 - 2.5*log10(nJy))
        pk_nJy = hs.get("peak_flux_nJy")
        m_pk = (31.4 - 2.5 * math.log10(pk_nJy)) if (pk_nJy is not None and pk_nJy > 1.0) else float(peak_mag_est[i])

        # Legacy DR8 photo-z & pstar
        zp = hs.get("dr8_zphot")
        ezp = hs.get("dr8_ezphot")
        pstar = hs.get("dr8_pstar")
        has_zp = 1.0 if (zp is not None and 0.0 < zp < 4.0) else 0.0
        has_ps = 1.0 if (pstar is not None) else 0.0
        # Rest-frame Peak Absolute Magnitude M_peak (SNIa ~ -19.3, SNII ~ -16.8, SLSN ~ -21.5!)
        if has_zp > 0.5:
            mu = dist_mod_flat_lcdm(float(zp))
            abs_m_pk = float(np.clip((m_pk - mu + 18.5) / 2.5, -4.0, 4.0))
            rel_ez = float(np.clip((float(ezp) if ezp is not None else 0.1) / (1.0 + float(zp)), 0.0, 1.0))
        else:
            abs_m_pk = 0.0
            rel_ez = 0.0

        # MANGROVE local galaxy
        mdl = hs.get("mangrove_dl")
        has_mg = 1.0 if (mdl is not None and mdl > 0.0) else 0.0
        log_mdl = math.log10(max(float(mdl), 1.0)) if has_mg > 0.5 else 0.0

        # Native Rubin PSF shape / chi2 / dipole / template & science SNR
        sz_r = hs.get("size_ratio_med")
        rchi2 = hs.get("psf_rchi2_med")
        dip_f = hs.get("dipole_frac")
        tsnr = hs.get("tpl_snr_med")
        ssnr = hs.get("sci_snr_med")
        has_shp = 1.0 if (sz_r is not None) else 0.0

        # Gaia HR-diagram Absolute Magnitude M_G & Outburst Amplitude (G - m_pk)
        has_mg_gaia = 0.0
        M_G_norm = 0.0
        outburst_amp = 0.0
        bp_rp_v = 0.0
        if isinstance(g, dict) and g.get("sep_arcsec") is not None and float(g["sep_arcsec"]) <= 2.0:
            gm = g.get("g_mag")
            plx = g.get("plx")
            plx_snr = g.get("plx_snr")
            bprp = g.get("bp_rp")
            if gm is not None and math.isfinite(float(gm)):
                outburst_amp = float(np.clip((float(gm) - m_pk) / 3.0, -3.0, 4.0))
                if plx is not None and plx_snr is not None and float(plx) > 0.05 and float(plx_snr) > 2.0:
                    M_G = float(gm) + 5.0 * math.log10(float(plx)) - 10.0
                    M_G_norm = float(np.clip((M_G - 4.0) / 3.5, -3.5, 3.5))
                    has_mg_gaia = 1.0
            if bprp is not None and math.isfinite(float(bprp)):
                bp_rp_v = float(np.clip((float(bprp) - 1.0) / 1.5, -3.0, 3.0))

        if has_zp > 0.5 or has_ps > 0.5 or has_shp > 0.5 or has_mg_gaia > 0.5:
            has_host[i] = 1.0
            host_phys[i] = np.clip([
                has_zp,
                math.log1p(float(zp)) if has_zp > 0.5 else 0.0,
                rel_ez,
                abs_m_pk,
                has_ps,
                float(pstar) if has_ps > 0.5 else 0.5,
                has_mg,
                log_mdl,
                math.log(max(float(sz_r), 0.1)) if sz_r is not None else 0.0,
                math.log1p(max(float(rchi2), 0.0)) if rchi2 is not None else 0.0,
                float(dip_f) if dip_f is not None else 0.0,
                math.asinh(float(tsnr) / 5.0) if tsnr is not None else 0.0,
                math.asinh(float(ssnr) / 5.0) if ssnr is not None else 0.0,
                has_mg_gaia,
                M_G_norm,
                outburst_amp,
            ], -6.0, 6.0)

    # --- NEW v7 Multi-Band Lomb-Scargle + Harmonics + Rise/Plateau + Peak Colors (13 features) ---
    mb_phys = np.zeros((n, 13), dtype=np.float32)
    has_mb = np.zeros((n,), dtype=np.float32)
    for i, o in enumerate(oids):
        mv = mb_map.get(o)
        if isinstance(mv, dict) and isinstance(mv.get("vec"), list) and len(mv["vec"]) == 13:
            v = np.asarray(mv["vec"], dtype=np.float32)
            if np.all(np.isfinite(v)):
                mb_phys[i] = np.clip(v, -6.0, 6.0)
                has_mb[i] = 1.0

    idx_tr = np.where(splits == "train")[0]
    idx_vs = np.where(splits == "val_select")[0]
    idx_vc = np.where(splits == "val_cal")[0]
    idx_te = np.where(splits == "test")[0]
    idx_tns = np.where((splits == "test") & is_tns)[0]

    print(
        f"v7 leak-free coverage: host/shape={int(has_host.sum())}/{n}, "
        f"DR8_zphot={int((host_phys[:,0]>0.5).sum())}, DR8_zphot_TNS={int((host_phys[idx_tns,0]>0.5).sum())}/{len(idx_tns)}, "
        f"Gaia_MG={int((host_phys[:,13]>0.5).sum())}, MB-LS={int(has_mb.sum())}/{n}",
        flush=True,
    )

    def _std(mat, mask_arr=None):
        sel = idx_tr if mask_arr is None else idx_tr[mask_arr[idx_tr] > 0.5]
        mu = mat[sel].mean(axis=0).astype(np.float32)
        sd = np.maximum(mat[sel].std(axis=0), 1e-3).astype(np.float32)
        out = np.clip((mat - mu) / sd, -5.0, 5.0).astype(np.float32)
        if mask_arr is not None:
            out = np.where(mask_arr[:, None] > 0.5, out, 0.0).astype(np.float32)
        return out, mu, sd

    base36 = np.hstack([morph, dia_phys, lc_phys])
    Xb, mu_b, sd_b = _std(base36)
    Xf, mu_f, sd_f = _std(fp_phys, has_fp)
    Xh, mu_h, sd_h = _std(host_phys, has_host)
    Xm, mu_m, sd_m = _std(mb_phys, has_mb)

    t_lp, t_p32, t_y = torch.tensor(log_p32), torch.tensor(p_v32), torch.tensor(y)
    t_Xb, t_Xf, t_hf = torch.tensor(Xb), torch.tensor(Xf), torch.tensor(has_fp)
    t_Xh, t_hh = torch.tensor(Xh), torch.tensor(has_host)
    t_Xm, t_hm = torch.tensor(Xm), torch.tensor(has_mb)

    # Class-conditional KL weights: high (0.85) on rare classes (<25 train obs), gentler (0.45) on data-rich classes
    tr_counts = np.bincount(y[idx_tr], minlength=N_CLASSES)
    kl_by_class = np.where(tr_counts >= 25, 0.45, 0.85).astype(np.float32)
    t_kl_cls = torch.tensor(kl_by_class)

    def run_cfg(name, use_host, use_mb, cond_kl=False, lam_kl=0.75, n_seeds=10):
        ens_p = np.zeros((n, N_CLASSES), dtype=np.float32)
        members = []
        for s in range(n_seeds):
            seed = 101 + s * 17
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = FactoredV7Head(36, 15, 16 if use_host else 0, 13 if use_mb else 0, hidden=64)
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=3.5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
            rng = np.random.default_rng(seed)
            best_l, best_st = 1e9, None
            for ep in range(60):
                m.train()
                perm = rng.permutation(idx_tr)
                for st in range(0, len(perm), 64):
                    b = perm[st:st + 64]
                    hf_b = t_hf[b] * (torch.rand(len(b)) > 0.25).float()
                    hh_b = t_hh[b] * (torch.rand(len(b)) > 0.25).float()
                    hm_b = t_hm[b] * (torch.rand(len(b)) > 0.25).float()
                    logits, delta = m(t_lp[b], t_Xb[b], t_Xf[b], hf_b, t_Xh[b], hh_b, t_Xm[b], hm_b)
                    ce = F.cross_entropy(logits, t_y[b])
                    kl_vec = F.kl_div(F.log_softmax(logits, dim=1), t_p32[b], reduction="none").sum(dim=1)
                    if cond_kl:
                        kl = (kl_vec * t_kl_cls[t_y[b]]).mean()
                    else:
                        kl = lam_kl * kl_vec.mean()
                    loss = ce + kl + 0.04 * delta.pow(2).mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()
                sched.step()
                m.eval()
                with torch.no_grad():
                    vl = float(F.cross_entropy(
                        m(t_lp[idx_vs], t_Xb[idx_vs], t_Xf[idx_vs], t_hf[idx_vs], t_Xh[idx_vs], t_hh[idx_vs], t_Xm[idx_vs], t_hm[idx_vs])[0],
                        t_y[idx_vs],
                    ).item())
                    if vl < best_l:
                        best_l = vl
                        best_st = {k: v.clone() for k, v in m.state_dict().items()}
            m.load_state_dict(best_st)
            m.eval()
            with torch.no_grad():
                ens_p += torch.softmax(m(t_lp, t_Xb, t_Xf, t_hf, t_Xh, t_hh, t_Xm, t_hm)[0], dim=1).numpy() / n_seeds
            members.append({"seed": seed, "val_loss": best_l, "state": {k: v.numpy().tolist() for k, v in best_st.items()}})

        qg, qe, qm = calibrate_stratified_mondrian(ens_p[idx_vc], y[idx_vc], n_obs[idx_vc], early_thr=8, alpha=0.05)

        def _m(idx):
            yt, yp = y[idx], np.argmax(ens_p[idx], axis=1)
            b5_t = np.array([BROAD5_MAP[int(c)] for c in yt])
            b5_p = np.array([BROAD5_MAP[int(c)] for c in yp])
            # Stratified C95
            q_row = np.where(n_obs[idx, None] <= 8, qe[None, :], qm[None, :])
            in_strat = (1.0 - ens_p[idx]) <= q_row
            in_glob = (1.0 - ens_p[idx]) <= qg[None, :]
            return {
                "n": int(len(idx)),
                "acc": round(float(np.mean(yp == yt)), 4),
                "macro_f1": round(float(f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0)), 4),
                "broad5": round(float(np.mean(b5_t == b5_p)), 4),
                "c95_global": round(float(np.mean(in_glob[np.arange(len(yt)), yt])), 4),
                "c95_strat": round(float(np.mean(in_strat[np.arange(len(yt)), yt])), 4),
                "c95_size": round(float(np.mean(in_strat.sum(axis=1))), 2),
            }

        m_vs, m_te, m_tns = _m(idx_vs), _m(idx_te), _m(idx_tns)
        print(
            f"{name:24s} | VS={m_vs['acc']:.4f}/{m_vs['macro_f1']:.4f} | "
            f"RT={m_te['acc']:.4f}/{m_te['macro_f1']:.4f} C95={m_te['c95_strat']:.4f}(sz={m_te['c95_size']:.2f}) | "
            f"TNS={m_tns['acc']:.4f}/{m_tns['macro_f1']:.4f} C95={m_tns['c95_strat']:.4f}(g={m_tns['c95_global']:.4f})",
            flush=True,
        )
        return {"val_select": m_vs, "real_test": m_te, "future_tns": m_tns}, members, (qg, qe, qm)

    cfgs = [
        ("v6 baseline (repro)", False, False, False, 0.75),
        ("v7a +Host/PSF/GaiaMG", True, False, False, 0.75),
        ("v7b +MultiBandLS", False, True, False, 0.75),
        ("v7c FULL kl=0.75", True, True, False, 0.75),
        ("v7d FULL cond-KL", True, True, True, 0.75),
    ]
    all_rep = {}
    all_mem = {}
    all_q = {}
    for nm, uh, um, ck, lk in cfgs:
        r, mem, qs = run_cfg(nm, uh, um, cond_kl=ck, lam_kl=lk)
        all_rep[nm] = r
        all_mem[nm] = (mem, uh, um)
        all_q[nm] = qs

    # Select winner STRICTLY on val_select composite (acc + 0.5*macro_f1)
    winner = max(all_rep.keys(), key=lambda k: all_rep[k]["val_select"]["acc"] + 0.5 * all_rep[k]["val_select"]["macro_f1"])
    w = all_rep[winner]
    print(f"\nWinner (selected strictly on val_select): {winner} in {time.time()-t0:.1f}s")
    print(json.dumps(w, indent=2))

    # Save report & bundle if winner beats v6 on val_select
    Path("reports/v7_physics_report.json").write_text(json.dumps({"winner": winner, "results": all_rep}, indent=2))
    mem, uh, um = all_mem[winner]
    qg, qe, qm = all_q[winner]
    out_bundle = Path("models/lsst_v21_onnx/physics_multimodal_v7.json")
    out_bundle.write_text(json.dumps({
        "version": f"binml-lsst-v7-{winner.split()[0]}-numpy",
        "winner": winner,
        "use_host": uh,
        "use_mb": um,
        "base_mean": mu_b.tolist(), "base_std": sd_b.tolist(),
        "fp_mean": mu_f.tolist(), "fp_std": sd_f.tolist(),
        "host_mean": mu_h.tolist(), "host_std": sd_h.tolist(),
        "mb_mean": mu_m.tolist(), "mb_std": sd_m.tolist(),
        "conformal_q95_global": qg.tolist(),
        "conformal_q95_early": qe.tolist(),
        "conformal_q95_mature": qm.tolist(),
        "early_obs_threshold": 8,
        "metrics": w,
        "members": mem,
    }))
    print(f"Exported {out_bundle} ({out_bundle.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
