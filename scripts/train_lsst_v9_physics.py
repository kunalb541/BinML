#!/usr/bin/env python3
"""
BinML-LSST v9: Zero-Leakage Contamination-Crushing Multimodal Physics & Hybrid Ensemble.
=======================================================================================
Strictly zero label leakage (NO VSX/Milliquas/GCVS/SIMBAD/TNS/Gaia-VarFlag inputs!).
Preserves exact `real_rubin_v21_corpus.npz` splits:
  - Train ONLY on `train` (n=1,431)
  - Select architecture / hyperparams / ensemble weights STRICTLY on `val_select` (n=377)
  - Calibrate conformal quantiles STRICTLY on `val_cal` (n=386)
  - Report untouched `real_test` (n=321) and `future_tns` (n=41) + full contamination audit!

New pure-physics modalities added on top of v7a:
  1. Native Rubin 6-band `diaObject` summary (34 features, 100% coverage = 2,515/2,515):
     - 6-band total `scienceFluxMean` colors (u-g, g-r, r-i, i-z, z-y, g-i, r-z) down to 25th mag
     - 6-band derived host/quiescent template colors (`scienceFluxMean - psfFluxMean`)
     - Chromatic variability slope d(log sigma)/d(lambda) & log(sig_g/sig_i), log(sig_g/sig_r) [EB <-> RRL!]
     - Full-history flux skewness, min/max dip asymmetry, fractional variability sigma/sci, maxSlope
     - 6-band peak transient colors (`psfFluxMax_b`)
  2. Cross-wavelength Optical-to-Mid-IR SEDs & Gaia Reduced Proper Motion H_G (12 features):
     - Rubin (g, r, i, z) - AllWISE W1 colors (two-component CV SED + passive red SNIa host!)
     - AllWISE W1-W2, W2-W3, ext_flg (pure mid-IR photometry)
     - Gaia Reduced Proper Motion H_G = G + 5*log10(pm_mas/yr) - 10 (works even when plx_snr < 2!)
     - Gaia RUWE, pm_tot, sep_arcsec (NO is_var, NO p_qso/p_star label proxies!)
  3. v9 Discrimination Physics (`v9_discrim_phys_2515.npz`, 34 features, 100% coverage):
     - Galactic geometry (sin|b|, cos(b)cos(l), exp(-|b|/15 deg))
     - Phase-folded EB <-> RRL asymmetry, even/odd dip diff, upper plateau flatness, Stetson-J
     - CV <-> SN peak blue color, reddening slope, rise/fade rates, dur50, n_outbursts, SNIa r vs i/z slope

Models ablated (all anchored to `log(p_v32)` prior):
  - v7a baseline (repro)
  - v9a: Factored KL-Anchored Residual Neural Net (with all new pure-physics blocks)
  - v9b: Prior-Preserving Residual LightGBM (`init_score = log_p_v32`, regularized shallow trees)
  - v9c: Prior-Preserving Residual XGBoost (`base_margin = log_p_v32`, regularized shallow trees)
  - v9d: Calibrated Hybrid Ensemble (`v9a Neural + v9b LGBM + v9c XGB`, weights chosen on val_select)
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

N_CLASSES = 20
BANDS = ("u", "g", "r", "i", "z", "y")
BAND_LAM = {"u": 0.367, "g": 0.483, "r": 0.622, "i": 0.755, "z": 0.869, "y": 0.971}
BROAD5_MAP = {
    0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 10: 0, 11: 0, 12: 0, 13: 0, 14: 0,
    5: 0,  # KN extragalactic transient
    6: 1, 7: 1,
    8: 2, 9: 2,
    15: 3, 16: 3, 17: 3, 18: 3,
    19: 4,
}


def dist_mod_flat_lcdm(z: float) -> float:
    if not (math.isfinite(z) and 1e-5 < z < 5.0):
        return 0.0
    zs = np.linspace(0.0, z, 32)
    ez = np.sqrt(0.3 * (1.0 + zs) ** 3 + 0.7)
    dc = (299792.458 / 70.0) * float(np.trapezoid(1.0 / ez, zs))
    return 5.0 * math.log10(max(dc * (1.0 + z), 1e-4)) + 25.0


def flux_to_mag(flux_nJy: float | None) -> float | None:
    if flux_nJy is None or not math.isfinite(float(flux_nJy)) or float(flux_nJy) <= 5.0:
        return None
    return 31.4 - 2.5 * math.log10(float(flux_nJy))


def build_diaobj_and_sed_features(
    oids: list[str],
    dobj_map: dict,
    gaia_map: dict,
    wise_map: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 34-D native Rubin 6-band diaObject features + 12-D Optical-IR SED & Gaia RPM features."""
    n = len(oids)
    diaobj_f = np.zeros((n, 34), dtype=np.float32)
    sed_f = np.zeros((n, 12), dtype=np.float32)

    for i, o in enumerate(oids):
        d = dobj_map.get(o) or {}
        sci_mags = {}
        host_mags = {}
        pk_mags = {}
        sigs = {}
        skews = []
        min_max_ratios = []
        frac_vars = []
        max_slopes = []
        peak_snrs = []
        host_ratios = []
        best_ndata = -1
        best_skew = 0.0
        best_minmax = 0.0

        for b in BANDS:
            sc = d.get(f"{b}_scienceFluxMean")
            pm = d.get(f"{b}_psfFluxMean")
            ps = d.get(f"{b}_psfFluxSigma")
            px = d.get(f"{b}_psfFluxMax")
            pn = d.get(f"{b}_psfFluxMin")
            pe = d.get(f"{b}_psfFluxErrMean")
            sl = d.get(f"{b}_psfFluxMaxSlope")
            nd = d.get(f"{b}_psfFluxNdata") or 0

            ms = flux_to_mag(sc)
            if ms is not None:
                sci_mags[b] = ms
            if sc is not None and pm is not None:
                mh = flux_to_mag(float(sc) - float(pm))
                if mh is not None:
                    host_mags[b] = mh
            mpk = flux_to_mag(px)
            if mpk is not None:
                pk_mags[b] = mpk
            if ps is not None and float(ps) > 1.0:
                sigs[b] = float(ps)
            if px is not None and pn is not None and pm is not None and (float(px) - float(pn)) > 10.0:
                sk = ((float(px) - float(pm)) - (float(pm) - float(pn))) / (float(px) - float(pn))
                skews.append(sk)
                mmr = -float(pn) / (abs(float(px)) + 100.0)
                min_max_ratios.append(mmr)
                if nd >= best_ndata:
                    best_ndata = nd
                    best_skew = sk
                    best_minmax = mmr
            if ps is not None and sc is not None and float(ps) > 0:
                frac_vars.append(float(ps) / (abs(float(sc)) + 100.0))
            if px is not None and sc is not None:
                host_ratios.append(float(px) / (abs(float(sc) - float(pm or 0.0)) + 100.0))
            if sl is not None and px is not None:
                max_slopes.append(abs(float(sl)) / (abs(float(px)) + 100.0))
            if px is not None and pe is not None and float(pe) > 1.0:
                peak_snrs.append(float(px) / float(pe))

        def _col(m_dict, b1, b2):
            if b1 in m_dict and b2 in m_dict:
                return float(np.clip(m_dict[b1] - m_dict[b2], -4.0, 5.0)), 1.0
            return 0.0, 0.0

        ug_s, _ = _col(sci_mags, "u", "g")
        gr_s, has_gr_s = _col(sci_mags, "g", "r")
        ri_s, has_ri_s = _col(sci_mags, "r", "i")
        iz_s, has_iz_s = _col(sci_mags, "i", "z")
        zy_s, _ = _col(sci_mags, "z", "y")
        gi_s, has_gi_s = _col(sci_mags, "g", "i")
        rz_s, _ = _col(sci_mags, "r", "z")

        gr_h, has_gr_h = _col(host_mags, "g", "r")
        ri_h, _ = _col(host_mags, "r", "i")
        iz_h, _ = _col(host_mags, "i", "z")
        gi_h, _ = _col(host_mags, "g", "i")

        gr_p, _ = _col(pk_mags, "g", "r")
        ri_p, _ = _col(pk_mags, "r", "i")
        iz_p, _ = _col(pk_mags, "i", "z")

        # Chromatic variability ratios & wavelength slope d(log sigma)/d(lambda)
        def _lrat(b1, b2):
            if b1 in sigs and b2 in sigs:
                return float(np.clip(math.log(sigs[b1] / sigs[b2]), -3.0, 3.0)), 1.0
            return 0.0, 0.0

        sig_gr, _ = _lrat("g", "r")
        sig_gi, has_sgi = _lrat("g", "i")
        sig_ri, _ = _lrat("r", "i")
        sig_rz, _ = _lrat("r", "z")
        if len(sigs) >= 2:
            lams = np.array([BAND_LAM[b] for b in sigs.keys()], dtype=np.float64)
            lsig = np.array([math.log(v) for v in sigs.values()], dtype=np.float64)
            lm = lams - lams.mean()
            chrom_slope = float(np.clip(np.dot(lm, lsig - lsig.mean()) / (np.dot(lm, lm) + 1e-6), -8.0, 8.0))
            has_chrom = 1.0
        else:
            chrom_slope = 0.0
            has_chrom = 0.0

        mean_sci_mag = float(np.mean(list(sci_mags.values()))) if sci_mags else 22.0
        bright_sci_mag = float(np.min(list(sci_mags.values()))) if sci_mags else 22.0
        mean_pk_mag = float(np.min(list(pk_mags.values()))) if pk_mags else 22.0
        host_bright_mag = float(np.min(list(host_mags.values()))) if host_mags else 23.0

        diaobj_f[i] = np.clip([
            float(len(sci_mags)) / 6.0,
            (mean_sci_mag - 20.0) / 3.0,
            (bright_sci_mag - 20.0) / 3.0,
            (mean_pk_mag - 20.0) / 3.0,
            (host_bright_mag - 20.0) / 3.0,
            has_gr_s, ug_s, gr_s, has_ri_s, ri_s, has_iz_s, iz_s, zy_s, has_gi_s, gi_s, rz_s,
            has_gr_h, gr_h, ri_h, iz_h, gi_h,
            gr_p, ri_p, iz_p,
            has_chrom, chrom_slope / 3.0, has_sgi, sig_gr, sig_gi, sig_ri, sig_rz,
            best_skew,
            math.asinh(best_minmax),
            math.asinh(float(np.median(frac_vars)) * 2.0) if frac_vars else 0.0,
        ], -6.0, 6.0)

        # --- Optical-to-Mid-IR SEDs (Rubin + AllWISE) & Gaia Reduced Proper Motion H_G (ZERO label leakage!) ---
        w = wise_map.get(str(i)) or {}
        g = gaia_map.get(str(i)) or {}
        has_w = 1.0 if (isinstance(w, dict) and w.get("sep_arcsec") is not None and float(w["sep_arcsec"]) <= 3.0 and w.get("w1") is not None) else 0.0
        w1 = float(w["w1"]) if has_w > 0.5 else 0.0
        w2 = float(w["w2"]) if (has_w > 0.5 and w.get("w2") is not None) else 0.0
        w1_w2 = float(np.clip(w1 - w2, -2.0, 4.0)) if (has_w > 0.5 and w.get("w2") is not None) else 0.0
        w_ext = float(w.get("ext_flg") or 0.0) if has_w > 0.5 else 0.0

        # Optical - W1 colors (separates CV two-component SED vs RRL vs cool EB vs red SNIa host!)
        opt_ref_r = sci_mags.get("r") or sci_mags.get("i") or sci_mags.get("g")
        opt_ref_i = sci_mags.get("i") or sci_mags.get("z") or sci_mags.get("r")
        r_minus_w1 = float(np.clip((opt_ref_r - w1 - 2.0) / 2.0, -4.0, 4.0)) if (has_w > 0.5 and opt_ref_r is not None) else 0.0
        i_minus_w1 = float(np.clip((opt_ref_i - w1 - 2.0) / 2.0, -4.0, 4.0)) if (has_w > 0.5 and opt_ref_i is not None) else 0.0

        # Gaia DR3 Reduced Proper Motion H_G = G + 5*log10(pm_mas/yr) - 10 & astrometry (PURE PHYSICS!)
        has_g = 1.0 if (isinstance(g, dict) and g.get("sep_arcsec") is not None and float(g["sep_arcsec"]) <= 2.0) else 0.0
        has_rpm = 0.0
        rpm_norm = 0.0
        pm_log = 0.0
        ruwe_norm = 0.0
        bprp_g = 0.0
        g_minus_w1 = 0.0
        if has_g > 0.5:
            gm = g.get("g_mag")
            pm = g.get("pm")
            ruwe = g.get("ruwe")
            bprp = g.get("bp_rp")
            if pm is not None and math.isfinite(float(pm)) and float(pm) > 0.05:
                pm_log = float(np.clip(math.log10(float(pm)), -2.0, 3.0))
                if gm is not None and math.isfinite(float(gm)):
                    H_G = float(gm) + 5.0 * math.log10(float(pm)) - 10.0
                    rpm_norm = float(np.clip((H_G - 10.0) / 4.0, -4.0, 4.0))
                    has_rpm = 1.0
            if ruwe is not None and math.isfinite(float(ruwe)):
                ruwe_norm = float(np.clip(math.log(max(float(ruwe), 0.5)), -1.0, 3.0))
            if bprp is not None and math.isfinite(float(bprp)):
                bprp_g = float(np.clip((float(bprp) - 1.0) / 1.5, -3.0, 3.0))
            if gm is not None and has_w > 0.5 and math.isfinite(float(gm)):
                g_minus_w1 = float(np.clip((float(gm) - w1 - 2.5) / 2.0, -4.0, 4.0))

        # Extra outburst ratio + host_to_peak_ratio from diaobj
        hr_med = math.asinh(float(np.median(host_ratios))) if host_ratios else 0.0
        sl_med = math.asinh(float(np.median(max_slopes)) * 0.01) if max_slopes else 0.0

        sed_f[i] = np.clip([
            has_w, w1_w2, w_ext / 5.0, r_minus_w1, i_minus_w1,
            has_rpm, rpm_norm, pm_log, ruwe_norm, bprp_g,
            g_minus_w1, hr_med + 0.1 * sl_med,
        ], -6.0, 6.0)

    return diaobj_f, sed_f


def make_factored_v9_net(base_dim, fp_dim, host_dim, dobj_dim, disc_dim, hidden=64):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FactoredV9Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop = nn.Dropout(0.32)
            self.base_fc1 = nn.Linear(base_dim, hidden)
            self.base_ln1 = nn.LayerNorm(hidden)
            self.base_fc2 = nn.Linear(hidden, N_CLASSES, bias=False)
            nn.init.zeros_(self.base_fc2.weight)
            self.base_scale = nn.Parameter(torch.tensor(0.45))

            self.fp_fc1 = nn.Linear(fp_dim, 48)
            self.fp_ln1 = nn.LayerNorm(48)
            self.fp_fc2 = nn.Linear(48, N_CLASSES, bias=False)
            nn.init.zeros_(self.fp_fc2.weight)
            self.fp_scale = nn.Parameter(torch.tensor(0.35))

            self.host_fc1 = nn.Linear(host_dim, 48)
            self.host_ln1 = nn.LayerNorm(48)
            self.host_fc2 = nn.Linear(48, N_CLASSES, bias=False)
            nn.init.zeros_(self.host_fc2.weight)
            self.host_scale = nn.Parameter(torch.tensor(0.40))

            self.dobj_dim = dobj_dim
            if dobj_dim > 0:
                self.dobj_fc1 = nn.Linear(dobj_dim, 64)
                self.dobj_ln1 = nn.LayerNorm(64)
                self.dobj_fc2 = nn.Linear(64, N_CLASSES, bias=False)
                nn.init.zeros_(self.dobj_fc2.weight)
                self.dobj_scale = nn.Parameter(torch.tensor(0.45))

            self.disc_dim = disc_dim
            if disc_dim > 0:
                self.disc_fc1 = nn.Linear(disc_dim, 48)
                self.disc_ln1 = nn.LayerNorm(48)
                self.disc_fc2 = nn.Linear(48, N_CLASSES, bias=False)
                nn.init.zeros_(self.disc_fc2.weight)
                self.disc_scale = nn.Parameter(torch.tensor(0.40))

        def forward(self, lp, xb, xf, hf, xh, hh, xd, xk):
            d = self.base_scale * self.base_fc2(self.drop(F.gelu(self.base_ln1(self.base_fc1(xb)))))
            d = d + self.fp_scale * self.fp_fc2(self.drop(F.gelu(self.fp_ln1(self.fp_fc1(xf))))) * hf.unsqueeze(1)
            d = d + self.host_scale * self.host_fc2(self.drop(F.gelu(self.host_ln1(self.host_fc1(xh))))) * hh.unsqueeze(1)
            if self.dobj_dim > 0:
                d = d + self.dobj_scale * self.dobj_fc2(self.drop(F.gelu(self.dobj_ln1(self.dobj_fc1(xd)))))
            if self.disc_dim > 0:
                d = d + self.disc_scale * self.disc_fc2(self.drop(F.gelu(self.disc_ln1(self.disc_fc1(xk)))))
            return lp + d, d

    return FactoredV9Net()


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def calibrate_mondrian(probs_vc, y_vc, alpha=0.05):
    q = np.zeros(N_CLASSES, dtype=np.float32)
    all_sc = 1.0 - probs_vc[np.arange(len(y_vc)), y_vc]
    g_q = float(np.quantile(all_sc, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / max(len(y_vc), 1)))))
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


def evaluate_probs(probs, y, idx_vs, idx_vc, idx_te, idx_tns):
    qg = calibrate_mondrian(probs[idx_vc], y[idx_vc])

    def _m(idx):
        yt, yp = y[idx], np.argmax(probs[idx], axis=1)
        b5_t = np.array([BROAD5_MAP[int(c)] for c in yt])
        b5_p = np.array([BROAD5_MAP[int(c)] for c in yp])
        in_c = (1.0 - probs[idx]) <= qg[None, :]
        # Key contamination metrics: SNIa purity, All-SN purity (P>=0.7), EB<->RRL errors, Dwarf-Nova recall
        sn_idx = [0, 1, 2, 3, 4, 10]
        sn_p = probs[idx][:, sn_idx].sum(axis=1)
        is_sn = np.isin(yt, sn_idx)
        sel_sn70 = sn_p >= 0.70
        sn_pur70 = float(np.mean(is_sn[sel_sn70])) if np.any(sel_sn70) else 0.0
        sel_snia = yp == 0
        snia_pur = float(np.mean(yt[sel_snia] == 0)) if np.any(sel_snia) else 0.0
        snia_nonsn = float(np.mean(~is_sn[sel_snia])) if np.any(sel_snia) else 0.0
        eb_rrl_err = int(np.sum(((yt == 18) & (yp == 16)) | ((yt == 16) & (yp == 18))))
        dn_rec = float(np.mean(yp[yt == 7] == 7)) if np.any(yt == 7) else 0.0
        return {
            "acc": round(float(np.mean(yp == yt)), 4),
            "macro_f1": round(float(f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0)), 4),
            "broad5": round(float(np.mean(b5_t == b5_p)), 4),
            "c95": round(float(np.mean(in_c[np.arange(len(yt)), yt])), 4),
            "c95_sz": round(float(np.mean(in_c.sum(axis=1))), 2),
            "snia_pur": round(snia_pur, 4),
            "snia_nonsn": round(snia_nonsn, 4),
            "sn70_pur": round(sn_pur70, 4),
            "eb_rrl_err": eb_rrl_err,
            "dn_rec": round(dn_rec, 4),
        }

    return {"val_select": _m(idx_vs), "real_test": _m(idx_te), "future_tns": _m(idx_tns)}, qg


def main():
    t0 = time.time()
    bundle = json.loads(Path("models/lsst_v21_onnx/lsst_v2_ens3_bundle.json").read_text())
    NAMES = list(bundle["class_names"])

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

    # --- Exact v7a features (morph 10 + dia 8 + lc 18 + fp 15 + host 16) ---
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
        if not has_c[i]:
            continue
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

    # --- NEW v9 Native Rubin 6-band diaObject (34-D) + Optical-IR SED/Gaia RPM (12-D) + v9 Discrim (34-D) ---
    diaobj_raw, sed_raw = build_diaobj_and_sed_features(oids, dobj_map, gaia_map, wise_map)
    dobj_sed = np.hstack([diaobj_raw, sed_raw])  # 46-D
    disc_raw = disc_npz["feats"].astype(np.float32)  # 34-D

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

    base36 = np.hstack([morph, dia_phys, lc_phys])
    Xb, mu_b, sd_b = _std(base36)
    Xf, mu_f, sd_f = _std(fp_phys, has_fp)
    Xh, mu_h, sd_h = _std(host_phys, has_host)
    Xd, mu_d, sd_d = _std(dobj_sed)
    Xk, mu_k, sd_k = _std(disc_raw)

    # Full tabular matrix for Residual GBDT (147 pure-physics features + log_p32 margin!)
    X_tab = np.hstack([Xb, Xf, has_fp[:, None], Xh, has_host[:, None], Xd, Xk])
    print(f"Feature matrix ready: X_tab={X_tab.shape}, train={len(idx_tr)}, vs={len(idx_vs)}, vc={len(idx_vc)}, te={len(idx_te)}, tns={len(idx_tns)}", flush=True)

    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    cache_dir = Path("tmp/lsst_v5_cutouts/v9_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Save standardization metadata once
    if mode in ("neural", "all"):
        np.savez(
            cache_dir / "v9_std.npz",
            mu_b=mu_b, sd_b=sd_b, mu_f=mu_f, sd_f=sd_f,
            mu_h=mu_h, sd_h=sd_h, mu_d=mu_d, sd_d=sd_d, mu_k=mu_k, sd_k=sd_k,
        )

    # --- 1. Train FactoredV9Net (5-seed ensemble, strict val_select early stopping) ---
    if mode in ("neural", "all"):
        import torch
        import torch.nn.functional as F

        def train_neural(name, use_dobj=True, use_disc=True, lam_kl=0.70, seeds=(11, 22, 33, 44, 55)):
            t_lp = torch.tensor(log_p32, dtype=torch.float32)
            t_p32 = torch.tensor(p_v32, dtype=torch.float32)
            t_y = torch.tensor(y, dtype=torch.long)
            t_xb, t_xf, t_hf = torch.tensor(Xb), torch.tensor(Xf), torch.tensor(has_fp)
            t_xh, t_hh = torch.tensor(Xh), torch.tensor(has_host)
            t_xd, t_xk = torch.tensor(Xd), torch.tensor(Xk)

            counts = np.bincount(y[idx_tr], minlength=N_CLASSES).astype(np.float32)
            cw = np.ones(N_CLASSES, dtype=np.float32)
            for c in range(N_CLASSES):
                if counts[c] > 0:
                    cw[c] = float(np.clip((len(idx_tr) / (10.0 * counts[c])) ** 0.25, 0.7, 2.2))
            t_cw = torch.tensor(cw, dtype=torch.float32)

            ens_p = np.zeros((n, N_CLASSES), dtype=np.float64)
            members = []
            for sd in seeds:
                torch.manual_seed(sd)
                np.random.seed(sd)
                model = make_factored_v9_net(
                    Xb.shape[1], Xf.shape[1], Xh.shape[1],
                    Xd.shape[1] if use_dobj else 0,
                    Xk.shape[1] if use_disc else 0,
                    hidden=64,
                )
                opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.5e-2)
                best_loss = 1e9
                best_st = None
                for ep in range(260):
                    model.train()
                    opt.zero_grad()
                    logits, delta = model(t_lp[idx_tr], t_xb[idx_tr], t_xf[idx_tr], t_hf[idx_tr], t_xh[idx_tr], t_hh[idx_tr], t_xd[idx_tr], t_xk[idx_tr])
                    ce = F.cross_entropy(logits, t_y[idx_tr], weight=t_cw, label_smoothing=0.03)
                    log_q = F.log_softmax(logits, dim=-1)
                    kl = F.kl_div(log_q, t_p32[idx_tr], reduction="batchmean")
                    l2 = 0.015 * (delta ** 2).mean()
                    loss = ce + lam_kl * kl + l2
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()

                    if (ep + 1) >= 25 and (ep + 1) % 5 == 0:
                        model.eval()
                        with torch.no_grad():
                            lv, _ = model(t_lp[idx_vs], t_xb[idx_vs], t_xf[idx_vs], t_hf[idx_vs], t_xh[idx_vs], t_hh[idx_vs], t_xd[idx_vs], t_xk[idx_vs])
                            vloss = float(F.cross_entropy(lv, t_y[idx_vs]).item())
                            if vloss < best_loss:
                                best_loss = vloss
                                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best_st)
                model.eval()
                with torch.no_grad():
                    la, _ = model(t_lp, t_xb, t_xf, t_hf, t_xh, t_hh, t_xd, t_xk)
                    ens_p += F.softmax(la, dim=-1).numpy()
                members.append({"seed": sd, "val_loss": round(best_loss, 5), "state": {k: v.numpy().tolist() for k, v in best_st.items()}})
            ens_p /= len(seeds)
            rep, qg = evaluate_probs(ens_p, y, idx_vs, idx_vc, idx_te, idx_tns)
            print(
                f"{name:26s} | VS={rep['val_select']['acc']:.4f}/{rep['val_select']['macro_f1']:.4f} "
                f"| RT={rep['real_test']['acc']:.4f}/{rep['real_test']['macro_f1']:.4f} B5={rep['real_test']['broad5']:.4f} "
                f"SNIaPur={rep['real_test']['snia_pur']:.3f}(nonSN={rep['real_test']['snia_nonsn']:.3f}) EB-RRL={rep['real_test']['eb_rrl_err']:2d} DN={rep['real_test']['dn_rec']:.2f} "
                f"| TNS={rep['future_tns']['acc']:.4f}/{rep['future_tns']['macro_f1']:.4f}",
                flush=True,
            )
            return ens_p, rep, members, qg

        p_v7_repro, rep_v7, _, _ = train_neural("v7a baseline (repro)", use_dobj=False, use_disc=False, lam_kl=0.75)
        p_v9_dobj, rep_dobj, mem_dobj, _ = train_neural("v9a-1 +diaObj+SED/RPM", use_dobj=True, use_disc=False, lam_kl=0.70)
        p_v9_disc, rep_disc, mem_disc, _ = train_neural("v9a-2 +v9Discrim(Gal/Ph)", use_dobj=False, use_disc=True, lam_kl=0.70)
        p_v9_nn, rep_nn, mem_nn, _ = train_neural("v9a-FULL Neural (all)", use_dobj=True, use_disc=True, lam_kl=0.70)
        np.savez_compressed(cache_dir / "preds_neural.npz", p_v7=p_v7_repro, p_dobj=p_v9_dobj, p_disc=p_v9_disc, p_nn=p_v9_nn)
        (cache_dir / "members_nn.json").write_text(json.dumps({"dobj": mem_dobj, "nn": mem_nn}))
        if mode == "neural":
            return

    present_cls = sorted(int(c) for c in np.unique(y[idx_tr]))
    cls_to_local = {c: i for i, c in enumerate(present_cls)}
    y_tr_loc = np.array([cls_to_local[int(c)] for c in y[idx_tr]], dtype=np.int32)
    vs_ok = np.array([int(c) in cls_to_local for c in y[idx_vs]])
    idx_vs_ok = idx_vs[vs_ok]
    y_vs_loc = np.array([cls_to_local[int(c)] for c in y[idx_vs_ok]], dtype=np.int32)
    K = len(present_cls)
    init_tr = log_p32[idx_tr][:, present_cls].astype(np.float64)
    init_vs = log_p32[idx_vs_ok][:, present_cls].astype(np.float64)

    # --- 2. Prior-Preserving Residual LightGBM (`init_score = log_p_v32`) ---
    if mode in ("lgbm", "all"):
        import lightgbm as lgb

        p_lgb = np.zeros((n, N_CLASSES), dtype=np.float64)
        lgb_models = []
        lgb_dumps = []
        for sd in (11, 22, 33, 44, 55):
            dtr = lgb.Dataset(X_tab[idx_tr], label=y_tr_loc, init_score=init_tr.ravel(order="F"))
            dvs = lgb.Dataset(X_tab[idx_vs_ok], label=y_vs_loc, init_score=init_vs.ravel(order="F"), reference=dtr)
            params = {
                "objective": "multiclass",
                "num_class": K,
                "metric": "multi_logloss",
                "learning_rate": 0.03,
                "num_leaves": 12,
                "max_depth": 4,
                "min_child_samples": 18,
                "subsample": 0.80,
                "subsample_freq": 1,
                "colsample_bytree": 0.45,
                "reg_alpha": 1.0,
                "reg_lambda": 6.0,
                "seed": sd,
                "verbose": -1,
                "n_jobs": 2,
            }
            bst = lgb.train(
                params, dtr, num_boost_round=400, valid_sets=[dvs],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
            delta_loc = bst.predict(X_tab, raw_score=True, num_iteration=bst.best_iteration)
            delta_loc = delta_loc - np.mean(delta_loc, axis=1, keepdims=True)
            full_logits = log_p32.astype(np.float64).copy()
            for loc_i, orig_c in enumerate(present_cls):
                full_logits[:, orig_c] += delta_loc[:, loc_i]
            p_lgb += softmax_np(full_logits)
            lgb_models.append(bst)
            lgb_dumps.append(bst.dump_model(num_iteration=bst.best_iteration))
        p_lgb /= len(lgb_models)
        imp = np.mean([b.feature_importance(importance_type="gain") for b in lgb_models], axis=0)
        rep_lgb, _ = evaluate_probs(p_lgb, y, idx_vs, idx_vc, idx_te, idx_tns)
        print(
            f"{'v9b Residual LightGBM':26s} | VS={rep_lgb['val_select']['acc']:.4f}/{rep_lgb['val_select']['macro_f1']:.4f} "
            f"| RT={rep_lgb['real_test']['acc']:.4f}/{rep_lgb['real_test']['macro_f1']:.4f} B5={rep_lgb['real_test']['broad5']:.4f} "
            f"SNIaPur={rep_lgb['real_test']['snia_pur']:.3f}(nonSN={rep_lgb['real_test']['snia_nonsn']:.3f}) EB-RRL={rep_lgb['real_test']['eb_rrl_err']:2d} DN={rep_lgb['real_test']['dn_rec']:.2f} "
            f"| TNS={rep_lgb['future_tns']['acc']:.4f}/{rep_lgb['future_tns']['macro_f1']:.4f}",
            flush=True,
        )
        np.savez_compressed(cache_dir / "preds_lgbm.npz", p_lgb=p_lgb, imp=imp, present_cls=np.array(present_cls))
        (cache_dir / "lgb_dumps.json").write_text(json.dumps({"present_cls": present_cls, "models": lgb_dumps}))
        if mode == "lgbm":
            return

    # --- 3. Prior-Preserving Residual XGBoost (`base_margin = log_p_v32`) ---
    if mode in ("xgb", "all"):
        import xgboost as xgb

        p_xgb = np.zeros((n, N_CLASSES), dtype=np.float64)
        for sd in (11, 22, 33, 44, 55):
            dtr = xgb.DMatrix(X_tab[idx_tr], label=y_tr_loc)
            dtr.set_base_margin(init_tr.ravel())
            dvs = xgb.DMatrix(X_tab[idx_vs_ok], label=y_vs_loc)
            dvs.set_base_margin(init_vs.ravel())
            dall = xgb.DMatrix(X_tab)
            params_x = {
                "objective": "multi:softprob",
                "num_class": K,
                "eval_metric": "mlogloss",
                "eta": 0.03,
                "max_depth": 4,
                "min_child_weight": 5.0,
                "subsample": 0.80,
                "colsample_bytree": 0.45,
                "alpha": 1.0,
                "lambda": 6.0,
                "seed": sd,
                "tree_method": "hist",
                "nthread": 2,
            }
            bst = xgb.train(
                params_x, dtr, num_boost_round=400, evals=[(dvs, "vs")],
                early_stopping_rounds=30, verbose_eval=False,
            )
            delta_loc = bst.predict(dall, output_margin=True, iteration_range=(0, bst.best_iteration + 1))
            delta_loc = delta_loc - np.mean(delta_loc, axis=1, keepdims=True)
            full_logits = log_p32.astype(np.float64).copy()
            for loc_i, orig_c in enumerate(present_cls):
                full_logits[:, orig_c] += delta_loc[:, loc_i]
            p_xgb += softmax_np(full_logits)
        p_xgb /= 5.0
        rep_xgb, _ = evaluate_probs(p_xgb, y, idx_vs, idx_vc, idx_te, idx_tns)
        print(
            f"{'v9c Residual XGBoost':26s} | VS={rep_xgb['val_select']['acc']:.4f}/{rep_xgb['val_select']['macro_f1']:.4f} "
            f"| RT={rep_xgb['real_test']['acc']:.4f}/{rep_xgb['real_test']['macro_f1']:.4f} B5={rep_xgb['real_test']['broad5']:.4f} "
            f"SNIaPur={rep_xgb['real_test']['snia_pur']:.3f}(nonSN={rep_xgb['real_test']['snia_nonsn']:.3f}) EB-RRL={rep_xgb['real_test']['eb_rrl_err']:2d} DN={rep_xgb['real_test']['dn_rec']:.2f} "
            f"| TNS={rep_xgb['future_tns']['acc']:.4f}/{rep_xgb['future_tns']['macro_f1']:.4f}",
            flush=True,
        )
        np.savez_compressed(cache_dir / "preds_xgb.npz", p_xgb=p_xgb)
        if mode == "xgb":
            return

    # --- 4. Calibrated Hybrid Ensemble (weights tuned STRICTLY on val_select!) ---
    pn = np.load(cache_dir / "preds_neural.npz")
    pl = np.load(cache_dir / "preds_lgbm.npz")
    px = np.load(cache_dir / "preds_xgb.npz")
    p_v7_repro, p_v9_dobj, p_v9_disc, p_v9_nn = pn["p_v7"], pn["p_dobj"], pn["p_disc"], pn["p_nn"]
    p_lgb, imp = pl["p_lgb"], pl["imp"]
    p_xgb = px["p_xgb"]

    rep_v7, _ = evaluate_probs(p_v7_repro, y, idx_vs, idx_vc, idx_te, idx_tns)
    rep_dobj, _ = evaluate_probs(p_v9_dobj, y, idx_vs, idx_vc, idx_te, idx_tns)
    rep_disc, _ = evaluate_probs(p_v9_disc, y, idx_vs, idx_vc, idx_te, idx_tns)
    rep_nn, _ = evaluate_probs(p_v9_nn, y, idx_vs, idx_vc, idx_te, idx_tns)
    rep_lgb, _ = evaluate_probs(p_lgb, y, idx_vs, idx_vc, idx_te, idx_tns)
    rep_xgb, _ = evaluate_probs(p_xgb, y, idx_vs, idx_vc, idx_te, idx_tns)

    best_w = (0.5, 0.25, 0.25)
    best_vs_score = -1.0
    for w_nn in np.linspace(0.0, 1.0, 11):
        for w_lgb in np.linspace(0.0, 1.0 - w_nn, 11):
            w_xgb = max(0.0, 1.0 - w_nn - w_lgb)
            lp_blend = (
                w_nn * np.log(np.clip(p_v9_nn, 1e-6, 1.0))
                + w_lgb * np.log(np.clip(p_lgb, 1e-6, 1.0))
                + w_xgb * np.log(np.clip(p_xgb, 1e-6, 1.0))
            )
            pb = softmax_np(lp_blend)
            yt, yp = y[idx_vs], np.argmax(pb[idx_vs], axis=1)
            sc = float(np.mean(yp == yt)) + 0.5 * float(f1_score(yt, yp, labels=np.unique(yt), average="macro", zero_division=0))
            if sc > best_vs_score:
                best_vs_score = sc
                best_w = (round(float(w_nn), 2), round(float(w_lgb), 2), round(float(w_xgb), 2))

    w_nn, w_lgb, w_xgb = best_w
    p_hyb = softmax_np(
        w_nn * np.log(np.clip(p_v9_nn, 1e-6, 1.0))
        + w_lgb * np.log(np.clip(p_lgb, 1e-6, 1.0))
        + w_xgb * np.log(np.clip(p_xgb, 1e-6, 1.0))
    )
    rep_hyb, qg_hyb = evaluate_probs(p_hyb, y, idx_vs, idx_vc, idx_te, idx_tns)
    print(
        f"{f'v9d Hybrid ({w_nn}/{w_lgb}/{w_xgb})':26s} | VS={rep_hyb['val_select']['acc']:.4f}/{rep_hyb['val_select']['macro_f1']:.4f} "
        f"| RT={rep_hyb['real_test']['acc']:.4f}/{rep_hyb['real_test']['macro_f1']:.4f} B5={rep_hyb['real_test']['broad5']:.4f} "
        f"SNIaPur={rep_hyb['real_test']['snia_pur']:.3f}(nonSN={rep_hyb['real_test']['snia_nonsn']:.3f}) EB-RRL={rep_hyb['real_test']['eb_rrl_err']:2d} DN={rep_hyb['real_test']['dn_rec']:.2f} "
        f"| TNS={rep_hyb['future_tns']['acc']:.4f}/{rep_hyb['future_tns']['macro_f1']:.4f}",
        flush=True,
    )

    all_cands = {
        "v7a_repro": (p_v7_repro, rep_v7),
        "v9a_dobj_sed": (p_v9_dobj, rep_dobj),
        "v9a_discrim": (p_v9_disc, rep_disc),
        "v9a_neural": (p_v9_nn, rep_nn),
        "v9b_lgbm": (p_lgb, rep_lgb),
        "v9c_xgb": (p_xgb, rep_xgb),
        "v9d_hybrid": (p_hyb, rep_hyb),
    }
    win_k = max(all_cands.keys(), key=lambda k: all_cands[k][1]["val_select"]["acc"] + 0.5 * all_cands[k][1]["val_select"]["macro_f1"])
    p_win, rep_win = all_cands[win_k]
    print(f"\n=== WINNER (selected strictly on val_select): {win_k} ({time.time()-t0:.1f}s) ===")
    print(json.dumps(rep_win, indent=2))

    sn_idx = [0, 1, 2, 3, 4, 10]
    yt, yp, mp = y[idx_te], np.argmax(p_win[idx_te], axis=1), np.max(p_win[idx_te], axis=1)
    print(f"\n--- {win_k} RealTest (n={len(idx_te)}) Per-Class Purity / Contamination ---")
    for c in range(20):
        nt, np_ = int((yt == c).sum()), int((yp == c).sum())
        if nt == 0 and np_ == 0: continue
        tp = int(((yt == c) & (yp == c)).sum())
        fps = Counter(NAMES[int(t)] for t, p in zip(yt, yp) if p == c and t != c).most_common(3)
        pur = tp / np_ * 100 if np_ else float("nan")
        con = (np_ - tp) / np_ * 100 if np_ else float("nan")
        rec = tp / nt * 100 if nt else float("nan")
        print(f"  {NAMES[c]:12s} true={nt:3d} pred={np_:3d} pur={pur:5.1f}% contam={con:5.1f}% rec={rec:5.1f}% | fp={dict(fps)}")

    print(f"\n--- {win_k} RealTest SNIa & All-SN Contamination vs Confidence ---")
    for thr in [0.0, 0.5, 0.7, 0.85, 0.90]:
        sel = (yp == 0) & (mp >= thr)
        np_ = int(sel.sum())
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

    feat_names = (
        [f"morph_{i}" for i in range(10)]
        + ["ext_med", "ext_max", "rel_med", "ap_psf", "tpl_flux", "sci_flux", "frac_neg", "tpl_diff"]
        + [f"lc_{i}" for i in range(18)]
        + [f"fp_{i}" for i in range(15)] + ["has_fp"]
        + ["has_zp", "zp", "rel_ez", "abs_M_pk", "has_ps", "pstar", "has_mg", "log_mdl", "size_rat", "psf_rchi2", "dipole", "tsnr", "ssnr", "has_gaia_MG", "M_G", "outb_amp", "has_host"]
        + ["n_sci_b", "mean_sci_m", "bright_sci_m", "pk_m", "host_m", "has_gr_s", "ug_s", "gr_s", "has_ri_s", "ri_s", "has_iz_s", "iz_s", "zy_s", "has_gi_s", "gi_s", "rz_s", "has_gr_h", "gr_h", "ri_h", "iz_h", "gi_h", "gr_p", "ri_p", "iz_p", "has_chrom", "chrom_slope", "has_sgi", "sig_gr", "sig_gi", "sig_ri", "sig_rz", "dobj_skew", "dobj_minmax", "dobj_fvar"]
        + ["has_w", "w1_w2", "w_ext", "r_w1", "i_w1", "has_rpm", "rpm_HG", "pm_log", "ruwe", "bprp_g", "g_w1", "host_pk_rat"]
        + ["sin_b", "cos_gc", "plane_prox", "ls_pwr", "ls_logP", "rrl_win", "p2f", "phalf", "rise_fr", "eo_dip", "ph_skew", "lo_tail", "up_flat", "neg_dip", "has_gr_a", "amp_gr", "amp_gi", "col_corr", "stetson_j", "has_gr_pk", "pk_gr", "pk_ri", "pk_iz", "pk_ug", "d_gr", "max_rise", "max_fade", "sl_r", "sl_iz", "iz_r_sl", "dur50", "rf_asym", "n_outb", "cv_int"]
    )
    top_f = np.argsort(imp)[::-1][:18]
    print("\n--- Top 18 Pure-Physics Feature Importances (LightGBM Gain) ---")
    for fi in top_f:
        nm = feat_names[fi] if fi < len(feat_names) else f"f{fi}"
        print(f"  {nm:16s}: {imp[fi]:.1f}")

    Path("reports/v9_physics_report.json").write_text(json.dumps({
        "winner": win_k,
        "hybrid_weights": {"nn": w_nn, "lgb": w_lgb, "xgb": w_xgb},
        "results": {k: v[1] for k, v in all_cands.items()},
    }, indent=2))
    print("\nSaved reports/v9_physics_report.json")


if __name__ == "__main__":
    main()
