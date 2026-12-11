#!/usr/bin/env python3
"""
BinML-LSST v9: Pure-Physics Contamination-Crushing Feature Extractor (Zero Label Leakage).
========================================================================================
Computes 34 strictly causal, label-free astrophysical features specifically targeting
the 3 verified contamination bottlenecks of BinML-LSST v7a:
  1. Galactic Geometry Prior (3 features): sin|b|, cos(b)*cos(l), exp(-|b|/15 deg)
  2. EB <-> RRL Multi-Band Phase-Folded Shape & Chromaticity (15 features):
     - Multi-band weighted Lomb-Scargle over P in [0.08d, 10.0d]
     - Harmonic P(2f)/P(f) (sawtooth RRL) & Subharmonic P(0.5f)/P(f) (unequal EB minima)
     - Phase-folded rise fraction (RRL ~0.22 vs EB ~0.50), flux skewness, lower-vs-upper tail
     - Even-vs-odd minimum depth difference at 2P (primary vs secondary eclipse!)
     - Out-of-eclipse upper-plateau flatness fraction (detached EBs!)
     - Chromatic amplitude ratios log(amp_g/amp_r) and log(amp_g/amp_i) (RRL ~1.8x vs EB ~1.0x!)
     - Flux-color phase correlation & multi-band Stetson-J proxy
  3. Dwarf-Nova (CV) <-> SN & SNIa <-> SNII/SNIbc Outburst / Color Physics (16 features):
     - Bluest peak colors (g-r, r-i, u-g, i-z) near max flux (+ availability flags)
     - Post-peak color reddening slope d(g-r)/dt (SNe cool & redden; CVs stay hot/blue!)
     - Max positive rise rate & max negative fade rate (mag-proxy/day)
     - Post-peak r-band slope vs i/z-band slope & (iz - r) slope diff (SNIa NIR 2nd max vs SNII-P plateau!)
     - Time above 50% peak flux (log1p days), rise-to-fade duration asymmetry
     - Number of distinct outbursts (>3.5 sigma separated by >12d with <1.5 sigma dip)
     - Positive-only detection purity & Galactic-plane x point-source interaction
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np


def eq_to_gal_lb(ra_deg: float, dec_deg: float) -> tuple[float, float]:
    """ICRS J2000 (ra, dec) -> Galactic (l_deg, b_deg)."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    # J2000 North Galactic Pole
    ra_g = math.radians(192.85948)
    dec_g = math.radians(27.12825)
    l_ncp = math.radians(122.93192)
    sin_b = math.sin(dec) * math.sin(dec_g) + math.cos(dec) * math.cos(dec_g) * math.cos(ra - ra_g)
    sin_b = max(-1.0, min(1.0, sin_b))
    b = math.asin(sin_b)
    y = math.cos(dec) * math.sin(ra - ra_g)
    x = math.sin(dec) * math.cos(dec_g) - math.cos(dec) * math.sin(dec_g) * math.cos(ra - ra_g)
    l = (l_ncp - math.atan2(y, x)) % (2.0 * math.pi)
    return math.degrees(l), math.degrees(b)


def multiband_ls_power(t: np.ndarray, y_norm: np.ndarray, b: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Fast vectorized multi-band Lomb-Scargle weighted power spectrum (pure NumPy)."""
    n_f = len(freqs)
    num = np.zeros(n_f, dtype=np.float64)
    den = 0.0
    for band_id in np.unique(b):
        m = b == band_id
        nb = int(m.sum())
        if nb < 4:
            continue
        tb = t[m] - float(t[m].min())
        yb = y_norm[m] - float(np.mean(y_norm[m]))
        yy = float(np.dot(yb, yb))
        if yy < 1e-9:
            continue
        # phase matrix: (n_f, nb)
        ang = (2.0 * math.pi) * np.outer(freqs, tb)
        cs = np.cos(ang)
        sn = np.sin(ang)
        yc = cs @ yb
        ys = sn @ yb
        cc = np.sum(cs * cs, axis=1) + 1e-6
        ss = np.sum(sn * sn, axis=1) + 1e-6
        # Classic floating-mean approximation (fast, bounded in [0, 1])
        p_b = np.clip((yc * yc / cc + ys * ys / ss) / yy, 0.0, 1.0)
        w = float(nb)
        num += w * p_b
        den += w
    if den <= 0.0:
        # Pool all bands together if no single band has >=4 points
        if len(t) >= 5:
            t0 = t - float(t.min())
            yn = y_norm - float(np.mean(y_norm))
            yy = float(np.dot(yn, yn))
            if yy > 1e-9:
                ang = (2.0 * math.pi) * np.outer(freqs, t0)
                cs, sn = np.cos(ang), np.sin(ang)
                yc, ys = cs @ yn, sn @ yn
                cc = np.sum(cs * cs, axis=1) + 1e-6
                ss = np.sum(sn * sn, axis=1) + 1e-6
                return np.clip((yc * yc / cc + ys * ys / ss) / yy, 0.0, 1.0)
        return np.zeros(n_f, dtype=np.float64)
    return num / den


def extract_v9_discrim(
    t: np.ndarray,
    f: np.ndarray,
    snr: np.ndarray,
    b: np.ndarray,
    ra_deg: float,
    dec_deg: float,
    ext_med: float = 0.0,
    fp_pts: list | None = None,
    freqs: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 34-D pure-physics v9 discrimination vector for one object."""
    out = np.zeros(34, dtype=np.float32)

    # --- Block 1: Galactic geometry (3 features) ---
    l_deg, b_deg = eq_to_gal_lb(ra_deg, dec_deg)
    abs_b = abs(b_deg)
    sin_abs_b = math.sin(math.radians(abs_b))
    cos_gc = math.cos(math.radians(b_deg)) * math.cos(math.radians(l_deg))
    plane_prox = math.exp(-abs_b / 15.0)
    out[0] = sin_abs_b
    out[1] = cos_gc
    out[2] = plane_prox

    if len(t) < 2:
        return out

    ord_ = np.argsort(t)
    t = t[ord_].astype(np.float64)
    f = f[ord_].astype(np.float64)
    snr = snr[ord_].astype(np.float64)
    b = b[ord_].astype(np.int32)

    # Normalize flux per band for periodicity & shape analysis
    med_all = float(np.median(f))
    mad_all = max(float(1.4826 * np.median(np.abs(f - med_all))), 1e-3)
    y_norm = np.zeros_like(f)
    band_amp = {}
    band_mad = {}
    for bid in np.unique(b):
        m = b == bid
        fb = f[m]
        mb = float(np.median(fb))
        sdb = max(float(1.4826 * np.median(np.abs(fb - mb))), mad_all * 0.25, 1e-3)
        y_norm[m] = np.clip((fb - mb) / sdb, -8.0, 8.0)
        if m.sum() >= 2:
            band_amp[int(bid)] = float(np.percentile(fb, 95) - np.percentile(fb, 5))
            band_mad[int(bid)] = sdb

    # --- Block 2: EB <-> RRL Periodicity, Phase Shape & Chromaticity (15 features: indices 3..17) ---
    if freqs is None:
        freqs = np.geomspace(0.1, 12.5, 480)

    ls_p = multiband_ls_power(t, y_norm, b, freqs) if len(t) >= 5 else np.zeros(len(freqs))
    best_i = int(np.argmax(ls_p))
    best_pwr = float(ls_p[best_i])
    f_best = float(freqs[best_i])
    p_best = 1.0 / max(f_best, 1e-3)

    # Refine harmonics: P(2f)/P(f) and P(0.5f)/P(f)
    harm_freqs = np.array([f_best, min(2.0 * f_best, 25.0), max(0.5 * f_best, 0.05)], dtype=np.float64)
    hp = multiband_ls_power(t, y_norm, b, harm_freqs) if len(t) >= 5 else np.zeros(3)
    p_2f_ratio = float(hp[1] / (hp[0] + 1e-3)) if hp[0] > 0.05 else 0.0
    p_half_f_ratio = float(hp[2] / (hp[0] + 1e-3)) if hp[0] > 0.05 else 0.0

    # Phase-folded morphology at P_best & 2*P_best
    t0 = float(t[0])
    phi1 = ((t - t0) / p_best) % 1.0
    phi2 = ((t - t0) / (2.0 * p_best)) % 1.0
    # 8-bin phase curve at P_best for rise fraction
    bins = np.floor(phi1 * 8.0).astype(int) % 8
    bmeans = np.array([float(np.median(y_norm[bins == k])) if np.any(bins == k) else np.nan for k in range(8)])
    valid_b = np.isfinite(bmeans)
    if valid_b.sum() >= 4:
        # Interpolate empty bins circularly
        if not np.all(valid_b):
            idx_v = np.where(valid_b)[0]
            for k in range(8):
                if not valid_b[k]:
                    d = np.minimum((idx_v - k) % 8, (k - idx_v) % 8)
                    bmeans[k] = bmeans[idx_v[int(np.argmin(d))]]
        k_min = int(np.argmin(bmeans))
        k_max = int(np.argmax(bmeans))
        rise_frac = float(((k_max - k_min) % 8) / 8.0)
    else:
        rise_frac = 0.5

    # Even vs odd dip depth at 2*P_best (primary vs secondary eclipse!)
    m_h1 = phi2 < 0.5
    m_h2 = ~m_h1
    yn_ptp = max(float(np.percentile(y_norm, 95) - np.percentile(y_norm, 5)), 1e-3)
    if m_h1.sum() >= 2 and m_h2.sum() >= 2:
        min1 = float(np.percentile(y_norm[m_h1], 10))
        min2 = float(np.percentile(y_norm[m_h2], 10))
        even_odd_dip = abs(min1 - min2) / yn_ptp
    else:
        even_odd_dip = 0.0

    # Standardized flux skewness & tail balance (EB has negative skew + deep lower tail + flat upper plateau!)
    y_c = y_norm - float(np.mean(y_norm))
    y_sd = max(float(np.std(y_c)), 1e-3)
    skew = float(np.mean((y_c / y_sd) ** 3))
    q05, q50, q85, q95 = np.percentile(y_norm, [5, 50, 85, 95])
    lower_tail = float((q50 - q05) / (q95 - q05 + 1e-3))
    upper_flat_frac = float(np.mean(np.abs(y_norm - q85) <= 0.25 * yn_ptp))
    neg_dip_frac = float(np.mean(y_norm < q85 - 0.55 * yn_ptp))

    # Chromatic amplitude ratios (RRL: amp_g >> amp_i; EB: amp_g ~ amp_i!)
    has_gr_amp = 1.0 if (1 in band_amp and 2 in band_amp) else 0.0
    has_gi_amp = 1.0 if (1 in band_amp and 3 in band_amp) else 0.0
    amp_g_r = math.log((band_amp[1] + mad_all * 0.5) / (band_amp[2] + mad_all * 0.5)) if has_gr_amp > 0.5 else 0.0
    amp_g_i = math.log((band_amp[1] + mad_all * 0.5) / (band_amp[3] + mad_all * 0.5)) if has_gi_amp > 0.5 else 0.0

    # Instantaneous multi-band color-brightness correlation (RRL is bluer at peak!)
    # Match near-simultaneous g (1) and r/i (2,3) pairs within 0.25d
    m_g = b == 1
    m_ri = (b == 2) | (b == 3)
    col_corr = 0.0
    if m_g.sum() >= 3 and m_ri.sum() >= 3:
        tg, yg = t[m_g], y_norm[m_g]
        tri, yri = t[m_ri], y_norm[m_ri]
        diffs = np.abs(tg[:, None] - tri[None, :])
        j_near = np.argmin(diffs, axis=1)
        ok_p = diffs[np.arange(len(tg)), j_near] < 0.35
        if ok_p.sum() >= 3:
            pg = yg[ok_p]
            pri = yri[j_near[ok_p]]
            diff_c = pg - pri
            avg_b = 0.5 * (pg + pri)
            if np.std(diff_c) > 1e-4 and np.std(avg_b) > 1e-4:
                col_corr = float(np.corrcoef(diff_c, avg_b)[0, 1])

    # Stetson-J proxy across consecutive observations within 1.0d
    stetson_j = 0.0
    if len(t) >= 4:
        dt_s = np.diff(t)
        ok_s = dt_s < 1.5
        if np.any(ok_s):
            prod = y_norm[:-1][ok_s] * y_norm[1:][ok_s]
            stetson_j = float(np.mean(np.sign(prod) * np.sqrt(np.abs(prod))))

    in_rrl_win = 1.0 if (0.25 <= p_best <= 0.95 and best_pwr >= 0.30) else 0.0
    out[3:18] = np.clip([
        best_pwr,
        math.log10(max(p_best, 0.05)),
        in_rrl_win,
        p_2f_ratio,
        p_half_f_ratio,
        rise_frac,
        even_odd_dip,
        skew,
        lower_tail,
        upper_flat_frac,
        neg_dip_frac,
        has_gr_amp,
        amp_g_r,
        amp_g_i,
        col_corr,
    ], -6.0, 6.0)
    out[18] = float(np.clip(stetson_j, -6.0, 6.0))

    # --- Block 3: CV <-> SN & SNIa <-> SNII/SNIbc Color, Timescale & Outburst Physics (15 features: 19..33) ---
    i_pk = int(np.argmax(f))
    t_pk = float(t[i_pk])
    f_pk = float(f[i_pk])

    def _band_flux_in_win(bid_mask, t_lo, t_hi):
        mm = bid_mask & (t >= t_lo) & (t <= t_hi) & (f > 0.0)
        if not np.any(mm):
            return None
        return float(np.median(f[mm]))

    # Peak colors within +-5d of t_pk
    fg_pk = _band_flux_in_win(b == 1, t_pk - 5.0, t_pk + 5.0)
    fr_pk = _band_flux_in_win(b == 2, t_pk - 5.0, t_pk + 5.0)
    fi_pk = _band_flux_in_win(b == 3, t_pk - 5.0, t_pk + 5.0)
    fz_pk = _band_flux_in_win(b == 4, t_pk - 5.0, t_pk + 5.0)
    fu_pk = _band_flux_in_win(b == 0, t_pk - 5.0, t_pk + 5.0)

    has_gr = 1.0 if (fg_pk and fr_pk) else 0.0
    pk_gr = float(-2.5 * math.log10(fg_pk / fr_pk)) if has_gr > 0.5 else 0.0
    pk_ri = float(-2.5 * math.log10(fr_pk / fi_pk)) if (fr_pk and fi_pk) else 0.0
    pk_iz = float(-2.5 * math.log10(fi_pk / fz_pk)) if (fi_pk and fz_pk) else 0.0
    pk_ug = float(-2.5 * math.log10(fu_pk / fg_pk)) if (fu_pk and fg_pk) else 0.0

    # Post-peak color evolution d(g-r)/dt (early [-5,+5] vs late [+5,+35] around peak)
    fg_late = _band_flux_in_win(b == 1, t_pk + 5.0, t_pk + 40.0)
    fr_late = _band_flux_in_win(b == 2, t_pk + 5.0, t_pk + 40.0)
    if has_gr > 0.5 and fg_late and fr_late:
        late_gr = float(-2.5 * math.log10(fg_late / fr_late))
        color_reddening = late_gr - pk_gr
    else:
        color_reddening = 0.0

    # Max rise & fade rates (asinh-flux per day, captures ultra-fast CV outbursts vs slower SNe!)
    af = np.arcsinh(f / 10.0)
    dt = np.diff(t)
    daf = np.diff(af)
    ok_dt = dt >= 0.08
    if np.any(ok_dt):
        rates = daf[ok_dt] / dt[ok_dt]
        max_rise_rate = float(np.max(rates))
        max_fade_rate = float(np.min(rates))
    else:
        max_rise_rate = max_fade_rate = 0.0

    # Post-peak linear slope in r vs i/z (SNIa NIR secondary bump vs SNII-P flat plateau vs fast CV!)
    def _post_slope(mask_b):
        mm = mask_b & (t >= t_pk) & (t <= t_pk + 50.0)
        if mm.sum() < 2:
            return None
        tt = t[mm] - t_pk
        if float(tt.max() - tt.min()) < 1.5:
            return None
        yy = af[mm]
        xm = tt - tt.mean()
        return float(np.dot(xm, yy - yy.mean()) / (np.dot(xm, xm) + 1e-6))

    sl_r = _post_slope(b == 2)
    sl_iz = _post_slope((b == 3) | (b == 4))
    sl_g = _post_slope(b == 1)
    if sl_r is None:
        sl_r = sl_g if sl_g is not None else 0.0
    if sl_iz is None:
        sl_iz = sl_r
    iz_minus_r_slope = sl_iz - sl_r

    # Duration above 50% of peak flux & rise-to-total ratio
    thr50 = med_all + 0.5 * max(f_pk - med_all, mad_all)
    above50 = t[f >= thr50]
    dur50 = float(above50.max() - above50.min()) if len(above50) >= 2 else 0.0
    t_rise_half = float(t_pk - above50.min()) if len(above50) >= 1 else 0.0
    t_fall_half = float(above50.max() - t_pk) if len(above50) >= 1 else 0.0
    rise_fall_asym = math.log((t_fall_half + 1.0) / (t_rise_half + 1.0))

    # Distinct outbursts (>3.5 sigma separated by >12d with low dip between)
    hi_t = t[snr > 3.5]
    n_outbursts = 0
    if len(hi_t) > 0:
        n_outbursts = 1
        last_peak_t = float(hi_t[0])
        for ti in hi_t[1:]:
            if float(ti) - last_peak_t > 12.0:
                between = snr[(t > last_peak_t) & (t < float(ti))]
                if len(between) == 0 or float(np.min(between)) < 1.5:
                    n_outbursts += 1
                    last_peak_t = float(ti)

    # Positive-only detection purity & Galactic-plane x point-source interaction
    sig_m = np.abs(snr) > 3.0
    pos_purity = float(np.mean(snr[sig_m] > 3.0)) if np.any(sig_m) else 0.5
    cv_prior_interact = plane_prox * max(0.0, 1.0 - float(ext_med)) * pos_purity

    out[19:34] = np.clip([
        has_gr,
        pk_gr,
        pk_ri,
        pk_iz,
        pk_ug,
        color_reddening,
        math.asinh(max_rise_rate * 2.0),
        math.asinh(max_fade_rate * 2.0),
        sl_r * 10.0,
        sl_iz * 10.0,
        iz_minus_r_slope * 10.0,
        math.log1p(max(dur50, 0.0)),
        rise_fall_asym,
        math.log1p(float(n_outbursts)),
        cv_prior_interact,
    ], -6.0, 6.0)
    return out


def main():
    t0 = time.time()
    corpus = np.load("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz", allow_pickle=True)
    dia_map = json.loads(Path("tmp/lsst_v5_cutouts/fink_dia_phys_2515.json").read_text())
    oids = [str(o) for o in corpus["oids"]]
    n = len(oids)
    obs, times, bands, valid = corpus["obs_feats"], corpus["times"], corpus["bands"], corpus["valid"].astype(bool)

    # Recover exact (ra, dec) for all 2,515 objects
    coords = {}
    for dbp in ["tmp/lsst_v21_finetune/lsst_broker_live_latest.db", "tmp/lsst_v21_finetune/lsst_broker_live.db"]:
        if Path(dbp).exists():
            con = sqlite3.connect(dbp)
            for oid, ra, dec in con.execute("SELECT dia_object_id, ra_deg, dec_deg FROM lsst_alerts WHERE ra_deg IS NOT NULL"):
                coords[str(oid)] = (float(ra), float(dec))
            con.close()
    p_j = Path("tmp/lsst_v21_finetune/antares_fetched_labeled.jsonl")
    if p_j.exists():
        for line in p_j.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            oid = str(d.get("dia_object_id") or d.get("oid") or "")
            ra = d.get("ra_deg") if d.get("ra_deg") is not None else d.get("ra")
            dec = d.get("dec_deg") if d.get("dec_deg") is not None else d.get("dec")
            if oid and ra is not None and dec is not None and oid not in coords:
                coords[oid] = (float(ra), float(dec))

    assert sum(1 for o in oids if o in coords) == n, "Missing coords!"

    freqs = np.geomspace(0.1, 12.5, 480)
    feats = np.zeros((n, 34), dtype=np.float32)
    for i, o in enumerate(oids):
        m = valid[i]
        if not np.any(m):
            continue
        f = 10.0 * np.sinh(np.clip(obs[i, m, 0].astype(np.float64), -12, 12))
        snr = 3.0 * np.sinh(np.clip(obs[i, m, 2].astype(np.float64), -10, 10))
        t = times[i, m].astype(np.float64)
        b = bands[i, m].astype(np.int32)
        ra, dec = coords[o]
        ext_med = float((dia_map.get(o) or {}).get("ext_med") or 0.0)
        feats[i] = extract_v9_discrim(t, f, snr, b, ra, dec, ext_med=ext_med, freqs=freqs)

    assert np.all(np.isfinite(feats)), "Non-finite values in v9 discrim features!"
    out_p = Path("tmp/lsst_v5_cutouts/v9_discrim_phys_2515.npz")
    np.savez_compressed(
        out_p,
        oids=np.array(oids),
        feats=feats,
        ra=np.array([coords[o][0] for o in oids], dtype=np.float64),
        dec=np.array([coords[o][1] for o in oids], dtype=np.float64),
    )

    # Sanity-check class medians on TRAIN split ONLY (zero test peeking!)
    y = corpus["labels"].astype(int)
    tr = corpus["splits"] == "train"
    print(f"Saved {out_p} shape={feats.shape} in {time.time()-t0:.1f}s")
    # Class indices: 0=SNIa, 4=SNII, 7=Dwarf-Nova, 16=RRL, 18=EB, 19=AGN
    for cname, cid in [("SNIa", 0), ("SNII", 4), ("Dwarf-Nova", 7), ("RRL", 16), ("EB", 18), ("AGN", 19)]:
        sel = tr & (y == cid)
        if not np.any(sel):
            continue
        sub = feats[sel]
        print(
            f"  TRAIN {cname:10s} (n={int(sel.sum()):3d}): "
            f"sin|b|={np.median(sub[:,0]):.2f} LS_pwr={np.median(sub[:,3]):.2f} "
            f"P={10**np.median(sub[:,4]):.2f}d skew={np.median(sub[:,10]):+.2f} "
            f"upFlat={np.median(sub[:,12]):.2f} g/i={np.median(sub[:,16]):+.2f} "
            f"g-r_pk={np.median(sub[:,20]):+.2f} d(g-r)={np.median(sub[:,24]):+.2f} "
            f"cvInt={np.median(sub[:,33]):.2f}"
        )


if __name__ == "__main__":
    main()
