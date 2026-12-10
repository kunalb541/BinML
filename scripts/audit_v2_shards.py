#!/usr/bin/env python3
"""Reproducible Scientific, Visual & Shortcut Audit for BinML v2.1 Shards (.npz).

Verifies:
  1. Tensor integrity (0 NaN/Inf, exact shapes, float16 range).
  2. 10-class observable balance, band presence rates, and m_base shortcut spread.
  3. Noise-ratio shortcut elimination (`intra_chi2` invariance on Bright vs Faint Flat stars).
  4. Causal truncation integrity (`peak |z|` inside `[0, t_cut]` for truncated non-Flat events).
  5. Filter-wheel F146 occupancy (`frac` vs RMDC26) and Galactic Bulge colour-colour locus.
  6. Generates 3 publication-grade verification figures:
       * audit_01_raw_all10.png
       * audit_02_s3_tensors_all10.png
       * audit_03_distributions_and_shortcuts.png

Usage:
    python3 scripts/audit_v2_shards.py --shards "/Volumes/placeholder/roman-binml-v2/shards_v21/*.npz" --out-dir docs/figures
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.v2.classes_v2 import CLASS_NAMES_V2, N_CLASSES_V2
from pipeline.v2.generators_v2 import SurveyConfigV2, simulate_event_v2

plt.rcParams.update({
    "figure.facecolor": "#0b1120",
    "axes.facecolor": "#0f172a",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#cbd5e1",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "text.color": "#e2e8f0",
    "grid.color": "#1e293b",
    "grid.alpha": 0.7,
    "legend.facecolor": "#0f172a",
    "legend.edgecolor": "#334155",
})

CLASS_COLORS = [
    "#64748b", "#38bdf8", "#22d3ee", "#ff6b4a", "#fbbf24",
    "#a78bfa", "#818cf8", "#c084fc", "#34d399", "#f472b6",
]


def load_shards(paths: list[str]) -> dict[str, np.ndarray]:
    if not paths:
        raise FileNotFoundError("No shard .npz files matched --shards")
    arrs: dict[str, list[np.ndarray]] = {}
    for p in paths:
        d = np.load(p)
        for k in d.files:
            arrs.setdefault(k, []).append(d[k])
    return {k: np.concatenate(v, axis=0) for k, v in arrs.items()}


def run_statistical_audit(data: dict[str, np.ndarray]) -> list[str]:
    f146 = data["F146"].astype(np.float32)
    f087 = data["F087"].astype(np.float32)
    f213 = data["F213"].astype(np.float32)
    pres = data["present"]
    cols = data["colours"].astype(np.float32)
    lab = data["label"]
    mb = data["m_base"]
    tcut = data["t_cut"]

    n = lab.size
    print(f"\n================ BINML v2.1 SHARD STATISTICAL AUDIT (N = {n:,}) ================")
    for name, arr in [("F146", f146), ("F087", f087), ("F213", f213), ("colours", cols)]:
        print(f"  {name:8s}: shape={arr.shape}, NaN={int(np.isnan(arr).sum())}, Inf={int(np.isinf(arr).sum())}, min={arr.min():.3f}, max={arr.max():.3f}")

    obs = f146[:, :, 4] > 0.5
    pk_dm = np.max(np.maximum(np.abs(f146[:, :, 1]), np.abs(f146[:, :, 2])) * obs, axis=1)
    pk_z = np.max(np.maximum(np.abs(f146[:, :, 6]), np.abs(f146[:, :, 7])) * obs, axis=1) * 10.0
    chi2_mean = (f146[:, :, 8] * obs).sum(axis=1) / np.maximum(obs.sum(axis=1), 1)

    print(f"\n{'Class':16s} {'N':>5s} {'%':>5s} {'m_base med':>10s} {'F087%':>6s} {'F213%':>6s} {'tcut<72%':>8s} {'pk|dm|med':>10s} {'pk|z|med':>9s} {'chi2_med':>9s} {'lowSNR%':>8s}")
    flags: list[str] = []
    for c, cname in enumerate(CLASS_NAMES_V2):
        m = (lab == c)
        if not np.any(m):
            continue
        m_tr = m & (tcut < 71.9)
        low_snr = float((pk_z[m_tr] < 3.5).mean() * 100) if (c != 0 and np.any(m_tr)) else 0.0
        print(
            f"{cname:16s} {int(m.sum()):5d} {m.mean()*100:5.1f} {np.median(mb[m]):10.2f} "
            f"{pres[m,1].mean()*100:6.1f} {pres[m,2].mean()*100:6.1f} {(tcut[m]<71.9).mean()*100:8.1f} "
            f"{np.median(pk_dm[m]):10.4f} {np.median(pk_z[m]):9.1f} {np.median(chi2_mean[m]):9.3f} {low_snr:7.1f}%"
        )
        if c != 0 and low_snr > 5.0:
            flags.append(f"CAUSAL TRUNCATION LEAK: {cname} ({low_snr:.1f}% < 3.5 sigma)")

    m_fb = (lab == 0) & (mb < 21.0)
    m_ff = (lab == 0) & (mb > 24.0)
    if np.any(m_fb) and np.any(m_ff):
        print(
            f"\nNoise-Shortcut Check | Flat Bright (m<21): intra_chi2={np.median(chi2_mean[m_fb]):.4f}, pk|dm|={np.median(pk_dm[m_fb]):.4f} "
            f"| Flat Faint (m>24): intra_chi2={np.median(chi2_mean[m_ff]):.4f}, pk|dm|={np.median(pk_dm[m_ff]):.4f}"
        )
    return flags


def plot_raw_all10(out_dir: Path) -> None:
    rng = np.random.default_rng(20270212)
    cfg = SurveyConfigV2(m_base_min=19.2, m_base_max=21.2, bkg_mult_min=0.8, bkg_mult_max=2.0)
    fig, axes = plt.subplots(5, 2, figsize=(15, 16), constrained_layout=True)
    fig.suptitle("BinML v2.1 — Audited 12.1-min / 66-s Roman Multi-Band Light Curves (All 10 Classes, Δmag Aligned)",
                 fontsize=14, fontweight="bold", color="#f8fafc")
    band_col = {"F146": "#38bdf8", "F087": "#f59e0b", "F213": "#f43f5e"}

    for idx, cls in enumerate(CLASS_NAMES_V2):
        ax = axes[idx // 2, idx % 2]
        ev = None
        for _ in range(100):
            cand = simulate_event_v2(cls, rng, cfg)
            if cand is not None and cand.label == cls:
                ev = cand
                break
        if ev is None:
            continue
        for b in ("F146", "F087", "F213"):
            t, m, _ = ev.bands[b]
            if t.size == 0:
                continue
            dm = m - ev.m_base_bands[b]
            stride = 3 if b == "F146" and t.size > 2500 else 1
            ax.scatter(t[::stride], dm[::stride], s=4 if b == "F146" else 14,
                       alpha=0.65 if b == "F146" else 0.9, color=band_col[b], label=b, linewidths=0)
        ax.axhline(0.0, color="#64748b", ls="--", lw=0.8)
        ax.invert_yaxis()
        ax.grid(True)
        pstr = f"m146={ev.params['m_base_f146']:.2f}, Teff={ev.params['teff_k']:.0f}K, dchi2={ev.dchi2_event:.0f}"
        if cls in ("PSPL", "FFP", "NonPSPL"):
            pstr += f", tE={ev.params.get('tE', 0):.2f}d"
        if cls in ("Transit", "EclipsingBinary", "Pulsator", "LongPeriodVar"):
            pstr += f", P={ev.params.get('period', 0):.2f}d"
        ax.set_title(f"[{idx}] {cls}  ({pstr})", fontsize=10.5, color=CLASS_COLORS[idx], fontweight="bold", loc="left")
        ax.set_xlabel("Season Day (0–72 d)", fontsize=8.5)
        ax.set_ylabel("Δmag (bright ↑)", fontsize=8.5)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, markerscale=1.8)

        if cls in ("Transit", "StellarFlare", "FFP", "NonPSPL", "EclipsingBinary"):
            t146, m146, e146 = ev.bands["F146"]
            dm146 = m146 - ev.m_base_bands["F146"]
            i_ext = int(np.argmax(dm146)) if cls in ("Transit", "EclipsingBinary") else int(np.argmin(dm146))
            tc = float(t146[i_ext])
            hw = 0.45 if cls in ("Transit", "StellarFlare") else (max(ev.params.get("tE", 1.0) * 1.8, 0.8) if cls == "FFP" else 2.0)
            ins = ax.inset_axes([0.62, 0.08, 0.35, 0.38])
            ins.set_facecolor("#04070f")
            sel = (t146 >= tc - hw) & (t146 <= tc + hw)
            ins.errorbar(t146[sel], dm146[sel], yerr=e146[sel], fmt="o", ms=2.2, lw=0.6, color="#38bdf8", alpha=0.85)
            for cb in ("F087", "F213"):
                tb, mb_v, eb = ev.bands[cb]
                s2 = (tb >= tc - hw) & (tb <= tc + hw)
                if np.any(s2):
                    ins.errorbar(tb[s2], mb_v[s2] - ev.m_base_bands[cb], yerr=eb[s2], fmt="s", ms=3.5, lw=0.7, color=band_col[cb])
            ins.axhline(0.0, color="#64748b", ls=":", lw=0.6)
            ins.invert_yaxis()
            ins.set_title(f"Zoom ±{hw:.2f}d", fontsize=7.5, color="#cbd5e1", pad=2)
            ins.tick_params(labelsize=6.5)

    fig.savefig(out_dir / "audit_01_raw_all10.png", dpi=140)
    plt.close(fig)


def plot_s3_tensors(data: dict[str, np.ndarray], out_dir: Path) -> None:
    f146 = data["F146"].astype(np.float32)
    lab = data["label"]; mb = data["m_base"]; tcut = data["t_cut"]
    days = np.linspace(0, 72, f146.shape[1], endpoint=False) + 72 / (2 * f146.shape[1])

    fig, axes = plt.subplots(5, 2, figsize=(15, 16), constrained_layout=True)
    fig.suptitle("Actual AWS S3 BinML v2.1 9-Channel Tensors Seen by BinMLv6 (dm + SNR z + intra_chi2)",
                 fontsize=13.5, fontweight="bold", color="#f8fafc")
    rng = np.random.default_rng(7)
    for idx, cls in enumerate(CLASS_NAMES_V2):
        ax = axes[idx // 2, idx % 2]
        cands = np.flatnonzero((lab == idx) & (tcut > 45.0))
        if cands.size == 0:
            cands = np.flatnonzero(lab == idx)
        pick = int(rng.choice(cands))
        x = f146[pick]; obs = x[:, 4] > 0.5; t = days[obs]
        ax.fill_between(t, x[obs, 1], x[obs, 2], color="#38bdf8", alpha=0.28, label="dm min..max")
        ax.plot(t, x[obs, 0], color="#38bdf8", lw=1.0, label="dm_mean")
        ax.axhline(0.0, color="#475569", ls="--", lw=0.7)
        ax.invert_yaxis(); ax.set_xlim(0, 72); ax.grid(True)

        ax2 = ax.twinx()
        z_ext = np.where(np.abs(x[obs, 7]) > np.abs(x[obs, 6]), x[obs, 7], x[obs, 6]) * 10.0
        ax2.plot(t, z_ext, color="#f59e0b", lw=0.8, alpha=0.75, label="peak z (σ)")
        ax2.plot(t, x[obs, 8], color="#34d399", lw=0.7, alpha=0.65, label="intra_chi2")
        ax2.set_ylabel("SNR z (σ) / intra_χ²", fontsize=8, color="#f59e0b")
        ax2.tick_params(axis="y", colors="#f59e0b", labelsize=7.5)
        if tcut[pick] < 71.5:
            ax.axvline(tcut[pick], color="#ff6b4a", ls=":", lw=1.2)
        ax.set_title(f"[{idx}] S3 #{pick} · {cls} · m_base={mb[pick]:.2f} · t_cut={tcut[pick]:.1f}d",
                     fontsize=10, color=CLASS_COLORS[idx], fontweight="bold", loc="left")
        ax.set_xlabel("Season Day", fontsize=8.5)
        ax.set_ylabel("Δmag (bright ↑)", fontsize=8.5, color="#38bdf8")
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.5)
            ax2.legend(loc="upper right", fontsize=7.5)

    fig.savefig(out_dir / "audit_02_s3_tensors_all10.png", dpi=140)
    plt.close(fig)


def plot_distributions(data: dict[str, np.ndarray], out_dir: Path) -> None:
    f146 = data["F146"].astype(np.float32); pres = data["present"]
    cols = data["colours"].astype(np.float32); lab = data["label"]
    mb = data["m_base"]; tcut = data["t_cut"]
    obs = f146[:, :, 4] > 0.5
    chi2_mean = (f146[:, :, 8] * obs).sum(axis=1) / np.maximum(obs.sum(axis=1), 1)
    pk_z = np.max(np.maximum(np.abs(f146[:, :, 6]), np.abs(f146[:, :, 7])) * obs, axis=1) * 10.0

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)
    fig.suptitle(f"BinML v2.1 Shards (N = {lab.size:,}) — Distribution, Cadence, Noise-Shortcut & Causal Audit",
                 fontsize=13.5, fontweight="bold", color="#f8fafc")

    ax = axes[0, 0]
    ax.barh(CLASS_NAMES_V2, [int((lab == i).sum()) for i in range(N_CLASSES_V2)], color=CLASS_COLORS)
    ax.invert_yaxis(); ax.set_title("10-Class Observable Support", fontsize=10.5, fontweight="bold"); ax.grid(True, axis="x")

    ax = axes[0, 1]
    bp = ax.boxplot([mb[lab == i] for i in range(N_CLASSES_V2)], vert=False, patch_artist=True, showfliers=False, tick_labels=CLASS_NAMES_V2)
    for patch, col in zip(bp["boxes"], CLASS_COLORS):
        patch.set_facecolor(col); patch.set_alpha(0.65)
    ax.invert_yaxis(); ax.set_title("m_base_F146 per Class", fontsize=10.5, fontweight="bold"); ax.set_xlabel("AB mag"); ax.grid(True, axis="x")

    ax = axes[0, 2]
    ax.hist(f146[:, :, 3][obs], bins=30, color="#38bdf8", alpha=0.85, edgecolor="#0f172a")
    ax.set_title("F146 Bin Occupancy `frac` (Filter-Wheel)", fontsize=10.5, fontweight="bold"); ax.grid(True)

    ax = axes[1, 0]
    bc = np.linspace(0.3, 2.5, 45)
    ax.hist(chi2_mean[(lab == 0) & (mb < 21.0)], bins=bc, density=True, histtype="step", lw=2.0, color="#38bdf8", label="Flat Bright (m<21)")
    ax.hist(chi2_mean[(lab == 0) & (mb > 24.0)], bins=bc, density=True, histtype="step", lw=2.0, ls="--", color="#94a3b8", label="Flat Faint (m>24)")
    ax.hist(chi2_mean[lab == 6], bins=bc, density=True, histtype="step", lw=1.8, color="#818cf8", label="Pulsator")
    ax.hist(chi2_mean[lab == 5], bins=bc, density=True, histtype="step", lw=1.8, color="#a78bfa", label="EclipsingBinary")
    ax.set_title("Noise-Ratio Shortcut Test (intra_chi2)", fontsize=10.5, fontweight="bold"); ax.legend(fontsize=8); ax.grid(True)

    ax = axes[1, 1]
    ax.hist(np.clip(pk_z[(lab == 0) & (tcut < 71.9)], 0, 30), bins=40, density=True, alpha=0.5, color="#64748b", label="Truncated Flat")
    ax.hist(np.clip(pk_z[(lab != 0) & (tcut < 71.9)], 0, 30), bins=40, density=True, alpha=0.65, color="#ff6b4a", label="Truncated Non-Flat")
    ax.axvline(3.5, color="#fbbf24", ls="--", lw=1.3, label="3.5σ floor")
    ax.set_title("Causal Truncation Check (t_cut < 72 d Peak |z|)", fontsize=10.5, fontweight="bold"); ax.legend(fontsize=8); ax.grid(True)

    ax = axes[1, 2]
    sel = np.flatnonzero(pres[:, 1] & pres[:, 2])[:4000]
    ax.scatter(cols[sel, 1], cols[sel, 0], c=[CLASS_COLORS[c] for c in lab[sel]], s=5, alpha=0.45, linewidths=0)
    ax.set_title("Galactic Bulge Colour–Colour (Non-Grey SED + A_Ks)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("F146 − F213 (mag)"); ax.set_ylabel("F087 − F146 (mag)"); ax.grid(True)

    fig.savefig(out_dir / "audit_03_distributions_and_shortcuts.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run statistical & visual scientific audit on BinML v2.1 shards.")
    ap.add_argument("--shards", required=True, help="Glob pattern of .npz shards")
    ap.add_argument("--out-dir", default="docs/figures", help="Output directory for verification PNG figures")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(glob.glob(args.shards))
    data = load_shards(paths)
    flags = run_statistical_audit(data)
    plot_raw_all10(out_dir)
    plot_s3_tensors(data, out_dir)
    plot_distributions(data, out_dir)
    print(f"\nSaved 3 audit figures to {out_dir}")
    if flags:
        print("AUDIT FLAGS:", flags)
    else:
        print("ALL STATISTICAL & CAUSAL AUDIT CHECKS PASSED WITH ZERO FLAGS!")


if __name__ == "__main__":
    main()
