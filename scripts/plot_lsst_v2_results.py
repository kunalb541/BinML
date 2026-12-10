"""Generate publication-grade diagnostic & zero-shot transfer figures for `BinML-LSST v2` (3-seed ELAsTiCC v2 ensemble).

Reads:
  - `results/lsst_v2/lsst_v2_ens3_eval.json` (all 5 benchmarks: 154,936 ELAsTiCC v2 test,
    causal horizons, metadata & Year-1 Rubin stress tests, zero-shot PLAsTiCC + unseen Mira OOD,
    and zero-shot 1-band Zenodo-ML `uLens-Single` vs `uLens-Binary`).

Writes:
  - `docs/figures/lsst_v2_ens3_overview.png` (2x2 overview)
  - `docs/figures/lsst_v2_external_transfer.png` (1x2 external transfer & OOD)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_JSON = ROOT / "results/lsst_v2/lsst_v2_ens3_eval.json"
FIG_DIR = ROOT / "docs/figures"

GROUP_ORDER = [
    ("SN-like", ["SNIa", "SNIa-91bg", "SNIax", "SNIbc", "SNII"]),
    ("Fast / uLens", ["KN", "M-dwarf", "Dwarf-Nova", "uLens-Single", "uLens-Binary"]),
    ("Long Exotic", ["SLSN-I", "TDE", "ILOT", "CART", "PISN"]),
    ("Periodic", ["Cepheid", "RRL", "Delta-Scuti", "EB"]),
    ("AGN", ["AGN"]),
]
FLAT_ORDER = [c for _, grp in GROUP_ORDER for c in grp]


def plot_v2_overview(rep: dict, out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.4), dpi=180)

    sky = rep["test_20class_sky"]
    bal = rep["test_20class_balanced"]
    off19 = rep["test_official19_sky"]
    b5 = rep["test_broad5_sky"]
    t2 = rep["test_top2_sky"]

    # --- Panel A: 20-Class Per-Class F1 (Rubin-Sky vs Balanced) ---
    ax = axes[0, 0]
    y_pos = np.arange(len(FLAT_ORDER))
    f1_sky = [sky["per_class"][c]["f1"] for c in FLAT_ORDER]
    f1_bal = [bal["per_class"][c]["f1"] for c in FLAT_ORDER]
    h = 0.37
    ax.barh(y_pos - h / 2, f1_sky, height=h, color="#1f77b4", label=f"Rubin-Sky Prior (Acc {sky['accuracy']:.2%}, F1 {sky['macro_f1']:.3f})")
    ax.barh(y_pos + h / 2, f1_bal, height=h, color="#ff7f0e", alpha=0.88, label=f"ELAsTiCC Balanced (F1 {bal['macro_f1']:.3f}, LL {bal['balanced_logloss']:.3f})")

    cursor = 0
    for gname, members in GROUP_ORDER[:-1]:
        cursor += len(members)
        ax.axhline(cursor - 0.5, color="#666666", ls="--", lw=0.9, alpha=0.65)
    for i, vs in enumerate(f1_sky):
        ax.text(min(vs + 0.012, 1.02), i - h / 2, f"{vs:.3f}", va="center", fontsize=7.2, color="#124d78")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(FLAT_ORDER, fontsize=8.2)
    ax.set_ylim(len(FLAT_ORDER) - 0.3, -2.1)
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("F1 Score (154,936 Untouched ELAsTiCC v2 Test Objects)")
    ax.set_title("A. 20-Class BinML-LSST v2 Per-Class F1 (Including uLens-Single & uLens-Binary)")
    ax.legend(loc="upper center", fontsize=7.8, ncol=1, framealpha=0.95)

    # --- Panel B: Strict Causal Early-Alert Horizons ---
    ax = axes[0, 1]
    hr = rep["causal_horizons"]
    h_keys = [k for k in ["+1d", "+3d", "+7d", "+14d", "+30d", "+60d", "full"] if k in hr]
    hx = np.arange(len(h_keys))
    acc20 = [hr[k]["sky_acc_20"] for k in h_keys]
    f120 = [hr[k]["sky_macro_f1_20"] for k in h_keys]
    acc5 = [hr[k]["broad5_acc"] for k in h_keys]
    m95 = [hr[k]["maha_id_fpr95"] for k in h_keys]

    ax2 = ax.twinx()
    ax2.grid(False)
    l1 = ax.plot(hx, acc5, "D-", color="#9467bd", lw=2.0, label="5-Broad Accuracy")
    l2 = ax.plot(hx, acc20, "o-", color="#1f77b4", lw=2.3, label="20-Class Rubin-Sky Acc")
    l3 = ax.plot(hx, f120, "s--", color="#2ca02c", lw=2.0, label="20-Class Macro-F1")
    l4 = ax2.plot(hx, m95, "^:", color="#d62728", lw=1.9, label="Maha ID FPR@95 (right)")
    for i, (a5, a20) in enumerate(zip(acc5, acc20)):
        ax.annotate(f"{a20:.1%}", (i, a20), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.3, color="#124d78", fontweight="bold")
        a5_dy = -14 if i == 0 else 7
        ax.annotate(f"{a5:.1%}", (i, a5), textcoords="offset points", xytext=(0, a5_dy), ha="center", fontsize=7.3, color="#5a2d82")
    ax.set_xticks(hx)
    ax.set_xticklabels(h_keys)
    ax.set_ylim(0.32, 1.08)
    ax2.set_ylim(0.0, max(0.68, max(m95) * 1.25))
    ax.set_ylabel("Accuracy / Macro-F1")
    ax2.set_ylabel("Mahalanobis ID FPR@95% (nominal 0.05)", color="#d62728")
    ax.set_xlabel("Strict Causal Horizon After First Trigger (Zero Future Leak)")
    ax.set_title("B. Real-Time Causal Early-Alert Classification Curve")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=7.7, framealpha=0.94)

    # --- Panel C: 20-Class Precision vs Recall + Mondrian 95% & Taxonomy Summary ---
    ax = axes[1, 0]
    c_names = [c for c in FLAT_ORDER if c in sky["per_class"]]
    prec_vals = [sky["per_class"][c]["precision"] for c in c_names]
    rec_vals = [sky["per_class"][c]["recall"] for c in c_names]
    cx = np.arange(len(c_names))
    w_pr = 0.38
    ax.bar(cx - w_pr / 2, prec_vals, color="#4c78a8", alpha=0.90, width=w_pr, label="Precision (Rubin-Sky)")
    ax.bar(cx + w_pr / 2, rec_vals, color="#f58518", alpha=0.88, width=w_pr, label="Recall (Rubin-Sky)")
    ax.set_xticks(cx)
    ax.set_xticklabels(c_names, rotation=48, ha="right", fontsize=7.8)
    ax.set_ylim(0.0, 1.36)
    ax.set_ylabel("Precision / Recall (Untouched Test)")
    ax.set_title("C. 20-Class Precision vs Recall & Calibration Summary (n=154,936)")
    ax.legend(loc="upper left", fontsize=7.6, ncol=1, framealpha=0.94)
    m95_info = sky["mondrian_95"]
    cov_txt = (
        f"Mondrian 95%: Cov {m95_info['overall_coverage']:.4f} | Avg Set {m95_info['avg_set_size']:.2f} | {m95_info['n_inf_quantiles']} +inf\n"
        f"19-Off: {off19['accuracy']:.2%} (F1 {off19['macro_f1']:.3f}) | 5-Broad: {b5['accuracy']:.2%} | 2-Top: {t2['accuracy']:.3%}\n"
        f"Sky ECE: {sky['ece']:.5f} | Maha FPR95/99: {sky['maha_id_fpr95']:.4f}/{sky['maha_id_fpr99']:.4f} | JSD: {rep['epistemic_jsd']['error_to_correct_ratio']:.2f}x"
    )
    ax.text(
        0.99, 0.97, cov_txt, transform=ax.transAxes, ha="right", va="top",
        fontsize=6.9, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#bbbbbb", alpha=0.95),
    )

    # --- Panel D: Metadata Ablations & Year-1 Rubin Commissioning Stress Tests ---
    ax = axes[1, 1]
    ab = rep["ablations_and_year1_stress"]
    stress_order = [
        ("Full 15-D\n(6-band)", sky["accuracy"], sky["macro_f1"], b5["accuracy"], sky["maha_id_fpr95"]),
        ("Live Fink\nParity", ab["live_fink_parity"]["sky_acc_20"], ab["live_fink_parity"]["sky_macro_f1_20"], ab["live_fink_parity"]["broad5_acc"], ab["live_fink_parity"]["maha_id_fpr95"]),
        ("No\nPhoto-z", ab["no_photoz"]["sky_acc_20"], ab["no_photoz"]["sky_macro_f1_20"], ab["no_photoz"]["broad5_acc"], ab["no_photoz"]["maha_id_fpr95"]),
        ("Pure Phot\n(0 Meta)", ab["pure_photometry"]["sky_acc_20"], ab["pure_photometry"]["sky_macro_f1_20"], ab["pure_photometry"]["broad5_acc"], ab["pure_photometry"]["maha_id_fpr95"]),
        ("Yr-1 14d\n3-Band", ab["year1_short_0pre_14d_3band_fink"]["sky_acc_20"], ab["year1_short_0pre_14d_3band_fink"]["sky_macro_f1_20"], ab["year1_short_0pre_14d_3band_fink"]["broad5_acc"], ab["year1_short_0pre_14d_3band_fink"]["maha_id_fpr95"]),
        ("Yr-1 7d\n3-Band", ab["year1_short_0pre_7d_3band_fink"]["sky_acc_20"], ab["year1_short_0pre_7d_3band_fink"]["sky_macro_f1_20"], ab["year1_short_0pre_7d_3band_fink"]["broad5_acc"], ab["year1_short_0pre_7d_3band_fink"]["maha_id_fpr95"]),
        ("1-Band r\n(0 Meta)", ab["single_band_r_only"]["sky_acc_20"], ab["single_band_r_only"]["sky_macro_f1_20"], ab["single_band_r_only"]["broad5_acc"], ab["single_band_r_only"]["maha_id_fpr95"]),
    ]
    sx = np.arange(len(stress_order))
    sw = 0.25
    b_a5 = ax.bar(sx - sw, [r[3] for r in stress_order], width=sw, color="#9467bd", label="5-Broad Acc")
    b_a20 = ax.bar(sx, [r[1] for r in stress_order], width=sw, color="#1f77b4", label="20-Class Sky Acc")
    b_f1 = ax.bar(sx + sw, [r[2] for r in stress_order], width=sw, color="#2ca02c", label="20-Class Macro-F1")
    for i, r in enumerate(stress_order):
        ax.text(i, r[1] + 0.015, f"{r[1]:.1%}", ha="center", fontsize=7.0, color="#124d78", fontweight="bold")
        ax.text(i, 0.03, f"M95:{r[4]:.2f}", ha="center", fontsize=6.6, color="#ffffff", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#333333", edgecolor="none", alpha=0.72))
    ax.set_xticks(sx)
    ax.set_xticklabels([r[0] for r in stress_order], fontsize=7.8)
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Accuracy / Macro-F1")
    ax.set_title("D. Metadata Ablations & Year-1 Rubin Short-Baseline Stress Tests")
    ax.legend(loc="upper right", fontsize=7.8, ncol=3, framealpha=0.93)

    fig.suptitle(
        f"BinML-LSST v2 (3-Seed ELAsTiCC v2 Ensemble, {rep['total_onnx_mb']:.1f} MB ONNX): 20-Class 6-Band ugrizy Benchmark",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_v2_external(rep: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=180)

    # --- Panel A: Zero-Shot PLAsTiCC + Unseen Mira OOD ---
    ax = axes[0]
    pl = rep.get("zero_shot_plasticc_and_mira_ood") or {}
    mira = pl.get("unseen_mira_ood") or {}
    bars_x = np.arange(4)
    vals = [
        float(pl.get("zero_shot_acc", 0.0)),
        float(pl.get("mapped_maha_gt95_rate", 0.0)),
        float(mira.get("maha_roc_auc", 0.0)),
        float(mira.get("mira_maha_gt95_rate", 0.0)),
    ]
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e"]
    lbls = [
        f"PLAsTiCC 13-Class\nZero-Shot Acc\n(n={pl.get('mapped_n', 0):,})",
        "PLAsTiCC Mapped\nMaha > 95% Rate\n(Domain Shift)",
        f"Unseen Mira OOD\nMahalanobis AUROC\n(n={mira.get('n_mira', 0):,})",
        "Unseen Mira\nMaha > 95% Flag\n(Never Trained)",
    ]
    bars = ax.bar(bars_x, vals, width=0.56, color=colors, alpha=0.9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_xticks(bars_x)
    ax.set_xticklabels(lbls, fontsize=8.3)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score / Rate")
    ax.set_title("A. Zero-Shot PLAsTiCC v1 Transfer & Strictly Unseen Mira OOD")
    if mira:
        ax.text(
            0.03, 0.96,
            f"Unseen Mira OOD PR-AUC: {mira.get('maha_pr_auc', 0.0):.4f}\nZero-shot transfer across simulator generations!",
            transform=ax.transAxes, va="top", fontsize=8.0, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.94),
        )

    # --- Panel B: Zero-Shot 1-Band r Zenodo-ML Microlensing ---
    ax = axes[1]
    zen = (rep.get("zero_shot_zenodo_ml") or {}).get("by_class") or {}
    z_bin = (rep.get("zero_shot_zenodo_ml") or {}).get("binary_vs_single_ml") or {}
    z_order = [c for c in ["MicroLIA_ML", "Binary_ML", "MicroLIA_RRLyrae", "Constant", "Boson_Stars", "NFW"] if c in zen]
    zx = np.arange(len(z_order))
    w = 0.27
    p_sng = [zen[c]["mean_p_ulens_single"] for c in z_order]
    p_bin = [zen[c]["mean_p_ulens_binary"] for c in z_order]
    top_ul = [zen[c]["top_ulens_any_rate"] for c in z_order]
    ax.bar(zx - w, p_sng, width=w, color="#1f77b4", label="Mean P(uLens-Single)")
    ax.bar(zx, p_bin, width=w, color="#d62728", label="Mean P(uLens-Binary)")
    ax.bar(zx + w, top_ul, width=w, color="#2ca02c", alpha=0.88, label="Top-1 Any uLens Rate")
    for i in range(len(z_order)):
        ax.text(i - w, p_sng[i] + 0.015, f"{p_sng[i]:.2f}", ha="center", fontsize=7.2, color="#124d78")
        ax.text(i, p_bin[i] + 0.015, f"{p_bin[i]:.2f}", ha="center", fontsize=7.2, color="#a01c1c")
        ax.text(i + w, top_ul[i] + 0.015, f"{top_ul[i]:.2f}", ha="center", fontsize=7.2, color="#1a6e1a")
    ax.set_xticks(zx)
    ax.set_xticklabels([f"{c}\n(n={zen[c]['n']})" for c in z_order], fontsize=7.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Mean Probability / Top-1 Rate (Balanced Prior)")
    ax.set_title("B. Zero-Shot Single-Band r Transfer: Zenodo-ML (Single vs Binary uLens)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.93)
    if z_bin:
        ax.text(
            0.02, 0.96,
            f"Binary_ML vs MicroLIA_ML (1-band r):\n"
            f"  P(uLens-Binary) AUROC {z_bin['p_ulens_binary_roc_auc']:.4f} | PR-AUC {z_bin['p_ulens_binary_pr_auc']:.4f}\n"
            f"  Mahalanobis AUROC     {z_bin['maha_roc_auc']:.4f} | PR-AUC {z_bin['maha_pr_auc']:.4f}",
            transform=ax.transAxes, va="top", fontsize=7.6, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.94),
        )

    fig.suptitle("BinML-LSST v2 Strictly Zero-Shot External Transfer (PLAsTiCC v1, Unseen Mira OOD & rubin-sim Microlensing)", fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    report = json.loads(EVAL_JSON.read_text())
    plot_v2_overview(report, FIG_DIR / "lsst_v2_ens3_overview.png")
    plot_v2_external(report, FIG_DIR / "lsst_v2_external_transfer.png")
    print("Generated BinML-LSST v2 figures in", FIG_DIR)
