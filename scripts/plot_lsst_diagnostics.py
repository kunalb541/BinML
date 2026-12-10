"""Generate publication-grade diagnostic & zero-shot transfer figures for BinML-LSST (3-seed ensemble).

Reads:
  - `results/lsst_v1/lsst_ens3_eval.json` (3-stage post-calibrated 3-seed ensemble + Class-99 OOD)
  - `results/lsst_v1/lsst_ens3_diagnostics.json` (causal horizons, photo-z ablations, ELAsTiCC2, Zenodo-ML)

Writes:
  - `docs/figures/lsst_v1_ens3_overview.png` (2x2: Per-Class F1, Class-99 OOD, Causal Horizons, Mondrian+Ablations)
  - `docs/figures/lsst_v1_external_transfer.png` (1x2: Zero-Shot ELAsTiCC v2 + Zero-Shot Zenodo-ML Microlensing)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipeline.lsst.classes_lsst import CLASS_NAMES_LSST

ROOT = Path(__file__).resolve().parents[1]
ENS_JSON = ROOT / "results/lsst_v1/lsst_ens3_eval.json"
DIAG_JSON = ROOT / "results/lsst_v1/lsst_ens3_diagnostics.json"
FIG_DIR = ROOT / "docs/figures"


def plot_overview(ens: dict, diag: dict, out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8), dpi=180)

    # --- Panel A: Per-Class F1 (Rubin-Sky vs PLAsTiCC) ---
    ax = axes[0, 0]
    sky_pc = ens["test_summary_sky_mode"]["per_class"]
    sky_all = ens["test_summary_sky_mode_all"]["per_class"]
    pl_pc = ens["test_summary_plasticc_mode"]["per_class"]
    pl_all = ens["test_summary_plasticc_mode_all"]["per_class"]

    order = [
        "Mira", "M-dwarf", "RRL", "EB", "muLens-Single",
        "AGN", "SNIa", "SNII", "SLSN-I", "TDE", "SNIa-91bg", "SNIbc", "SNIax", "KN",
    ]
    y_pos = np.arange(len(order))
    f1_sky = [sky_pc[c]["f1"] if sky_pc[c]["support"] > 0 else sky_all[c]["f1"] for c in order]
    f1_pl = [pl_pc[c]["f1"] if pl_pc[c]["support"] > 0 else pl_all[c]["f1"] for c in order]
    labels_y = [f"{c}*" if sky_pc[c]["support"] == 0 else c for c in order]

    h = 0.36
    ax.barh(y_pos - h / 2, f1_sky, height=h, color="#1f77b4", label="Rubin-Sky Prior (Acc {:.2%})".format(ens["test_summary_sky_mode"]["accuracy"]))
    ax.barh(y_pos + h / 2, f1_pl, height=h, color="#ff7f0e", alpha=0.88, label="PLAsTiCC Prior (WLL {:.4f})".format(ens["test_summary_plasticc_mode_all"]["plasticc_weighted_logloss"]))
    ax.axhline(4.5, color="#555555", ls="--", lw=1.0, alpha=0.7)
    ax.text(1.11, 4.25, "Galactic ↑", fontsize=8, color="#222222", va="bottom", ha="left", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9))
    ax.text(1.11, 4.78, "Extragalactic ↓", fontsize=8, color="#222222", va="top", ha="left", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9))
    for i, (vs, vp) in enumerate(zip(f1_sky, f1_pl)):
        ax.text(min(vs + 0.012, 1.01), i - h / 2, f"{vs:.3f}", va="center", fontsize=7.5, color="#124d78")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_y)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.34)
    ax.set_xlabel("F1 Score (Untouched Test; *KN from pooled test n=7)")
    ax.set_title("A. 3-Seed BinML-LSST Per-Class F1 (Dual-Mode Bayes Prior Shift)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    # --- Panel B: Zero-Shot Unseen Class-99 OOD AUROC ---
    ax = axes[0, 1]
    ood = ens["ood_class99_summary"]
    fams = ["Pooled\n(n=2,712)", "991 muLens-Bin\n(n=108)", "992 ILOT\n(n=355)", "993 CaRT\n(n=2,003)", "994 PISN\n(n=246)"]
    fam_dicts = [
        ood["pooled_class99"],
        ood["by_unseen_class"]["991_muLens-Binary"],
        ood["by_unseen_class"]["992_ILOT"],
        ood["by_unseen_class"]["993_CaRT"],
        ood["by_unseen_class"]["994_PISN"],
    ]
    x = np.arange(len(fams))
    w = 0.20
    s_ent = [d["predictive_entropy"]["roc_auc"] for d in fam_dicts]
    s_jsd = [d.get("epistemic_jsd", {}).get("roc_auc", 0.0) for d in fam_dicts]
    s_mah = [d["mahalanobis"]["roc_auc"] for d in fam_dicts]
    s_cmb = [d.get("combined_maha_plus_jsd", {}).get("roc_auc", 0.0) for d in fam_dicts]

    b1 = ax.bar(x - 1.5 * w, s_ent, width=w, color="#999999", label="Softmax Entropy")
    b2 = ax.bar(x - 0.5 * w, s_jsd, width=w, color="#2ca02c", label="3-Seed Epistemic JSD")
    b3 = ax.bar(x + 0.5 * w, s_mah, width=w, color="#1f77b4", label="128-D Mahalanobis")
    b4 = ax.bar(x + 1.5 * w, s_cmb, width=w, color="#d62728", label="Combined Maha + JSD")
    ax.axhline(0.5, color="#666666", ls=":", lw=1.0)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(fams, fontsize=8.5)
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Zero-Shot OOD ROC-AUC (vs 72,086 Pure-lincc ID)")
    ax.set_title("B. Strictly Unseen Class-99 Anomaly Detection (Never Trained)")
    ax.legend(loc="lower right", fontsize=8, ncol=2, framealpha=0.92)

    # --- Panel C: Causal Early-Alert Horizon Sweep ---
    ax = axes[1, 0]
    h_keys = ["+3d", "+7d", "+14d", "+30d", "+60d", "full"]
    hx = np.arange(len(h_keys))
    hr = diag["early_alert_horizons"]
    wlls = [hr[k]["plasticc_mode"]["wll"] for k in h_keys]
    sky_accs = [hr[k]["sky_mode"]["accuracy"] for k in h_keys]
    sky_f1s = [hr[k]["sky_mode"]["macro_f1"] for k in h_keys]
    med_obs = [hr[k]["median_vis_obs"] for k in h_keys]

    ax2 = ax.twinx()
    ax2.grid(False)
    l1 = ax.plot(hx, sky_accs, "o-", color="#1f77b4", lw=2.2, label="Rubin-Sky Accuracy")
    l2 = ax.plot(hx, sky_f1s, "s--", color="#2ca02c", lw=2.0, label="Rubin-Sky Macro-F1")
    l3 = ax2.plot(hx, wlls, "^-", color="#d62728", lw=2.2, label="PLAsTiCC WLL (right axis ↓)")
    for i, (acc, obs) in enumerate(zip(sky_accs, med_obs)):
        y_off = -22 if i == 1 else 8
        ax.annotate(f"{acc:.1%}\n({obs:.0f} obs)", (i, acc), textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=7.5, color="#124d78")
    for i, wv in enumerate(wlls):
        y_off_w = 10 if i == 1 else -14
        ax2.annotate(f"{wv:.3f}", (i, wv), textcoords="offset points", xytext=(4 if i == 1 else 0, y_off_w), ha="center", fontsize=7.5, color="#a01c1c")
    ax.set_xticks(hx)
    ax.set_xticklabels(h_keys)
    ax.set_ylim(0.45, 1.06)
    ax2.set_ylim(0.0, max(wlls) * 1.25)
    ax.set_ylabel("Rubin-Sky Accuracy / Macro-F1")
    ax2.set_ylabel("Malz+2019 PLAsTiCC Weighted Log-Loss (↓ better)", color="#d62728")
    ax.set_xlabel("Strict Causal Horizon After First Alert Trigger (Zero Future Leak)")
    ax.set_title("C. Real-Time Causal Early-Alert Classification Curve")
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=8, framealpha=0.92)

    # --- Panel D: 95% Mondrian Conformal Coverage + Metadata Ablation ---
    ax = axes[1, 1]
    cov_map = ens["test_summary_sky_mode_all"]["mondrian_95"]["per_class_coverage"]
    c_names = [c for c in order if c in cov_map]
    cov_vals = [cov_map[c] for c in c_names]
    cx = np.arange(len(c_names))
    ax.bar(cx, cov_vals, color="#4c78a8", alpha=0.88, width=0.68)
    ax.axhline(0.95, color="#d62728", ls="--", lw=1.6, label="Nominal 95.0% Target")
    ax.set_xticks(cx)
    ax.set_xticklabels(c_names, rotation=42, ha="right", fontsize=8)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("Empirical 95% Mondrian Coverage")
    ax.set_title("D. Per-Class 95% Conformal Coverage & Metadata Ablation")
    ax.legend(loc="lower left", fontsize=8)

    ab = diag["metadata_ablations"]
    full_sky = ens["test_summary_sky_mode"]
    full_pl = ens["test_summary_plasticc_mode"]
    box_txt = (
        f"Overall Cov: {ens['test_summary_sky_mode']['mondrian_95']['overall_coverage']:.4f} "
        f"(size {ens['test_summary_sky_mode']['mondrian_95']['mean_set_size']:.2f}, 0 inf)\n"
        f"Sky ECE: {full_sky['ece']:.5f} | Maha ID FPR95/99: "
        f"{full_sky['mahalanobis_id_fpr95']:.4f}/{full_sky['mahalanobis_id_fpr99']:.4f}\n"
        f"Full Meta: Sky Acc {full_sky['accuracy']:.2%} / F1 {full_sky['macro_f1']:.3f} / WLL {full_pl['plasticc_weighted_logloss']:.4f}\n"
        f"No Photo-z: Sky Acc {ab['no_photoz']['sky_acc']:.2%} / F1 {ab['no_photoz']['sky_macro_f1']:.3f} / WLL {ab['no_photoz']['plasticc_wll']:.4f}\n"
        f"Pure Phot:  Sky Acc {ab['pure_photometry_no_meta']['sky_acc']:.2%} / F1 {ab['pure_photometry_no_meta']['sky_macro_f1']:.3f} / WLL {ab['pure_photometry_no_meta']['plasticc_wll']:.4f}"
    )
    ax.text(
        0.98, 0.04, box_txt, transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.95),
    )

    fig.suptitle("BinML-LSST (3-Seed Continuous-Time Ensemble): 6-Band ugrizy Rubin/LSST Benchmark & Class-99 OOD", fontsize=13.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_external(diag: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=180)

    # --- Panel A: Zero-Shot ELAsTiCC v2 ---
    ax = axes[0]
    el = diag["zero_shot_elasticc2"]["by_class"]
    el_ood = diag["zero_shot_elasticc2"]["ood_vs_in_tax"]
    cats = ["EB", "RRL", "Cepheid_OOD", "DeltaScuti_OOD"]
    labels = [
        f"EB\n(in-tax, n={el['EB']['n_stars']})",
        f"RRL\n(in-tax, n={el['RRL']['n_stars']})",
        f"Cepheid\n(UNSEEN OOD, n={el['Cepheid_OOD']['n_stars']})",
        f"Delta Scuti\n(UNSEEN OOD, n={el['DeltaScuti_OOD']['n_stars']})",
    ]
    x = np.arange(len(cats))
    w = 0.28
    m95 = [el[c]["mahalanobis_gt95_frac"] for c in cats]
    m99 = [el[c]["mahalanobis_gt99_frac"] for c in cats]
    id_acc = [
        el["EB"]["top_pred_dist_sky"].get("EB", 0.0),
        el["RRL"]["top_pred_dist_sky"].get("RRL", 0.0),
        0.0,
        0.0,
    ]
    ax.bar(x[:2] - w, id_acc[:2], width=w, color="#2ca02c", label="Zero-Shot True-Class Recall (Sky)")
    ax.bar(x, m95, width=w, color="#1f77b4", label="Mahalanobis OOD > 95% Flag")
    ax.bar(x + w, m99, width=w, color="#d62728", label="Mahalanobis OOD > 99% Flag")
    for i in range(len(cats)):
        if i < 2:
            ax.text(i - w, id_acc[i] + 0.02, f"{id_acc[i]:.1%}", ha="center", fontsize=8, color="#1a6e1a", fontweight="bold")
        ax.text(i, m95[i] + 0.02, f"{m95[i]:.1%}", ha="center", fontsize=8, color="#124d78")
        ax.text(i + w, m99[i] + 0.02, f"{m99[i]:.1%}", ha="center", fontsize=8, color="#a01c1c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 1.34)
    ax.set_ylabel("Fraction of ELAsTiCC v2 Stars")
    ax.set_title("A. Zero-Shot External Transfer: ELAsTiCC v2 (6-Band ugrizy SNANA)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    txt = (
        f"Unseen OOD vs EB+RRL (AUROC: Maha / JSD / Comb):\n"
        f"  Cepheid:     {el_ood['Cepheid_OOD']['maha_roc_auc']:.3f} / {el_ood['Cepheid_OOD']['jsd_roc_auc']:.3f} / {el_ood['Cepheid_OOD']['combined_roc_auc']:.3f}\n"
        f"  Delta Scuti: {el_ood['DeltaScuti_OOD']['maha_roc_auc']:.3f} / {el_ood['DeltaScuti_OOD']['jsd_roc_auc']:.3f} / {el_ood['DeltaScuti_OOD']['combined_roc_auc']:.3f}"
    )
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", fontsize=7.6, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.95))

    # --- Panel B: Zero-Shot Zenodo-ML Galactic Microlensing (rubin-sim) ---
    ax = axes[1]
    zen = diag["zero_shot_zenodo_ml"]["by_class"]
    zen_ood = diag["zero_shot_zenodo_ml"]["ood_vs_single_ml"]
    z_order = [c for c in ["MicroLIA_ML", "MicroLIA_RRLyrae", "Constant", "Binary_ML", "Boson_Stars", "NFW"] if c in zen]
    zx = np.arange(len(z_order))
    z_jsd = [zen[c]["mean_epistemic_jsd"] for c in z_order]
    z_p_ml = [zen[c]["mean_p_muLens_plasticc"] for c in z_order]
    z_p_rrl = [zen[c]["mean_p_RRL_sky"] for c in z_order]
    w2 = 0.26
    ax.bar(zx - w2, z_p_ml, width=w2, color="#ff7f0e", label="Mean P(muLens-Single) [PLAsTiCC]")
    ax.bar(zx, z_p_rrl, width=w2, color="#2ca02c", label="Mean P(RRL) [Rubin-Sky]")
    ax.bar(zx + w2, z_jsd, width=w2, color="#9467bd", label="Mean 3-Seed Epistemic JSD")
    for i in range(len(z_order)):
        ax.text(i - w2, z_p_ml[i] + 0.015, f"{z_p_ml[i]:.2f}", ha="center", fontsize=7.3, color="#b85600")
        ax.text(i, z_p_rrl[i] + 0.015, f"{z_p_rrl[i]:.2f}", ha="center", fontsize=7.3, color="#1a6e1a")
        ax.text(i + w2, z_jsd[i] + 0.015, f"{z_jsd[i]:.2f}", ha="center", fontsize=7.3, color="#5a2d82")
    ax.set_xticks(zx)
    ax.set_xticklabels([f"{c}\n(n={zen[c]['n_curves']})" for c in z_order], fontsize=7.6)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean Probability / Epistemic JSD")
    ax.set_title("B. Zero-Shot Single-Band Transfer: Zenodo-ML (1-Band r rubin-sim)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)
    z_txt = (
        f"1-vs-6-Band Domain Shift: Maha>95% = 98.2–99.9%\n"
        f"Binary_ML vs MicroLIA_ML OOD AUROC:\n"
        f"  Maha {zen_ood['Binary_ML']['maha_roc_auc']:.3f} | JSD {zen_ood['Binary_ML']['jsd_roc_auc']:.3f} | Comb {zen_ood['Binary_ML']['combined_roc_auc']:.3f}"
    )
    ax.text(0.02, 0.98, z_txt, transform=ax.transAxes, va="top", fontsize=7.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.95))

    fig.suptitle("BinML-LSST Strictly Zero-Shot External Survey Transfer (ELAsTiCC v2 & rubin-sim Galactic Microlensing)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    ens_d = json.loads(ENS_JSON.read_text())
    diag_d = json.loads(DIAG_JSON.read_text())
    plot_overview(ens_d, diag_d, FIG_DIR / "lsst_v1_ens3_overview.png")
    plot_external(diag_d, FIG_DIR / "lsst_v1_external_transfer.png")
    print("Generated figures in", FIG_DIR)
