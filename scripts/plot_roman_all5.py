"""Generate publication-grade figures and independent sklearn verification for the All-5 Roman Dataset Benchmark.

Reads outputs produced by `deploy/modal_eval_rmdc26_all.py` in `--in-dir`:
  - `rmdc26_ml_all_summary.json` & `rmdc26_ml_all_predictions.npz`
  - `rmdc26_false_positives_all.json`
  - `wfirst_mdc2018_all.json`
  - `rmdc26_blind_tiers_all.json`

Produces:
  1. `docs/figures/v22_roman_ml_and_mdc2018.png` (6-panel ML + 2018 WFIRST 2-band + Blind Tiers + OOD/JSD)
  2. `docs/figures/v22_roman_false_positives_real.png` (3-panel 7,449 REAL OGLE/UKIRT/TESS stars + unseen HB OOD)
  3. Prints independent `sklearn` ROC-AUC / PR-AUC parity check on ALL 56,975 matched events.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from pipeline.v2.classes_v2 import CLASS_NAMES_V2  # noqa: E402


def verify_sklearn_parity(in_dir: Path) -> Dict[str, Any]:
    """Independently verify full-population 56,975-event ROC/PR against scikit-learn."""
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    npz_p = in_dir / "rmdc26_ml_all_predictions.npz"
    sum_p = in_dir / "rmdc26_ml_all_summary.json"
    csv_p = REPO_ROOT / "validation" / "gulls" / "rmdc26_scores.csv.gz"
    if not (npz_p.is_file() and sum_p.is_file() and csv_p.is_file()):
        return {"verified": False, "reason": "missing input files"}

    d = np.load(npz_p)
    s = json.loads(sum_p.read_text())
    df = pd.read_csv(csv_p)
    v2_df = pd.DataFrame({
        "event_id": d["event_id"],
        "v22_s1_raw": d["s1_probs"][:, 3].astype(np.float64),
        "v22_ens3_raw": d["ens_probs"][:, 3].astype(np.float64),
        "v22_ens3_cond": d["ens_cond_l"].astype(np.float64),
    })
    mg = df.merge(v2_df, on="event_id", how="inner")
    s1l = mg[mg["sim_label"] == "RMDC26_1S1L_ML"]
    s2l = mg[mg["sim_label"] == "RMDC26_1S2L_ML"]
    s22 = mg[mg["sim_label"] == "RMDC26_2S2L_ML"]

    mc = s["exact_56975_v1_comparison"]["matched_comparison"]
    max_diff = 0.0
    checks = {}
    for col in ("v22_s1_raw", "v22_ens3_raw", "v22_ens3_cond"):
        for lbl, pos_df in (("1S2L_vs_1S1L", s2l), ("2S2L_vs_1S1L", s22)):
            yb = np.r_[np.ones(len(pos_df), dtype=np.int64), np.zeros(len(s1l), dtype=np.int64)]
            scv = np.r_[pos_df[col].to_numpy(dtype=np.float64), s1l[col].to_numpy(dtype=np.float64)]
            ra = float(roc_auc_score(yb, scv))
            pa = float(average_precision_score(yb, scv))
            rep_ra = float(mc[col][lbl]["roc_auc"])
            rep_pa = float(mc[col][lbl]["pr_auc"])
            max_diff = max(max_diff, abs(ra - rep_ra), abs(pa - rep_pa))
            checks[f"{col}|{lbl}"] = {"sk_roc": round(ra, 6), "rep_roc": rep_ra, "sk_pr": round(pa, 6), "rep_pr": rep_pa}

    ok = max_diff < 1e-4
    print(f"[SKLEARN PARITY] matched={len(mg):,}/{len(df):,} | max |diff|={max_diff:.2e} | PASS={ok}")
    return {"verified": ok, "n_matched": int(len(mg)), "n_v1_total": int(len(df)), "max_abs_diff": max_diff, "checks": checks}


def plot_ml_and_mdc2018(in_dir: Path, out_png: Path) -> None:
    ml = json.loads((in_dir / "rmdc26_ml_all_summary.json").read_text())
    mdc = json.loads((in_dir / "wfirst_mdc2018_all.json").read_text())
    blind = json.loads((in_dir / "rmdc26_blind_tiers_all.json").read_text())
    fp = json.loads((in_dir / "rmdc26_false_positives_all.json").read_text())

    fig, axes = plt.subplots(2, 3, figsize=(20.2, 11.4), dpi=180)
    plt.subplots_adjust(hspace=0.40, wspace=0.33)

    # Panel A: Exact 56,975-event matched ROC-AUC & PR-AUC (v1 vs v2.2)
    ax = axes[0, 0]
    mc = ml["exact_56975_v1_comparison"]["matched_comparison"]
    n_m = ml["exact_56975_v1_comparison"]["n_exact_matched_total"]
    models = [
        ("shipped", "v1\nshipped"),
        ("ft_g08e12", "v1\ngap-FT"),
        ("fspl5s_seasons_g08", "v1\nfspl5s"),
        ("v1_ens3", "v1\n3-seed"),
        ("v22_s1_raw", "v2.2 S1\n(raw)"),
        ("v22_ens3_raw", "v2.2 Ens3\n(raw)"),
        ("v22_ens3_cond", "v2.2 Ens3\n(cond)"),
    ]
    x = np.arange(len(models))
    w = 0.27
    r12 = [mc[k]["1S2L_vs_1S1L"]["roc_auc"] for k, _ in models]
    r22 = [mc[k]["2S2L_vs_1S1L"]["roc_auc"] for k, _ in models]
    p12 = [mc[k]["1S2L_vs_1S1L"]["pr_auc"] for k, _ in models]
    ax.bar(x - w, r12, w, label="1S2L ROC-AUC", color="#1f77b4")
    ax.bar(x, r22, w, label="2S2L ROC-AUC", color="#2ca02c")
    ax.bar(x + w, p12, w, label="1S2L PR-AUC", color="#ff7f0e")
    for xi, v in zip(x - w, r12):
        ax.text(xi, v + 0.010, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=8.3)
    ax.set_ylim(0.32, 1.05)
    ax.set_ylabel("Area Under Curve")
    ax.set_title(f"(A) RMDC26 ML Matched (N={n_m:,}): v1 vs v2.2", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 1S2L Recall at fixed 1S1L False-Alarm Rates (1%, 5%, 10%)
    ax = axes[0, 1]
    fpr_keys = [("fpr<=0.01", "1% FPR"), ("fpr<=0.05", "5% FPR"), ("fpr<=0.1", "10% FPR")]
    comp_m = [
        ("shipped", "v1 shipped", "#8c564b", "--"),
        ("v1_ens3", "v1 3-seed", "#7f7f7f", "-."),
        ("v22_s1_raw", "v2.2 Seed 1 (raw)", "#1f77b4", "-"),
        ("v22_ens3_raw", "v2.2 Ens3 (raw)", "#2ca02c", "-"),
        ("v22_ens3_cond", "v2.2 Ens3 (cond)", "#d62728", "-"),
    ]
    xs = np.array([1.0, 5.0, 10.0])
    for col, lbl, clr, ls in comp_m:
        ys = [mc[col]["1S2L_vs_1S1L"]["recall_at_1s1l_fpr"][fk] * 100.0 for fk, _ in fpr_keys]
        ax.plot(xs, ys, marker="o", lw=2.2, color=clr, ls=ls, label=f"{lbl} ({ys[0]:.1f}% / {ys[1]:.1f}%)")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in fpr_keys])
    ax.set_xlim(0.2, 10.8)
    ax.set_ylim(0, 92)
    ax.set_xlabel("Fixed 1S1L False-Alarm Rate (FPR)")
    ax.set_ylabel("1S2L Planetary/Binary Recall (%)")
    ax.set_title(f"(B) Matched 1S2L Recall @ 1S1L FPR (N={n_m:,})", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: ALL ~33,300 Sub-Day 1S1L (tE < 1 d) FFP Recovery vs v1
    ax = axes[0, 2]
    sd = ml["ens3_postcal"]["by_group"]["RMDC26_1S1L_SUBDAY_all_dense"]
    n_sd = sd["n_dense"]
    sd_s1 = ml["seed1"]["by_group"]["RMDC26_1S1L_SUBDAY_all_dense"]
    bars = [
        ("v1 shipped\n(5-class)", {"Pulsator/Var": 93.36, "PSPL": 1.15, "NonPSPL": 0.90, "Other": 4.59}),
        ("v1 fspl5s\n(5-class)", {"Pulsator/Var": 74.37, "PSPL": 22.84, "NonPSPL": 1.59, "Other": 1.20}),
        ("v2.2 Seed 1\n(10-class)", {
            "FFP": sd_s1["argmax_distribution"]["FFP"] * 100,
            "PSPL": sd_s1["argmax_distribution"]["PSPL"] * 100,
            "NonPSPL": sd_s1["argmax_distribution"]["NonPSPL"] * 100,
            "Pulsator/Var": (sd_s1["argmax_distribution"]["Pulsator"] + sd_s1["argmax_distribution"]["LongPeriodVar"]) * 100,
            "Other": 100 - sum(sd_s1["argmax_distribution"][c] * 100 for c in ("FFP", "PSPL", "NonPSPL", "Pulsator", "LongPeriodVar")),
        }),
        ("v2.2 Ens3\n(10-class)", {
            "FFP": sd["argmax_distribution"]["FFP"] * 100,
            "PSPL": sd["argmax_distribution"]["PSPL"] * 100,
            "NonPSPL": sd["argmax_distribution"]["NonPSPL"] * 100,
            "Pulsator/Var": (sd["argmax_distribution"]["Pulsator"] + sd["argmax_distribution"]["LongPeriodVar"]) * 100,
            "Other": 100 - sum(sd["argmax_distribution"][c] * 100 for c in ("FFP", "PSPL", "NonPSPL", "Pulsator", "LongPeriodVar")),
        }),
    ]
    palette = {"FFP": "#2ca02c", "PSPL": "#1f77b4", "NonPSPL": "#d62728", "Pulsator/Var": "#9467bd", "Other": "#c7c7c7"}
    bx = np.arange(len(bars))
    bottoms = np.zeros(len(bars))
    for cname in ("FFP", "PSPL", "NonPSPL", "Pulsator/Var", "Other"):
        vals = np.array([b[1].get(cname, 0.0) for b in bars])
        ax.bar(bx, vals, 0.56, bottom=bottoms, color=palette[cname], label=cname)
        for i, v in enumerate(vals):
            if v >= 8.0:
                ax.text(bx[i], bottoms[i] + v * 0.5, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        bottoms += vals
    ax.set_xticks(bx)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Predicted Class Share (%)")
    ax.set_title(f"(C) ALL {n_sd:,} Sub-Day 1S1L (tE<1d): v1 -> v2.2 FFP", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.8, ncol=3, loc="upper center")
    ax.grid(axis="y", alpha=0.2)

    # Panel D: 2018 WFIRST Data Challenge (2-band W149+Z087 ONLY, F213 absent!)
    ax = axes[1, 0]
    mg = mdc["ens3_postcal"]["by_group"]
    mdc_rows = [
        ("ulens_offpeak_quiescent_seasons", "Off-Peak\nFlat"),
        ("dccv_peak_season", "Real OGLE\nCV (dccv)"),
        ("dcnormffp_ffp_tE_lt_1d_t0season", "FFP\n(tE<1d)"),
        ("dcnormffp_pspl_tE_ge_1d_t0season", "Single Lens\nPSPL"),
        ("ombin_t0season", "Binary\n(ombin)"),
        ("omcassan_t0season", "Planet\n(omcassan)"),
    ]
    mdc_rows = [(k, lbl) for k, lbl in mdc_rows if k in mg]
    cmap_cls = {
        "Flat": "#7f7f7f", "PSPL": "#1f77b4", "FFP": "#2ca02c", "NonPSPL": "#d62728",
        "Eruptive": "#ff7f0e", "StellarFlare": "#e377c2", "LongPeriodVar": "#9467bd",
        "Transit": "#17becf", "Other": "#c7c7c7",
    }
    mx = np.arange(len(mdc_rows))
    bot = np.zeros(len(mdc_rows))
    for cname in ("Flat", "PSPL", "FFP", "NonPSPL", "Eruptive", "LongPeriodVar", "Transit", "Other"):
        vals = []
        for k, _ in mdc_rows:
            ad = mg[k]["argmax_distribution"]
            if cname == "Other":
                v = 100.0 * sum(ad[c] for c in CLASS_NAMES_V2 if c not in ("Flat", "PSPL", "FFP", "NonPSPL", "Eruptive", "LongPeriodVar", "Transit"))
            else:
                v = 100.0 * ad.get(cname, 0.0)
            vals.append(v)
        vals_a = np.array(vals)
        ax.bar(mx, vals_a, 0.58, bottom=bot, color=cmap_cls[cname], label=cname)
        for i, v in enumerate(vals_a):
            if v >= 10.0:
                ax.text(mx[i], bot[i] + v * 0.5, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8)
        bot += vals_a
    ax.set_xticks(mx)
    ax.set_xticklabels([f"{lbl}\n(N={mg[k]['n']})" for k, lbl in mdc_rows], fontsize=8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Predicted Class Share (%)")
    ax.set_title("(D) 2018 WFIRST DC (2-Band W149+Z087, F213 Absent)", fontweight="bold")
    ax.legend(fontsize=7.0, ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.2)

    # Panel E: Mahalanobis OOD (>95%) & Epistemic JSD across ALL 5 Roman Datasets
    ax = axes[1, 1]
    ood_items = [
        ("ML 1S1L", ml["ens3_postcal"]["by_group"]["RMDC26_1S1L_ML_all_dense"]["mahalanobis_gt95_frac"] * 100,
         ml["ens3_postcal"]["by_group"]["RMDC26_1S1L_ML_all_dense"]["mean_ensemble_jsd"]),
        ("ML 1S2L", ml["ens3_postcal"]["by_group"]["RMDC26_1S2L_ML_all_dense"]["mahalanobis_gt95_frac"] * 100,
         ml["ens3_postcal"]["by_group"]["RMDC26_1S2L_ML_all_dense"]["mean_ensemble_jsd"]),
        ("ML Sub-Day", ml["ens3_postcal"]["by_group"]["RMDC26_1S1L_SUBDAY_all_dense"]["mahalanobis_gt95_frac"] * 100,
         ml["ens3_postcal"]["by_group"]["RMDC26_1S1L_SUBDAY_all_dense"]["mean_ensemble_jsd"]),
        ("MDC18 2-Band", mg["ombin_t0season"]["mahalanobis_gt95_frac"] * 100, mg["ombin_t0season"]["mean_jsd"]),
        ("Blind Exp.", blind["tiers"]["experienced"]["ens3_postcal"]["peak_season_per_event"]["mahalanobis_gt95_frac"] * 100,
         blind["tiers"]["experienced"]["ens3_postcal"]["peak_season_per_event"]["mean_jsd"]),
        ("Real OGLE CV", fp["by_vartype"]["cv"]["ens3_postcal"]["peak_season_per_star"]["mahalanobis_gt95_frac"] * 100,
         fp["by_vartype"]["cv"]["ens3_postcal"]["peak_season_per_star"]["mean_jsd"]),
        ("Real TESS Flare", fp["by_vartype"]["fl"]["ens3_postcal"]["peak_season_per_star"]["mahalanobis_gt95_frac"] * 100,
         fp["by_vartype"]["fl"]["ens3_postcal"]["peak_season_per_star"]["mean_jsd"]),
        ("UNSEEN HB", fp["by_vartype"]["hb"]["ens3_postcal"]["peak_season_per_star"]["mahalanobis_gt95_frac"] * 100,
         fp["by_vartype"]["hb"]["ens3_postcal"]["peak_season_per_star"]["mean_jsd"]),
    ]
    ox = np.arange(len(ood_items))
    m95s = [it[1] for it in ood_items]
    jsds = [it[2] for it in ood_items]
    clrs = ["#1f77b4"] * 5 + ["#ff7f0e", "#ff7f0e", "#d62728"]
    ax.bar(ox, m95s, 0.56, color=clrs, alpha=0.88, label="Mahalanobis >95% OOD (%)")
    ax.axhline(5.0, color="black", ls="--", lw=1.2, label="Nominal ID 5% Rate")
    ax2 = ax.twinx()
    ax2.plot(ox, jsds, color="#111111", marker="D", lw=1.8, ms=5, label="Mean Epistemic JSD")
    ax.set_xticks(ox)
    ax.set_xticklabels([it[0] for it in ood_items], fontsize=8.0, rotation=30, ha="right")
    ax.set_ylabel("Mahalanobis >95% Rate (%)")
    ax2.set_ylabel("Mean Ensemble JSD (nats)")
    ax.set_title("(E) 128-D OOD Manifold & Epistemic JSD Across Datasets", fontweight="bold", fontsize=10.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Official Active Blind RMDC26 Tiers (Beginner 188 + Experienced 2,078)
    ax = axes[1, 2]
    n_beg_ev = blind["tiers"]["beginner"]["n_unique_events"]
    n_exp_ev = blind["tiers"]["experienced"]["n_unique_events"]
    bl_rows = [
        ("Beginner\nNon-Peak", blind["tiers"]["beginner"]["ens3_postcal"]["non_peak_seasons"]),
        (f"Beginner\nPeak ({n_beg_ev})", blind["tiers"]["beginner"]["ens3_postcal"]["peak_season_per_event"]),
        ("Experienced\nNon-Peak", blind["tiers"]["experienced"]["ens3_postcal"]["non_peak_seasons"]),
        (f"Experienced\nPeak ({n_exp_ev:,})", blind["tiers"]["experienced"]["ens3_postcal"]["peak_season_per_event"]),
    ]
    bx = np.arange(len(bl_rows))
    bot = np.zeros(len(bl_rows))
    for cname in ("Flat", "PSPL", "FFP", "NonPSPL", "Eruptive", "LongPeriodVar", "Other"):
        vals = []
        for _, blk in bl_rows:
            ad = blk["argmax_distribution"]
            if cname == "Other":
                v = 100.0 * sum(ad[c] for c in CLASS_NAMES_V2 if c not in ("Flat", "PSPL", "FFP", "NonPSPL", "Eruptive", "LongPeriodVar"))
            else:
                v = 100.0 * ad.get(cname, 0.0)
            vals.append(v)
        vals_a = np.array(vals)
        ax.bar(bx, vals_a, 0.56, bottom=bot, color=cmap_cls[cname], label=cname)
        for i, v in enumerate(vals_a):
            if v >= 7.0:
                ax.text(bx[i], bot[i] + v * 0.5, f"{v:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8)
        bot += vals_a
    ax.set_xticks(bx)
    ax.set_xticklabels([r[0] for r in bl_rows], fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Predicted Class Share (%)")
    ax.set_title("(F) Blind RMDC26 Competition Tiers: Peak vs Off-Peak", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.2, ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.2)

    tot_seas = (
        ml["n_scored_total"]
        + sum(v["n_star_seasons"] for v in fp["by_vartype"].values())
        + mdc["n_seasons_scored"]
        + blind["tiers"]["beginner"]["n_star_seasons"]
        + blind["tiers"]["experienced"]["n_star_seasons"]
    )
    fig.suptitle(
        f"BinML v2.2 Post-Calibrated 3-Seed Ensemble — Zero-Shot Benchmark Across ALL 5 Public Roman / WFIRST Datasets ({tot_seas:,} Star-Seasons)",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


def plot_false_positives(in_dir: Path, out_png: Path) -> None:
    fp = json.loads((in_dir / "rmdc26_false_positives_all.json").read_text())["by_vartype"]
    order = ["cep", "t2cep", "rrlyr", "dsct", "ell", "lpv", "ecl", "cv", "fl", "hb"]
    labels = [
        "Cepheid (cep)", "Type-II Cep (t2cep)", "RR Lyrae (rrlyr)", "Delta Scuti (dsct)",
        "Ellipsoidal (ell)", "Long-Period (lpv)", "Eclipsing Bin (ecl)",
        "Dwarf Nova (cv)", "TESS Flare (fl)", "Heartbeat [UNSEEN] (hb)",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(21.0, 6.6), dpi=180, gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]})
    plt.subplots_adjust(wspace=0.32)

    # Panel A: 10x10 Zero-Shot Confusion Heatmap (peak_season_per_star, 7,449 real stars)
    ax = axes[0]
    mat = np.zeros((len(order), len(CLASS_NAMES_V2)), dtype=np.float64)
    for i, vt in enumerate(order):
        ad = fp[vt]["ens3_postcal"]["peak_season_per_star"]["argmax_distribution"]
        for j, cn in enumerate(CLASS_NAMES_V2):
            mat[i, j] = 100.0 * ad.get(cn, 0.0)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 52 else "#111111", fontweight="bold" if v >= 15 else "normal")
    ax.set_xticks(np.arange(len(CLASS_NAMES_V2)))
    ax.set_xticklabels(CLASS_NAMES_V2, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([f"{lbl} (N={fp[vt]['n_unique_stars']})" for vt, lbl in zip(order, labels)], fontsize=8.5)
    ax.set_xlabel("BinML v2.2 Predicted Class (Argmax, %)")
    ax.set_title("(A) 7,449 REAL OGLE/UKIRT/TESS Stars (Peak Season Zero-Shot)", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.036, pad=0.02, label="% of stars")

    # Panel B: Real-Data Microlensing NonPSPL False-Alarm Rates across all 10 types
    ax = axes[1]
    y = np.arange(len(order))
    fa_904_all = [fp[vt]["ens3_postcal"]["all_seasons"]["p_nonpspl_ge_09042"] * 100 for vt in order]
    fa_99_all = [fp[vt]["ens3_postcal"]["all_seasons"]["p_nonpspl_ge_099"] * 100 for vt in order]
    fa_904_pk = [fp[vt]["ens3_postcal"]["peak_season_per_star"]["p_nonpspl_ge_09042"] * 100 for vt in order]
    ax.barh(y - 0.22, fa_904_all, 0.22, label="All 6 Seasons: p(NonPSPL)>=0.904", color="#1f77b4")
    ax.barh(y, fa_904_pk, 0.22, label="Peak Season: p(NonPSPL)>=0.904", color="#ff7f0e")
    ax.barh(y + 0.22, fa_99_all, 0.22, label="All 6 Seasons: p(NonPSPL)>=0.99", color="#2ca02c")
    for i, (va, vp) in enumerate(zip(fa_904_all, fa_904_pk)):
        if vp > 0.05:
            ax.text(max(va, vp) + 0.4, i, f"all {va:.2f}% / pk {vp:.1f}%", va="center", fontsize=7.2)
        else:
            ax.text(0.4, i, "0.00%", va="center", fontsize=7.3, color="#2ca02c", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, max(fa_904_pk) + 12.0)
    ax.set_xlabel("Microlensing NonPSPL False-Alarm Rate (%)")
    tot_fp_seas = sum(fp[vt]["n_star_seasons"] for vt in order)
    ax.set_title(f"(B) Real-Data NonPSPL FA Rate ({tot_fp_seas:,} Seasons)", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Mahalanobis OOD & Epistemic JSD across all 10 real variable types (highlighting UNSEEN HB!)
    ax = axes[2]
    m95 = [fp[vt]["ens3_postcal"]["peak_season_per_star"]["mahalanobis_gt95_frac"] * 100 for vt in order]
    jsd = [fp[vt]["ens3_postcal"]["peak_season_per_star"]["mean_jsd"] for vt in order]
    clrs = ["#1f77b4"] * 9 + ["#d62728"]
    ax.barh(y, m95, 0.55, color=clrs, alpha=0.85, label="Mahalanobis >95% OOD (%)")
    ax.axvline(5.0, color="black", ls="--", lw=1.1, label="Nominal ID 5%")
    ax2 = ax.twiny()
    ax2.plot(jsd, y, color="#111111", marker="D", lw=1.6, ms=5, label="Mean JSD (nats)")
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Mahalanobis >95% OOD Rate (%)")
    ax2.set_xlabel("Mean Epistemic JSD (nats)")
    ax.set_title("(C) OOD Manifold & Epistemic JSD (Peak Season)", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper right", bbox_to_anchor=(0.99, 0.62))
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"RGES-PIT/FalsePositives (Oct 2026) — 100% Zero-Shot Evaluation on ALL 7,449 REAL OGLE + UKIRT + TESS Stars ({tot_fp_seas:,} Roman Seasons)",
        fontsize=12.8, fontweight="bold", y=1.01,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in-dir", default="checkpoints/v22_roman_all5")
    ap.add_argument("--out-dir", default="docs/figures")
    args = ap.parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)

    par = verify_sklearn_parity(in_dir)
    (in_dir / "sklearn_parity_check.json").write_text(json.dumps(par, indent=2))
    plot_ml_and_mdc2018(in_dir, out_dir / "v22_roman_ml_and_mdc2018.png")
    plot_false_positives(in_dir, out_dir / "v22_roman_false_positives_real.png")


if __name__ == "__main__":
    main()
