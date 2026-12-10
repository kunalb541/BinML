"""Scientific evaluation metrics & dual-mode Bayes prior-shift calibration for Rubin/LSST.

Pure-NumPy / SciPy implementation (ZERO coupling to `scripts/`!):
  1. **Exact Official PLAsTiCC Weighted Multi-Class Log-Loss** (Malz et al. 2019, AJ 158, 171)
     with strict finite & non-negative validation.
  2. **Exact Dual-Mode Bayes Prior-Shift Calibration:** Maps a tempered-sampling LogitNorm model
     trained under `train_effective_prior` (`P_eff`) via `T_base` (fit on `Val-Select` weighted to
     `P_eff`) into BOTH:
       - **Malz+2019 PLAsTiCC-Optimal Posterior:** `z_plasticc = z_base + log(pi_plasticc / P_eff)`
       - **Rubin Natural-Sky Posterior:** `z_sky = z_base + log(pi_sky / P_eff)`
  3. **Tie-Safe Zero-Shot Unseen Class-99 OOD Anomaly Evaluation** (`991 muLens-Binary`,
     `992 ILOT`, `993 CaRT`, `994 PISN`) with degenerate-variance guards.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from pipeline.lsst.classes_lsst import (
    CLASS_NAMES_LSST,
    EXTRAGALACTIC_CLASS_INDICES,
    GALACTIC_CLASS_INDICES,
    N_CLASSES_LSST,
    OOD_TARGET_NAMES,
    PLASTICC_WEIGHTS,
)
from pipeline.v2.calibrate import TempBiasCalibration, _softmax_np, fit_temperature_and_bias


def _logsumexp_np(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """Overflow- and all-`-inf`-safe NumPy logsumexp."""
    a = np.asarray(a, dtype=np.float64)
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(over="ignore", invalid="ignore"):
        s = np.sum(np.exp(a - m_safe), axis=axis, keepdims=True)
    out = m_safe + np.log(np.maximum(s, 1e-300))
    out = np.where(np.isfinite(m), out, m)
    return np.squeeze(out, axis=axis)


def binary_roc_pr_auc(scores: np.ndarray, y_binary: np.ndarray) -> Tuple[float, float]:
    """Exact tie-safe binary ROC-AUC and Average Precision (matches scikit-learn to ~1e-15)."""
    s = np.asarray(scores, dtype=np.float64)
    y = (np.asarray(y_binary) > 0).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted))
    threshold_idxs = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs - tps).astype(np.float64)

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    roc_auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    rec = np.r_[0.0, tps / n_pos]
    prec = tps / np.maximum(tps + fps, 1.0)
    pr_auc = float(np.sum(np.diff(rec) * prec))
    return roc_auc, pr_auc


def apply_bayes_prior_shift(
    z_base: np.ndarray,
    source_prior: np.ndarray,
    target_prior: np.ndarray,
) -> np.ndarray:
    """Exact Bayes prior shift on calibrated logits: `z_target = z_base + log(pi_target / pi_source)`."""
    z = np.asarray(z_base, dtype=np.float64)
    p_src = np.maximum(np.asarray(source_prior, dtype=np.float64), 1e-12)
    p_tgt = np.maximum(np.asarray(target_prior, dtype=np.float64), 1e-12)
    p_src = p_src / p_src.sum()
    p_tgt = p_tgt / p_tgt.sum()
    shift = np.log(p_tgt) - np.log(p_src)
    return z + shift[None, :]


def fit_lsst_base_calibration(
    val_select_logits: np.ndarray,
    val_select_labels: np.ndarray,
    train_effective_prior: np.ndarray,
    normalize_logits: bool = True,
    fit_bias: bool = True,
) -> TempBiasCalibration:
    """Fit `(T_base, b_base)` on `val_select` reweighted strictly to `train_effective_prior` (`P_eff`).

    Why `fit_bias=True` is essential with `LogitNorm(tau=0.04)`:
      When `T_base != tau`, unit-sphere projection rescales the learned `log(P_eff)` offsets by
      `tau / T_base`, miscalibrating rare-class marginals (e.g. KN). Fitting `(T_base, b_base)` on
      `val_select` strictly reweighted to `P_eff` restores exact `P_eff` marginal calibration
      WITHOUT absorbing natural `val_select` priors, so analytical Bayes prior shift to BOTH
      Malz+2019 (`pi_plasticc`) AND Rubin natural sky (`pi_sky`) is simultaneously optimal!
    """
    y = np.asarray(val_select_labels, dtype=np.int64)
    p_eff = np.maximum(np.asarray(train_effective_prior, dtype=np.float64), 1e-12)
    p_eff = p_eff / p_eff.sum()
    cnt_vs = np.bincount(y, minlength=p_eff.size).astype(np.float64)
    w_per_cls = np.where(cnt_vs > 0, p_eff / np.maximum(cnt_vs, 1.0), 0.0)
    sample_w = w_per_cls[y]
    return fit_temperature_and_bias(
        val_select_logits,
        y,
        weights=sample_w,
        fit_bias=fit_bias,
        normalize_logits=normalize_logits,
    )


def mix_ensemble_uniform_log_likelihoods(
    member_raw_logits: Sequence[np.ndarray],
    member_calibrators: Sequence[TempBiasCalibration],
    member_source_priors: Sequence[np.ndarray] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mix `M` members in exact uniform-prior likelihood space and compute prior-invariant epistemic JSD.

    Each member `m` is calibrated to its own `P_eff_m`, analytically Bayes-shifted to uniform prior
    `1/C` (`log P_m(x|y) + const`), converted to uniform-prior probabilities, and averaged across
    members. Subsequent ensemble `(T_ens, b_ens)` calibration + Bayes prior shift to `pi_plasticc`
    or `pi_sky` NEVER distorts `target_prior` by `1 / T_ens`!

    Returns `(lp_unif_mix [N, C], epistemic_jsd [N])`.
    """
    n_members = len(member_raw_logits)
    if n_members == 0 or len(member_calibrators) != n_members:
        raise ValueError("member_raw_logits and member_calibrators must be non-empty and equal length")
    first = np.asarray(member_raw_logits[0], dtype=np.float64)
    if first.ndim == 1:
        logits_list = [np.asarray(z, dtype=np.float64)[None, :] for z in member_raw_logits]
    else:
        logits_list = [np.asarray(z, dtype=np.float64) for z in member_raw_logits]
    n_cls = logits_list[0].shape[1]
    pi_unif = np.full(n_cls, 1.0 / n_cls, dtype=np.float64)

    # Normalize member_source_priors: accept either single (C,) array or list of M (C,) arrays
    priors_arr = np.asarray(member_source_priors, dtype=np.float64)
    if priors_arr.ndim == 1:
        src_priors = [priors_arr for _ in range(n_members)]
    elif priors_arr.ndim == 2 and priors_arr.shape[0] == n_members:
        src_priors = [priors_arr[m] for m in range(n_members)]
    else:
        raise ValueError(f"member_source_priors shape {priors_arr.shape} incompatible with M={n_members}, C={n_cls}")

    p_unif_members = []
    for m in range(n_members):
        z_base = member_calibrators[m].apply_logits(logits_list[m])
        z_unif = apply_bayes_prior_shift(z_base, src_priors[m], pi_unif)
        p_unif_members.append(_softmax_np(z_unif))

    p_stack = np.stack(p_unif_members, axis=0)  # (M, N, C)
    p_mix = np.mean(p_stack, axis=0)            # (N, C)
    lp_unif_mix = np.log(np.clip(p_mix, 1e-30, 1.0))

    # Prior-invariant epistemic JSD across members in uniform-likelihood space
    ent_mix = -np.sum(p_mix * np.log(np.clip(p_mix, 1e-30, 1.0)), axis=1)
    ent_mem = -np.mean(np.sum(p_stack * np.log(np.clip(p_stack, 1e-30, 1.0)), axis=2), axis=0)
    jsd = np.maximum(ent_mix - ent_mem, 0.0)
    return lp_unif_mix, jsd


def apply_ensemble_prior_mode_probs(
    lp_unif_mix: np.ndarray,
    ens_calibrator: TempBiasCalibration,
    target_prior: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply ensemble `(T_ens, b_ens)` in uniform-likelihood space, then exact Bayes shift to `target_prior`."""
    z_ens_unif = ens_calibrator.apply_logits(np.asarray(lp_unif_mix, dtype=np.float64))
    n_cls = z_ens_unif.shape[1]
    if target_prior is not None:
        pi_unif = np.full(n_cls, 1.0 / n_cls, dtype=np.float64)
        z_out = apply_bayes_prior_shift(z_ens_unif, pi_unif, target_prior)
    else:
        z_out = z_ens_unif
    return _softmax_np(z_out)


def plasticc_weighted_log_loss(
    probs: np.ndarray,
    labels: np.ndarray,
    class_weights: Optional[np.ndarray] = None,
    eps: float = 1e-15,
) -> float:
    """Exact Malz et al. (2019) PLAsTiCC weighted multi-class log-loss.

    Validates finite, non-negative probabilities, row-renormalizes (all-zero rows fall back to
    uniform `1/C`), clips to `[eps, 1-eps]`, and averages per-class log-loss weighted by `w_c`.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or y.ndim != 1 or p.shape[0] != y.shape[0]:
        raise ValueError(f"Shape mismatch: probs={p.shape}, labels={y.shape}")
    n_cls = p.shape[1]
    if p.shape[0] == 0:
        return float("nan")
    if not np.all(np.isfinite(p)):
        raise ValueError("probs contains NaN or Inf")
    if np.any(p < -1e-12):
        raise ValueError(f"probs contains negative entries (min={float(p.min()):.3e})")
    if np.any((y < 0) | (y >= n_cls)):
        raise ValueError(f"labels must lie in [0, {n_cls - 1}], got [{int(y.min())}, {int(y.max())}]")
    w = PLASTICC_WEIGHTS if class_weights is None else np.asarray(class_weights, dtype=np.float64)
    if w.shape != (n_cls,):
        raise ValueError(f"class_weights shape {w.shape} != ({n_cls},)")

    p_pos = np.maximum(p, 0.0)
    row_sums = p_pos.sum(axis=1, keepdims=True)
    p_norm = np.where(row_sums > 0.0, p_pos / np.maximum(row_sums, 1e-30), 1.0 / n_cls)
    p_norm = np.clip(p_norm, eps, 1.0 - eps)

    num = 0.0
    den = 0.0
    for c in range(n_cls):
        mc = y == c
        if not np.any(mc):
            continue
        loss_c = -float(np.mean(np.log(p_norm[mc, c])))
        num += float(w[c]) * loss_c
        den += float(w[c])
    if den <= 0.0:
        return float("nan")
    return float(num / den)


def summarize_lsst_classification(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    ddf: Optional[np.ndarray] = None,
    conformal_q95: Optional[np.ndarray] = None,
    maha_scores: Optional[np.ndarray] = None,
    maha_thrs: Optional[tuple[float, float]] = None,
    jsd: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute comprehensive 14-class Rubin/LSST evaluation metrics on an in-taxonomy split."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if y.size == 0:
        return {"n_events": 0, "plasticc_weighted_logloss": float("nan"), "accuracy": 0.0, "macro_f1": 0.0}
    if np.any((y < 0) | (y >= N_CLASSES_LSST)):
        raise ValueError(f"labels must lie in [0, {N_CLASSES_LSST - 1}], got [{int(y.min())}, {int(y.max())}]")

    preds = p.argmax(axis=1)
    per_class: Dict[str, Dict[str, Any]] = {}
    f1s, gal_f1s, exg_f1s = [], [], []
    for c in range(N_CLASSES_LSST):
        tp = int(((preds == c) & (y == c)).sum())
        fp = int(((preds == c) & (y != c)).sum())
        fn = int(((preds != c) & (y == c)).sum())
        sup = tp + fn
        prec = tp / max(tp + fp, 1)
        rec = tp / max(sup, 1)
        f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)
        per_class[CLASS_NAMES_LSST[c]] = {
            "support": sup,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if sup > 0:
            f1s.append(f1)
            if c in GALACTIC_CLASS_INDICES:
                gal_f1s.append(f1)
            elif c in EXTRAGALACTIC_CLASS_INDICES:
                exg_f1s.append(f1)

    y_oh = np.zeros_like(p)
    y_oh[np.arange(y.size), y] = 1.0
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
    conf = p.max(axis=1)
    corr = (preds == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for i in range(15):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / y.size) * abs(float(corr[m].mean()) - float(conf[m].mean()))

    out: Dict[str, Any] = {
        "n_events": int(y.size),
        "n_classes_present": int(len(f1s)),
        "plasticc_weighted_logloss": round(plasticc_weighted_log_loss(p, y), 5),
        "accuracy": round(float(corr.mean()), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "galactic_macro_f1": round(float(np.mean(gal_f1s)) if gal_f1s else 0.0, 4),
        "extragalactic_macro_f1": round(float(np.mean(exg_f1s)) if exg_f1s else 0.0, 4),
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "per_class": per_class,
    }

    if ddf is not None:
        dm = np.asarray(ddf, dtype=np.bool_)
        strat = {}
        for name, mask in (("WFD", ~dm), ("DDF", dm)):
            if np.any(mask):
                strat[name] = {
                    "n": int(mask.sum()),
                    "n_classes_present": int(np.unique(y[mask]).size),
                    "plasticc_weighted_logloss": round(plasticc_weighted_log_loss(p[mask], y[mask]), 5),
                    "accuracy": round(float((preds[mask] == y[mask]).mean()), 4),
                }
        out["by_survey_mode"] = strat

    if conformal_q95 is not None:
        q95 = np.asarray(conformal_q95, dtype=np.float64)
        inc = (1.0 - p) <= q95[None, :]
        cov_all = float(inc[np.arange(y.size), y].mean())
        pc_cov = {}
        for c in range(N_CLASSES_LSST):
            mc = y == c
            if np.any(mc):
                pc_cov[CLASS_NAMES_LSST[c]] = round(float(inc[mc, c].mean()), 4)
        out["mondrian_95"] = {
            "overall_coverage": round(cov_all, 4),
            "mean_set_size": round(float(inc.sum(axis=1).mean()), 3),
            "empty_rate": round(float((inc.sum(axis=1) == 0).mean()), 5),
            "n_infinite_quantiles": int(np.isinf(q95).sum()),
            "per_class_coverage": pc_cov,
        }

    if maha_scores is not None and maha_thrs is not None:
        ms = np.asarray(maha_scores, dtype=np.float64)
        out["mahalanobis_id_fpr95"] = round(float((ms > maha_thrs[0]).mean()), 4)
        out["mahalanobis_id_fpr99"] = round(float((ms > maha_thrs[1]).mean()), 4)

    if jsd is not None:
        jv = np.asarray(jsd, dtype=np.float64)
        out["epistemic_jsd"] = {
            "mean": round(float(jv.mean()), 5),
            "correct": round(float(jv[corr > 0.5].mean()), 5) if np.any(corr > 0.5) else 0.0,
            "error": round(float(jv[corr < 0.5].mean()), 5) if np.any(corr < 0.5) else 0.0,
        }

    return out


def _recall_at_fpr_ood(y_ood: np.ndarray, scores: np.ndarray, fprs=(0.01, 0.05, 0.10)) -> Dict[str, float]:
    """Tie-safe OOD recall guaranteeing empirical ID FPR <= target `f` (never inflates on constant ties!)."""
    neg = scores[y_ood == 0]
    pos = scores[y_ood == 1]
    if neg.size == 0 or pos.size == 0:
        return {f"fpr<={f:g}": 0.0 for f in fprs}
    # Sort descending and collapse exact tie blocks so FPR is exact
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = (y_ood[order] > 0).astype(np.int64)
    distinct = np.flatnonzero(np.diff(s_sorted))
    idx_blocks = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[idx_blocks].astype(np.float64)
    fps = (1 + idx_blocks - tps).astype(np.float64)
    fpr_arr = fps / float(neg.size)
    tpr_arr = tps / float(pos.size)
    out = {}
    for f in fprs:
        ok = fpr_arr <= (f + 1e-12)
        out[f"fpr<={f:g}"] = round(float(tpr_arr[ok].max()) if np.any(ok) else 0.0, 4)
    return out


def evaluate_class99_ood(
    id_maha: np.ndarray,
    ood_maha: np.ndarray,
    ood_true_targets: np.ndarray,
    *,
    id_jsd: Optional[np.ndarray] = None,
    ood_jsd: Optional[np.ndarray] = None,
    id_probs: Optional[np.ndarray] = None,
    ood_probs: Optional[np.ndarray] = None,
    maha_thrs: Optional[tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Evaluate zero-shot OOD detection on strictly unseen PLAsTiCC Class-99 anomalies (`991..994`)."""
    id_m = np.asarray(id_maha, dtype=np.float64)
    ood_m = np.asarray(ood_maha, dtype=np.float64)
    targs = np.asarray(ood_true_targets, dtype=np.int64)
    if id_m.size == 0 or ood_m.size == 0:
        return {"pooled_class99": {"n_ood": int(ood_m.size), "n_id": int(id_m.size)}, "by_unseen_class": {}}

    # Zero-variance-safe standardization (degenerate signal contributes 0.0 instead of 1e6 swamping!)
    m_mu, m_sd = float(np.mean(id_m)), float(np.std(id_m))
    id_z_m = (id_m - m_mu) / m_sd if m_sd > 1e-12 else np.zeros_like(id_m)
    ood_z_m = (ood_m - m_mu) / m_sd if m_sd > 1e-12 else np.zeros_like(ood_m)

    signals: Dict[str, tuple[np.ndarray, np.ndarray]] = {"mahalanobis": (id_m, ood_m)}
    if id_jsd is not None and ood_jsd is not None:
        id_j = np.asarray(id_jsd, dtype=np.float64)
        ood_j = np.asarray(ood_jsd, dtype=np.float64)
        signals["epistemic_jsd"] = (id_j, ood_j)
        j_mu, j_sd = float(np.mean(id_j)), float(np.std(id_j))
        id_z_j = (id_j - j_mu) / j_sd if j_sd > 1e-12 else np.zeros_like(id_j)
        ood_z_j = (ood_j - j_mu) / j_sd if j_sd > 1e-12 else np.zeros_like(ood_j)
        signals["combined_maha_plus_jsd"] = (id_z_m + id_z_j, ood_z_m + ood_z_j)
    if id_probs is not None and ood_probs is not None:
        ip = np.maximum(np.asarray(id_probs, dtype=np.float64), 0.0)
        op = np.maximum(np.asarray(ood_probs, dtype=np.float64), 0.0)
        ip = ip / np.maximum(ip.sum(axis=1, keepdims=True), 1e-30)
        op = op / np.maximum(op.sum(axis=1, keepdims=True), 1e-30)
        id_ent = -np.sum(np.where(ip > 1e-15, ip * np.log(np.maximum(ip, 1e-15)), 0.0), axis=1)
        ood_ent = -np.sum(np.where(op > 1e-15, op * np.log(np.maximum(op, 1e-15)), 0.0), axis=1)
        signals["predictive_entropy"] = (id_ent, ood_ent)

    def _eval_subset(sub_mask: np.ndarray) -> Dict[str, Any]:
        n_pos = int(sub_mask.sum())
        res: Dict[str, Any] = {"n_ood": n_pos, "n_id": int(id_m.size)}
        if n_pos == 0:
            return res
        y_b = np.r_[np.ones(n_pos, dtype=np.int64), np.zeros(id_m.size, dtype=np.int64)]
        for sname, (s_id, s_ood) in signals.items():
            sc = np.r_[s_ood[sub_mask], s_id]
            roc, pr = binary_roc_pr_auc(sc, y_b)
            res[sname] = {
                "roc_auc": round(roc, 4),
                "pr_auc": round(pr, 4),
                "recall_at_id_fpr": _recall_at_fpr_ood(y_b, sc),
            }
        if maha_thrs is not None:
            res["mahalanobis_gt95_frac"] = round(float((ood_m[sub_mask] > maha_thrs[0]).mean()), 4)
            res["mahalanobis_gt99_frac"] = round(float((ood_m[sub_mask] > maha_thrs[1]).mean()), 4)
        return res

    out: Dict[str, Any] = {"pooled_class99": _eval_subset(np.ones(targs.size, dtype=bool)), "by_unseen_class": {}}
    for tid, tname in OOD_TARGET_NAMES.items():
        sm = targs == tid
        if np.any(sm):
            out["by_unseen_class"][f"{tid}_{tname}"] = _eval_subset(sm)
    return out
