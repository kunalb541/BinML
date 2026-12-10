"""Modal GPU pipeline for BinML-LSST (Rubin Observatory 6-band `ugrizy` continuous-time classifier).

Hardened by Breaker Agents #6 & #7 — ZERO cloud GPUs launched until user review & "go"!

Three clean, zero-leakage stages (all data streamed on Modal's 10 Gbps network — ZERO local bulk downloads!):

  1. `--build-shards` (`sync_plasticc_object_meta` + `build_plasticc_train_supplement_shard` +
     `build_plasticc_source_part` + `stitch_boundary_objects`):
     - Streams `lincc-frameworks/plasticc` (`5` object files + up to `193` source files, stratified
       DDF+WFD when `n_source_files < 193`) AND the official LSST DESC PLAsTiCC Training Release on
       Zenodo DOI `10.5281/zenodo.2539456` (`7,848` objects incl. `102` KN [`100` WFD / `2` DDF],
       verified 0 `object_id` overlap with `lincc`, **ZERO missing-metadata shortcut**: full
       `ra, decl, ddf_bool, hostgal_photoz, hostgal_photoz_err, mwebv, detected_bool`!).
     - Every object carries `is_lincc: bool` so Rubin natural sky priors (`sky_prior`) and pure
       Rubin survey test metrics are computed STRICTLY on unskewed `lincc` objects (`is_lincc=True`)!
     - **Orphan-Safe Boundary-Object Stitching:** Boundary `oid_min`/`oid_max` split across adjacent
       `source/part.{i,i+1}` files are isolated into `boundary/` and stitched ONCE; any orphan whose
       adjacent partner part was NOT downloaded (at `n_source_files < 193`) is cleanly dropped rather
       than silently injecting truncated half-light-curves!
     - **Strict Class-99 OOD Firewall:** 100% of `true_target in {991..995}` routed exclusively to
       `ood_class99/`. Zero spectroscopic-redshift leakage (`hostgal_specz` strictly ignored).

  2. `--train --seed S` (`train_lsst_on_gpu`):
     - Streaming per-class reservoir capping during `train` load + lazy `vc`/`te`/`ood` loading +
       `np.intersect1d` disjoint verification -> comfortably fits in 48 GiB even across ALL 193 files!
     - **Single-Weighting + LogitNorm `(T_base, b_base)` + Exact Dual-Mode Bayes Prior Shift:**
       Tempered sampling ONLY (`(w_c / counts)**0.55`, unweighted CE) with exact `train_effective_prior`
       (`P_eff`). Fits `(T_base, b_base)` on `Val-Select` reweighted strictly to `P_eff` (fixing
       LogitNorm unit-sphere marginal distortion!), then analytically shifts to BOTH:
         - **Malz+2019 PLAsTiCC mode:** `z_plasticc = z_base + log(pi_plasticc / P_eff)`
         - **Rubin Natural-Sky mode:** `z_sky = z_base + log(pi_sky / P_eff)` (pure `lincc` `pi_sky`!)
     - **Zero-Sync Vectorized On-GPU Causal Prefix / Band / Obs Dropout Augmentation**
       (`horizon ~ LogUniform(2, 180) d`) recomputing `ch1`, `ch5` (`dt_any`), `ch6` (`dt_same`),
       `ch7` (`slope_same`), and all `30` `band_stats` strictly on visible tokens with ZERO CUDA syncs!
     - **Disjoint Mahalanobis OOD:** Fits `(class_means, precision)` on `Val-Select` (with `train`
       rare-class fallback), then scores strictly disjoint `Val-Cal` to set `(thr_95, thr_99)`.
     - **Exact-Order-Statistic Finite Mondrian Conformal Guard:** Uses exact `k = ceil((n+1)*(1-alpha))`
       order statistics (`n >= 19` at `alpha=0.05`) with superclass/pooled fallback for finite `q95`.

  3. `--eval-ensemble ckpt1,ckpt2,ckpt3` (`eval_lsst_ensemble_on_vol`):
     - Full 3-stage zero-leakage dual-mode (`PLAsTiCC` & `Rubin-Sky`) post-ensemble calibration:
       - Stage 1 (`Val-Select`): uniform-prior likelihood mixture -> `(T_ens, b_ens)` in uniform space
         -> analytical Bayes shift to BOTH `PLAsTiCC` AND pure-`lincc` `Rubin-Sky` (never distorting
         `target_prior` by `1 / T_ens`!) + prior-invariant epistemic JSD!
       - Stage 2 (`Val-Cal`): `conformal_q95_plasticc`, `conformal_q95_sky`, & continuous `ens_maha_thrs`.
       - Stage 3 (`Untouched Test` [both pure-`lincc` & pooled] + `Zero-Shot Unseen Class-99 OOD 991..994`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-v1")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=True)

lsst_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "numpy>=1.26",
        "scipy>=1.12",
        "pyarrow>=15",
        "pandas>=2.2",
        "httpx>=0.27",
    )
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
)

# Verified DDF/WFD partition boundary in `lincc-frameworks/plasticc`:
# part.3 max oid = 342,868  <  part.4 min oid = 1,000,183 (ZERO objects span part.3 -> part.4!)
DDF_LAST_PART_IDX: int = 3
WFD_FIRST_PART_IDX: int = 4


def _select_stratified_source_parts(n_source_files: int, total_parts: int = 193) -> List[int]:
    """Select DDF (`0..3`) + WFD (`4..192`) source parts proportionally (exact length, no 5x DDF skew)."""
    if n_source_files <= 0:
        return []
    if n_source_files == 1:
        return [0]
    if n_source_files >= total_parts:
        return list(range(total_parts))
    n_ddf = max(1, min(4, round(n_source_files * (4.0 / total_parts))))
    n_wfd = max(1, min(total_parts - 4, n_source_files - n_ddf))
    ddf_idx = list(range(n_ddf))
    wfd_idx = sorted(set(np.linspace(4, total_parts - 1, n_wfd).round().astype(int).tolist()))
    return ddf_idx + wfd_idx


def _exact_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact split-conformal order statistic `scores_sorted[ceil((n+1)*(1-alpha)) - 1]` (or +inf if insufficient)."""
    s = np.asarray(scores, dtype=np.float64)
    n = int(s.size)
    if n == 0:
        return float("inf")
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    if k > n:
        return float("inf")
    return float(np.sort(s)[max(k - 1, 0)])


def _fit_finite_mondrian_q95(probs: np.ndarray, labels: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, List[str]]:
    """Fit exact-order-statistic Mondrian conformal quantiles with superclass/pooled fallback for `nc < 19`."""
    from pipeline.lsst.classes_lsst import CLASS_NAMES_LSST, CLASS_TO_SUPERCLASS_LSST, N_CLASSES_LSST
    from pipeline.v2.calibrate import fit_mondrian_conformal

    q = fit_mondrian_conformal(probs, labels, n_classes=N_CLASSES_LSST, alpha=alpha)
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    scores_all = 1.0 - p[np.arange(y.size), y]
    q_pooled = _exact_conformal_quantile(scores_all, alpha)
    if not np.isfinite(q_pooled) and scores_all.size > 0:
        q_pooled = float(np.max(scores_all))
    min_finite_n = int(math.ceil((1.0 - alpha) / max(alpha, 1e-12)))  # exact 19 at alpha=0.05

    fallback_classes: List[str] = []
    for c in range(N_CLASSES_LSST):
        if np.isfinite(q[c]):
            continue
        fallback_classes.append(CLASS_NAMES_LSST[c])
        sc_id = CLASS_TO_SUPERCLASS_LSST[c]
        sc_members = [j for j in range(N_CLASSES_LSST) if CLASS_TO_SUPERCLASS_LSST[j] == sc_id]
        m_sc = np.isin(y, sc_members)
        if int(m_sc.sum()) >= min_finite_n:
            q_sc = _exact_conformal_quantile(scores_all[m_sc], alpha)
            q[c] = q_sc if np.isfinite(q_sc) else q_pooled
        else:
            q[c] = q_pooled
    return q, fallback_classes


def _compute_pure_lincc_sky_prior(labels: np.ndarray, is_lincc: Optional[np.ndarray], n_classes: int) -> np.ndarray:
    """Estimate Rubin natural-sky class prior STRICTLY on unskewed `lincc` objects (no supplement KN inflation!)."""
    y = np.asarray(labels, dtype=np.int64)
    if is_lincc is not None:
        m = np.asarray(is_lincc, dtype=np.bool_)
        if np.any(m):
            y = y[m]
    cnt = np.bincount(y, minlength=n_classes).astype(np.float64)
    return np.maximum(cnt, 1.0) / max(float(np.maximum(cnt, 1.0).sum()), 1.0)


def _parquet_oid_min_max(pf: Any, col_name: str = "object_id") -> Optional[Tuple[int, int]]:
    """Return exact `(min, max)` of `col_name` across ALL Parquet row groups (never row-group-0-only!)."""
    col_i = pf.schema_arrow.get_field_index(col_name)
    if col_i < 0 or pf.num_row_groups == 0:
        return None
    mins, maxs = [], []
    for rg in range(pf.num_row_groups):
        st = pf.metadata.row_group(rg).column(col_i).statistics
        if st is None or not st.has_min_max:
            return None
        mins.append(int(st.min))
        maxs.append(int(st.max))
    return min(mins), max(maxs)


def _filter_complete_boundary_oids(
    b_df: Any,
    processed_parts: Sequence[int],
    total_parts: int = 193,
) -> Tuple[Any, int]:
    """Keep ONLY boundary objects whose adjacent partner part(s) were processed (drops truncated orphans!)."""
    part_set = set(int(p) for p in processed_parts)
    if b_df.empty:
        return b_df, 0
    keep_oids = set()
    n_orphans = 0
    for oid, grp in b_df.groupby("object_id", sort=False):
        complete = True
        for p_idx, is_min, is_max in zip(
            grp["_part_idx"].tolist(), grp["_is_min"].tolist(), grp["_is_max"].tolist()
        ):
            p = int(p_idx)
            if bool(is_min) and p > 0 and p != WFD_FIRST_PART_IDX:
                if (p - 1) not in part_set:
                    complete = False
                    break
            if bool(is_max) and p < (total_parts - 1) and p != DDF_LAST_PART_IDX:
                if (p + 1) not in part_set:
                    complete = False
                    break
        if complete:
            keep_oids.add(int(oid))
        else:
            n_orphans += 1
    if not keep_oids:
        return b_df.iloc[:0].copy(), n_orphans
    return b_df[b_df["object_id"].isin(keep_oids)].copy(), n_orphans


def calibrate_and_evaluate_lsst_ensemble_arrays(
    *,
    member_calibrators: Sequence[Any],
    member_source_priors: Sequence[np.ndarray],
    vs_raw_logits: Sequence[np.ndarray],
    vs_labels: np.ndarray,
    vs_is_lincc: Optional[np.ndarray],
    vc_raw_logits: Sequence[np.ndarray],
    vc_labels: np.ndarray,
    vc_maha_norm: np.ndarray,
    te_raw_logits: Sequence[np.ndarray],
    te_labels: np.ndarray,
    te_ddf: np.ndarray,
    te_is_lincc: Optional[np.ndarray],
    te_maha_norm: np.ndarray,
    ood_raw_logits: Sequence[np.ndarray],
    ood_true_targets: np.ndarray,
    ood_maha_norm: np.ndarray,
) -> Dict[str, Any]:
    """Pure-NumPy 3-stage dual-mode (`PLAsTiCC` & `Rubin-Sky`) ensemble calibration & Class-99 OOD evaluation.

    Shared single source of truth testable directly on CPU and matching `broker_adapter.score_lsst_tokenized_ensemble`
    to machine precision (`< 1e-12`)!
    """
    from pipeline.lsst.classes_lsst import N_CLASSES_LSST, PLASTICC_WEIGHTS
    from pipeline.lsst.metrics_lsst import (
        apply_ensemble_prior_mode_probs,
        evaluate_class99_ood,
        fit_lsst_base_calibration,
        mix_ensemble_uniform_log_likelihoods,
        summarize_lsst_classification,
    )

    pi_unif = np.full(N_CLASSES_LSST, 1.0 / N_CLASSES_LSST, dtype=np.float64)
    plasticc_prior = PLASTICC_WEIGHTS / PLASTICC_WEIGHTS.sum()
    sky_prior = _compute_pure_lincc_sky_prior(vs_labels, vs_is_lincc, N_CLASSES_LSST)

    # Stage 1 (`Val-Select`): Mix in uniform-likelihood space -> fit `(T_ens, b_ens)` strictly on `pi_unif`
    vs_lp_unif, _ = mix_ensemble_uniform_log_likelihoods(vs_raw_logits, member_calibrators, member_source_priors)
    ens_cal = fit_lsst_base_calibration(
        vs_lp_unif,
        vs_labels,
        pi_unif,
        normalize_logits=False,
        fit_bias=True,
    )

    # Stage 2 (`Val-Cal`): Fit BOTH `PLAsTiCC` and `Rubin-Sky` finite Mondrian q95 + continuous Mahalanobis thrs
    vc_lp_unif, _ = mix_ensemble_uniform_log_likelihoods(vc_raw_logits, member_calibrators, member_source_priors)
    vc_probs_pl = apply_ensemble_prior_mode_probs(vc_lp_unif, ens_cal, target_prior=plasticc_prior)
    vc_probs_sky = apply_ensemble_prior_mode_probs(vc_lp_unif, ens_cal, target_prior=sky_prior)
    q95_pl, fb_pl = _fit_finite_mondrian_q95(vc_probs_pl, vc_labels, alpha=0.05)
    q95_sky, fb_sky = _fit_finite_mondrian_q95(vc_probs_sky, vc_labels, alpha=0.05)
    ens_maha_thrs = (
        float(np.percentile(vc_maha_norm, 95.0)),
        float(np.percentile(vc_maha_norm, 99.0)),
    )

    # Stage 3 (`Untouched Test` [both pure-lincc AND pooled] + `Unseen Class-99 OOD`)
    te_lp_unif, te_jsd = mix_ensemble_uniform_log_likelihoods(te_raw_logits, member_calibrators, member_source_priors)
    te_probs_pl = apply_ensemble_prior_mode_probs(te_lp_unif, ens_cal, target_prior=plasticc_prior)
    te_probs_sky = apply_ensemble_prior_mode_probs(te_lp_unif, ens_cal, target_prior=sky_prior)

    ood_lp_unif, ood_jsd = mix_ensemble_uniform_log_likelihoods(ood_raw_logits, member_calibrators, member_source_priors)
    ood_probs_pl = apply_ensemble_prior_mode_probs(ood_lp_unif, ens_cal, target_prior=plasticc_prior)

    te_sum_pl_all = summarize_lsst_classification(
        te_probs_pl, te_labels,
        ddf=te_ddf, conformal_q95=q95_pl, maha_scores=te_maha_norm, maha_thrs=ens_maha_thrs, jsd=te_jsd,
    )
    te_sum_sky_all = summarize_lsst_classification(
        te_probs_sky, te_labels,
        ddf=te_ddf, conformal_q95=q95_sky, maha_scores=te_maha_norm, maha_thrs=ens_maha_thrs, jsd=te_jsd,
    )

    if te_is_lincc is not None and np.any(te_is_lincc) and not np.all(te_is_lincc):
        ml = np.asarray(te_is_lincc, dtype=np.bool_)
        te_sum_pl_lincc = summarize_lsst_classification(
            te_probs_pl[ml], te_labels[ml],
            ddf=te_ddf[ml], conformal_q95=q95_pl, maha_scores=te_maha_norm[ml], maha_thrs=ens_maha_thrs, jsd=te_jsd[ml],
        )
        te_sum_sky_lincc = summarize_lsst_classification(
            te_probs_sky[ml], te_labels[ml],
            ddf=te_ddf[ml], conformal_q95=q95_sky, maha_scores=te_maha_norm[ml], maha_thrs=ens_maha_thrs, jsd=te_jsd[ml],
        )
        ood_id_maha = te_maha_norm[ml]
        ood_id_jsd = te_jsd[ml]
        ood_id_probs = te_probs_pl[ml]
    else:
        te_sum_pl_lincc = te_sum_pl_all
        te_sum_sky_lincc = te_sum_sky_all
        ood_id_maha = te_maha_norm
        ood_id_jsd = te_jsd
        ood_id_probs = te_probs_pl

    ood_sum = evaluate_class99_ood(
        ood_id_maha, ood_maha_norm, ood_true_targets,
        id_jsd=ood_id_jsd, ood_jsd=ood_jsd, id_probs=ood_id_probs, ood_probs=ood_probs_pl, maha_thrs=ens_maha_thrs,
    )

    return {
        "ens_calibration": ens_cal.to_dict(),
        "ens_temperature": float(ens_cal.temperature),
        "ens_bias": ens_cal.prior_bias.tolist(),
        "member_source_priors": [np.asarray(p, dtype=np.float64).tolist() for p in member_source_priors],
        "plasticc_prior": plasticc_prior.tolist(),
        "sky_prior": sky_prior.tolist(),
        "ens_maha_thresholds": list(ens_maha_thrs),
        "conformal_q95_plasticc": q95_pl.tolist(),
        "conformal_fallback_classes_plasticc": fb_pl,
        "conformal_q95_sky": q95_sky.tolist(),
        "conformal_fallback_classes_sky": fb_sky,
        "test_summary_plasticc_mode": te_sum_pl_lincc,
        "test_summary_plasticc_mode_all": te_sum_pl_all,
        "test_summary_sky_mode": te_sum_sky_lincc,
        "test_summary_sky_mode_all": te_sum_sky_all,
        "ood_class99_summary": ood_sum,
    }


def _download_with_retry(url: str, dest: Path, max_attempts: int = 6) -> None:
    """Stream-download a file atomically with exponential backoff and HTTP 429 Retry-After handling."""
    import random
    import httpx

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(max_attempts):
        try:
            with httpx.stream("GET", url, timeout=300.0, follow_redirects=True) as r:
                if r.status_code == 429 and attempt < max_attempts - 1:
                    ra = float(r.headers.get("Retry-After", 5 * (2 ** attempt)))
                    time.sleep(min(ra, 60.0) + random.uniform(0.5, 2.5))
                    continue
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in r.iter_bytes(2 * 1024 * 1024):
                        f.write(ch)
            tmp.replace(dest)
            return
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(4 * (2 ** attempt), 60.0) + random.uniform(0.5, 2.0))


@app.function(image=lsst_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1800)
def sync_plasticc_object_meta() -> str:
    """Download all 5 `lincc-frameworks/plasticc` object metadata files + Zenodo 2539456 full train files once."""
    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.datasets_lsst import (
        LINCC_PLASTICC_BASE,
        ZENODO_PLASTICC_TRAIN_LC_URL,
        ZENODO_PLASTICC_TRAIN_META_URL,
    )

    mdir = Path("/vol/lsst_plasticc/meta")
    mdir.mkdir(parents=True, exist_ok=True)
    files = [(f"object_part_{i}.parquet", f"{LINCC_PLASTICC_BASE}object/part.{i}.parquet") for i in range(5)]
    files.extend([
        ("zenodo_plasticc_train_metadata.csv.gz", ZENODO_PLASTICC_TRAIN_META_URL),
        ("zenodo_plasticc_train_lightcurves.csv.gz", ZENODO_PLASTICC_TRAIN_LC_URL),
    ])
    for fname, url in files:
        dest = mdir / fname
        if dest.is_file():
            continue
        _download_with_retry(url, dest)
    vol.commit()
    return str(mdir)


@app.function(image=lsst_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1800)
def build_plasticc_train_supplement_shard(shard_subdir: str = "lsst_plasticc/shards_v1") -> Dict[str, int]:
    """Ingest official Zenodo 2539456 PLAsTiCC training release (7,848 objs incl. 102 KN, 100% complete metadata!).

    Replaces `MultimodalUniverse/plasticc` (which stripped ra, decl, mwebv, ddf_bool, hostgal_photoz_err,
    and detected_bool, creating a ~540x KN metadata-provenance shortcut!). Tags `is_lincc=False` so
    natural Rubin sky priors and pure-Rubin test summaries remain strictly unskewed.
    """
    import pandas as pd

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.datasets_lsst import (
        VALID_SPLITS_LSST,
        assert_no_ood_in_training_shard,
        map_plasticc_label,
        pack_lsst_records_to_shard,
        save_lsst_shard,
        split_object_id,
        tokenize_plasticc_object,
    )

    out_root = Path("/vol") / shard_subdir
    done_m = out_root / ".done_zenodo_train"
    if done_m.is_file():
        return json.loads(done_m.read_text())

    meta_df = pd.read_csv(
        "/vol/lsst_plasticc/meta/zenodo_plasticc_train_metadata.csv.gz",
        usecols=["object_id", "ra", "decl", "ddf_bool", "hostgal_photoz", "hostgal_photoz_err", "mwebv", "target"],
    ).drop_duplicates("object_id").set_index("object_id")
    lc_df = pd.read_csv(
        "/vol/lsst_plasticc/meta/zenodo_plasticc_train_lightcurves.csv.gz",
        usecols=["object_id", "mjd", "passband", "flux", "flux_err", "detected_bool"],
    )
    lc_df.sort_values(["object_id", "mjd"], kind="mergesort", inplace=True)

    oids = lc_df["object_id"].to_numpy(dtype=np.int64)
    mjds = lc_df["mjd"].to_numpy(dtype=np.float64)
    pbs = lc_df["passband"].to_numpy()
    fls = lc_df["flux"].to_numpy(dtype=np.float64)
    fes = lc_df["flux_err"].to_numpy(dtype=np.float64)
    dets = lc_df["detected_bool"].fillna(False).to_numpy(dtype=np.bool_)
    u_oids, starts, counts = np.unique(oids, return_index=True, return_counts=True)
    meta_sub = meta_df.reindex(u_oids)

    buckets: Dict[str, List[Dict[str, Any]]] = {sp: [] for sp in VALID_SPLITS_LSST}
    for idx_u, (oid, st, cnt) in enumerate(zip(u_oids, starts, counts)):
        mrow = meta_sub.iloc[idx_u]
        if pd.isna(mrow["target"]):
            continue
        oid_i = int(oid)
        cls_idx, raw_tid = map_plasticc_label(int(mrow["target"]))
        sp = split_object_id(oid_i, true_target=raw_tid)
        a, b_ = int(st), int(st + cnt)
        tok = tokenize_plasticc_object(
            mjd=mjds[a:b_],
            passband=pbs[a:b_],
            flux=fls[a:b_],
            flux_err=fes[a:b_],
            detected_bool=dets[a:b_],
            meta_row=mrow.to_dict(),
        )
        if tok["n_valid"] < 3:
            continue
        tok["label"] = cls_idx
        tok["true_target"] = raw_tid
        tok["object_id"] = oid_i
        tok["ddf"] = bool(pd.notna(mrow["ddf_bool"]) and float(mrow["ddf_bool"]) > 0.0)
        tok["is_lincc"] = False
        buckets[sp].append(tok)

    written: Dict[str, int] = {}
    for sp, recs in buckets.items():
        if not recs:
            written[sp] = 0
            continue
        shard = pack_lsst_records_to_shard(recs)
        assert_no_ood_in_training_shard(shard, sp)
        save_lsst_shard(out_root / sp / f"plasticc_{sp}_zenodo_train.npz", shard)
        written[sp] = len(recs)
    done_m.parent.mkdir(parents=True, exist_ok=True)
    done_m.write_text(json.dumps(written))
    vol.commit()
    print(f"[LSST build Zenodo train] DONE -> {written}", flush=True)
    return written


@app.function(image=lsst_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1800, max_containers=8)
def build_plasticc_source_part(
    part_idx: int,
    shard_subdir: str = "lsst_plasticc/shards_v1",
    total_parts: int = 193,
) -> Dict[str, Any]:
    """Stream one `lincc-frameworks/plasticc` source part, isolating boundary object_ids for orphan-safe stitching."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.datasets_lsst import (
        LINCC_PLASTICC_BASE,
        VALID_SPLITS_LSST,
        assert_no_ood_in_training_shard,
        map_plasticc_label,
        pack_lsst_records_to_shard,
        save_lsst_shard,
        split_object_id,
        tokenize_plasticc_object,
    )

    t0 = time.perf_counter()
    out_root = Path("/vol") / shard_subdir
    done_marker = out_root / f".done_part_{part_idx:03d}"
    if done_marker.is_file():
        return {"part_idx": part_idx, "cached": True}

    src_url = f"{LINCC_PLASTICC_BASE}source/part.{part_idx}.parquet"
    tmp_pq = Path(f"/tmp/plasticc_src_{part_idx}.parquet")
    _download_with_retry(src_url, tmp_pq)

    df = pq.read_table(str(tmp_pq), columns=["object_id", "mjd", "passband", "flux", "flux_err", "detected_bool"]).to_pandas()
    tmp_pq.unlink(missing_ok=True)
    if df.empty:
        done_marker.parent.mkdir(parents=True, exist_ok=True)
        done_marker.write_text(json.dumps({sp: 0 for sp in VALID_SPLITS_LSST}))
        vol.commit()
        return {"part_idx": part_idx, "counts": {sp: 0 for sp in VALID_SPLITS_LSST}}

    df.sort_values("object_id", kind="mergesort", inplace=True)

    # Isolate boundary oid_min / oid_max with explicit side tags for orphan-safe stitching
    oid_min, oid_max = int(df["object_id"].iloc[0]), int(df["object_id"].iloc[-1])
    boundary_ids = set()
    if part_idx > 0 and part_idx != WFD_FIRST_PART_IDX:
        boundary_ids.add(oid_min)
    if part_idx < total_parts - 1 and part_idx != DDF_LAST_PART_IDX:
        boundary_ids.add(oid_max)
    if boundary_ids:
        b_mask = df["object_id"].isin(boundary_ids)
        b_df = df[b_mask].copy()
        b_df["_part_idx"] = int(part_idx)
        b_df["_is_min"] = (b_df["object_id"] == oid_min) & (part_idx > 0 and part_idx != WFD_FIRST_PART_IDX)
        b_df["_is_max"] = (b_df["object_id"] == oid_max) & (part_idx < total_parts - 1 and part_idx != DDF_LAST_PART_IDX)
        b_dir = out_root / "boundary"
        b_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(b_df, preserve_index=False), b_dir / f"boundary_{part_idx:03d}.parquet")
        df = df[~b_mask]

    written: Dict[str, int] = {sp: 0 for sp in VALID_SPLITS_LSST}
    if not df.empty:
        oids = df["object_id"].to_numpy(dtype=np.int64)
        mjds = df["mjd"].to_numpy(dtype=np.float64)
        pbs = df["passband"].to_numpy()
        fls = df["flux"].to_numpy(dtype=np.float64)
        fes = df["flux_err"].to_numpy(dtype=np.float64)
        dets = df["detected_bool"].fillna(False).to_numpy(dtype=np.bool_)
        u_oids, starts, counts = np.unique(oids, return_index=True, return_counts=True)

        # Load only object metadata files whose ALL-row-group [min, max] overlaps [u_oids[0], u_oids[-1]]
        meta_cols = ["object_id", "ra", "decl", "ddf_bool", "hostgal_photoz", "hostgal_photoz_err", "mwebv", "true_target"]
        meta_parts = []
        lo_oid, hi_oid = int(u_oids[0]), int(u_oids[-1])
        for i in range(5):
            pf = pq.ParquetFile(f"/vol/lsst_plasticc/meta/object_part_{i}.parquet")
            mm = _parquet_oid_min_max(pf, "object_id")
            if mm is not None and (mm[1] < lo_oid or mm[0] > hi_oid):
                continue
            meta_parts.append(pf.read(columns=meta_cols).to_pandas())

        if meta_parts:
            meta_all = pd.concat(meta_parts, ignore_index=True).drop_duplicates("object_id").set_index("object_id")
            meta_sub = meta_all.reindex(u_oids)
            del meta_parts, meta_all

            buckets: Dict[str, List[Dict[str, Any]]] = {sp: [] for sp in VALID_SPLITS_LSST}
            for idx_u, (oid, st, cnt) in enumerate(zip(u_oids, starts, counts)):
                mrow = meta_sub.iloc[idx_u]
                if pd.isna(mrow["true_target"]):
                    continue
                oid_i = int(oid)
                cls_idx, raw_tid = map_plasticc_label(int(mrow["true_target"]))
                sp = split_object_id(oid_i, true_target=raw_tid)

                a, b_ = int(st), int(st + cnt)
                tok = tokenize_plasticc_object(
                    mjd=mjds[a:b_], passband=pbs[a:b_], flux=fls[a:b_], flux_err=fes[a:b_],
                    detected_bool=dets[a:b_], meta_row=mrow.to_dict(),
                )
                if tok["n_valid"] < 3:
                    continue
                tok["label"] = cls_idx
                tok["true_target"] = raw_tid
                tok["object_id"] = oid_i
                tok["ddf"] = bool(pd.notna(mrow["ddf_bool"]) and float(mrow["ddf_bool"]) > 0.0)
                tok["is_lincc"] = True
                buckets[sp].append(tok)

            for sp, recs in buckets.items():
                if not recs:
                    continue
                shard = pack_lsst_records_to_shard(recs)
                assert_no_ood_in_training_shard(shard, sp)
                save_lsst_shard(out_root / sp / f"plasticc_{sp}_{part_idx:03d}.npz", shard)
                written[sp] = len(recs)

    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(json.dumps(written))
    vol.commit()
    print(f"[LSST build part {part_idx:03d}] DONE in {time.perf_counter()-t0:.1f}s -> {written}", flush=True)
    return {"part_idx": part_idx, "counts": written}


@app.function(image=lsst_image, cpu=4, memory=16384, volumes={"/vol": vol}, timeout=1800)
def stitch_boundary_objects(
    part_ids: List[int],
    shard_subdir: str = "lsst_plasticc/shards_v1",
    total_parts: int = 193,
) -> Dict[str, Any]:
    """Stitch ONLY complete boundary object_ids whose adjacent partner part(s) were processed (drops orphans!)."""
    import pandas as pd
    import pyarrow.parquet as pq

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.datasets_lsst import (
        VALID_SPLITS_LSST,
        assert_no_ood_in_training_shard,
        map_plasticc_label,
        pack_lsst_records_to_shard,
        save_lsst_shard,
        split_object_id,
        tokenize_plasticc_object,
    )

    out_root = Path("/vol") / shard_subdir
    b_dir = out_root / "boundary"
    b_files = [b_dir / f"boundary_{int(p):03d}.parquet" for p in sorted(set(part_ids))]
    b_files = [f for f in b_files if f.is_file()]
    if not b_files:
        for sp in VALID_SPLITS_LSST:
            (out_root / sp / f"plasticc_{sp}_boundary.npz").unlink(missing_ok=True)
        vol.commit()
        return {"written": {sp: 0 for sp in VALID_SPLITS_LSST}, "orphans_dropped": 0}

    df_raw = pd.concat([pq.read_table(str(f)).to_pandas() for f in b_files], ignore_index=True)
    df, n_orphans = _filter_complete_boundary_oids(df_raw, part_ids, total_parts=total_parts)
    if df.empty:
        for sp in VALID_SPLITS_LSST:
            (out_root / sp / f"plasticc_{sp}_boundary.npz").unlink(missing_ok=True)
        vol.commit()
        print(f"[LSST stitch boundary] 0 complete boundary objects ({n_orphans} single-side orphans safely dropped)", flush=True)
        return {"written": {sp: 0 for sp in VALID_SPLITS_LSST}, "orphans_dropped": n_orphans}

    df.sort_values(["object_id", "mjd"], kind="mergesort", inplace=True)
    meta_cols = ["object_id", "ra", "decl", "ddf_bool", "hostgal_photoz", "hostgal_photoz_err", "mwebv", "true_target"]
    meta_all = pd.concat(
        [pq.read_table(f"/vol/lsst_plasticc/meta/object_part_{i}.parquet", columns=meta_cols).to_pandas() for i in range(5)],
        ignore_index=True,
    ).drop_duplicates("object_id").set_index("object_id")

    oids = df["object_id"].to_numpy(dtype=np.int64)
    mjds = df["mjd"].to_numpy(dtype=np.float64)
    pbs = df["passband"].to_numpy()
    fls = df["flux"].to_numpy(dtype=np.float64)
    fes = df["flux_err"].to_numpy(dtype=np.float64)
    dets = df["detected_bool"].fillna(False).to_numpy(dtype=np.bool_)
    u_oids, starts, counts = np.unique(oids, return_index=True, return_counts=True)
    meta_sub = meta_all.reindex(u_oids)

    buckets: Dict[str, List[Dict[str, Any]]] = {sp: [] for sp in VALID_SPLITS_LSST}
    for idx_u, (oid, st, cnt) in enumerate(zip(u_oids, starts, counts)):
        mrow = meta_sub.iloc[idx_u]
        if pd.isna(mrow["true_target"]):
            continue
        oid_i = int(oid)
        cls_idx, raw_tid = map_plasticc_label(int(mrow["true_target"]))
        sp = split_object_id(oid_i, true_target=raw_tid)
        a, b_ = int(st), int(st + cnt)
        tok = tokenize_plasticc_object(
            mjd=mjds[a:b_], passband=pbs[a:b_], flux=fls[a:b_], flux_err=fes[a:b_],
            detected_bool=dets[a:b_], meta_row=mrow.to_dict(),
        )
        if tok["n_valid"] < 3:
            continue
        tok["label"] = cls_idx
        tok["true_target"] = raw_tid
        tok["object_id"] = oid_i
        tok["ddf"] = bool(pd.notna(mrow["ddf_bool"]) and float(mrow["ddf_bool"]) > 0.0)
        tok["is_lincc"] = True
        buckets[sp].append(tok)

    written: Dict[str, int] = {}
    for sp, recs in buckets.items():
        b_path = out_root / sp / f"plasticc_{sp}_boundary.npz"
        if not recs:
            b_path.unlink(missing_ok=True)
            written[sp] = 0
            continue
        shard = pack_lsst_records_to_shard(recs)
        assert_no_ood_in_training_shard(shard, sp)
        save_lsst_shard(b_path, shard)
        written[sp] = len(recs)
    vol.commit()
    print(f"[LSST stitch boundary] Stitched {len(u_oids)} complete objects ({n_orphans} orphans dropped) -> {written}", flush=True)
    return {"written": written, "orphans_dropped": n_orphans}


def _load_split_streaming(
    root: Path,
    split_name: str,
    *,
    max_per_class: int = 0,
    seed: int = 1,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Memory-safe shard loader: optionally caps dominant classes per-shard BEFORE concat!"""
    from pipeline.lsst.classes_lsst import N_CLASSES_LSST
    from pipeline.lsst.datasets_lsst import assert_no_ood_in_training_shard, load_lsst_shard

    files = sorted((root / split_name).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No shards found for split '{split_name}' in {root / split_name}")

    all_oids = []
    tot_counts = np.zeros(N_CLASSES_LSST, dtype=np.int64)
    for f in files:
        with np.load(f) as d:
            all_oids.append(d["object_id"].astype(np.int64))
            labs = d["label"]
            if split_name in ("train", "val_select", "val_cal"):
                assert_no_ood_in_training_shard({"label": labs, "true_target": d["true_target"]}, split_name)
                for c in range(N_CLASSES_LSST):
                    tot_counts[c] += int((labs == c).sum())
    full_oids = np.concatenate(all_oids, axis=0)

    rng = np.random.default_rng(seed)
    keep_prob = np.ones(N_CLASSES_LSST, dtype=np.float64)
    if max_per_class > 0 and split_name == "train":
        for c in range(N_CLASSES_LSST):
            if tot_counts[c] > max_per_class:
                keep_prob[c] = float(max_per_class) / float(tot_counts[c])

    kept_parts: List[Dict[str, np.ndarray]] = []
    for f in files:
        sh = load_lsst_shard(f)
        if "is_lincc" not in sh:
            sh["is_lincc"] = np.ones(sh["label"].shape, dtype=np.bool_)
        if max_per_class > 0 and split_name == "train":
            labs = sh["label"].astype(np.int64)
            u = rng.random(labs.size)
            m = u < keep_prob[labs]
            if not np.any(m):
                continue
            sh = {k: v[m] for k, v in sh.items()}
        kept_parts.append(sh)

    merged = {k: np.concatenate([p[k] for p in kept_parts], axis=0) for k in kept_parts[0]}
    del kept_parts
    return merged, full_oids


@app.function(
    image=lsst_image,
    gpu=["L40S", "A100-40GB", "A100-80GB", "A10G"],
    cpu=8,
    memory=49152,
    volumes={"/vol": vol},
    timeout=14400,
)
def train_lsst_on_gpu(
    seed: int = 1,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    d_model: int = 128,
    n_layers: int = 5,
    shard_subdir: str = "lsst_plasticc/shards_v1",
    ckpt_tag: str = "v1",
    max_per_class_train: int = 60_000,
) -> Dict[str, Any]:
    """Train one `BinMLv6LSST` seed with single-weighting, LogitNorm (T,b), dual-mode shift & disjoint OOD."""
    import gc
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.classes_lsst import N_CLASSES_LSST, PLASTICC_WEIGHTS
    from pipeline.lsst.datasets_lsst import verify_disjoint_splits
    from pipeline.lsst.metrics_lsst import (
        apply_bayes_prior_shift,
        evaluate_class99_ood,
        fit_lsst_base_calibration,
        plasticc_weighted_log_loss,
        summarize_lsst_classification,
    )
    from pipeline.lsst.model_lsst import BinMLv6LSST, apply_lsst_train_augmentations
    from pipeline.v2.calibrate import MahalanobisOODParams, _softmax_np, fit_mahalanobis_ood

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    root = Path("/vol") / shard_subdir

    # Verify strict 5-way disjointness + zero intra-split duplicates BEFORE touching training!
    oid_map: Dict[str, np.ndarray] = {}
    for sp in ("train", "val_select", "val_cal", "test", "ood_class99"):
        sp_files = sorted((root / sp).glob("*.npz"))
        if not sp_files:
            raise FileNotFoundError(f"Missing shards in {root / sp}")
        parts_o = []
        for f in sp_files:
            with np.load(f) as d:
                parts_o.append(d["object_id"].astype(np.int64))
        oid_map[sp] = np.concatenate(parts_o, axis=0)
    verify_disjoint_splits(oid_map)
    del oid_map

    # Load ONLY train (streaming capped!) + val_select during training -> low RAM even at 193 parts!
    tr, _ = _load_split_streaming(root, "train", max_per_class=max_per_class_train, seed=seed)
    vs, _ = _load_split_streaming(root, "val_select")

    # Single-source tempered sampling (NO double-weighting in cross_entropy!)
    tr_y = tr["label"].astype(np.int64)
    counts_tr = np.bincount(tr_y, minlength=N_CLASSES_LSST).astype(np.float64)
    cls_sample_w = np.where(counts_tr > 0, (PLASTICC_WEIGHTS / np.maximum(counts_tr, 1.0)) ** 0.55, 0.0)
    p_eff_raw = counts_tr * cls_sample_w
    train_effective_prior = p_eff_raw / np.maximum(p_eff_raw.sum(), 1e-12)
    plasticc_prior = PLASTICC_WEIGHTS / PLASTICC_WEIGHTS.sum()
    sky_prior = _compute_pure_lincc_sky_prior(vs["label"], vs.get("is_lincc"), N_CLASSES_LSST)

    per_sample_w = torch.from_numpy(cls_sample_w[tr_y]).double()
    sampler = WeightedRandomSampler(per_sample_w, num_samples=len(tr_y), replacement=True)

    tr_ds = TensorDataset(
        torch.from_numpy(tr["obs_feats"]),
        torch.from_numpy(tr["times"]),
        torch.from_numpy(tr["bands"]),
        torch.from_numpy(tr["valid"]),
        torch.from_numpy(tr["meta"]),
        torch.from_numpy(tr["band_stats"]),
        torch.from_numpy(tr_y),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True, drop_last=True)

    model = BinMLv6LSST(d_model=d_model, n_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    @torch.no_grad()
    def _infer_all(d: Dict[str, np.ndarray], bs: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        model.eval()
        n = int(d["label"].shape[0])
        if n == 0:
            return np.zeros((0, N_CLASSES_LSST), dtype=np.float32), np.zeros((0, d_model), dtype=np.float32)
        logits_l, embeds_l = [], []
        for i in range(0, n, bs):
            obs = torch.from_numpy(d["obs_feats"][i : i + bs]).to(device, dtype=torch.float32)
            tm = torch.from_numpy(d["times"][i : i + bs]).to(device, dtype=torch.float32)
            bd = torch.from_numpy(d["bands"][i : i + bs]).to(device, dtype=torch.long)
            vl = torch.from_numpy(d["valid"][i : i + bs]).to(device, dtype=torch.bool)
            mt = torch.from_numpy(d["meta"][i : i + bs]).to(device, dtype=torch.float32)
            bs_t = torch.from_numpy(d["band_stats"][i : i + bs]).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, em = model(obs, tm, bd, vl, mt, bs_t, return_embed=True)
            logits_l.append(lg.float().cpu().numpy())
            embeds_l.append(em.float().cpu().numpy())
        return np.concatenate(logits_l, axis=0), np.concatenate(embeds_l, axis=0)

    ckpt_dir = Path(f"/vol/checkpoints/lsst_{ckpt_tag}_s{seed}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_path = ckpt_dir / f"latest_resume_s{seed}.pt"
    run_cfg_fp = {
        "seed": seed,
        "epochs": epochs,
        "d_model": d_model,
        "n_layers": n_layers,
        "shard_subdir": shard_subdir,
    }

    start_ep = 1
    best_loss = float("inf")
    best_state = None
    if resume_path.is_file():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if rck.get("config_fp") == run_cfg_fp:
            model.load_state_dict(rck["model_state"])
            opt.load_state_dict(rck["opt_state"])
            sched.load_state_dict(rck["sched_state"])
            best_state = rck["best_state"]
            best_loss = float(rck["best_loss"])
            start_ep = int(rck["epoch"]) + 1
            if "torch_rng" in rck:
                torch.set_rng_state(rck["torch_rng"])
            if "cuda_rng" in rck and torch.cuda.is_available():
                torch.cuda.set_rng_state(rck["cuda_rng"])
            if "numpy_rng" in rck:
                np.random.set_state(rck["numpy_rng"])
            print(f"[LSST s{seed}] RESUMED from {resume_path} at epoch {start_ep}/{epochs} (best_wll={best_loss:.5f})", flush=True)
        else:
            print(f"[LSST s{seed}] Ignoring stale resume checkpoint with mismatched config fingerprint", flush=True)

    for ep in range(start_ep, epochs + 1):
        model.train()
        for obs_h, tm, bd, vl, mt, bstat, yb in tr_loader:
            obs = obs_h.to(device, dtype=torch.float32, non_blocking=True)
            tm = tm.to(device, dtype=torch.float32, non_blocking=True)
            bd = bd.to(device, dtype=torch.long, non_blocking=True)
            vl = vl.to(device, dtype=torch.bool, non_blocking=True)
            mt = mt.to(device, dtype=torch.float32, non_blocking=True)
            bstat = bstat.to(device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            obs, tm, bd, vl, mt, bstat = apply_lsst_train_augmentations(obs, tm, bd, vl, mt, bstat)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(obs, tm, bd, vl, mt, bstat)
                loss = F.cross_entropy(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Select checkpoint using exact calibrated & Bayes prior-shifted PLAsTiCC WLL!
        vs_logits, _ = _infer_all(vs)
        cal_ep = fit_lsst_base_calibration(vs_logits, vs["label"], train_effective_prior, normalize_logits=True, fit_bias=True)
        z_ep_pl = apply_bayes_prior_shift(cal_ep.apply_logits(vs_logits), train_effective_prior, plasticc_prior)
        vs_wll = plasticc_weighted_log_loss(_softmax_np(z_ep_pl), vs["label"])
        print(f"[LSST s{seed} ep {ep:02d}/{epochs}] val_select cal+shifted WLL={vs_wll:.5f} (T_base={cal_ep.temperature:.4f})", flush=True)
        if vs_wll < best_loss:
            best_loss = vs_wll
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep % 3 == 0) or (ep == epochs):
            tmp_res = resume_path.with_suffix(".pt.tmp")
            torch.save({
                "config_fp": run_cfg_fp,
                "epoch": ep,
                "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "opt_state": opt.state_dict(),
                "sched_state": sched.state_dict(),
                "best_state": best_state,
                "best_loss": best_loss,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                "numpy_rng": np.random.get_state(),
            }, tmp_res)
            tmp_res.replace(resume_path)
            vol.commit()

    assert best_state is not None
    model.load_state_dict(best_state)

    # Stage 1 (`Val-Select`): Fit `(T_base, b_base)` (reweighted strictly to P_eff!) & Mahalanobis geometry
    vs_logits, vs_embeds = _infer_all(vs)
    cal = fit_lsst_base_calibration(vs_logits, vs["label"], train_effective_prior, normalize_logits=True, fit_bias=True)

    # Fit Mahalanobis (means, precision) on val_select + train rare-class fallback (<20 val_select samples)
    rare_classes = [c for c in range(N_CLASSES_LSST) if int((vs["label"] == c).sum()) < 20]
    m_rare = np.isin(tr["label"], rare_classes) if rare_classes else np.zeros(tr["label"].shape, dtype=np.bool_)
    if np.any(m_rare):
        tr_rare = {k: v[m_rare] for k, v in tr.items()}
        _, tr_rare_emb = _infer_all(tr_rare)
        fit_emb = np.concatenate([vs_embeds, tr_rare_emb], axis=0)
        fit_y = np.concatenate([vs["label"], tr_rare["label"]], axis=0)
    else:
        fit_emb, fit_y = vs_embeds, vs["label"]
    maha_geom = fit_mahalanobis_ood(fit_emb, fit_y, n_classes=N_CLASSES_LSST)

    del tr_loader, tr_ds, tr, vs, vs_logits, vs_embeds, fit_emb, fit_y
    gc.collect()

    # Stage 2 (Strictly Disjoint `Val-Cal`): Mahalanobis thresholds (95/99) & finite Mondrian q95 (BOTH modes!)
    vc, _ = _load_split_streaming(root, "val_cal")
    vc_logits, vc_embeds = _infer_all(vc)
    vc_maha = maha_geom.score(vc_embeds)
    maha = MahalanobisOODParams(
        class_means=maha_geom.class_means,
        precision=maha_geom.precision,
        threshold_95=float(np.percentile(vc_maha, 95.0)),
        threshold_99=float(np.percentile(vc_maha, 99.0)),
    )
    vc_z_base = cal.apply_logits(vc_logits)
    vc_probs_pl = _softmax_np(apply_bayes_prior_shift(vc_z_base, train_effective_prior, plasticc_prior))
    vc_probs_sky = _softmax_np(apply_bayes_prior_shift(vc_z_base, train_effective_prior, sky_prior))
    conf_q95_pl, fallback_pl = _fit_finite_mondrian_q95(vc_probs_pl, vc["label"], alpha=0.05)
    conf_q95_sky, fallback_sky = _fit_finite_mondrian_q95(vc_probs_sky, vc["label"], alpha=0.05)
    del vc, vc_logits, vc_embeds, vc_maha, vc_z_base, vc_probs_pl, vc_probs_sky
    gc.collect()

    # Stage 3 (Strictly Untouched `Test` [pure-lincc & pooled] + Zero-Shot Unseen `Class-99 OOD`)
    te, _ = _load_split_streaming(root, "test")
    te_logits, te_embeds = _infer_all(te)
    te_z_base = cal.apply_logits(te_logits)
    te_probs_pl = _softmax_np(apply_bayes_prior_shift(te_z_base, train_effective_prior, plasticc_prior))
    te_probs_sky = _softmax_np(apply_bayes_prior_shift(te_z_base, train_effective_prior, sky_prior))
    te_maha = maha.score(te_embeds)

    ood, _ = _load_split_streaming(root, "ood_class99")
    ood_logits, ood_embeds = _infer_all(ood)
    ood_probs_pl = _softmax_np(apply_bayes_prior_shift(cal.apply_logits(ood_logits), train_effective_prior, plasticc_prior))
    ood_maha = maha.score(ood_embeds)

    te_sum_pl_all = summarize_lsst_classification(
        te_probs_pl, te["label"],
        ddf=te["ddf"], conformal_q95=conf_q95_pl, maha_scores=te_maha, maha_thrs=(maha.threshold_95, maha.threshold_99),
    )
    te_sum_sky_all = summarize_lsst_classification(
        te_probs_sky, te["label"],
        ddf=te["ddf"], conformal_q95=conf_q95_sky, maha_scores=te_maha, maha_thrs=(maha.threshold_95, maha.threshold_99),
    )
    ml = te["is_lincc"].astype(bool)
    if np.any(ml) and not np.all(ml):
        te_sum_pl = summarize_lsst_classification(
            te_probs_pl[ml], te["label"][ml],
            ddf=te["ddf"][ml], conformal_q95=conf_q95_pl, maha_scores=te_maha[ml], maha_thrs=(maha.threshold_95, maha.threshold_99),
        )
        te_sum_sky = summarize_lsst_classification(
            te_probs_sky[ml], te["label"][ml],
            ddf=te["ddf"][ml], conformal_q95=conf_q95_sky, maha_scores=te_maha[ml], maha_thrs=(maha.threshold_95, maha.threshold_99),
        )
        ood_summary = evaluate_class99_ood(
            te_maha[ml], ood_maha, ood["true_target"],
            id_probs=te_probs_pl[ml], ood_probs=ood_probs_pl, maha_thrs=(maha.threshold_95, maha.threshold_99),
        )
    else:
        te_sum_pl, te_sum_sky = te_sum_pl_all, te_sum_sky_all
        ood_summary = evaluate_class99_ood(
            te_maha, ood_maha, ood["true_target"],
            id_probs=te_probs_pl, ood_probs=ood_probs_pl, maha_thrs=(maha.threshold_95, maha.threshold_99),
        )

    ckpt_dir = Path(f"/vol/checkpoints/lsst_{ckpt_tag}_s{seed}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"binml_lsst_{ckpt_tag}_s{seed}.pt"
    torch.save({
        "model_state": best_state,
        "model_kwargs": {"d_model": d_model, "n_layers": n_layers, "n_classes": N_CLASSES_LSST},
        "calibration": cal.to_dict(),
        "train_effective_prior": train_effective_prior.tolist(),
        "plasticc_prior": plasticc_prior.tolist(),
        "sky_prior": sky_prior.tolist(),
        "mahalanobis": {
            "class_means": maha.class_means.tolist(),
            "precision": maha.precision.tolist(),
            "threshold_95": float(maha.threshold_95),
            "threshold_99": float(maha.threshold_99),
        },
        "conformal_q95_plasticc": conf_q95_pl.tolist(),
        "conformal_fallback_classes_plasticc": fallback_pl,
        "conformal_q95_sky": conf_q95_sky.tolist(),
        "conformal_fallback_classes_sky": fallback_sky,
        "seed": seed,
        "test_summary_plasticc_mode": te_sum_pl,
        "test_summary_plasticc_mode_all": te_sum_pl_all,
        "test_summary_sky_mode": te_sum_sky,
        "test_summary_sky_mode_all": te_sum_sky_all,
        "ood_class99_summary": ood_summary,
    }, ckpt_path)
    summary_out = {
        "ckpt_vol_path": str(ckpt_path),
        "gpu_name": torch.cuda.get_device_name(0),
        "temperature_base": float(cal.temperature),
        "conformal_fallback_classes_plasticc": fallback_pl,
        "conformal_fallback_classes_sky": fallback_sky,
        "test_summary_plasticc_mode": te_sum_pl,
        "test_summary_plasticc_mode_all": te_sum_pl_all,
        "test_summary_sky_mode": te_sum_sky,
        "test_summary_sky_mode_all": te_sum_sky_all,
        "ood_class99_summary": ood_summary,
    }
    (ckpt_dir / f"lsst_s{seed}_summary.json").write_text(json.dumps(summary_out, indent=2))
    resume_path.unlink(missing_ok=True)
    vol.commit()
    print(f"[LSST s{seed}] SAVED {ckpt_path} | PLAsTiCC WLL={te_sum_pl['plasticc_weighted_logloss']:.5f} | Sky Acc={te_sum_sky['accuracy']:.4f} | Class99 OOD AUROC={ood_summary['pooled_class99']['mahalanobis']['roc_auc']:.4f}", flush=True)
    return summary_out


@app.function(
    image=lsst_image,
    gpu=["L40S", "A100-40GB", "A100-80GB", "A10G"],
    cpu=8,
    memory=49152,
    volumes={"/vol": vol},
    timeout=7200,
)
def eval_lsst_ensemble_on_vol(
    ckpt_paths: List[str],
    shard_subdir: str = "lsst_plasticc/shards_v1",
    batch_size: int = 512,
) -> Dict[str, Any]:
    """3-Stage zero-leakage dual-mode (`PLAsTiCC` & `Rubin-Sky`) post-calibrated ensemble evaluation."""
    import gc
    import torch

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.v2.calibrate import MahalanobisOODParams, TempBiasCalibration

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    members = []
    member_cals: List[TempBiasCalibration] = []
    member_priors: List[np.ndarray] = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = BinMLv6LSST(**ck["model_kwargs"]).to(device)
        model.load_state_dict(ck["model_state"])
        model.eval()
        cd = ck["calibration"]
        cal = TempBiasCalibration(
            temperature=float(cd["temperature"]),
            prior_bias=np.asarray(cd["prior_bias"], dtype=np.float64),
            nll_before=float(cd["nll_before"]),
            nll_after=float(cd["nll_after"]),
            ece_before=float(cd["ece_before"]),
            ece_after=float(cd["ece_after"]),
            normalize_logits=bool(cd.get("normalize_logits", True)),
        )
        md = ck["mahalanobis"]
        maha = MahalanobisOODParams(
            class_means=np.asarray(md["class_means"], dtype=np.float64),
            precision=np.asarray(md["precision"], dtype=np.float64),
            threshold_95=float(md["threshold_95"]),
            threshold_99=float(md["threshold_99"]),
        )
        p_eff = np.asarray(ck["train_effective_prior"], dtype=np.float64)
        members.append((model, maha))
        member_cals.append(cal)
        member_priors.append(p_eff)

    root = Path("/vol") / shard_subdir

    @torch.no_grad()
    def _infer_members_split(d: Dict[str, np.ndarray]) -> Tuple[List[np.ndarray], np.ndarray]:
        n = int(d["label"].shape[0])
        raw_logits_list, md_norm_list = [], []
        for model, maha in members:
            z_chunks, e_chunks = [], []
            for i in range(0, n, batch_size):
                obs = torch.from_numpy(d["obs_feats"][i : i + batch_size]).to(device, dtype=torch.float32)
                tm = torch.from_numpy(d["times"][i : i + batch_size]).to(device, dtype=torch.float32)
                bd = torch.from_numpy(d["bands"][i : i + batch_size]).to(device, dtype=torch.long)
                vl = torch.from_numpy(d["valid"][i : i + batch_size]).to(device, dtype=torch.bool)
                mt = torch.from_numpy(d["meta"][i : i + batch_size]).to(device, dtype=torch.float32)
                bs_t = torch.from_numpy(d["band_stats"][i : i + batch_size]).to(device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, em = model(obs, tm, bd, vl, mt, bs_t, return_embed=True)
                z_chunks.append(lg.float().cpu().numpy())
                e_chunks.append(em.float().cpu().numpy())
            raw_logits_list.append(np.concatenate(z_chunks, axis=0))
            em_all = np.concatenate(e_chunks, axis=0)
            md_norm_list.append(maha.score(em_all) / max(float(maha.threshold_95), 1e-12))
        return raw_logits_list, np.mean(md_norm_list, axis=0)

    # Stream splits lazily one-by-one so RAM stays tiny even at all 193 parts!
    vs, _ = _load_split_streaming(root, "val_select")
    vs_raw, _ = _infer_members_split(vs)
    vs_y, vs_lincc = vs["label"].copy(), vs["is_lincc"].copy()
    del vs
    gc.collect()

    vc, _ = _load_split_streaming(root, "val_cal")
    vc_raw, vc_md = _infer_members_split(vc)
    vc_y = vc["label"].copy()
    del vc
    gc.collect()

    te, _ = _load_split_streaming(root, "test")
    te_raw, te_md = _infer_members_split(te)
    te_y, te_ddf, te_lincc = te["label"].copy(), te["ddf"].copy(), te["is_lincc"].copy()
    del te
    gc.collect()

    ood, _ = _load_split_streaming(root, "ood_class99")
    ood_raw, ood_md = _infer_members_split(ood)
    ood_tt = ood["true_target"].copy()
    del ood
    gc.collect()

    out = calibrate_and_evaluate_lsst_ensemble_arrays(
        member_calibrators=member_cals,
        member_source_priors=member_priors,
        vs_raw_logits=vs_raw,
        vs_labels=vs_y,
        vs_is_lincc=vs_lincc,
        vc_raw_logits=vc_raw,
        vc_labels=vc_y,
        vc_maha_norm=vc_md,
        te_raw_logits=te_raw,
        te_labels=te_y,
        te_ddf=te_ddf,
        te_is_lincc=te_lincc,
        te_maha_norm=te_md,
        ood_raw_logits=ood_raw,
        ood_true_targets=ood_tt,
        ood_maha_norm=ood_md,
    )
    out["checkpoints"] = [Path(p).name for p in ckpt_paths]

    cal_dir = Path("/vol/checkpoints/lsst_ens_cal")
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_file = cal_dir / ("_".join(Path(p).stem for p in ckpt_paths) + "_cal.json")
    cal_file.write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main(
    build_shards: bool = False,
    n_source_files: int = 40,
    train: bool = False,
    eval_ensemble: str = "",
    seed: int = 1,
    epochs: int = 24,
    out_dir: str = "checkpoints/lsst_v1",
):
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    if build_shards:
        print("=== Syncing 5 lincc-frameworks/plasticc object tables + Zenodo 2539456 full train set to Modal Volume ===")
        sync_plasticc_object_meta.remote()
        zen_res = build_plasticc_train_supplement_shard.remote()
        part_ids = _select_stratified_source_parts(n_source_files, total_parts=193)
        print(f"=== Building zero-leakage 4-way + Class-99 OOD shards from {len(part_ids)} DDF/WFD-stratified source parts ===")
        res = list(build_plasticc_source_part.map(part_ids))
        print("=== Stitching complete boundary objects (dropping single-side orphans!) ===")
        stitched = stitch_boundary_objects.remote(part_ids)
        (dest / "build_shards_summary.json").write_text(
            json.dumps({"zenodo_train": zen_res, "part_ids": part_ids, "parts": res, "stitched_boundary": stitched}, indent=2)
        )
        print(f"Built {len(res)} PLAsTiCC source partitions + Zenodo train + boundary stitch -> {dest / 'build_shards_summary.json'}")

    if train:
        print(f"=== Training BinMLv6LSST Seed {seed} on Modal A100 ({epochs} epochs) ===")
        res = train_lsst_on_gpu.remote(seed=seed, epochs=epochs)
        (dest / f"lsst_s{seed}_summary.json").write_text(json.dumps(res, indent=2))
        print("PLAsTiCC mode (pure lincc):", json.dumps(res["test_summary_plasticc_mode"], indent=2))
        print("Rubin-Sky mode (pure lincc):", json.dumps(res["test_summary_sky_mode"], indent=2))
        print("Class-99 OOD:", json.dumps(res["ood_class99_summary"], indent=2))

    if eval_ensemble:
        ckpts = [p.strip() for p in eval_ensemble.split(",") if p.strip()]
        print(f"=== Evaluating 3-stage dual-mode post-calibrated {len(ckpts)}-seed BinML-LSST ensemble ===")
        res = eval_lsst_ensemble_on_vol.remote(ckpts)
        (dest / f"lsst_ens{len(ckpts)}_eval.json").write_text(json.dumps(res, indent=2))
        print("PLAsTiCC mode (pure lincc):", json.dumps(res["test_summary_plasticc_mode"], indent=2))
        print("Rubin-Sky mode (pure lincc):", json.dumps(res["test_summary_sky_mode"], indent=2))
        print("Class-99 OOD:", json.dumps(res["ood_class99_summary"], indent=2))
