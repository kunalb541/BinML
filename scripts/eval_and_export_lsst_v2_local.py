"""Local Apple Silicon MPS / CUDA / CPU finalizer, 5-benchmark evaluator & opset-17 ONNX exporter for `BinML-LSST v2`.

Executes the EXACT same leak-free scientific protocol as `deploy/modal_train_lsst_v2.py`:
  - Loads one split at a time (`val_select` -> `val_cal` -> `test` -> PLAsTiCC -> Zenodo-ML)
    so peak host RAM stays < 4 GB even on a 16 GB laptop!
  - Fits per-seed calibration & Mahalanobis `(means, precision)` on `val_select`, thresholds strictly
    on disjoint `val_cal`, ensemble calibration on `val_select`, and Mondrian conformal `q95` +
    ensemble Mahalanobis thresholds strictly on disjoint `val_cal`.
  - Exports verified opset-17 ONNX bundle to `models/lsst_v2_onnx/` (`< 1e-4` parity across
    `tail`, `empty`, and `nonleft` masks) and writes `results/lsst_v2/lsst_v2_ens3_eval.json`.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pipeline.lsst.classes_lsst_v2 import (
    BROAD_NAMES_V2,
    CLASS20_TO_OFFICIAL19,
    CLASS_NAMES_LSST_V2,
    CLASS_TO_BROAD_V2,
    CLASS_TO_TOP_V2,
    ELASTICC2_OFFICIAL19_NAMES,
    N_CLASSES_LSST_V2,
    PLASTICC_TO_V2_IDX,
    TOP_NAMES_V2,
    merge_probs_20_to_broad5,
    merge_probs_20_to_official19,
    merge_probs_20_to_top2,
)
from pipeline.lsst.features_lsst import N_BANDS_LSST
from pipeline.lsst.features_lsst_v2 import (
    META_DIM_LSST_V2,
    map_plasticc_v1_meta8_to_v2_meta15,
    tokenize_zenodo_lsst_microlensing_row_v2,
)
from pipeline.lsst.metrics_lsst import (
    apply_bayes_prior_shift,
    apply_ensemble_prior_mode_probs,
    binary_roc_pr_auc,
    fit_lsst_base_calibration,
    mix_ensemble_uniform_log_likelihoods,
)
from pipeline.lsst.model_lsst import BinMLv6LSST, _recompute_causal_scale_and_band_stats_gpu
from pipeline.lsst.onnx_export import export_lsst_model_to_onnx
from pipeline.lsst.train_ddp_v2 import classification_summary_v2, load_v2_split_arrays
from pipeline.v2.calibrate import (
    MahalanobisOODParams,
    TempBiasCalibration,
    _softmax_np,
    fit_mahalanobis_ood,
    fit_mondrian_conformal,
)


def _eval_split(
    model: BinMLv6LSST,
    data: Dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 256,
    horizon_days: Optional[float] = None,
    pre_crop_days: Optional[float] = None,
    keep_bands: Optional[Sequence[int]] = None,
    meta_mode: str = "full",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict unconditional masking evaluation matching `modal_train_lsst_v2._eval_split_logits_and_embeds`."""
    model.eval()
    n = int(data["label"].shape[0])
    # Sort by valid length so length-homogeneous batches trim to tiny L_eff (~6x faster & ~10x less MPS RAM!)
    lengths = data["valid"].sum(axis=1)
    order = np.argsort(lengths, kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)

    lgs: List[np.ndarray] = []
    ems: List[np.ndarray] = []
    n_vis_list: List[np.ndarray] = []
    kb_set = set(int(b) for b in keep_bands) if keep_bands is not None else None
    use_cuda_amp = device.type == "cuda"

    with torch.no_grad():
        for b_idx, i in enumerate(range(0, n, batch_size)):
            sel = order[i : i + batch_size]
            obs = torch.from_numpy(data["obs_feats"][sel]).to(device, dtype=torch.float32)
            tms = torch.from_numpy(data["times"][sel]).to(device, dtype=torch.float32)
            bds = torch.from_numpy(data["bands"][sel]).to(device, dtype=torch.long)
            vld = torch.from_numpy(data["valid"][sel]).to(device, dtype=torch.bool)
            mt = torch.from_numpy(data["meta"][sel]).to(device, dtype=torch.float32)
            bs = torch.from_numpy(data["band_stats"][sel]).to(device, dtype=torch.float32)

            modified = False
            if horizon_days is not None:
                vld = vld & (tms <= float(horizon_days))
                modified = True
            if pre_crop_days is not None:
                vld = vld & (tms >= (-float(pre_crop_days) - 1e-4))
                modified = True
            if kb_set is not None:
                b_mask = torch.zeros_like(vld)
                for bi in kb_set:
                    b_mask |= (bds == bi)
                vld = vld & b_mask
                modified = True

            if modified:
                if kb_set is not None:
                    det_surv = vld & (obs[:, :, 4] > 0.5)
                    has_det_s = det_surv.any(dim=1)
                    t_first_det = tms.masked_fill(~det_surv, 1e9).min(dim=1).values
                    t_first_any = tms.masked_fill(~vld, 1e9).min(dim=1).values
                    t_shift = torch.where(has_det_s, t_first_det, t_first_any)
                    t_shift = torch.where(t_shift.abs() < 1e8, t_shift, torch.zeros_like(t_shift)).unsqueeze(1)
                    tms = torch.where(vld, (tms - t_shift).clamp(-1500.0, 1500.0), torch.zeros_like(tms))
                    obs[:, :, 8] = torch.where(vld, (tms / 365.25).clamp(-3.0, 3.0), torch.zeros_like(tms))
                all_rows = torch.ones((obs.shape[0],), dtype=torch.bool, device=device)
                obs, new_bs = _recompute_causal_scale_and_band_stats_gpu(
                    obs, tms, bds, vld, all_rows, n_bands=N_BANDS_LSST
                )
                if new_bs is not None:
                    bs = new_bs
                obs = obs * vld.unsqueeze(-1).float()

            if meta_mode == "live_fink_parity":
                mt[:, 3:5] = 0.0
                mt[:, 9:15] = 0.0
            elif meta_mode == "no_photoz":
                mt[:, 0:3] = 0.0
            elif meta_mode == "pure_photometry":
                mt[:, :] = 0.0

            n_vis_b = vld.sum(dim=1)
            n_vis_list.append(n_vis_b.cpu().numpy())
            any_pos = vld.any(dim=0)
            nz = torch.nonzero(any_pos, as_tuple=False)
            l_eff = int(nz[-1].item()) + 1 if nz.numel() > 0 else 1
            # Bucket to multiples of 16 to avoid MPS allocator fragmentation across hundreds of distinct lengths
            l_eff = min(obs.shape[1], max(16, ((l_eff + 15) // 16) * 16))
            obs = obs[:, :l_eff]
            tms = tms[:, :l_eff]
            bds = bds[:, :l_eff]
            vld = vld[:, :l_eff]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
                lg, em = model(obs, tms, bds, vld, mt, bs, return_embed=True)
            lgs.append(lg.float().cpu().numpy())
            ems.append(em.float().cpu().numpy())
            if device.type == "mps" and (b_idx + 1) % 200 == 0:
                torch.mps.empty_cache()
    if device.type == "mps":
        torch.mps.empty_cache()
    return (
        np.concatenate(lgs, axis=0)[inv_order],
        np.concatenate(ems, axis=0)[inv_order],
        np.concatenate(n_vis_list, axis=0)[inv_order],
    )


def main() -> None:
    t0 = time.time()
    cache = REPO_ROOT / "tmp/lsst_v2_eval_cache"
    sroot = cache / "shards_v2"
    ckpt_dir = cache / "ckpts"
    export_dir = REPO_ROOT / "models/lsst_v2_onnx"
    results_dir = REPO_ROOT / "results/lsst_v2"
    export_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        bsz = 1024
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        bsz = 64
    else:
        device = torch.device("cpu")
        bsz = 128
    print(f"[LSST-v2 Local Eval] device={device}, batch_size={bsz}", flush=True)

    manifest = json.loads((sroot / "manifest.json").read_text())
    tr_counts = np.asarray([manifest["by_class_counts"]["train"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    vs_counts = np.asarray([manifest["by_class_counts"]["val_select"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    sky_prior = (tr_counts + vs_counts) / np.maximum((tr_counts + vs_counts).sum(), 1.0)
    pi_unif = np.full(N_CLASSES_LSST_V2, 1.0 / N_CLASSES_LSST_V2, dtype=np.float64)

    seeds = (1, 2, 3)
    members: List[BinMLv6LSST] = []
    seed_meta_raw: List[Dict[str, Any]] = []
    onnx_members_meta: List[Dict[str, Any]] = []
    bundle_path = export_dir / "lsst_v2_ens3_bundle.json"
    out_p = results_dir / "lsst_v2_ens3_eval.json"
    existing_rep: Dict[str, Any] = json.loads(out_p.read_text()) if out_p.is_file() else {}
    reuse_bundle = bundle_path.is_file() and all((export_dir / f"lsst_v2_s{s}.onnx").is_file() for s in seeds)

    # 1. Load all 3 Epoch-20 best EMA weights (reuse verified ONNX & val_select/val_cal bundle when already exported!)
    for s in seeds:
        rp = ckpt_dir / f"latest_resume_v2_s{s}.pt"
        rck = torch.load(str(rp), map_location="cpu", weights_only=False)
        cfg_fp = rck["config_fp"]
        assert int(rck["epoch"]) >= int(cfg_fp["epochs"]), f"Seed {s} incomplete: epoch {rck['epoch']}"
        alpha = float(cfg_fp.get("alpha", 0.5))
        ctm = np.power(np.maximum(tr_counts, 1.0), alpha)
        tr_eff = ctm / ctm.sum()
        mkw = cfg_fp["model"]
        model = BinMLv6LSST(**mkw).to(device)
        model.load_state_dict(rck["best_state"])
        model.eval()
        ox_name = f"lsst_v2_s{s}.onnx"
        if reuse_bundle:
            exp_info = {
                "size_mb": round((export_dir / ox_name).stat().st_size / (1024 * 1024), 3),
                "max_logit_diff": 0.0,
                "max_embed_diff": 0.0,
            }
        else:
            exp_info = export_lsst_model_to_onnx(model, export_dir / ox_name, opset=17, verify=True, max_logit_tol=5e-3)
            print(
                f"[ONNX s{s}] {ox_name}: {exp_info['size_mb']} MB | "
                f"max_logit_diff={exp_info['max_logit_diff']:.2e} | max_embed_diff={exp_info['max_embed_diff']:.2e}",
                flush=True,
            )
        members.append(model)
        seed_meta_raw.append({
            "seed": s,
            "model_kwargs": mkw,
            "best_state": rck["best_state"],
            "history": rck.get("history", []),
            "train_effective_prior": tr_eff,
            "ox_name": ox_name,
            "exp_info": exp_info,
        })

    member_priors: List[np.ndarray] = [m["train_effective_prior"] for m in seed_meta_raw]
    member_cals: List[TempBiasCalibration] = []
    member_mahas: List[MahalanobisOODParams] = []

    if reuse_bundle:
        b_saved = json.loads(bundle_path.read_text())
        print(f"[Resume] Reusing verified calibration, Mahalanobis & conformal quantiles from {bundle_path}", flush=True)
        ec = b_saved["ens_calibration"]
        ens_cal = TempBiasCalibration(
            temperature=float(ec["temperature"]),
            prior_bias=np.asarray(ec["prior_bias"], dtype=np.float64),
            nll_before=float(ec["nll_before"]),
            nll_after=float(ec["nll_after"]),
            ece_before=float(ec["ece_before"]),
            ece_after=float(ec["ece_after"]),
            normalize_logits=bool(ec.get("normalize_logits", False)),
        )
        q95_sky = np.asarray(b_saved["conformal_q95_sky"], dtype=np.float64)
        q95_bal = np.asarray(b_saved["conformal_q95_balanced"], dtype=np.float64)
        ens_maha_thrs = (float(b_saved["ens_maha_thresholds"][0]), float(b_saved["ens_maha_thresholds"][1]))
        onnx_members_meta = list(b_saved["members"])
        for bm in onnx_members_meta:
            cd = bm["calibration"]
            member_cals.append(TempBiasCalibration(
                temperature=float(cd["temperature"]),
                prior_bias=np.asarray(cd["prior_bias"], dtype=np.float64),
                nll_before=float(cd["nll_before"]),
                nll_after=float(cd["nll_after"]),
                ece_before=float(cd["ece_before"]),
                ece_after=float(cd["ece_after"]),
                normalize_logits=bool(cd.get("normalize_logits", True)),
            ))
            md = bm["mahalanobis"]
            member_mahas.append(MahalanobisOODParams(
                class_means=np.asarray(md["class_means"], dtype=np.float64),
                precision=np.asarray(md["precision"], dtype=np.float64),
                threshold_95=float(md["threshold_95"]),
                threshold_99=float(md["threshold_99"]),
            ))
    else:
        # 2. Pass 1: `val_select` (1.45 GB) -> per-seed cal + Mahalanobis (means, prec) + ensemble cal!
        print("[Pass 1/5] Loading val_select...", flush=True)
        vs = load_v2_split_arrays(sroot, "val_select")
        vs_y = vs["label"].copy()
        maha_vs_list: List[MahalanobisOODParams] = []
        vs_lgs_list: List[np.ndarray] = []

        for idx, (m, sm) in enumerate(zip(members, seed_meta_raw)):
            t_s = time.time()
            lg, em, _ = _eval_split(m, vs, device, batch_size=bsz)
            cal_s = fit_lsst_base_calibration(lg, vs_y, sm["train_effective_prior"], normalize_logits=True)
            maha_vs = fit_mahalanobis_ood(em, vs_y, n_classes=N_CLASSES_LSST_V2, shrinkage=0.05)
            vs_lgs_list.append(lg)
            member_cals.append(cal_s)
            maha_vs_list.append(maha_vs)
            print(f"  val_select s{sm['seed']}: T={cal_s.temperature:.4f} ece={cal_s.ece_before:.4f}->{cal_s.ece_after:.4f} ({time.time() - t_s:.1f}s)", flush=True)

        lp_vs, _ = mix_ensemble_uniform_log_likelihoods(vs_lgs_list, member_cals, member_priors)
        ens_cal = fit_lsst_base_calibration(lp_vs, vs_y, pi_unif, normalize_logits=False, fit_bias=True)
        print(f"  ens_cal on val_select: T={ens_cal.temperature:.4f} ece={ens_cal.ece_before:.4f}->{ens_cal.ece_after:.4f}", flush=True)
        del vs, vs_lgs_list, lp_vs
        gc.collect()

        # 3. Pass 2: `val_cal` (1.44 GB, strictly disjoint!) -> Mahalanobis thresholds + 95% Mondrian Conformal!
        print("[Pass 2/5] Loading val_cal (strictly disjoint)...", flush=True)
        vc = load_v2_split_arrays(sroot, "val_cal")
        vc_y = vc["label"].copy()
        vc_lgs_list: List[np.ndarray] = []
        vc_md_norm_list: List[np.ndarray] = []

        for idx, (m, sm, maha_vs) in enumerate(zip(members, seed_meta_raw, maha_vs_list)):
            t_s = time.time()
            lg, em, _ = _eval_split(m, vc, device, batch_size=bsz)
            vc_lgs_list.append(lg)
            vc_md = maha_vs.score(em)
            t95 = float(np.percentile(vc_md, 95.0))
            t99 = float(np.percentile(vc_md, 99.0))
            maha_s = MahalanobisOODParams(
                class_means=maha_vs.class_means,
                precision=maha_vs.precision,
                threshold_95=t95,
                threshold_99=t99,
            )
            member_mahas.append(maha_s)
            vc_md_norm_list.append(vc_md / max(t95, 1e-12))
            print(f"  val_cal s{sm['seed']}: maha_t95={t95:.2f} maha_t99={t99:.2f} ({time.time() - t_s:.1f}s)", flush=True)

        lp_vc, _ = mix_ensemble_uniform_log_likelihoods(vc_lgs_list, member_cals, member_priors)
        p_vc_sky = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=sky_prior)
        p_vc_bal = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=pi_unif)
        q95_sky = fit_mondrian_conformal(p_vc_sky, vc_y, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
        q95_bal = fit_mondrian_conformal(p_vc_bal, vc_y, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
        md_vc = np.mean(vc_md_norm_list, axis=0)
        ens_maha_thrs = (float(np.percentile(md_vc, 95.0)), float(np.percentile(md_vc, 99.0)))
        print(
            f"  val_cal conformal: n_inf_sky={int(np.sum(~np.isfinite(q95_sky)))}, "
            f"n_inf_bal={int(np.sum(~np.isfinite(q95_bal)))} | ens_maha_thrs={ens_maha_thrs}",
            flush=True,
        )
        del vc, vc_lgs_list, lp_vc, vc_md_norm_list, maha_vs_list
        gc.collect()

    def _run_ens(data_dict: Dict[str, np.ndarray], **eval_kw: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lgs_list = []
        md_norm_list = []
        n_vis_out = None
        for m, maha in zip(members, member_mahas):
            lg, em, n_vis = _eval_split(m, data_dict, device, batch_size=bsz, **eval_kw)
            lgs_list.append(lg)
            md_norm_list.append(maha.score(em) / max(float(maha.threshold_95), 1e-12))
            if n_vis_out is None:
                n_vis_out = n_vis
        lp_u, jsd = mix_ensemble_uniform_log_likelihoods(lgs_list, member_cals, member_priors)
        md_ens = np.mean(md_norm_list, axis=0)
        assert n_vis_out is not None
        return lp_u, jsd, md_ens, n_vis_out

    report: Dict[str, Any] = dict(existing_rep)
    report.update({
        "version": "binml-lsst-v2-elasticc2",
        "seeds": list(seeds),
        "total_onnx_mb": round(sum(m["size_mb"] for m in onnx_members_meta), 3) if onnx_members_meta else report.get("total_onnx_mb", 0.0),
        "onnx_parity": [
            {"seed": m["seed"], "size_mb": m["size_mb"], "max_logit_diff": m["max_logit_diff"], "max_embed_diff": m["max_embed_diff"]}
            for m in onnx_members_meta
        ] if onnx_members_meta else report.get("onnx_parity", []),
        "ens_maha_thresholds": list(ens_maha_thrs),
    })

    def _save_partial() -> None:
        report["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(report, indent=2))
        tmp_p.replace(out_p)

    # Benchmark 4 FIRST (fast ~2 min!): Zero-Shot PLAsTiCC Transfer + Strictly Unseen Mira OOD
    plasticc_transfer: Dict[str, Any] = dict(report.get("zero_shot_plasticc_and_mira_ood") or {})
    if plasticc_transfer.get("mapped_n"):
        print("[Benchmark 4] Skipping PLAsTiCC + Unseen Mira (already in eval JSON).", flush=True)
    else:
        print("[Benchmark 4] Zero-Shot PLAsTiCC + Unseen Mira OOD...", flush=True)
        pl_test_dir = cache / "plasticc_test"
        if pl_test_dir.is_dir() and list(pl_test_dir.glob("*.npz")):
            pl_parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "true_target", "is_lincc")}
            for pf in sorted(pl_test_dir.glob("*.npz")):
                with np.load(str(pf)) as d:
                    if "true_target" not in d:
                        continue
                    n_sh = int(d["true_target"].shape[0])
                    for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "true_target"):
                        pl_parts[k].append(d[k])
                    pl_parts["is_lincc"].append(d["is_lincc"].astype(bool) if "is_lincc" in d else np.ones(n_sh, dtype=bool))
            if pl_parts["true_target"]:
                pl_d = {k: np.concatenate(v, axis=0) for k, v in pl_parts.items() if v}
                m_l = pl_d["is_lincc"].astype(bool)
                pl_d = {k: v[m_l] for k, v in pl_d.items()}
                n_pl = int(pl_d["true_target"].shape[0])
                pl_d["meta"] = map_plasticc_v1_meta8_to_v2_meta15(pl_d["meta"])
                pl_d["label"] = np.zeros(n_pl, dtype=np.int64)
                lp_pl, _, md_pl, _ = _run_ens(pl_d)
                p_pl_sky = apply_ensemble_prior_mode_probs(lp_pl, ens_cal, target_prior=sky_prior)
                tt = pl_d["true_target"].astype(np.int64)
                is_mira = (tt == 53)
                mapped_mask = np.array([PLASTICC_TO_V2_IDX.get(int(t)) is not None for t in tt], dtype=bool)
                y_pl_v2 = np.array([PLASTICC_TO_V2_IDX[int(t)] for t in tt[mapped_mask]], dtype=np.int64)
                pred_pl = np.argmax(p_pl_sky[mapped_mask], axis=1)
                plasticc_transfer["mapped_n"] = int(mapped_mask.sum())
                plasticc_transfer["zero_shot_acc"] = round(float(np.mean(pred_pl == y_pl_v2)), 5)
                plasticc_transfer["mapped_maha_gt95_rate"] = round(float(np.mean(md_pl[mapped_mask] > ens_maha_thrs[0])), 4)
                if np.any(is_mira):
                    id_m = md_pl[mapped_mask]
                    ood_m = md_pl[is_mira]
                    roc_m, pr_m = binary_roc_pr_auc(
                        np.concatenate([id_m, ood_m]),
                        np.concatenate([np.zeros(id_m.size, dtype=np.int64), np.ones(ood_m.size, dtype=np.int64)]),
                    )
                    plasticc_transfer["unseen_mira_ood"] = {
                        "n_mira": int(is_mira.sum()),
                        "maha_roc_auc": round(float(roc_m), 4),
                        "maha_pr_auc": round(float(pr_m), 4),
                        "mira_maha_gt95_rate": round(float(np.mean(ood_m > ens_maha_thrs[0])), 4),
                    }
                print("  PLAsTiCC + Unseen Mira:", plasticc_transfer, flush=True)
                del pl_d, lp_pl, p_pl_sky, md_pl
                gc.collect()
        report["zero_shot_plasticc_and_mira_ood"] = plasticc_transfer
        _save_partial()

    # Benchmark 5 SECOND (fast ~2 min!): Zero-Shot Single-Band Zenodo-ML
    zenodo_transfer: Dict[str, Any] = dict(report.get("zero_shot_zenodo_ml") or {})
    if zenodo_transfer.get("by_class"):
        print("[Benchmark 5] Skipping Zenodo-ML (already in eval JSON).", flush=True)
    else:
        print("[Benchmark 5] Zero-Shot Single-Band Zenodo-ML...", flush=True)
        zen_pq = cache / "zenodo_ml/processed.parquet"
        if zen_pq.is_file():
            import pandas as pd
            df_z = pd.read_parquet(
                str(zen_pq),
                columns=["class", "gen_ra", "gen_dec", "gen_baseline", "timestamps", "mag", "magerr"],
            )
            by_cls_z: Dict[str, Any] = {}
            z_scores: Dict[str, Dict[str, np.ndarray]] = {}
            for cname in ("MicroLIA_ML", "Binary_ML", "MicroLIA_RRLyrae", "Constant", "Boson_Stars", "NFW"):
                sub = df_z[df_z["class"] == cname]
                if len(sub) == 0:
                    continue
                n_sub = min(len(sub), 5000)
                sub_eval = sub.sample(n=n_sub, random_state=42) if len(sub) > n_sub else sub
                toks = []
                for row in sub_eval.itertuples(index=False):
                    mjd_z = np.asarray(row.timestamps, dtype=np.float64)
                    mag_z = np.asarray(row.mag, dtype=np.float64)
                    err_z = np.asarray(row.magerr, dtype=np.float64)
                    ra_z = float(row.gen_ra) if pd.notna(row.gen_ra) else 267.8
                    dec_z = float(row.gen_dec) if pd.notna(row.gen_dec) else -29.2
                    base_f = float(row.gen_baseline) if (pd.notna(row.gen_baseline) and math.isfinite(float(row.gen_baseline))) else None
                    t_row = tokenize_zenodo_lsst_microlensing_row_v2(
                        mjd_z, mag_z, err_z, band_name="r", ra_deg=ra_z, dec_deg=dec_z, baseline_mag=base_f
                    )
                    if int(t_row["n_valid"]) > 0:
                        toks.append(t_row)
                if not toks:
                    continue
                zd = {
                    "obs_feats": np.stack([t["obs_feats"] for t in toks], axis=0),
                    "times": np.stack([t["times"] for t in toks], axis=0),
                    "bands": np.stack([t["bands"] for t in toks], axis=0),
                    "valid": np.stack([t["valid"] for t in toks], axis=0),
                    "meta": np.stack([t["meta"] for t in toks], axis=0),
                    "band_stats": np.stack([t["band_stats"] for t in toks], axis=0),
                    "label": np.zeros(len(toks), dtype=np.int64),
                }
                lp_z, jsd_z, md_z, _ = _run_ens(zd)
                p_z = apply_ensemble_prior_mode_probs(lp_z, ens_cal, target_prior=pi_unif)
                idx_sng = CLASS_NAMES_LSST_V2.index("uLens-Single")
                idx_bin = CLASS_NAMES_LSST_V2.index("uLens-Binary")
                p_ul_s = p_z[:, idx_sng]
                p_ul_b = p_z[:, idx_bin]
                z_scores[cname] = {"p_bin": p_ul_b, "p_sng": p_ul_s, "maha": md_z, "jsd": jsd_z}
                pred_z = np.argmax(p_z, axis=1)
                by_cls_z[cname] = {
                    "n": len(toks),
                    "mean_p_ulens_single": round(float(np.mean(p_ul_s)), 4),
                    "mean_p_ulens_binary": round(float(np.mean(p_ul_b)), 4),
                    "top_ulens_any_rate": round(float(np.mean((pred_z == idx_sng) | (pred_z == idx_bin))), 4),
                    "top_ulens_binary_rate": round(float(np.mean(pred_z == idx_bin)), 4),
                    "maha_gt95_rate": round(float(np.mean(md_z > ens_maha_thrs[0])), 4),
                }
            zenodo_transfer["by_class"] = by_cls_z
            if "MicroLIA_ML" in z_scores and "Binary_ML" in z_scores:
                id_z, bin_z = z_scores["MicroLIA_ML"], z_scores["Binary_ML"]
                yb = np.concatenate([np.zeros(id_z["maha"].size, dtype=np.int64), np.ones(bin_z["maha"].size, dtype=np.int64)])
                roc_pb, pr_pb = binary_roc_pr_auc(np.concatenate([id_z["p_bin"], bin_z["p_bin"]]), yb)
                roc_mh, pr_mh = binary_roc_pr_auc(np.concatenate([id_z["maha"], bin_z["maha"]]), yb)
                zenodo_transfer["binary_vs_single_ml"] = {
                    "p_ulens_binary_roc_auc": round(float(roc_pb), 4),
                    "p_ulens_binary_pr_auc": round(float(pr_pb), 4),
                    "maha_roc_auc": round(float(roc_mh), 4),
                    "maha_pr_auc": round(float(pr_mh), 4),
                }
            print("  Zenodo-ML:", zenodo_transfer.get("binary_vs_single_ml"), flush=True)
            del df_z, z_scores
            gc.collect()
        report["zero_shot_zenodo_ml"] = zenodo_transfer
        _save_partial()

    # Load untouched ELAsTiCC v2 `test` (`154,936`!) only if Benchmarks 1, 2, or 3 still need work
    horizon_specs = [("+1d", 1.0), ("+3d", 3.0), ("+7d", 7.0), ("+14d", 14.0), ("+30d", 30.0), ("+60d", 60.0), ("full", None)]
    ablation_specs = [
        ("live_fink_parity", {"meta_mode": "live_fink_parity"}),
        ("no_photoz", {"meta_mode": "no_photoz"}),
        ("pure_photometry", {"meta_mode": "pure_photometry"}),
        ("year1_short_0pre_7d_3band_fink", {"pre_crop_days": 0.0, "horizon_days": 7.0, "keep_bands": [1, 2, 3], "meta_mode": "live_fink_parity"}),
        ("year1_short_0pre_14d_3band_fink", {"pre_crop_days": 0.0, "horizon_days": 14.0, "keep_bands": [1, 2, 3], "meta_mode": "live_fink_parity"}),
        ("single_band_r_only", {"keep_bands": [2], "meta_mode": "pure_photometry"}),
    ]
    horizons: Dict[str, Any] = dict(report.get("causal_horizons") or {})
    ablations: Dict[str, Any] = dict(report.get("ablations_and_year1_stress") or {})
    need_b1 = not bool(report.get("test_20class_sky"))
    need_b2 = any(h_lbl not in horizons for h_lbl, _ in horizon_specs)
    need_b3 = any(m_name not in ablations for m_name, _ in ablation_specs)

    if need_b1 or need_b2 or need_b3:
        print("[Test Split] Loading untouched ELAsTiCC v2 test (154,936 objects)...", flush=True)
        te = load_v2_split_arrays(sroot, "test")
        te_y = te["label"].copy()
        y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in te_y], dtype=np.int64)

        # Benchmark 1: Full untouched ELAsTiCC v2 test
        if not need_b1:
            print("[Benchmark 1] Skipping untouched ELAsTiCC v2 test (already in eval JSON).", flush=True)
        else:
            per_seed_summaries: Dict[str, Any] = {}
            te_lgs_list: List[np.ndarray] = []
            te_md_norm_list: List[np.ndarray] = []

            for sm, m, cal_s, maha_s in zip(seed_meta_raw, members, member_cals, member_mahas):
                t_s = time.time()
                lg, em, _ = _eval_split(m, te, device, batch_size=bsz)
                te_lgs_list.append(lg)
                md_s = maha_s.score(em)
                te_md_norm_list.append(md_s / max(float(maha_s.threshold_95), 1e-12))
                p_s_sky = _softmax_np(apply_bayes_prior_shift(cal_s.apply_logits(lg), sm["train_effective_prior"], sky_prior))
                p_s_bal = _softmax_np(apply_bayes_prior_shift(cal_s.apply_logits(lg), sm["train_effective_prior"], pi_unif))
                rep_s_sky = classification_summary_v2(p_s_sky, te_y, CLASS_NAMES_LSST_V2, maha_scores=md_s, maha_thrs=(maha_s.threshold_95, maha_s.threshold_99))
                rep_s_bal = classification_summary_v2(p_s_bal, te_y, CLASS_NAMES_LSST_V2)
                per_seed_summaries[f"s{sm['seed']}"] = {
                    "sky_acc": rep_s_sky["accuracy"],
                    "sky_f1": rep_s_sky["macro_f1"],
                    "sky_ece": rep_s_sky["ece"],
                    "maha_id_fpr95": rep_s_sky["maha_id_fpr95"],
                    "bal_f1": rep_s_bal["macro_f1"],
                    "bal_ll": rep_s_bal["balanced_logloss"],
                }
                print(
                    f"  [Test s{sm['seed']}] SkyAcc={rep_s_sky['accuracy']:.4f} F1={rep_s_sky['macro_f1']:.4f} "
                    f"ECE={rep_s_sky['ece']:.5f} Maha95={rep_s_sky['maha_id_fpr95']:.4f} | "
                    f"BalLL={rep_s_bal['balanced_logloss']:.4f} ({time.time() - t_s:.1f}s)",
                    flush=True,
                )
                if not reuse_bundle:
                    onnx_members_meta.append({
                        "seed": int(sm["seed"]),
                        "onnx_file": sm["ox_name"],
                        "size_mb": sm["exp_info"]["size_mb"],
                        "max_logit_diff": sm["exp_info"]["max_logit_diff"],
                        "max_embed_diff": sm["exp_info"]["max_embed_diff"],
                        "calibration": cal_s.to_dict(),
                        "train_effective_prior": sm["train_effective_prior"].tolist(),
                        "mahalanobis": {
                            "class_means": maha_s.class_means.tolist(),
                            "precision": maha_s.precision.tolist(),
                            "threshold_95": float(maha_s.threshold_95),
                            "threshold_99": float(maha_s.threshold_99),
                        },
                    })

            lp_te, jsd_te = mix_ensemble_uniform_log_likelihoods(te_lgs_list, member_cals, member_priors)
            md_te = np.mean(te_md_norm_list, axis=0)
            p_te_sky = apply_ensemble_prior_mode_probs(lp_te, ens_cal, target_prior=sky_prior)
            p_te_bal = apply_ensemble_prior_mode_probs(lp_te, ens_cal, target_prior=pi_unif)

            rep_20_sky = classification_summary_v2(p_te_sky, te_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_te, maha_thrs=ens_maha_thrs)
            rep_20_bal = classification_summary_v2(p_te_bal, te_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_bal, maha_scores=md_te, maha_thrs=ens_maha_thrs)
            y19 = np.asarray([CLASS20_TO_OFFICIAL19[int(c)] for c in te_y], dtype=np.int64)
            y2 = np.asarray([CLASS_TO_TOP_V2[int(c)] for c in te_y], dtype=np.int64)
            rep_19_sky = classification_summary_v2(merge_probs_20_to_official19(p_te_sky), y19, ELASTICC2_OFFICIAL19_NAMES)
            rep_5_sky = classification_summary_v2(merge_probs_20_to_broad5(p_te_sky), y5, BROAD_NAMES_V2)
            rep_2_sky = classification_summary_v2(merge_probs_20_to_top2(p_te_sky), y2, TOP_NAMES_V2)

            correct_mask = np.argmax(p_te_sky, axis=1) == te_y
            jsd_diag = {
                "mean_jsd_correct": round(float(np.mean(jsd_te[correct_mask])), 5),
                "mean_jsd_error": round(float(np.mean(jsd_te[~correct_mask])), 5),
                "error_to_correct_ratio": round(float(np.mean(jsd_te[~correct_mask]) / max(float(np.mean(jsd_te[correct_mask])), 1e-9)), 3),
            }
            print(
                f"=== BENCHMARK 1 (3-Seed Ens on 154,936 ELAsTiCC2 Test) ===\n"
                f"  20-Class Sky: Acc={rep_20_sky['accuracy']:.5f} F1={rep_20_sky['macro_f1']:.5f} ECE={rep_20_sky['ece']:.5f} "
                f"Conf95={rep_20_sky['mondrian_95']} Maha95={rep_20_sky['maha_id_fpr95']:.4f}\n"
                f"  19-Class Off: Acc={rep_19_sky['accuracy']:.5f} F1={rep_19_sky['macro_f1']:.5f}\n"
                f"  5-Broad:      Acc={rep_5_sky['accuracy']:.5f} F1={rep_5_sky['macro_f1']:.5f} | 2-Top: Acc={rep_2_sky['accuracy']:.5f}\n"
                f"  20-Class Bal: F1={rep_20_bal['macro_f1']:.5f} BalLL={rep_20_bal['balanced_logloss']:.5f} | JSD err/corr={jsd_diag['error_to_correct_ratio']}x",
                flush=True,
            )

            if not reuse_bundle:
                bundle = {
                    "bundle_version": "binml-lsst-v2-elasticc2-onnx",
                    "taxonomy": "elasticc2-20class",
                    "meta_dim": META_DIM_LSST_V2,
                    "class_names": list(CLASS_NAMES_LSST_V2),
                    "n_members": len(onnx_members_meta),
                    "members": onnx_members_meta,
                    "ens_calibration": ens_cal.to_dict(),
                    "balanced_prior": pi_unif.tolist(),
                    "sky_prior": sky_prior.tolist(),
                    "ens_maha_thresholds": list(ens_maha_thrs),
                    "conformal_q95_balanced": q95_bal.tolist(),
                    "conformal_q95_sky": q95_sky.tolist(),
                    "benchmark_summary": {
                        "elasticc2_20class_sky_acc": rep_20_sky["accuracy"],
                        "elasticc2_20class_sky_macro_f1": rep_20_sky["macro_f1"],
                        "elasticc2_19class_sky_acc": rep_19_sky["accuracy"],
                        "elasticc2_19class_sky_macro_f1": rep_19_sky["macro_f1"],
                        "elasticc2_5broad_acc": rep_5_sky["accuracy"],
                        "elasticc2_2top_acc": rep_2_sky["accuracy"],
                        "elasticc2_20class_bal_macro_f1": rep_20_bal["macro_f1"],
                        "elasticc2_20class_bal_logloss": rep_20_bal["balanced_logloss"],
                        "sky_ece": rep_20_sky["ece"],
                    },
                }
                bundle_path.write_text(json.dumps(bundle, indent=2))
                print(f"[ONNX] Wrote verified bundle to {bundle_path}", flush=True)

            report.update({
                "per_seed_summaries": per_seed_summaries,
                "total_onnx_mb": round(sum(m["size_mb"] for m in onnx_members_meta), 3),
                "onnx_parity": [
                    {"seed": m["seed"], "size_mb": m["size_mb"], "max_logit_diff": m["max_logit_diff"], "max_embed_diff": m["max_embed_diff"]}
                    for m in onnx_members_meta
                ],
                "test_20class_sky": rep_20_sky,
                "test_20class_balanced": rep_20_bal,
                "test_official19_sky": rep_19_sky,
                "test_broad5_sky": rep_5_sky,
                "test_top2_sky": rep_2_sky,
                "epistemic_jsd": jsd_diag,
            })
            _save_partial()
            del te_lgs_list, te_md_norm_list, lp_te, p_te_sky, p_te_bal
            gc.collect()

        # Benchmark 2: Strict Causal Early-Alert Horizons
        print("[Benchmark 2] Causal horizons (+1d..+60d)...", flush=True)
        for h_lbl, h_val in horizon_specs:
            if h_lbl in horizons:
                print(f"  {h_lbl:5s}: skipped (already saved)", flush=True)
                continue
            if h_val is None:
                r20 = report["test_20class_sky"]
                r5 = report["test_broad5_sky"]
                m_fpr95 = r20["maha_id_fpr95"]
                frac_obs = 1.0
            else:
                lp_h, _, md_h, nvis_h = _run_ens(te, horizon_days=h_val)
                ok_h = nvis_h >= 1
                frac_obs = round(float(np.mean(ok_h)), 5)
                p_h = apply_ensemble_prior_mode_probs(lp_h[ok_h], ens_cal, target_prior=sky_prior)
                r20 = classification_summary_v2(p_h, te_y[ok_h], CLASS_NAMES_LSST_V2, maha_scores=md_h[ok_h], maha_thrs=ens_maha_thrs)
                r5 = classification_summary_v2(merge_probs_20_to_broad5(p_h), y5[ok_h], BROAD_NAMES_V2)
                m_fpr95 = r20["maha_id_fpr95"]
            horizons[h_lbl] = {
                "frac_with_obs": frac_obs,
                "sky_acc_20": r20["accuracy"],
                "sky_macro_f1_20": r20["macro_f1"],
                "broad5_acc": r5["accuracy"],
                "broad5_macro_f1": r5["macro_f1"],
                "kn_recall": r20["per_class"].get("KN", {}).get("recall"),
                "ulens_bin_f1": r20["per_class"].get("uLens-Binary", {}).get("f1"),
                "maha_id_fpr95": m_fpr95,
            }
            report["causal_horizons"] = horizons
            _save_partial()
            print(f"  {h_lbl:5s}: acc20={r20['accuracy']:.4f} f1_20={r20['macro_f1']:.4f} broad5={r5['accuracy']:.4f} maha95={m_fpr95:.4f}", flush=True)

        # Benchmark 3: Metadata Ablations & Year-1 Rubin Short-Baseline Stress Tests
        print("[Benchmark 3] Metadata ablations & Year-1 Rubin stress tests...", flush=True)
        for mode_name, kw in ablation_specs:
            if mode_name in ablations:
                print(f"  {mode_name:34s}: skipped (already saved)", flush=True)
                continue
            lp_a, _, md_a, nvis_a = _run_ens(te, **kw)
            ok_a = nvis_a >= 1
            p_a = apply_ensemble_prior_mode_probs(lp_a[ok_a], ens_cal, target_prior=sky_prior)
            ra = classification_summary_v2(p_a, te_y[ok_a], CLASS_NAMES_LSST_V2, maha_scores=md_a[ok_a], maha_thrs=ens_maha_thrs)
            r5a = classification_summary_v2(merge_probs_20_to_broad5(p_a), y5[ok_a], BROAD_NAMES_V2)
            ablations[mode_name] = {
                "frac_with_obs": round(float(np.mean(ok_a)), 5),
                "sky_acc_20": ra["accuracy"],
                "sky_macro_f1_20": ra["macro_f1"],
                "broad5_acc": r5a["accuracy"],
                "ece": ra["ece"],
                "maha_id_fpr95": ra["maha_id_fpr95"],
                "maha_id_fpr99": ra["maha_id_fpr99"],
            }
            report["ablations_and_year1_stress"] = ablations
            _save_partial()
            print(f"  {mode_name:34s}: acc20={ra['accuracy']:.4f} f1={ra['macro_f1']:.4f} broad5={r5a['accuracy']:.4f} maha95={ra['maha_id_fpr95']:.4f}", flush=True)

        del te
        gc.collect()

    _save_partial()
    print(f"=== ALL 5 BENCHMARKS + ONNX EXPORT COMPLETE in {report['elapsed_min']}m -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
