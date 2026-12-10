"""Zero-PyTorch ONNX Runtime CPU scorer for the 3-seed `BinML-LSST` ensemble.

Designed explicitly for co-hosting alongside Roman inside a 2 GB RAM AWS Lightsail container:
  - ZERO PyTorch imported at runtime (`numpy + onnxruntime` only; ~21 MB static RSS delta).
  - `intra_op_num_threads=1`, `inter_op_num_threads=1`, `enable_cpu_mem_arena=False` (prevents
    multi-hundred-MB ORT CPU arena retention on attention matrices!).
  - Dynamic sequence trimming to `L_eff = max(1, max_n_valid_in_batch)` + hard batch cap `B <= 4`
    (`~5.4 ms/alert` WFD, `~2.7 ms/alert` early alerts, `< 225 MB` combined RSS alongside Roman!).
  - Exact single-source-of-truth calibration math shared with `deploy/modal_train_lsst.py`
    (outputs BOTH `Rubin-Sky` AND `PLAsTiCC` 14-class posteriors, 4-way super-classes, exact
    95% Mondrian conformal sets, 128-D Mahalanobis OOD, 3-seed Epistemic JSD, & Class-99 flag).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.lsst.classes_lsst import (
    CLASS_NAMES_LSST,
    CLASS_TO_SUPERCLASS_LSST,
    N_CLASSES_LSST,
    SUPERCLASS_NAMES_LSST,
)
from pipeline.lsst.metrics_lsst import (
    apply_ensemble_prior_mode_probs,
    mix_ensemble_uniform_log_likelihoods,
)
from pipeline.v2.calibrate import MahalanobisOODParams, TempBiasCalibration


def _build_conformal_set(probs: np.ndarray, q95: np.ndarray) -> Tuple[List[str], bool]:
    """Return `(conformal_set_95, is_empty_finite)` honoring `+inf` inclusion for >=95% coverage."""
    has_all_finite = bool(np.all(np.isfinite(q95)))
    cset = [
        CLASS_NAMES_LSST[c]
        for c in range(N_CLASSES_LSST)
        if (not math.isnan(float(q95[c]))) and ((1.0 - float(probs[c])) <= float(q95[c]))
    ]
    return cset, bool(has_all_finite and len(cset) == 0)


def _superclass_probs(probs: np.ndarray) -> Dict[str, float]:
    sc = {name: 0.0 for name in SUPERCLASS_NAMES_LSST}
    for c_idx in range(N_CLASSES_LSST):
        sc[SUPERCLASS_NAMES_LSST[CLASS_TO_SUPERCLASS_LSST[c_idx]]] += float(probs[c_idx])
    return {k: round(v, 5) for k, v in sc.items()}


class OnnxLSSTEnsembleScorer:
    """Thread-safe, low-RAM ONNX Runtime CPU scorer for the calibrated `BinML-LSST` ensemble."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        intra_op_threads: int = 1,
        max_batch_size: int = 4,
        jsd_ood_threshold: float = 0.08,
    ):
        import onnxruntime as ort

        self.bundle_dir = Path(bundle_dir)
        bundle_file = self.bundle_dir / "lsst_ens3_bundle.json"
        if not bundle_file.is_file():
            # Support nested export directory if user copied exports/lsst_v1_ens3_onnx/ directly
            alt = self.bundle_dir / "lsst_v1_ens3_onnx" / "lsst_ens3_bundle.json"
            if alt.is_file():
                self.bundle_dir = alt.parent
                bundle_file = alt
            else:
                raise FileNotFoundError(f"LSST ONNX bundle metadata not found at {bundle_file}")

        self.meta: Dict[str, Any] = json.loads(bundle_file.read_text())
        self.max_batch_size = max(1, min(int(max_batch_size), 4))
        self.jsd_ood_threshold = float(jsd_ood_threshold)

        ec = self.meta["ens_calibration"]
        self.ens_cal = TempBiasCalibration(
            temperature=float(ec["temperature"]),
            prior_bias=np.asarray(ec["prior_bias"], dtype=np.float64),
            nll_before=float(ec["nll_before"]),
            nll_after=float(ec["nll_after"]),
            ece_before=float(ec["ece_before"]),
            ece_after=float(ec["ece_after"]),
            normalize_logits=bool(ec.get("normalize_logits", False)),
        )
        self.plasticc_prior = np.asarray(self.meta["plasticc_prior"], dtype=np.float64)
        self.sky_prior = np.asarray(self.meta["sky_prior"], dtype=np.float64)
        self.q95_plasticc = np.asarray(self.meta["conformal_q95_plasticc"], dtype=np.float64)
        self.q95_sky = np.asarray(self.meta["conformal_q95_sky"], dtype=np.float64)
        thrs = self.meta["ens_maha_thresholds"]
        self.ens_maha_thrs = (float(thrs[0]), float(thrs[1]))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False  # Prevents +430 MB arena retention on Lightsail 2 GB RAM!
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.sessions: List[Any] = []
        self.member_cals: List[TempBiasCalibration] = []
        self.member_priors: List[np.ndarray] = []
        self.member_mahas: List[MahalanobisOODParams] = []
        for m in self.meta["members"]:
            ox_path = self.bundle_dir / m["onnx_file"]
            if not ox_path.is_file():
                raise FileNotFoundError(f"Missing LSST ONNX model file: {ox_path}")
            self.sessions.append(ort.InferenceSession(str(ox_path), sess_options=opts, providers=["CPUExecutionProvider"]))
            cd = m["calibration"]
            self.member_cals.append(TempBiasCalibration(
                temperature=float(cd["temperature"]),
                prior_bias=np.asarray(cd["prior_bias"], dtype=np.float64),
                nll_before=float(cd["nll_before"]),
                nll_after=float(cd["nll_after"]),
                ece_before=float(cd["ece_before"]),
                ece_after=float(cd["ece_after"]),
                normalize_logits=bool(cd.get("normalize_logits", True)),
            ))
            self.member_priors.append(np.asarray(m["train_effective_prior"], dtype=np.float64))
            md = m["mahalanobis"]
            self.member_mahas.append(MahalanobisOODParams(
                class_means=np.asarray(md["class_means"], dtype=np.float64),
                precision=np.asarray(md["precision"], dtype=np.float64),
                threshold_95=float(md["threshold_95"]),
                threshold_99=float(md["threshold_99"]),
            ))

    @property
    def n_members(self) -> int:
        return len(self.sessions)

    def info(self) -> Dict[str, Any]:
        return {
            "bundle_version": self.meta.get("bundle_version", "binml-lsst-v1-onnx"),
            "n_members": self.n_members,
            "backend": "onnxruntime-cpu",
            "max_batch_size": self.max_batch_size,
            "ens_maha_thresholds": list(self.ens_maha_thrs),
            "benchmark_summary": self.meta.get("benchmark_summary", {}),
        }

    def score_batch(self, toks: Sequence[Dict[str, np.ndarray]]) -> List[Dict[str, Any]]:
        """Score a list of tokenized LSST light curves in RAM-safe micro-batches (`<= 4`) with sequence trimming."""
        if not toks:
            return []
        results: List[Dict[str, Any]] = []
        for start in range(0, len(toks), self.max_batch_size):
            chunk = toks[start : start + self.max_batch_size]
            t0 = time.perf_counter()
            # Compute rightmost True index across heterogeneous / non-left-aligned masks safely
            l_eff = 1
            for t in chunk:
                v_arr = np.asarray(t["valid"], dtype=np.bool_)
                obs_len = int(np.asarray(t["obs_feats"]).shape[0])
                v_lim = v_arr[:obs_len]
                idx_true = np.flatnonzero(v_lim)
                if idx_true.size > 0:
                    l_eff = max(l_eff, int(idx_true[-1]) + 1)
            l_eff = min(l_eff, 384)

            bsz = len(chunk)
            feat_dim = int(np.asarray(chunk[0]["obs_feats"]).shape[-1])
            obs = np.zeros((bsz, l_eff, feat_dim), dtype=np.float32)
            tms = np.zeros((bsz, l_eff), dtype=np.float32)
            bds = np.zeros((bsz, l_eff), dtype=np.int64)
            vld = np.zeros((bsz, l_eff), dtype=np.bool_)
            for i, t in enumerate(chunk):
                o_i = np.asarray(t["obs_feats"], dtype=np.float32)
                n_copy = min(l_eff, o_i.shape[0])
                obs[i, :n_copy] = np.nan_to_num(o_i[:n_copy], nan=0.0, posinf=30.0, neginf=-30.0)
                tms[i, :n_copy] = np.nan_to_num(np.asarray(t["times"][:n_copy], dtype=np.float32), nan=0.0, posinf=1500.0, neginf=-1500.0)
                bds[i, :n_copy] = np.asarray(t["bands"][:n_copy], dtype=np.int64)
                vld[i, :n_copy] = np.asarray(t["valid"][:n_copy], dtype=np.bool_)
            mt = np.stack([np.nan_to_num(np.asarray(t["meta"], dtype=np.float32), nan=0.0, posinf=10.0, neginf=-10.0) for t in chunk], axis=0)
            bs = np.stack([np.nan_to_num(np.asarray(t["band_stats"], dtype=np.float32), nan=0.0, posinf=30.0, neginf=-30.0) for t in chunk], axis=0)
            feed = {"obs_feats": obs, "times": tms, "bands": bds, "valid": vld, "meta": mt, "band_stats": bs}

            raw_logits_list: List[np.ndarray] = []
            md_norm_list: List[np.ndarray] = []
            for sess, maha in zip(self.sessions, self.member_mahas):
                lg, em = sess.run(None, feed)
                raw_logits_list.append(np.asarray(lg, dtype=np.float64))
                md = maha.score(np.asarray(em, dtype=np.float64))
                md_norm_list.append(md / max(float(maha.threshold_95), 1e-12))

            lp_unif, jsd_arr = mix_ensemble_uniform_log_likelihoods(
                raw_logits_list, self.member_cals, self.member_priors
            )
            probs_sky = apply_ensemble_prior_mode_probs(lp_unif, self.ens_cal, target_prior=self.sky_prior)
            probs_pl = apply_ensemble_prior_mode_probs(lp_unif, self.ens_cal, target_prior=self.plasticc_prior)
            md_ens = np.mean(md_norm_list, axis=0)
            lat_ms = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)

            for i, tok in enumerate(chunk):
                p_sky = probs_sky[i]
                p_pl = probs_pl[i]
                top_sky = int(np.argmax(p_sky))
                top_pl = int(np.argmax(p_pl))
                md_v = float(md_ens[i])
                jsd_v = float(jsd_arr[i])
                is_m95 = bool(md_v > self.ens_maha_thrs[0])
                is_m99 = bool(md_v > self.ens_maha_thrs[1])
                cset_sky, empty_sky = _build_conformal_set(p_sky, self.q95_sky)
                cset_pl, empty_pl = _build_conformal_set(p_pl, self.q95_plasticc)
                is_c99 = bool(is_m99 or (is_m95 and jsd_v >= self.jsd_ood_threshold) or empty_sky)
                results.append({
                    "top_class": CLASS_NAMES_LSST[top_sky],
                    "top_prob": round(float(p_sky[top_sky]), 5),
                    "top_class_plasticc": CLASS_NAMES_LSST[top_pl],
                    "top_prob_plasticc": round(float(p_pl[top_pl]), 5),
                    "n_valid_obs": int(tok.get("n_valid", int(vld[i].sum()))),
                    "probabilities": {CLASS_NAMES_LSST[c]: round(float(p_sky[c]), 5) for c in range(N_CLASSES_LSST)},
                    "probabilities_plasticc": {CLASS_NAMES_LSST[c]: round(float(p_pl[c]), 5) for c in range(N_CLASSES_LSST)},
                    "superclass_probabilities": _superclass_probs(p_sky),
                    "superclass_probabilities_plasticc": _superclass_probs(p_pl),
                    "conformal_set_95": cset_sky,
                    "conformal_set_size": len(cset_sky),
                    "conformal_set_95_plasticc": cset_pl,
                    "mahalanobis_norm_score": round(md_v, 4),
                    "is_ood_95": is_m95,
                    "is_ood_99": is_m99,
                    "epistemic_jsd": round(jsd_v, 5),
                    "is_class99_anomaly_candidate": is_c99,
                    "latency_ms": round(lat_ms, 2),
                })
        return results

    def score_one(self, tok: Dict[str, np.ndarray]) -> Dict[str, Any]:
        return self.score_batch([tok])[0]
