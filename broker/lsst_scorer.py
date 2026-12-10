"""Zero-PyTorch ONNX Runtime CPU scorer for the 3-seed `BinML-LSST` ensemble (auto-supports v1 14-class & v2 20-class ELAsTiCC v2).

Designed explicitly for co-hosting alongside Roman inside a 2 GB RAM AWS Lightsail container:
  - ZERO PyTorch imported at runtime (`numpy + onnxruntime` only; ~22 MB static RSS delta).
  - `intra_op_num_threads=1`, `inter_op_num_threads=1`, `enable_cpu_mem_arena=False` (prevents
    multi-hundred-MB ORT CPU arena retention on attention matrices!).
  - Dynamic sequence trimming to `L_eff = max(1, max_n_valid_in_batch)` + hard batch cap `B <= 4`
    (`~5–7 ms/alert` on CPU, `< 225 MB` combined RSS alongside Roman!).
  - Auto-detects BOTH:
      * **`BinML-LSST v2` (`lsst_v2_ens3_bundle.json`)**: 20-class ELAsTiCC v2 (`uLens-Single` +
        `uLens-Binary`), 15-D observation-time meta, 5-way ELAsTiCC broad hierarchy + 2-way top split,
        dual `Rubin-Sky` & `ELAsTiCC-Balanced` posteriors, finite 95% Mondrian conformal sets.
      * **`BinML-LSST v1` (`lsst_ens3_bundle.json`)**: 14-class PLAsTiCC, 8-D meta, 4-way superclasses.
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
from pipeline.lsst.classes_lsst_v2 import (
    CLASS_NAMES_LSST_V2,
    broad5_prob_dict,
    top2_prob_dict,
)
from pipeline.lsst.metrics_lsst import (
    apply_ensemble_prior_mode_probs,
    mix_ensemble_uniform_log_likelihoods,
)
from pipeline.v2.calibrate import MahalanobisOODParams, TempBiasCalibration


def _build_conformal_set(
    probs: np.ndarray,
    q95: np.ndarray,
    class_names: Sequence[str],
) -> Tuple[List[str], bool]:
    """Return `(conformal_set_95, is_empty_finite)` honoring `+inf` inclusion for >=95% coverage."""
    has_all_finite = bool(np.all(np.isfinite(q95)))
    cset = [
        class_names[c]
        for c in range(len(class_names))
        if (not math.isnan(float(q95[c]))) and ((1.0 - float(probs[c])) <= float(q95[c]))
    ]
    return cset, bool(has_all_finite and len(cset) == 0)


def _superclass_probs_v1(probs: np.ndarray) -> Dict[str, float]:
    sc = {name: 0.0 for name in SUPERCLASS_NAMES_LSST}
    for c_idx in range(N_CLASSES_LSST):
        sc[SUPERCLASS_NAMES_LSST[CLASS_TO_SUPERCLASS_LSST[c_idx]]] += float(probs[c_idx])
    return {k: round(v, 5) for k, v in sc.items()}


def _locate_bundle_file(bundle_dir: Path) -> Tuple[Path, Path]:
    """Locate v2 (`lsst_v2_ens3_bundle.json`) or v1 (`lsst_ens3_bundle.json`) manifest inside `bundle_dir`."""
    candidates = [
        bundle_dir / "lsst_v2_ens3_bundle.json",
        bundle_dir / "lsst_v2_ens3_onnx" / "lsst_v2_ens3_bundle.json",
        bundle_dir / "lsst_ens3_bundle.json",
        bundle_dir / "lsst_v1_ens3_onnx" / "lsst_ens3_bundle.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.parent, cand
    raise FileNotFoundError(
        f"LSST ONNX bundle metadata not found in {bundle_dir} (expected lsst_v2_ens3_bundle.json or lsst_ens3_bundle.json)"
    )


def _detectability_from_tok(tok: Dict[str, Any], obs_row: np.ndarray, tms_row: np.ndarray, bds_row: np.ndarray, vld_row: np.ndarray) -> Dict[str, Any]:
    """Return Stage-0 Smart Sparse detectability stats from `tok['detectability']` or reconstruct from tensors."""
    det_dict = tok.get("detectability")
    if isinstance(det_dict, dict) and "is_flat" in det_dict:
        return det_dict
    m = vld_row.astype(np.bool_)
    n_v = int(np.sum(m))
    if n_v == 0:
        return {
            "stage0_label": "Flat",
            "is_flat": True,
            "gate_reason": "empty",
            "p_flat": 0.99,
            "p_active": 0.01,
            "n_valid": 0,
            "n_detected": 0,
            "n_nights": 0,
            "n_bands": 0,
            "span_days": 0.0,
            "n_snr5": 0,
            "n_snr3": 0,
            "peak_abs_snr": 0.0,
            "chi2_null_red": 0.0,
            "chi2_const_red": 0.0,
            "excess_var_z": 0.0,
        }
    from pipeline.lsst.features_lsst import GLOBAL_FLUX_SCALE
    from pipeline.lsst.features_lsst_v2 import assess_lsst_detectability

    # Exact inversion of tokenized channels: ch0 = asinh(f / GLOBAL_FLUX_SCALE), ch3 = log1p(fe) / 5.0, ch4 = det
    f_rec = GLOBAL_FLUX_SCALE * np.sinh(np.clip(obs_row[m, 0].astype(np.float64), -20.0, 20.0))
    fe_rec = np.maximum(np.expm1(np.clip(5.0 * obs_row[m, 3].astype(np.float64), 0.0, 20.0)), 1e-4)
    det_rec = obs_row[m, 4] > 0.5
    return assess_lsst_detectability(
        mjd=tms_row[m].astype(np.float64),
        bands=[str(int(b)) for b in bds_row[m]],
        flux=f_rec,
        flux_err=fe_rec,
        detected=det_rec,
    )


class OnnxLSSTEnsembleScorer:
    """Thread-safe, low-RAM ONNX Runtime CPU scorer for calibrated `BinML-LSST` v1 or v2 ensembles."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        intra_op_threads: int = 1,
        max_batch_size: int = 4,
        jsd_ood_threshold: float = 0.08,
    ):
        import onnxruntime as ort

        self.bundle_dir, bundle_file = _locate_bundle_file(Path(bundle_dir))
        self.meta: Dict[str, Any] = json.loads(bundle_file.read_text())
        self.max_batch_size = max(1, min(int(max_batch_size), 4))
        self.jsd_ood_threshold = float(jsd_ood_threshold)

        raw_cls = self.meta.get("class_names")
        self.is_v2: bool = bool(
            self.meta.get("taxonomy") == "elasticc2-20class"
            or "v2" in str(self.meta.get("bundle_version", "")).lower()
            or (isinstance(raw_cls, list) and len(raw_cls) == len(CLASS_NAMES_LSST_V2))
        )
        if isinstance(raw_cls, list) and raw_cls:
            self.class_names: Tuple[str, ...] = tuple(str(x) for x in raw_cls)
        else:
            self.class_names = CLASS_NAMES_LSST_V2 if self.is_v2 else CLASS_NAMES_LSST
        self.n_classes: int = len(self.class_names)
        self.meta_dim: int = int(self.meta.get("meta_dim", 15 if self.is_v2 else 8))
        self.taxonomy: str = str(self.meta.get("taxonomy", "elasticc2-20class" if self.is_v2 else "plasticc-14class"))
        self.alt_prior_name: str = "balanced" if self.is_v2 else "plasticc"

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
        alt_prior_key = "balanced_prior" if "balanced_prior" in self.meta else "plasticc_prior"
        alt_q95_key = "conformal_q95_balanced" if "conformal_q95_balanced" in self.meta else "conformal_q95_plasticc"
        self.plasticc_prior = np.asarray(self.meta[alt_prior_key], dtype=np.float64)
        self.sky_prior = np.asarray(self.meta["sky_prior"], dtype=np.float64)
        self.q95_plasticc = np.asarray(self.meta[alt_q95_key], dtype=np.float64)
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
            "bundle_version": self.meta.get("bundle_version", "binml-lsst-v2-elasticc2-onnx" if self.is_v2 else "binml-lsst-v1-onnx"),
            "taxonomy": self.taxonomy,
            "is_v2": self.is_v2,
            "n_classes": self.n_classes,
            "meta_dim": self.meta_dim,
            "alt_prior_name": self.alt_prior_name,
            "class_names": list(self.class_names),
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
            if mt.shape[1] != self.meta_dim:
                raise ValueError(f"Expected meta dim {self.meta_dim} for {self.taxonomy}, got {mt.shape[1]}")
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
            probs_alt = apply_ensemble_prior_mode_probs(lp_unif, self.ens_cal, target_prior=self.plasticc_prior)
            md_ens = np.mean(md_norm_list, axis=0)
            lat_ms = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)

            for i, tok in enumerate(chunk):
                p_sky = probs_sky[i]
                p_alt = probs_alt[i]
                top_sky = int(np.argmax(p_sky))
                top_alt = int(np.argmax(p_alt))
                md_v = float(md_ens[i])
                jsd_v = float(jsd_arr[i])
                det_info = _detectability_from_tok(tok, obs[i], tms[i], bds[i], vld[i])
                is_flat = bool(det_info.get("is_flat", False))
                cset_sky_raw, empty_sky_raw = (["Flat"], False) if is_flat else _build_conformal_set(p_sky, self.q95_sky, self.class_names)
                cset_alt_raw, _ = (["Flat"], False) if is_flat else _build_conformal_set(p_alt, self.q95_plasticc, self.class_names)
                # Stage-0.5 Smart Sparse-Ambiguity Gate: when an alert has too few observations/nights AND the
                # calibrated ensemble itself cannot narrow down the class (>=5 plausible classes, top_prob < 0.45,
                # modest SNR < 30), defer cleanly as Flat ("Needs more data points") instead of guessing randomly!
                n_v_det = int(det_info.get("n_valid", int(vld[i].sum())))
                n_ni_det = int(det_info.get("n_nights", 0))
                pk_snr_det = float(det_info.get("peak_abs_snr", 0.0))
                if (
                    (not is_flat)
                    and (n_v_det <= 6)
                    and (n_ni_det <= 3)
                    and (pk_snr_det < 30.0)
                    and (len(cset_sky_raw) >= 5)
                    and (float(p_sky[top_sky]) < 0.45)
                ):
                    is_flat = True
                    p_flat_amb = round(float(np.clip(0.86 - 0.55 * float(p_sky[top_sky]), 0.58, 0.85)), 5)
                    det_info = dict(det_info)
                    det_info.update({
                        "stage0_label": "Flat",
                        "is_flat": True,
                        "gate_reason": "sparse_ambiguous_needs_more_data",
                        "p_flat": p_flat_amb,
                        "p_active": round(1.0 - p_flat_amb, 5),
                    })
                is_m95 = False if is_flat else bool(md_v > self.ens_maha_thrs[0])
                is_m99 = False if is_flat else bool(md_v > self.ens_maha_thrs[1])
                cset_sky, empty_sky = (["Flat"], False) if is_flat else (cset_sky_raw, empty_sky_raw)
                cset_alt = ["Flat"] if is_flat else cset_alt_raw
                is_c99 = False if is_flat else bool(is_m99 or (is_m95 and jsd_v >= self.jsd_ood_threshold) or empty_sky)
                sc_sky = broad5_prob_dict(p_sky) if self.is_v2 else _superclass_probs_v1(p_sky)
                sc_alt = broad5_prob_dict(p_alt) if self.is_v2 else _superclass_probs_v1(p_alt)
                cond_top_cls = self.class_names[top_sky]
                cond_top_prob = round(float(p_sky[top_sky]), 5)
                final_top_sky = "Flat" if is_flat else cond_top_cls
                final_prob_sky = round(float(det_info["p_flat"]), 5) if is_flat else cond_top_prob
                final_top_alt = "Flat" if is_flat else self.class_names[top_alt]
                final_prob_alt = round(float(det_info["p_flat"]), 5) if is_flat else round(float(p_alt[top_alt]), 5)
                p_flat_val = round(float(det_info["p_flat"]), 5)
                p_act_val = round(float(det_info["p_active"]), 5)
                probs_sky_out = {"Flat": p_flat_val, "Active": p_act_val} if is_flat else {
                    self.class_names[c]: round(float(p_sky[c]), 5) for c in range(self.n_classes)
                }
                probs_alt_out = {"Flat": p_flat_val, "Active": p_act_val} if is_flat else {
                    self.class_names[c]: round(float(p_alt[c]), 5) for c in range(self.n_classes)
                }
                sc_sky_out = {"Flat": p_flat_val, "Active": p_act_val} if is_flat else sc_sky
                sc_alt_out = {"Flat": p_flat_val, "Active": p_act_val} if is_flat else sc_alt
                rec: Dict[str, Any] = {
                    "taxonomy": self.taxonomy,
                    "alt_prior_name": self.alt_prior_name,
                    "top_class": final_top_sky,
                    "top_prob": final_prob_sky,
                    "top_class_plasticc": final_top_alt,
                    "top_prob_plasticc": final_prob_alt,
                    "hierarchical_label": final_top_sky,
                    "suppress_probabilities": is_flat,
                    "detectability": det_info,
                    "n_valid_obs": int(tok.get("n_valid", int(vld[i].sum()))),
                    "probabilities": probs_sky_out,
                    "probabilities_plasticc": probs_alt_out,
                    "superclass_probabilities": sc_sky_out,
                    "superclass_probabilities_plasticc": sc_alt_out,
                    "conformal_set_95": cset_sky,
                    "conformal_set_size": len(cset_sky),
                    "conformal_set_95_plasticc": cset_alt,
                    "mahalanobis_norm_score": round(md_v, 4),
                    "is_ood_95": is_m95,
                    "is_ood_99": is_m99,
                    "epistemic_jsd": round(jsd_v, 5),
                    "is_class99_anomaly_candidate": is_c99,
                    "latency_ms": round(lat_ms, 2),
                }
                if self.is_v2 and not is_flat:
                    rec["top2_probabilities"] = top2_prob_dict(p_sky)
                results.append(rec)
        return results

    def score_one(self, tok: Dict[str, np.ndarray]) -> Dict[str, Any]:
        return self.score_batch([tok])[0]
