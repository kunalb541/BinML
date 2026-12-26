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
import os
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
        # Optional v3.2 Factored Gaia DR3 + AllWISE residual catalog fusion (pure NumPy, < 0.5 ms CPU)
        self.v32_fusion: Optional[Dict[str, Any]] = None
        v32_path = self.bundle_dir / "gaia_wise_fusion_v32.json"
        if v32_path.is_file():
            try:
                raw_v32 = json.loads(v32_path.read_text(encoding="utf-8"))
                parsed_members = []
                for mem in raw_v32.get("members", []):
                    st = {k: np.asarray(v, dtype=np.float32) for k, v in mem["state"].items()}
                    t_mem = float(mem["temp"])
                    if math.isfinite(t_mem) and t_mem > 0.0:
                        parsed_members.append({"temp": t_mem, "state": st})
                if parsed_members:
                    self.v32_fusion = {
                        "version": raw_v32.get("version", "binml-lsst-v3.2-factored-gaia-wise"),
                        "gaia_max_sep": float(raw_v32.get("gaia_max_sep", 2.0)),
                        "wise_max_sep": float(raw_v32.get("wise_max_sep", 3.0)),
                        "members": parsed_members,
                    }
            except Exception:
                self.v32_fusion = None

        # Optional v5 Cutout Morphology Residual Fusion (pure NumPy, 343 KB, < 0.5 ms CPU)
        self.v5_cutout_fusion: Optional[Dict[str, Any]] = None
        v5_path = self.bundle_dir / "cutout_morph_fusion_v5.json"
        if os.environ.get("BINML_V5_CUTOUT_ENABLED", "1") != "0" and v5_path.is_file():
            try:
                raw_v5 = json.loads(v5_path.read_text(encoding="utf-8"))
                sc_mean = np.asarray(raw_v5["scalar_mean"], dtype=np.float32)
                sc_std = np.asarray(raw_v5["scalar_std"], dtype=np.float32)
                q95_v5 = np.asarray(raw_v5["conformal_q95"], dtype=np.float64)
                parsed_v5 = []
                for mem in raw_v5.get("members", []):
                    st = {k: np.asarray(v, dtype=np.float32) for k, v in mem["state"].items()}
                    if all(np.all(np.isfinite(arr)) for arr in st.values()):
                        parsed_v5.append({"state": st})
                if (
                    parsed_v5
                    and sc_mean.shape == (10,)
                    and sc_std.shape == (10,)
                    and np.all(np.isfinite(sc_mean))
                    and np.all(np.isfinite(sc_std))
                    and np.all(sc_std > 0.0)
                    and q95_v5.shape == (self.n_classes,)
                    and np.all(np.isfinite(q95_v5))
                ):
                    self.v5_cutout_fusion = {
                        "version": raw_v5.get("version", "binml-lsst-v5-morph_kl05-numpy"),
                        "img_size": int(raw_v5.get("img_size", 32)),
                        "scalar_mean": sc_mean,
                        "scalar_std": sc_std,
                        "conformal_q95": q95_v5,
                        "members": parsed_v5,
                    }
            except Exception:
                self.v5_cutout_fusion = None

        # Optional v8-Hard21 21-Class Learned Undetectable/Flat Guard & Hard-Case Sidecar (~7 MB ONNX, +10 MB RAM)
        self.v8_hard21_session: Optional[Any] = None
        v8_path = self.bundle_dir / "lsst_v8_hard21_s1.onnx"
        if self.is_v2 and os.environ.get("BINML_V8_HARD21_ENABLED", "1") != "0" and v8_path.is_file():
            try:
                self.v8_hard21_session = ort.InferenceSession(str(v8_path), sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception:
                self.v8_hard21_session = None

        # Optional v9.1 Sky-Invariant, Zero-Leakage Pure-Physics Residual LightGBM (pure NumPy, ~3.5 ms CPU)
        self.v91_physics_fusion: Optional[Dict[str, Any]] = None
        v91_path = self.bundle_dir / "physics_multimodal_v91.json"
        if self.is_v2 and os.environ.get("BINML_V91_PHYSICS_ENABLED", "1") != "0" and v91_path.is_file():
            try:
                raw_v91 = json.loads(v91_path.read_text(encoding="utf-8"))
                std_blk = raw_v91.get("std") or {}
                q95_v91 = np.asarray(raw_v91.get("conformal_q95", []), dtype=np.float64)
                p_cls = [int(c) for c in raw_v91.get("present_cls", [])]
                mems = raw_v91.get("members") or []
                if (
                    len(p_cls) >= 2
                    and len(mems) >= 1
                    and q95_v91.shape == (self.n_classes,)
                    and np.all(np.isfinite(q95_v91))
                    and all(k in std_blk for k in ("base", "fp", "host", "dobj"))
                ):
                    parsed_std = {}
                    ok_std = True
                    for k in ("base", "fp", "host", "dobj"):
                        mu_k = np.asarray(std_blk[k]["mean"], dtype=np.float32)
                        sd_k = np.asarray(std_blk[k]["std"], dtype=np.float32)
                        if mu_k.shape != sd_k.shape or not (np.all(np.isfinite(mu_k)) and np.all(np.isfinite(sd_k)) and np.all(sd_k > 0)):
                            ok_std = False
                            break
                        parsed_std[k] = (mu_k, sd_k)
                    if ok_std:
                        compact_mems = []
                        for mem in mems:
                            c_trees = [
                                (tuple(tr["f"]), tuple(tr["t"]), tuple(tr["l"]), tuple(tr["r"]), tuple(tr["v"]))
                                for tr in mem["trees"]
                            ]
                            compact_mems.append({
                                "mean_shift": np.asarray(mem["mean_shift"], dtype=np.float64),
                                "trees": c_trees,
                            })
                        self.v91_physics_fusion = {
                            "version": str(raw_v91.get("version", "binml-lsst-v9.1-physics-lgbm-numpy")),
                            "n_features": int(raw_v91.get("n_features", 117)),
                            "present_cls": p_cls,
                            "shrink": float(raw_v91.get("shrink", 0.85)),
                            "std": parsed_std,
                            "conformal_q95": q95_v91,
                            "members": compact_mems,
                        }
            except Exception:
                self.v91_physics_fusion = None

    @property
    def n_members(self) -> int:
        return len(self.sessions)

    def info(self) -> Dict[str, Any]:
        bv = str(self.meta.get("bundle_version", "binml-lsst-v2-elasticc2-onnx" if self.is_v2 else "binml-lsst-v1-onnx"))
        if self.v5_cutout_fusion and "v5" not in bv:
            bv = bv.replace("-onnx", "-v5-onnx") if bv.endswith("-onnx") else f"{bv}-v5"
        if self.v8_hard21_session is not None and "v8" not in bv:
            bv = bv.replace("-onnx", "-v8-onnx") if bv.endswith("-onnx") else f"{bv}-v8"
        if self.v91_physics_fusion is not None and "v91" not in bv:
            bv = bv.replace("-onnx", "-v91-onnx") if bv.endswith("-onnx") else f"{bv}-v91"
        return {
            "bundle_version": bv,
            "v32_catalog_fusion": self.v32_fusion["version"] if self.v32_fusion else None,
            "v5_cutout_fusion": self.v5_cutout_fusion["version"] if self.v5_cutout_fusion else None,
            "v8_hard21_guard": "binml-lsst-v8-hard21-onnx" if self.v8_hard21_session is not None else None,
            "v91_physics_fusion": self.v91_physics_fusion["version"] if self.v91_physics_fusion else None,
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

            # Optional v8-Hard21 21-Class Learned Undetectable/Flat Guard & Hard-Case Sidecar
            p21_v8_batch: Optional[np.ndarray] = None
            if self.v8_hard21_session is not None:
                try:
                    lg21_v8, _ = self.v8_hard21_session.run(None, feed)
                    z21 = np.asarray(lg21_v8, dtype=np.float64)
                    z21 = z21 - z21.max(axis=1, keepdims=True)
                    ez21 = np.exp(z21)
                    p21_v8_batch = ez21 / np.maximum(ez21.sum(axis=1, keepdims=True), 1e-12)
                except Exception:
                    p21_v8_batch = None

            lat_ms = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)

            for i, tok in enumerate(chunk):
                p_sky = probs_sky[i]
                p_alt = probs_alt[i]
                p_undet_v8: Optional[float] = None
                if p21_v8_batch is not None and p21_v8_batch.shape[1] == self.n_classes + 1 and np.all(np.isfinite(p21_v8_batch[i])):
                    p_undet_v8 = float(p21_v8_batch[i, self.n_classes])
                    p20_v8 = p21_v8_batch[i, : self.n_classes]
                    s20 = float(p20_v8.sum())
                    if s20 > 1e-8:
                        p20_v8 = np.clip(p20_v8 / s20, 1e-6, 1.0)
                        # Gentle 0.10 logit blend boosts rare sparse classes while preserving 16/16 simulator presets
                        zb = 0.90 * np.log(np.clip(p_sky, 1e-6, 1.0)) + 0.10 * np.log(p20_v8)
                        zb -= zb.max()
                        ezb = np.exp(zb)
                        p_sky = ezb / ezb.sum()
                top_sky = int(np.argmax(p_sky))
                top_alt = int(np.argmax(p_alt))
                md_v = float(md_ens[i])
                jsd_v = float(jsd_arr[i])
                det_info = _detectability_from_tok(tok, obs[i], tms[i], bds[i], vld[i])
                if p_undet_v8 is not None:
                    det_info = dict(det_info)
                    det_info["p_undetectable_v8"] = round(p_undet_v8, 5)
                is_flat = bool(det_info.get("is_flat", False))
                n_v_det = int(det_info.get("n_valid", int(vld[i].sum())))
                n_ni_det = int(det_info.get("n_nights", 0))
                pk_snr_det = float(det_info.get("peak_abs_snr", 0.0))
                # Learned v8-Hard21 rescue of coherent early SNe falsely gated by heuristic Stage-0
                if is_flat and p_undet_v8 is not None and p_undet_v8 < 0.25 and n_v_det >= 4 and pk_snr_det >= 3.5:
                    is_flat = False
                    det_info = dict(det_info)
                    det_info.update({
                        "stage0_label": "Active",
                        "is_flat": False,
                        "gate_reason": "v8_hard21_rescued_early_transient",
                        "p_flat": round(p_undet_v8, 5),
                        "p_active": round(1.0 - p_undet_v8, 5),
                    })
                # Learned v8-Hard21 catch of bogus single-blip spikes / undetectable noise missed by heuristic Stage-0
                if (not is_flat) and p_undet_v8 is not None and p_undet_v8 >= 0.50:
                    is_flat = True
                    det_info = dict(det_info)
                    det_info.update({
                        "stage0_label": "Flat",
                        "is_flat": True,
                        "gate_reason": "v8_hard21_learned_undetectable",
                        "p_flat": round(p_undet_v8, 5),
                        "p_active": round(1.0 - p_undet_v8, 5),
                    })
                cset_sky_raw, empty_sky_raw = (["Flat"], False) if is_flat else _build_conformal_set(p_sky, self.q95_sky, self.class_names)
                cset_alt_raw, _ = (["Flat"], False) if is_flat else _build_conformal_set(p_alt, self.q95_plasticc, self.class_names)
                # Stage-0.5 Smart Sparse-Ambiguity Gate: when an alert has too few observations/nights AND the
                # calibrated ensemble itself cannot narrow down the class (>=5 plausible classes, top_prob < 0.45,
                # modest SNR < 30), defer cleanly as Flat ("Needs more data points") instead of guessing randomly!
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

    def refine_with_catalogs(
        self,
        probs_sky: Dict[str, float],
        *,
        gaia: Optional[Dict[str, Any]] = None,
        wise: Optional[Dict[str, Any]] = None,
        n_obs: int = 10,
        jsd: float = 0.0,
        maha_norm: float = 0.6,
        abs_sin_b: float = 0.5,
    ) -> Optional[Dict[str, Any]]:
        """Apply v3.2 Factored Gaia DR3 + AllWISE residual fusion (pure NumPy, exact PyTorch parity).

        Returns None if v3.2 weights aren't loaded or neither Gaia (<=2") nor AllWISE (<=3") matched.
        """
        if not self.v32_fusion or not self.is_v2 or not isinstance(probs_sky, dict):
            return None
        g_max = self.v32_fusion["gaia_max_sep"]
        w_max = self.v32_fusion["wise_max_sep"]

        def _finite_float(val: Any) -> Optional[float]:
            if val is None or isinstance(val, bool):
                return None
            try:
                fv = float(val)
            except (TypeError, ValueError):
                return None
            return fv if math.isfinite(fv) else None

        def _to_bool(val: Any) -> bool:
            if isinstance(val, bool):
                return val
            if isinstance(val, (int, float)):
                return bool(math.isfinite(val) and val != 0)
            if isinstance(val, str):
                return val.strip().lower() in ("1", "true", "yes", "variable")
            return False

        g_vec = np.zeros((12,), dtype=np.float32)
        used: List[str] = []
        g_sep = _finite_float(gaia.get("sep_arcsec")) if isinstance(gaia, dict) else None
        g_mag_val: Optional[float] = None
        if isinstance(gaia, dict) and g_sep is not None and 0.0 <= g_sep <= g_max:
            g_vec[0] = 1.0
            g_vec[1] = g_sep / max(g_max, 1e-6)
            g_vec[2] = 1.0 if g_sep < 1.0 else 0.0
            g_mag_val = _finite_float(gaia.get("g_mag"))
            if g_mag_val is not None: g_vec[3] = float(np.clip((g_mag_val - 19.0) / 3.0, -3.0, 3.0))
            bp_rp_v = _finite_float(gaia.get("bp_rp"))
            if bp_rp_v is not None: g_vec[4] = float(np.clip(bp_rp_v / 2.0, -2.0, 3.0))
            plx_v = _finite_float(gaia.get("plx_snr"))
            if plx_v is not None: g_vec[5] = float(np.clip(plx_v / 10.0, -2.0, 5.0))
            pm_v = _finite_float(gaia.get("pm"))
            if pm_v is not None: g_vec[6] = float(np.clip(np.log1p(max(pm_v, 0.0)) / 4.0, 0.0, 2.0))
            ruwe_v = _finite_float(gaia.get("ruwe"))
            if ruwe_v is not None: g_vec[7] = float(np.clip(ruwe_v - 1.0, -0.5, 5.0))
            p_star_v = _finite_float(gaia.get("p_star"))
            if p_star_v is not None: g_vec[8] = float(np.clip(p_star_v, 0.0, 1.0))
            p_gal_v = _finite_float(gaia.get("p_gal"))
            if p_gal_v is not None: g_vec[9] = float(np.clip(p_gal_v, 0.0, 1.0))
            p_qso_v = _finite_float(gaia.get("p_qso"))
            if p_qso_v is not None: g_vec[10] = float(np.clip(p_qso_v, 0.0, 1.0))
            g_vec[11] = 1.0 if _to_bool(gaia.get("is_var")) else 0.0
            used.append("GAIA_DR3")

        w_vec = np.zeros((8,), dtype=np.float32)
        w_sep = _finite_float(wise.get("sep_arcsec")) if isinstance(wise, dict) else None
        if isinstance(wise, dict) and w_sep is not None and 0.0 <= w_sep <= w_max:
            w_vec[0] = 1.0
            w_vec[1] = min(w_sep / max(w_max, 1e-6), 1.0)
            w1_v = _finite_float(wise.get("w1"))
            w2_v = _finite_float(wise.get("w2"))
            w3_v = _finite_float(wise.get("w3"))
            if w1_v is not None: w_vec[2] = float(np.clip((w1_v - 15.0) / 3.0, -3.0, 3.0))
            if w1_v is not None and w2_v is not None:
                w12 = w1_v - w2_v
                w_vec[3] = float(np.clip(w12, -1.0, 2.5))
                w_vec[5] = 1.0 if w12 > 0.6 else 0.0
            if w2_v is not None and w3_v is not None:
                w_vec[4] = float(np.clip((w2_v - w3_v) / 3.0, -1.0, 3.0))
            ext_v = _finite_float(wise.get("ext_flg"))
            w_vec[6] = 1.0 if (ext_v is not None and ext_v > 0.0) else 0.0
            if g_vec[0] > 0.5 and g_mag_val is not None and w1_v is not None:
                w_vec[7] = float(np.clip((g_mag_val - w1_v - 3.0) / 2.0, -3.0, 3.0))
            used.append("ALLWISE")

        if not used:
            return None

        p_list: List[float] = []
        for c in self.class_names:
            pv = _finite_float(probs_sky.get(c, 0.0))
            p_list.append(pv if (pv is not None and pv > 0.0) else 0.0)
        p_arr = np.asarray(p_list, dtype=np.float32)
        p_sum = float(p_arr.sum())
        if not math.isfinite(p_sum) or p_sum <= 1e-6:
            return None
        p_arr /= p_sum
        log_p = np.log(np.clip(p_arr, 1e-7, 1.0))
        n_obs_v = _finite_float(n_obs)
        jsd_v = _finite_float(jsd)
        maha_v = _finite_float(maha_norm)
        sinb_v = _finite_float(abs_sin_b)
        s_vec = np.asarray([
            np.log1p(max(n_obs_v if n_obs_v is not None else 10.0, 0.0)) / 4.0,
            float(np.clip(jsd_v, 0.0, 5.0)) if jsd_v is not None else 0.0,
            float(np.clip(maha_v, 0.0, 20.0)) if maha_v is not None else 0.6,
            float(np.clip(abs(sinb_v), 0.0, 1.0)) if sinb_v is not None else 0.5,
        ], dtype=np.float32)
        g_in = np.concatenate([g_vec, s_vec])
        w_in = np.concatenate([w_vec, s_vec])

        def _gelu(x: np.ndarray) -> np.ndarray:
            return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

        def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
            m = x.mean()
            v = ((x - m) ** 2).mean()
            return (x - m) / np.sqrt(v + eps) * w + b

        ens_p = np.zeros((self.n_classes,), dtype=np.float64)
        for mem in self.v32_fusion["members"]:
            st = mem["state"]
            dg = np.zeros((self.n_classes,), dtype=np.float32)
            if g_vec[0] > 0.5:
                h = _gelu(_ln(g_in @ st["g_net.0.weight"].T + st["g_net.0.bias"], st["g_net.1.weight"], st["g_net.1.bias"]))
                h = _gelu(h @ st["g_net.4.weight"].T + st["g_net.4.bias"])
                dg = h @ st["g_net.7.weight"].T + st["g_net.7.bias"]
            dw = np.zeros((self.n_classes,), dtype=np.float32)
            if w_vec[0] > 0.5:
                h = _gelu(_ln(w_in @ st["w_net.0.weight"].T + st["w_net.0.bias"], st["w_net.1.weight"], st["w_net.1.bias"]))
                dw = h @ st["w_net.4.weight"].T + st["w_net.4.bias"]
            z = (log_p + dg + dw).astype(np.float64) / max(float(mem["temp"]), 1e-6)
            z -= z.max()
            ez = np.exp(z)
            ens_p += ez / ez.sum()
        ens_p /= len(self.v32_fusion["members"])
        if not np.all(np.isfinite(ens_p)):
            return None
        top_idx = int(np.argmax(ens_p))
        cset_sky, _ = _build_conformal_set(ens_p, self.q95_sky, self.class_names)
        return {
            "version": self.v32_fusion["version"],
            "catalogs_used": used,
            "top_class": self.class_names[top_idx],
            "top_prob": round(float(ens_p[top_idx]), 5),
            "probabilities": {self.class_names[c]: round(float(ens_p[c]), 5) for c in range(self.n_classes)},
            "conformal_set_95": cset_sky,
            "conformal_set_size": len(cset_sky),
        }

    @staticmethod
    def extract_cutout_morphology_scalars(
        science: Any,
        template: Any,
        difference: Any,
        *,
        target_size: int = 32,
    ) -> Optional[np.ndarray]:
        """Extract the 10 rotation-invariant physics morphology features from 2D [Science, Template, Difference] stamps.

        Returns None if any stamp is malformed, non-2D, empty, or contains no finite pixels.
        """
        def _prep(arr: Any) -> Optional[np.ndarray]:
            try:
                a = np.asarray(arr, dtype=np.float32)
            except Exception:
                return None
            if a.ndim != 2 or a.shape[0] < 8 or a.shape[1] < 8:
                return None
            fin = a[np.isfinite(a)]
            if fin.size == 0:
                return None
            fill = float(np.median(fin))
            a = np.where(np.isfinite(a), a, fill)
            h, w = a.shape
            out = np.full((target_size, target_size), fill, dtype=np.float32)
            sy = max(0, (h - target_size) // 2)
            sx = max(0, (w - target_size) // 2)
            dy = max(0, (target_size - h) // 2)
            dx = max(0, (target_size - w) // 2)
            ch = min(h, target_size)
            cw = min(w, target_size)
            out[dy:dy + ch, dx:dx + cw] = a[sy:sy + ch, sx:sx + cw]
            return out

        sci = _prep(science)
        tpl = _prep(template)
        dif = _prep(difference)
        if sci is None or tpl is None or dif is None:
            return None
        # Reject completely flat/all-zero dummy stamps across all 3 channels
        if float(np.ptp(sci)) == 0.0 and float(np.ptp(tpl)) == 0.0 and float(np.ptp(dif)) == 0.0:
            return None

        h = w = target_size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        m_c3 = rr <= 1.8
        m_c25 = rr <= 2.5
        m_c5 = rr <= 5.0
        m_c6 = rr <= 6.0
        m_c7 = rr <= 7.0
        m_c10 = rr <= 10.0
        m_ann = (rr >= 3.0) & (rr <= 9.0)
        m_bg = rr >= 10.0

        def _bg_mad(a: np.ndarray) -> Tuple[float, float]:
            med = float(np.median(a))
            bg = a[m_bg]
            bg_med = float(np.median(bg)) if bg.size > 0 else med
            mad = float(1.4826 * np.median(np.abs(bg - bg_med)))
            if not math.isfinite(mad) or mad < 1e-3:
                mad = float(1.4826 * np.median(np.abs(a - med)))
            return bg_med, max(mad, 1e-3)

        med_s, mad_s = _bg_mad(sci)
        med_t, mad_t = _bg_mad(tpl)
        med_d, mad_d = _bg_mad(dif)

        d_sub_raw = dif - med_d
        t_sub = tpl - med_t
        s_sub = sci - med_s

        d_pos_max = float(np.max(d_sub_raw[m_c3]))
        d_neg_min = float(np.min(d_sub_raw[m_c25]))
        f1 = float(np.clip(np.arcsinh(d_pos_max / (2.0 * mad_d)), -5.0, 5.0))
        f2 = float(np.clip(abs(min(d_neg_min, 0.0)) / (max(d_pos_max, 0.0) + mad_d), 0.0, 5.0))
        t_c3 = float(np.mean(t_sub[m_c3]))
        f3 = float(np.clip(np.arcsinh(t_c3 / (2.0 * mad_t)), -5.0, 5.0))
        t_pos = np.maximum(t_sub, 0.0)
        f4 = float(np.clip(float(np.sum(t_pos[m_c25])) / (float(np.sum(t_pos[m_c7])) + 1e-3), 0.0, 1.0))
        f5 = float(np.clip(np.arcsinh(float(np.mean(t_sub[m_ann])) / (2.0 * mad_t)), -5.0, 5.0))
        t_masked = np.where(m_c10, t_sub, -1e9)
        py, px = np.unravel_index(int(np.argmax(t_masked)), (h, w))
        offset_px = math.sqrt((py - cy) ** 2 + (px - cx) ** 2)
        if t_masked[py, px] < 2.0 * mad_t:
            offset_px = 0.0
        f6 = float(np.clip(offset_px / 8.0, 0.0, 1.5))
        s_c3 = float(np.mean(s_sub[m_c3]))
        f7 = float(np.clip(np.arcsinh((s_c3 - t_c3) / (abs(t_c3) + mad_t)), -5.0, 5.0))
        d_pos = np.maximum(d_sub_raw, 0.0)
        f8 = float(np.clip(float(np.sum(d_pos[m_c25])) / (float(np.sum(d_pos[m_c6])) + 1e-3), 0.0, 1.0))

        w_m = np.maximum(t_sub, 0.0) * m_c5
        w_sum = float(np.sum(w_m))
        if w_sum > 5.0 * mad_t:
            my = float(np.sum(w_m * yy) / w_sum)
            mx = float(np.sum(w_m * xx) / w_sum)
            r2 = float(np.sum(w_m * ((yy - my) ** 2 + (xx - mx) ** 2)) / w_sum)
            f9 = float(np.clip(math.sqrt(max(r2, 0.0)) / 5.0, 0.0, 1.5))
            f10 = float(np.clip(math.sqrt((my - cy) ** 2 + (mx - cx) ** 2) / 5.0, 0.0, 1.5))
        else:
            f9 = 0.0
            f10 = 0.0

        vec = np.asarray([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], dtype=np.float32)
        return vec if np.all(np.isfinite(vec)) else None

    def refine_with_cutout(
        self,
        probs_base: Dict[str, float],
        *,
        science: Any,
        template: Any,
        difference: Any,
    ) -> Optional[Dict[str, Any]]:
        """Apply v5 Prior-Preserving Cutout Morphology residual fusion on top of v3.2 (or v2.1) probabilities.

        Pure NumPy (< 0.5 ms CPU). Returns None if v5 weights aren't loaded or stamps are invalid.
        """
        if not self.v5_cutout_fusion or not self.is_v2 or not isinstance(probs_base, dict):
            return None

        raw_sc = self.extract_cutout_morphology_scalars(
            science, template, difference, target_size=self.v5_cutout_fusion["img_size"]
        )
        if raw_sc is None:
            return None

        p_vals = []
        for c in self.class_names:
            raw_v = probs_base.get(c, 0.0)
            try:
                fv = float(raw_v) if not isinstance(raw_v, bool) else 0.0
            except (TypeError, ValueError):
                fv = 0.0
            p_vals.append(fv if (math.isfinite(fv) and fv > 0.0) else 0.0)
        p_arr = np.asarray(p_vals, dtype=np.float32)
        if float(p_arr.sum()) <= 0.0:
            return None
        p_arr = np.clip(p_arr / float(p_arr.sum()), 1e-6, 1.0)
        p_arr = p_arr / float(p_arr.sum())
        log_p = np.log(p_arr)

        x_sc = np.clip(
            (raw_sc - self.v5_cutout_fusion["scalar_mean"]) / self.v5_cutout_fusion["scalar_std"],
            -5.0,
            5.0,
        ).astype(np.float32)

        def _gelu(x: np.ndarray) -> np.ndarray:
            return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

        def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
            m = x.mean()
            v = ((x - m) ** 2).mean()
            return (x - m) / np.sqrt(v + eps) * w + b

        ens_p = np.zeros((self.n_classes,), dtype=np.float64)
        for mem in self.v5_cutout_fusion["members"]:
            st = mem["state"]
            h = _gelu(_ln(x_sc @ st["fc1.weight"].T + st["fc1.bias"], st["ln1.weight"], st["ln1.bias"]))
            delta = float(st["scale"]) * (h @ st["fc2.weight"].T)
            z = (log_p + delta).astype(np.float64)
            z -= z.max()
            ez = np.exp(z)
            ens_p += ez / ez.sum()
        ens_p /= len(self.v5_cutout_fusion["members"])
        if not np.all(np.isfinite(ens_p)):
            return None
        top_idx = int(np.argmax(ens_p))
        cset_v5, _ = _build_conformal_set(ens_p, self.v5_cutout_fusion["conformal_q95"], self.class_names)
        return {
            "version": self.v5_cutout_fusion["version"],
            "top_class": self.class_names[top_idx],
            "top_prob": round(float(ens_p[top_idx]), 5),
            "probabilities": {self.class_names[c]: round(float(ens_p[c]), 5) for c in range(self.n_classes)},
            "conformal_set_95": cset_v5,
            "conformal_set_size": len(cset_v5),
            "morphology": {
                "diff_peak_snr_asinh": round(float(raw_sc[0]), 3),
                "diff_dipole_ratio": round(float(raw_sc[1]), 3),
                "tpl_concentration": round(float(raw_sc[3]), 3),
                "tpl_peak_offset_px": round(float(raw_sc[5] * 8.0), 2),
                "tpl_second_moment_px": round(float(raw_sc[8] * 5.0), 2),
            },
        }

    def refine_with_physics_v91(
        self,
        probs_base: Dict[str, float],
        *,
        science: Any = None,
        template: Any = None,
        difference: Any = None,
        morph_vec: Optional[np.ndarray] = None,
        photometry: Optional[Dict[str, Any]] = None,
        dia_sources: Optional[Sequence[Dict[str, Any]]] = None,
        dia_object: Optional[Dict[str, Any]] = None,
        gaia: Optional[Dict[str, Any]] = None,
        wise: Optional[Dict[str, Any]] = None,
        ra_deg: Optional[float] = None,
        dec_deg: Optional[float] = None,
        fp_vec: Optional[Sequence[float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Apply v9.1 Sky-Invariant, Zero-Leakage Pure-Physics Residual LightGBM fusion (pure NumPy, ~3.5 ms CPU).

        Stacks 117 strictly leak-free physical features (3-ch cutout morphology + Rubin DIA + causal LC stats +
        optional forced photometry + Legacy DR8/PSF-shape/Gaia M_G + native Rubin 6-band diaObject +
        Optical-to-Mid-IR SEDs + Gaia Reduced Proper Motion H_G + symmetric Galactic latitude |sin(b)|)
        on top of `probs_base` (v3.2 catalog-refined or v2.1 probabilities).
        """
        cfg = self.v91_physics_fusion
        if not cfg or not self.is_v2 or not isinstance(probs_base, dict):
            return None

        def _f(val: Any) -> Optional[float]:
            if val is None or isinstance(val, bool):
                return None
            try:
                fv = float(val)
                return fv if math.isfinite(fv) else None
            except (TypeError, ValueError):
                return None

        # Base probabilities -> log_p32
        p_vals = []
        for c in self.class_names:
            fv = _f(probs_base.get(c, 0.0))
            p_vals.append(fv if (fv is not None and fv > 0.0) else 0.0)
        p_arr = np.asarray(p_vals, dtype=np.float64)
        if float(p_arr.sum()) <= 1e-6:
            return None
        p_arr = np.clip(p_arr / float(p_arr.sum()), 1e-6, 1.0)
        p_arr /= float(p_arr.sum())
        log_p = np.log(p_arr)

        # 1. Cutout morphology (10-D)
        if morph_vec is not None and len(morph_vec) == 10 and np.all(np.isfinite(morph_vec)):
            morph = np.asarray(morph_vec, dtype=np.float32)
        elif science is not None and template is not None and difference is not None:
            m_ext = self.extract_cutout_morphology_scalars(science, template, difference, target_size=32)
            morph = m_ext if m_ext is not None else np.zeros((10,), dtype=np.float32)
        else:
            morph = np.zeros((10,), dtype=np.float32)

        # 2. Native Rubin DIA source physics (8-D) + Host/PSF shape scalars from dia_sources
        dia_phys = np.zeros((8,), dtype=np.float32)
        src_list = [s for s in (dia_sources or []) if isinstance(s, dict)]
        dr8_zp = dr8_ezp = dr8_pstar = mg_dl = None
        peak_flux_nJy = None
        size_ratio_med = psf_rchi2_med = dipole_frac = tpl_snr_med = sci_snr_med = None
        if src_list:
            exts, rels, ap_psf, tfl, sfl, pfl = [], [], [], [], [], []
            sz_rats, rchi2s, dips, tsnrs, ssnrs = [], [], [], [], []
            for s in src_list:
                ev = _f(s.get("r:extendedness"))
                if ev is not None: exts.append(ev)
                rv = _f(s.get("r:reliability"))
                if rv is not None: rels.append(rv)
                pf = _f(s.get("r:psfFlux"))
                af = _f(s.get("r:apFlux"))
                tf = _f(s.get("r:templateFlux"))
                sf = _f(s.get("r:scienceFlux"))
                tfe = _f(s.get("r:templateFluxErr"))
                sfe = _f(s.get("r:scienceFluxErr"))
                if pf is not None:
                    pfl.append(pf)
                    if peak_flux_nJy is None or pf > peak_flux_nJy:
                        peak_flux_nJy = pf
                    if af is not None and abs(pf) > 10.0:
                        rat = af / pf
                        if 0.05 < rat < 20.0:
                            ap_psf.append(rat)
                if tf is not None:
                    tfl.append(tf)
                    if tfe is not None and tfe > 1e-3:
                        tsnrs.append(tf / tfe)
                if sf is not None:
                    sfl.append(sf)
                    if sfe is not None and sfe > 1e-3:
                        ssnrs.append(sf / sfe)
                ixx, iyy = _f(s.get("r:ixx")), _f(s.get("r:iyy"))
                ixp, iyp = _f(s.get("r:ixxPSF")), _f(s.get("r:iyyPSF"))
                if ixx is not None and iyy is not None and ixp is not None and iyp is not None:
                    den = ixp + iyp
                    if den > 1e-4 and (ixx + iyy) > 0:
                        sz_rats.append((ixx + iyy) / den)
                chi2 = _f(s.get("r:psfChi2"))
                ndat = _f(s.get("r:psfNdata"))
                if chi2 is not None and ndat is not None and ndat > 3:
                    rchi2s.append(chi2 / (ndat - 3.0))
                dip = s.get("r:isDipole")
                if dip is not None:
                    dips.append(1.0 if bool(dip) else 0.0)
                if dr8_zp is None:
                    zv = _f(s.get("f:xm_legacydr8_zphot"))
                    if zv is not None and 0.0 < zv < 4.0:
                        dr8_zp = zv
                        dr8_ezp = _f(s.get("f:xm_legacydr8_e_zphot"))
                if dr8_pstar is None:
                    pv = _f(s.get("f:xm_legacydr8_pstar"))
                    if pv is not None:
                        dr8_pstar = pv
                if mg_dl is None:
                    mv = _f(s.get("f:xm_mangrove_lum_dist"))
                    if mv is not None and mv > 0.0:
                        mg_dl = mv
            ext_med = float(np.median(exts)) if exts else 0.0
            ext_max = float(np.max(exts)) if exts else 0.0
            rel_med = float(np.median(rels)) if rels else 0.9
            ap_med = float(np.median(ap_psf)) if ap_psf else 1.0
            tfl_med = float(np.median(tfl)) if tfl else 0.0
            sfl_med = float(np.median(sfl)) if sfl else 0.0
            frac_neg = float(np.mean([p < 0.0 for p in pfl])) if pfl else 0.0
            diff_med = float(np.median([abs(p) for p in pfl])) if pfl else 100.0
            tpl_to_diff = tfl_med / max(diff_med, 100.0)
            dia_phys = np.clip([
                ext_med, ext_max, rel_med,
                math.log(max(ap_med, 0.1)), math.asinh(tfl_med / 1000.0),
                math.asinh(sfl_med / 1000.0), frac_neg, math.asinh(tpl_to_diff),
            ], -6.0, 6.0).astype(np.float32)
            if sz_rats: size_ratio_med = float(np.median(sz_rats))
            if rchi2s: psf_rchi2_med = float(np.median(rchi2s))
            if dips: dipole_frac = float(np.mean(dips))
            if tsnrs: tpl_snr_med = float(np.median(tsnrs))
            if ssnrs: sci_snr_med = float(np.median(ssnrs))

        # 3. Causal Light-Curve physics (18-D) from stored FLUXCAL photometry
        lc_phys = np.zeros((18,), dtype=np.float32)
        peak_mag_est = 22.0
        if isinstance(photometry, dict):
            mjds_raw = photometry.get("mjd") or []
            bands_raw = photometry.get("band") or []
            flux_raw = photometry.get("flux_fluxcal") or photometry.get("flux") or []
            err_raw = photometry.get("flux_err_fluxcal") or photometry.get("flux_err") or []
            det_raw = photometry.get("detected") or []
            bmap = {"u": 0, "g": 1, "r": 2, "i": 3, "z": 4, "y": 5}
            ts_l, fs_l, snr_l, bs_l, det_l = [], [], [], [], []
            n_ph = min(len(mjds_raw), len(bands_raw), len(flux_raw))
            for idx_p in range(n_ph):
                tv = _f(mjds_raw[idx_p])
                fv = _f(flux_raw[idx_p])
                ev = _f(err_raw[idx_p]) if idx_p < len(err_raw) else None
                if tv is None or fv is None:
                    continue
                ev_use = max(ev, 1e-3) if (ev is not None and ev > 0) else 10.0
                sv = fv / ev_use
                b_str = str(bands_raw[idx_p]).strip().lower()
                bid = bmap.get(b_str, 2)
                dv = bool(det_raw[idx_p]) if idx_p < len(det_raw) else (abs(sv) >= 3.0)
                ts_l.append(tv); fs_l.append(fv); snr_l.append(sv); bs_l.append(bid); det_l.append(1.0 if dv else 0.0)
            if ts_l:
                t = np.asarray(ts_l, dtype=np.float64)
                f = np.asarray(fs_l, dtype=np.float64)
                snr = np.asarray(snr_l, dtype=np.float64)
                b = np.asarray(bs_l, dtype=np.int32)
                det = np.asarray(det_l, dtype=np.float64)
                med = float(np.median(f))
                mad = max(float(1.4826 * np.median(np.abs(f - med))), 1e-3)
                fp, fn = float(np.max(f)), float(np.min(f))
                if fp > 1.0:
                    peak_mag_est = 27.5 - 2.5 * math.log10(fp)
                q10, q25, q50, q75, q90 = np.percentile(f, [10, 25, 50, 75, 90])
                ord_ = np.argsort(t)
                ts, fs = t[ord_], f[ord_]
                dt, df = np.diff(ts), np.abs(np.diff(fs))
                fm = (dt > 1e-3) & (dt < 2.0)
                gm, rm = (b == 1), (b == 2)
                lc_phys = np.clip([
                    math.log1p(max((fp - med) / (abs(fn - med) + mad), 0.0)),
                    float(np.mean(f < 0)), float(np.mean(snr < -3)), float(np.mean(snr > 3)),
                    (q75 + q25 - 2 * q50) / (abs(q75 - q25) + mad),
                    math.log1p(max((q90 - q50) / (abs(q50 - q10) + mad), 0.0)),
                    float(np.mean(f > med + 0.5 * max(fp - med, mad))),
                    float(np.mean(f < med - 0.5 * max(med - fn, mad))),
                    math.asinh(float(np.max(snr)) / 5.0), math.asinh(float(np.min(snr)) / 5.0),
                    math.log1p(max(float(t.max() - t.min()), 0.0)), float(len(np.unique(b))) / 6.0,
                    (float(t[int(np.argmax(f))]) - float(t.min())) / max(float(t.max() - t.min()), 1e-3),
                    math.asinh(float(np.max(df[fm] / (dt[fm] * mad))) / 5.0) if np.any(fm) else 0.0,
                    math.log((float(np.ptp(f[gm])) + mad) / (float(np.ptp(f[rm])) + mad)) if (gm.sum() >= 2 and rm.sum() >= 2) else 0.0,
                    float(np.sum(np.diff(np.sign(fs - med)) != 0)) / max(len(fs) - 1, 1),
                    abs(float(fs[-1] - fs[0])) / (float(np.sum(df)) + mad), float(np.mean(det)),
                ], -6.0, 6.0).astype(np.float32)

        # 4. Optional Forced Photometry (15-D + has_fp)
        fp_phys = np.zeros((15,), dtype=np.float32)
        has_fp = 0.0
        if fp_vec is not None and len(fp_vec) == 15:
            fp_arr = np.asarray(fp_vec, dtype=np.float32)
            if np.all(np.isfinite(fp_arr)):
                fp_phys = np.clip(fp_arr, -6.0, 6.0)
                has_fp = 1.0

        # 5. Host / PSF shape / Gaia HR M_G (16-D + has_host)
        def _dist_mod(z_val: float) -> float:
            zs = np.linspace(0.0, z_val, 32)
            ez = np.sqrt(0.3 * (1.0 + zs) ** 3 + 0.7)
            dc = (299792.458 / 70.0) * float(np.trapezoid(1.0 / ez, zs))
            return 5.0 * math.log10(max(dc * (1.0 + z_val), 1e-4)) + 25.0

        m_pk = (31.4 - 2.5 * math.log10(peak_flux_nJy)) if (peak_flux_nJy is not None and peak_flux_nJy > 1.0) else peak_mag_est
        has_zp = 1.0 if (dr8_zp is not None and 0.0 < dr8_zp < 4.0) else 0.0
        has_ps = 1.0 if (dr8_pstar is not None) else 0.0
        if has_zp > 0.5:
            abs_m_pk = float(np.clip((m_pk - _dist_mod(dr8_zp) + 18.5) / 2.5, -4.0, 4.0))
            rel_ez = float(np.clip((dr8_ezp if dr8_ezp is not None else 0.1) / (1.0 + dr8_zp), 0.0, 1.0))
        else:
            abs_m_pk = rel_ez = 0.0
        has_mg = 1.0 if (mg_dl is not None and mg_dl > 0.0) else 0.0
        log_mdl = math.log10(max(mg_dl, 1.0)) if has_mg > 0.5 else 0.0
        has_shp = 1.0 if (size_ratio_med is not None) else 0.0

        g_sep = _f(gaia.get("sep_arcsec")) if isinstance(gaia, dict) else None
        has_g = 1.0 if (isinstance(gaia, dict) and g_sep is not None and 0.0 <= g_sep <= 2.0) else 0.0
        g_mag_v = _f(gaia.get("g_mag") if gaia.get("g_mag") is not None else gaia.get("mag_g")) if has_g > 0.5 else None
        # Training used plx. Both direct and ANTARES matches publish parallax_mas.
        plx_v = None
        if has_g > 0.5:
            for key in ("plx", "parallax", "parallax_mas"):
                if gaia.get(key) is not None:
                    plx_v = _f(gaia[key])
                    break
        plx_snr_v = _f(gaia.get("plx_snr") if gaia.get("plx_snr") is not None else gaia.get("parallax_snr")) if has_g > 0.5 else None
        has_mg_gaia = 0.0
        M_G_norm = 0.0
        outburst_amp = 0.0
        if has_g > 0.5 and g_mag_v is not None:
            outburst_amp = float(np.clip((g_mag_v - m_pk) / 3.0, -3.0, 4.0))
            if plx_v is not None and plx_snr_v is not None and plx_v > 0.05 and plx_snr_v > 2.0:
                M_G_norm = float(np.clip((g_mag_v + 5.0 * math.log10(plx_v) - 10.0 - 4.0) / 3.5, -3.5, 3.5))
                has_mg_gaia = 1.0

        host_phys = np.zeros((16,), dtype=np.float32)
        has_host = 0.0
        if has_zp > 0.5 or has_ps > 0.5 or has_shp > 0.5 or has_mg_gaia > 0.5:
            has_host = 1.0
            host_phys = np.clip([
                has_zp, math.log1p(dr8_zp) if has_zp > 0.5 else 0.0, rel_ez, abs_m_pk,
                has_ps, float(dr8_pstar) if has_ps > 0.5 else 0.5, has_mg, log_mdl,
                math.log(max(size_ratio_med, 0.1)) if size_ratio_med is not None else 0.0,
                math.log1p(max(psf_rchi2_med, 0.0)) if psf_rchi2_med is not None else 0.0,
                float(dipole_frac) if dipole_frac is not None else 0.0,
                math.asinh(tpl_snr_med / 5.0) if tpl_snr_med is not None else 0.0,
                math.asinh(sci_snr_med / 5.0) if sci_snr_med is not None else 0.0,
                has_mg_gaia, M_G_norm, outburst_amp,
            ], -6.0, 6.0).astype(np.float32)

        # 6. Native Rubin 6-band diaObject (34-D) + Optical-IR SED & Gaia RPM (12-D) + Symmetric |sin(b)| (2-D)
        dobj = dia_object if isinstance(dia_object, dict) else {}
        band_lam = {"u": 0.367, "g": 0.483, "r": 0.622, "i": 0.755, "z": 0.869, "y": 0.971}

        def _dget(b_k: str, suf: str) -> Optional[float]:
            v = dobj.get(f"{b_k}_{suf}")
            if v is None:
                v = dobj.get(f"r:{b_k}_{suf}")
            return _f(v)

        def _f2m(val: Optional[float]) -> Optional[float]:
            if val is None or val <= 5.0:
                return None
            return 31.4 - 2.5 * math.log10(val)

        sci_mags: Dict[str, float] = {}
        host_mags: Dict[str, float] = {}
        pk_mags: Dict[str, float] = {}
        sigs: Dict[str, float] = {}
        frac_vars, host_ratios, max_slopes = [], [], []
        best_ndata, best_skew, best_minmax = -1, 0.0, 0.0
        for bk in ("u", "g", "r", "i", "z", "y"):
            sc = _dget(bk, "scienceFluxMean")
            pm = _dget(bk, "psfFluxMean")
            ps = _dget(bk, "psfFluxSigma")
            px = _dget(bk, "psfFluxMax")
            pn = _dget(bk, "psfFluxMin")
            sl = _dget(bk, "psfFluxMaxSlope")
            nd = _dget(bk, "psfFluxNdata") or 0.0
            ms = _f2m(sc)
            if ms is not None: sci_mags[bk] = ms
            if sc is not None and pm is not None:
                mh = _f2m(sc - pm)
                if mh is not None: host_mags[bk] = mh
            mpk = _f2m(px)
            if mpk is not None: pk_mags[bk] = mpk
            if ps is not None and ps > 1.0: sigs[bk] = ps
            if px is not None and pn is not None and pm is not None and (px - pn) > 10.0:
                sk = ((px - pm) - (pm - pn)) / (px - pn)
                mmr = -pn / (abs(px) + 100.0)
                if nd >= best_ndata:
                    best_ndata, best_skew, best_minmax = int(nd), sk, mmr
            if ps is not None and sc is not None and ps > 0:
                frac_vars.append(ps / (abs(sc) + 100.0))
            if px is not None and sc is not None:
                host_ratios.append(px / (abs(sc - (pm or 0.0)) + 100.0))
            if sl is not None and px is not None:
                max_slopes.append(abs(sl) / (abs(px) + 100.0))

        def _col(md: Dict[str, float], b1: str, b2: str) -> Tuple[float, float]:
            if b1 in md and b2 in md:
                return float(np.clip(md[b1] - md[b2], -4.0, 5.0)), 1.0
            return 0.0, 0.0

        ug_s, _ = _col(sci_mags, "u", "g")
        gr_s, has_gr_s = _col(sci_mags, "g", "r")
        ri_s, has_ri_s = _col(sci_mags, "r", "i")
        iz_s, has_iz_s = _col(sci_mags, "i", "z")
        zy_s, _ = _col(sci_mags, "z", "y")
        gi_s, has_gi_s = _col(sci_mags, "g", "i")
        rz_s, _ = _col(sci_mags, "r", "z")
        gr_h, has_gr_h = _col(host_mags, "g", "r")
        ri_h, _ = _col(host_mags, "r", "i")
        iz_h, _ = _col(host_mags, "i", "z")
        gi_h, _ = _col(host_mags, "g", "i")
        gr_p, _ = _col(pk_mags, "g", "r")
        ri_p, _ = _col(pk_mags, "r", "i")
        iz_p, _ = _col(pk_mags, "i", "z")

        def _lrat(b1: str, b2: str) -> Tuple[float, float]:
            if b1 in sigs and b2 in sigs:
                return float(np.clip(math.log(sigs[b1] / sigs[b2]), -3.0, 3.0)), 1.0
            return 0.0, 0.0

        sig_gr, _ = _lrat("g", "r")
        sig_gi, has_sgi = _lrat("g", "i")
        sig_ri, _ = _lrat("r", "i")
        sig_rz, _ = _lrat("r", "z")
        if len(sigs) >= 2:
            lams = np.array([band_lam[bk] for bk in sigs.keys()], dtype=np.float64)
            lsig = np.array([math.log(v) for v in sigs.values()], dtype=np.float64)
            lm = lams - lams.mean()
            chrom_slope = float(np.clip(np.dot(lm, lsig - lsig.mean()) / (np.dot(lm, lm) + 1e-6), -8.0, 8.0))
            has_chrom = 1.0
        else:
            chrom_slope, has_chrom = 0.0, 0.0

        mean_sci_mag = float(np.mean(list(sci_mags.values()))) if sci_mags else 22.0
        bright_sci_mag = float(np.min(list(sci_mags.values()))) if sci_mags else 22.0
        mean_pk_mag = float(np.min(list(pk_mags.values()))) if pk_mags else 22.0
        host_bright_mag = float(np.min(list(host_mags.values()))) if host_mags else 23.0

        diaobj_f = np.clip([
            float(len(sci_mags)) / 6.0,
            (mean_sci_mag - 20.0) / 3.0, (bright_sci_mag - 20.0) / 3.0,
            (mean_pk_mag - 20.0) / 3.0, (host_bright_mag - 20.0) / 3.0,
            has_gr_s, ug_s, gr_s, has_ri_s, ri_s, has_iz_s, iz_s, zy_s, has_gi_s, gi_s, rz_s,
            has_gr_h, gr_h, ri_h, iz_h, gi_h,
            gr_p, ri_p, iz_p,
            has_chrom, chrom_slope / 3.0, has_sgi, sig_gr, sig_gi, sig_ri, sig_rz,
            best_skew, math.asinh(best_minmax),
            math.asinh(float(np.median(frac_vars)) * 2.0) if frac_vars else 0.0,
        ], -6.0, 6.0).astype(np.float32)

        w_sep = _f(wise.get("sep_arcsec")) if isinstance(wise, dict) else None
        w1_v = _f(wise.get("w1") if wise.get("w1") is not None else wise.get("w1mpro")) if isinstance(wise, dict) else None
        w2_v = _f(wise.get("w2") if wise.get("w2") is not None else wise.get("w2mpro")) if isinstance(wise, dict) else None
        has_w = 1.0 if (w_sep is not None and 0.0 <= w_sep <= 3.0 and w1_v is not None) else 0.0
        w1_w2 = float(np.clip(w1_v - w2_v, -2.0, 4.0)) if (has_w > 0.5 and w2_v is not None) else 0.0
        w_ext = float(_f(wise.get("ext_flg")) or 0.0) if has_w > 0.5 else 0.0
        opt_ref_r = sci_mags.get("r") or sci_mags.get("i") or sci_mags.get("g")
        opt_ref_i = sci_mags.get("i") or sci_mags.get("z") or sci_mags.get("r")
        r_w1_raw = (opt_ref_r - w1_v) if (has_w > 0.5 and opt_ref_r is not None and w1_v is not None) else None
        i_w1_raw = (opt_ref_i - w1_v) if (has_w > 0.5 and opt_ref_i is not None and w1_v is not None) else None
        r_minus_w1 = float(np.clip((r_w1_raw - 2.0) / 2.0, -4.0, 4.0)) if r_w1_raw is not None else 0.0
        i_minus_w1 = float(np.clip((i_w1_raw - 2.0) / 2.0, -4.0, 4.0)) if i_w1_raw is not None else 0.0

        has_rpm = 0.0
        rpm_norm = pm_log = ruwe_norm = bprp_g = g_minus_w1 = 0.0
        rpm_raw: Optional[float] = None
        if has_g > 0.5:
            pm_v = _f(gaia.get("pm"))
            ruwe_v = _f(gaia.get("ruwe"))
            bprp_v = _f(gaia.get("bp_rp"))
            if pm_v is not None and pm_v > 0.05:
                pm_log = float(np.clip(math.log10(pm_v), -2.0, 3.0))
                if g_mag_v is not None:
                    rpm_raw = g_mag_v + 5.0 * math.log10(pm_v) - 10.0
                    rpm_norm = float(np.clip((rpm_raw - 10.0) / 4.0, -4.0, 4.0))
                    has_rpm = 1.0
            if ruwe_v is not None:
                ruwe_norm = float(np.clip(math.log(max(ruwe_v, 0.5)), -1.0, 3.0))
            if bprp_v is not None:
                bprp_g = float(np.clip((bprp_v - 1.0) / 1.5, -3.0, 3.0))
            if g_mag_v is not None and has_w > 0.5 and w1_v is not None:
                g_minus_w1 = float(np.clip((g_mag_v - w1_v - 2.5) / 2.0, -4.0, 4.0))

        hr_med = math.asinh(float(np.median(host_ratios))) if host_ratios else 0.0
        sl_med = math.asinh(float(np.median(max_slopes)) * 0.01) if max_slopes else 0.0
        sed_f = np.clip([
            has_w, w1_w2, w_ext / 5.0, r_minus_w1, i_minus_w1,
            has_rpm, rpm_norm, pm_log, ruwe_norm, bprp_g,
            g_minus_w1, hr_med + 0.1 * sl_med,
        ], -6.0, 6.0).astype(np.float32)

        # Symmetric Galactic latitude ONLY (ZERO longitude!)
        if ra_deg is not None and dec_deg is not None and math.isfinite(float(ra_deg)) and math.isfinite(float(dec_deg)):
            ra_r, dec_r = math.radians(float(ra_deg)), math.radians(float(dec_deg))
            sin_b = math.sin(dec_r) * math.sin(math.radians(27.12825)) + math.cos(dec_r) * math.cos(math.radians(27.12825)) * math.cos(ra_r - math.radians(192.85948))
            sin_b = max(-1.0, min(1.0, sin_b))
            abs_b_deg = abs(math.degrees(math.asin(sin_b)))
            sin_abs_b = abs(sin_b)
            plane_prox = math.exp(-abs_b_deg / 15.0)
        else:
            abs_b_deg = 30.0
            sin_abs_b = 0.5
            plane_prox = math.exp(-30.0 / 15.0)
        gal_lat = np.asarray([sin_abs_b, plane_prox], dtype=np.float32)

        # Standardize & assemble exact 117-D vector
        def _std1(arr: np.ndarray, key: str, active: float = 1.0) -> np.ndarray:
            if active < 0.5:
                return np.zeros_like(arr, dtype=np.float32)
            mu_k, sd_k = cfg["std"][key]
            return np.clip((arr - mu_k) / sd_k, -5.0, 5.0).astype(np.float32)

        xb = _std1(np.concatenate([morph, dia_phys, lc_phys]), "base", 1.0)
        xf = _std1(fp_phys, "fp", has_fp)
        xh = _std1(host_phys, "host", has_host)
        xd = _std1(np.concatenate([diaobj_f, sed_f, gal_lat]), "dobj", 1.0)
        x_tab = np.concatenate([xb, xf, np.asarray([has_fp], dtype=np.float32), xh, np.asarray([has_host], dtype=np.float32), xd])
        if x_tab.shape[0] != cfg["n_features"] or not np.all(np.isfinite(x_tab)):
            return None

        # Evaluate 5-member prior-neutralized Residual LightGBM ensemble in pure Python/NumPy (~3.5 ms)
        present_cls = cfg["present_cls"]
        K = len(present_cls)
        shrink = cfg["shrink"]
        ens_p = np.zeros((self.n_classes,), dtype=np.float64)
        x_list = x_tab.tolist()
        for mem in cfg["members"]:
            d_loc = np.zeros((K,), dtype=np.float64)
            for ti, (f_arr, t_arr, l_arr, r_arr, v_arr) in enumerate(mem["trees"]):
                nd = 0
                while f_arr[nd] >= 0:
                    nd = l_arr[nd] if x_list[f_arr[nd]] <= t_arr[nd] else r_arr[nd]
                d_loc[ti % K] += v_arr[nd]
            d_loc -= d_loc.mean()
            d_loc = shrink * (d_loc - mem["mean_shift"])
            fl = log_p.copy()
            for li, oc in enumerate(present_cls):
                fl[oc] += d_loc[li]
            fl -= fl.max()
            ef = np.exp(fl)
            ens_p += ef / ef.sum()
        ens_p /= len(cfg["members"])
        if not np.all(np.isfinite(ens_p)):
            return None

        top_idx = int(np.argmax(ens_p))
        cset_v91, _ = _build_conformal_set(ens_p, cfg["conformal_q95"], self.class_names)
        mods = ["LC"]
        if has_g > 0.5: mods.append("Gaia")
        if has_w > 0.5: mods.append("WISE")
        if float(np.any(morph != 0.0)): mods.append("Cutout")
        if sci_mags: mods.append("6-Band")
        if src_list: mods.append("DIA/PSF")
        return {
            "version": cfg["version"],
            "top_class": self.class_names[top_idx],
            "top_prob": round(float(ens_p[top_idx]), 5),
            "probabilities": {self.class_names[c]: round(float(ens_p[c]), 5) for c in range(self.n_classes)},
            "conformal_set_95": cset_v91,
            "conformal_set_size": len(cset_v91),
            "modalities_used": mods,
            "physics": {
                "gal_b_deg": round(abs_b_deg, 1),
                "i_minus_w1": round(float(i_w1_raw), 2) if i_w1_raw is not None else None,
                "r_minus_w1": round(float(r_w1_raw), 2) if r_w1_raw is not None else None,
                "host_g_minus_r": round(float(gr_h), 2) if has_gr_h > 0.5 else None,
                "chrom_slope": round(float(chrom_slope), 2) if has_chrom > 0.5 else None,
                "gaia_rpm_hg": round(float(rpm_raw), 2) if rpm_raw is not None else None,
                "psf_size_ratio": round(float(size_ratio_med), 2) if size_ratio_med is not None else None,
                "dr8_zphot": round(float(dr8_zp), 3) if dr8_zp is not None else None,
                "tpl_peak_offset_px": round(float(morph[5] * 8.0), 2) if float(np.any(morph != 0.0)) else None,
            },
        }
