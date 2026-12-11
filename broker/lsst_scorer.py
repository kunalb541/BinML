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

    @property
    def n_members(self) -> int:
        return len(self.sessions)

    def info(self) -> Dict[str, Any]:
        bv = str(self.meta.get("bundle_version", "binml-lsst-v2-elasticc2-onnx" if self.is_v2 else "binml-lsst-v1-onnx"))
        if self.v5_cutout_fusion and "v5" not in bv:
            bv = bv.replace("-onnx", "-v5-onnx") if bv.endswith("-onnx") else f"{bv}-v5"
        if self.v8_hard21_session is not None and "v8" not in bv:
            bv = bv.replace("-onnx", "-v8-onnx") if bv.endswith("-onnx") else f"{bv}-v8"
        return {
            "bundle_version": bv,
            "v32_catalog_fusion": self.v32_fusion["version"] if self.v32_fusion else None,
            "v5_cutout_fusion": self.v5_cutout_fusion["version"] if self.v5_cutout_fusion else None,
            "v8_hard21_guard": "binml-lsst-v8-hard21-onnx" if self.v8_hard21_session is not None else None,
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
