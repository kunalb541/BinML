"""Roman GBTDS `BinML v2.2` 10-Class ONNX Sidecar Scorer (ROTAC-2025 / Roman 2027).

Runs strictly as a pure NumPy + ONNX Runtime sidecar alongside the untouched frozen
`BinML 1.0.0` 6-class microlensing backbone (`binml/weights/`). Gracefully disables
itself (`available=False`) when `models/roman_v2_onnx` is not mounted.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.v2.calibrate import (
    MahalanobisOODParams,
    TempBiasCalibration,
    conformal_prediction_sets,
)
from pipeline.v2.classes_v2 import CLASS_NAMES_V2

BAND_BINS_V6: Dict[str, int] = {"F146": 1024, "F087": 96, "F213": 96}
IN_CH_V6: int = 9

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None  # type: ignore

log = logging.getLogger(__name__)
_DEFAULT_ROMAN_V2_DIR = Path(__file__).resolve().parent.parent / "models" / "roman_v2_onnx"


def tokenize_roman_v2_bands(
    bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    meta_vec: Optional[np.ndarray] = None,
    season_days: float = 72.0,
) -> Dict[str, np.ndarray]:
    """Encode 3-band Roman GBTDS lightcurve into `ModelConfigV6` 9-channel uniform grids (pure NumPy)."""
    out: Dict[str, np.ndarray] = {}
    t_all = [np.asarray(v[0], dtype=np.float64) for v in bands.values() if len(v[0]) > 0]
    t0 = float(min(np.min(t) for t in t_all)) if t_all else 0.0

    for band, n_bins in BAND_BINS_V6.items():
        grid = np.zeros((IN_CH_V6, n_bins), dtype=np.float32)
        if band in bands and len(bands[band][0]) > 0:
            t, mag, err = bands[band]
            t = np.asarray(t, dtype=np.float64) - t0
            mag = np.asarray(mag, dtype=np.float64)
            err = np.maximum(np.asarray(err, dtype=np.float64), 1e-4)
            # Baseline magnitude from faintest/median half
            med_m = float(np.median(mag))
            # Convert delta-mag to normalized relative flux: 10^(-0.4*(mag - med_m)) - 1
            rel_f = np.power(10.0, -0.4 * np.clip(mag - med_m, -10.0, 10.0)) - 1.0
            rel_e = np.abs(rel_f + 1.0) * (0.921034 * err)
            valid = np.isfinite(t) & np.isfinite(rel_f) & np.isfinite(rel_e) & (t >= 0.0) & (t <= season_days)
            if np.any(valid):
                idx = np.clip((t[valid] / season_days * n_bins).astype(np.int64), 0, n_bins - 1)
                rf_v = rel_f[valid]
                re_v = np.maximum(rel_e[valid], 1e-4)
                snr = rf_v / re_v
                for k, j in enumerate(idx):
                    grid[0, j] = float(rf_v[k])
                    grid[1, j] = float(re_v[k])
                    grid[2, j] = float(np.clip(snr[k] / 20.0, -5.0, 20.0))
                    grid[3, j] = float(np.clip(mag[valid][k] - med_m, -8.0, 8.0))
                    grid[4, j] = float(t[valid][k] / season_days)
                    grid[5, j] = 1.0  # observation mask
                    grid[6, j] = float(np.sign(rf_v[k]))
                    grid[7, j] = float(np.log1p(abs(rf_v[k])))
                    grid[8, j] = float(np.clip(1.0 / max(re_v[k], 1e-2), 0.0, 20.0) / 20.0)
        out[band.lower()] = grid[None, :, :]  # (1, 9, n_bins)

    if meta_vec is not None:
        m_arr = np.asarray(meta_vec, dtype=np.float32).reshape(1, -1)
    else:
        n_pts = sum(len(v[0]) for v in bands.values())
        m_arr = np.asarray([[float(np.log1p(n_pts)), 0.0, 0.0, 0.0]], dtype=np.float32)
    out["meta"] = m_arr
    return out


class OnnxRomanV2Scorer:
    """10-class ROTAC-2025 `BinML v2.2` ONNX sidecar with temperature scaling, conformal sets & Mahalanobis OOD."""

    def __init__(
        self,
        bundle_dir: Optional[str] = None,
        *,
        intra_op_threads: int = 1,
    ):
        env_dir = (os.environ.get("BINML_ROMAN_V2_ONNX_DIR") or "").strip()
        self.bundle_dir = Path(bundle_dir or env_dir or _DEFAULT_ROMAN_V2_DIR)
        self.class_names: List[str] = list(CLASS_NAMES_V2)
        self.model_version: str = "binml-roman-v2.2-unavailable"
        self.available: bool = False
        self.sessions: List[Any] = []
        self.cal: Optional[TempBiasCalibration] = None
        self.maha: Optional[MahalanobisOODParams] = None
        self.conformal_q95: Optional[np.ndarray] = None
        self.meta_dim: int = 4

        meta_path = self.bundle_dir / "metadata.json"
        if not meta_path.is_file() or ort is None:
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._load_from_meta(meta, intra_op_threads=intra_op_threads)
        except Exception as exc:
            log.warning("Roman v2.2 sidecar disabled (%s): %s", self.bundle_dir, exc)
            self.available = False

    def _load_from_meta(self, meta: Dict[str, Any], *, intra_op_threads: int = 1) -> None:
        assert ort is not None
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        sessions = []
        for mf in meta.get("onnx_files", [meta.get("onnx_file", "model_v22.onnx")]):
            p = self.bundle_dir / str(mf)
            if p.is_file():
                sessions.append(ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"]))
        if not sessions:
            return

        self.init_from_components(
            sessions=sessions,
            class_names=list(meta.get("class_names") or CLASS_NAMES_V2),
            calibration=meta.get("calibration"),
            mahalanobis=meta.get("mahalanobis"),
            conformal_q95=meta.get("conformal_q95"),
            model_version=str(meta.get("version") or "binml-roman-v2.2"),
            meta_dim=int(meta.get("meta_dim", 4)),
        )

    def init_from_components(
        self,
        *,
        sessions: Sequence[Any],
        class_names: Optional[Sequence[str]] = None,
        calibration: Optional[Dict[str, Any]] = None,
        mahalanobis: Optional[Dict[str, Any]] = None,
        conformal_q95: Optional[Sequence[float]] = None,
        model_version: str = "binml-roman-v2.2",
        meta_dim: int = 4,
    ) -> None:
        self.sessions = list(sessions)
        self.class_names = list(class_names or CLASS_NAMES_V2)
        self.model_version = model_version
        self.meta_dim = int(meta_dim)
        k = len(self.class_names)

        if isinstance(calibration, dict):
            self.cal = TempBiasCalibration(
                temperature=float(calibration.get("temperature", 1.0)),
                prior_bias=np.asarray(calibration.get("prior_bias") or [0.0] * k, dtype=np.float64),
                nll_before=float(calibration.get("nll_before", 0.0)),
                nll_after=float(calibration.get("nll_after", 0.0)),
                ece_before=float(calibration.get("ece_before", 0.0)),
                ece_after=float(calibration.get("ece_after", 0.0)),
                normalize_logits=bool(calibration.get("normalize_logits", False)),
            )
        else:
            self.cal = TempBiasCalibration(1.0, np.zeros((k,), dtype=np.float64), 0.0, 0.0, 0.0, 0.0, False)

        if isinstance(mahalanobis, dict) and mahalanobis.get("class_means") and mahalanobis.get("precision"):
            self.maha = MahalanobisOODParams(
                class_means=np.asarray(mahalanobis["class_means"], dtype=np.float64),
                precision=np.asarray(mahalanobis["precision"], dtype=np.float64),
                threshold_95=float(mahalanobis.get("threshold_95", 200.0)),
                threshold_99=float(mahalanobis.get("threshold_99", 300.0)),
            )
        else:
            self.maha = None

        if conformal_q95 is not None and len(conformal_q95) == k:
            self.conformal_q95 = np.asarray(conformal_q95, dtype=np.float64)
        else:
            self.conformal_q95 = np.full((k,), 0.98, dtype=np.float64)

        self.available = len(self.sessions) > 0

    def score_one(
        self,
        bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        meta_vec: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run ONNX `v2.2` inference on one 3-band Roman chunk; returns None if sidecar unavailable."""
        if not self.available or not self.sessions:
            return None

        encoded = tokenize_roman_v2_bands(bands, meta_vec=meta_vec)
        if encoded["meta"].shape[1] != self.meta_dim:
            m = np.zeros((1, self.meta_dim), dtype=np.float32)
            copy_n = min(self.meta_dim, encoded["meta"].shape[1])
            m[0, :copy_n] = encoded["meta"][0, :copy_n]
            encoded["meta"] = m

        logits_list: List[np.ndarray] = []
        embs_list: List[np.ndarray] = []
        for sess in self.sessions:
            in_names = {inp.name for inp in sess.get_inputs()}
            feed: Dict[str, np.ndarray] = {}
            for key in ("f146", "f087", "f213", "meta"):
                if key in in_names:
                    feed[key] = encoded[key]
            if not feed and len(in_names) == 1:
                only = next(iter(in_names))
                feed[only] = encoded["f146"]
            outs = sess.run(None, feed)
            logits_list.append(np.asarray(outs[0], dtype=np.float64).reshape(1, -1))
            if len(outs) > 1:
                embs_list.append(np.asarray(outs[1], dtype=np.float64).reshape(1, -1))

        mean_logits = np.mean(np.stack(logits_list, axis=0), axis=0)
        probs = self.cal.apply(mean_logits)[0] if self.cal is not None else np.exp(mean_logits[0])
        probs = np.clip(probs / max(float(np.sum(probs)), 1e-12), 0.0, 1.0)
        probs /= float(np.sum(probs))

        top_idx = int(np.argmax(probs))
        cset = conformal_prediction_sets(probs[None, :], self.conformal_q95, self.class_names)[0] if self.conformal_q95 is not None else []

        maha_dist = 0.0
        is_ood_95 = False
        is_ood_99 = False
        if self.maha is not None and embs_list:
            mean_emb = np.mean(np.stack(embs_list, axis=0), axis=0)
            maha_dist = float(self.maha.score(mean_emb)[0])
            is_ood_95 = maha_dist > self.maha.threshold_95
            is_ood_99 = maha_dist > self.maha.threshold_99

        return {
            "model_version": self.model_version,
            "top_class_v2": self.class_names[top_idx],
            "top_prob_v2": round(float(probs[top_idx]), 5),
            "probabilities_v2": {self.class_names[i]: round(float(probs[i]), 5) for i in range(len(self.class_names))},
            "conformal_set_95": cset,
            "mahalanobis_distance": round(maha_dist, 4),
            "is_ood_95": is_ood_95,
            "is_ood_99": is_ood_99,
        }
