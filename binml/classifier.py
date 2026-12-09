"""BinML — the 6-class inference API.

    import binml
    clf = binml.Classifier()
    r = clf.predict({"F146": (t, mag), "F087": (t2, mag2), "F213": (t3, mag3)})
    print(r)                       # <BinML NonPSPL 0.98 | microlensing 0.99 anomalous 0.98>
    r.probabilities                # {'Flat':.., 'PSPL':.., 'NonPSPL':.., ...}

Single-band (F146 only) is accepted too: ``clf.predict(t, mag)``.
"""
from __future__ import annotations

import os
import operator
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .preprocess import BAND_BINS, Tokens, to_tokens

_HERE = os.path.dirname(__file__)
_DEFAULT_WEIGHTS = os.path.join(_HERE, "weights", "binml.pt")
# The gap-aware checkpoint for schedules with observing pauses (the RMDC26/GBTDS case; see README, "known
# limitations"): finite-source single lenses and the measured RMDC26 season pauses in training
# (validation/gulls/weights/ft_fspl5s_seasons_g08.pt). Its threshold was chosen at 90% purity on our own simulated
# seasons with those pauses imposed (validation/gulls/gapped_threshold_fspl5s_seasons_g08_seasons.json, full pool);
# the shipped threshold does not apply to it.
GAPAWARE_WEIGHTS = os.path.join(os.path.dirname(_DEFAULT_WEIGHTS), "binml-gapaware.pt")
GAPAWARE_THRESHOLD = 0.9563422799110413
_NAMED_WEIGHTS = {"shipped": _DEFAULT_WEIGHTS, "gapaware": GAPAWARE_WEIGHTS}
CLASS_NAMES = ["Flat", "PSPL", "NonPSPL", "PeriodicVar", "LongPeriodVar", "Eruptive"]

BandInput = Dict[str, Tuple[np.ndarray, np.ndarray]]


@dataclass
class Prediction:
    probabilities: Dict[str, float]
    label: str
    n_points: Dict[str, int]

    @property
    def confidence(self) -> float:
        return max(self.probabilities.values())

    @property
    def is_microlensing(self) -> float:
        """P(PSPL) + P(NonPSPL) — 'is this a microlensing event at all'."""
        return self.probabilities["PSPL"] + self.probabilities["NonPSPL"]

    @property
    def is_anomalous(self) -> float:
        """P(NonPSPL) — 'is it binary/planetary rather than a plain single lens'."""
        return self.probabilities["NonPSPL"]

    def __repr__(self) -> str:
        return (f"<BinML {self.label} {self.confidence:.2f} | "
                f"microlensing {self.is_microlensing:.2f} anomalous {self.is_anomalous:.2f}>")


class Classifier:
    """Load BinML and classify Roman light curves into six classes."""

    def __init__(self, weights: Optional[str] = None, device: str = "cpu",
                 backend: str = "auto", intra_op_threads: Optional[int] = None):
        """``weights``: a checkpoint path (``.pt`` or ``.onnx``), ``"shipped"`` (default) or
        ``"gapaware"`` (for gapped schedules; use it with ``GAPAWARE_THRESHOLD``, not the shipped
        operating threshold). ``backend``: ``"auto"``, ``"torch"``, or ``"onnx"``."""
        resolved = _NAMED_WEIGHTS.get(weights, weights) or _DEFAULT_WEIGHTS
        if backend not in ("auto", "torch", "onnx"):
            raise ValueError(f"backend must be 'auto', 'torch', or 'onnx', got {backend!r}")
        use_onnx = backend == "onnx" or (backend == "auto" and str(resolved).lower().endswith(".onnx"))
        self.device = device
        self.backend = "onnx" if use_onnx else "torch"
        self.weights_path = resolved

        if use_onnx:
            if not str(resolved).lower().endswith(".onnx"):
                raise ValueError(
                    f"backend='onnx' requires an .onnx model path, got {resolved!r}. "
                    "Export one first with `python -m binml.onnx_export --weights gapaware --out binml-gapaware.onnx`."
                )
            from .onnx_export import OnnxForward
            self._onnx = OnnxForward(resolved, intra_op_threads=intra_op_threads)
            self._torch = None
            self._net = None
            self._mag_scale = self._onnx.mag_scale
            self.class_names = list(self._onnx.class_names)
        else:
            import torch
            from pipeline.model import BinMLv5, ModelConfigV5
            self._torch = torch
            self._onnx = None
            ck = torch.load(resolved, map_location="cpu")
            cfg = ModelConfigV5(**{k: v for k, v in ck["config"].items()
                                   if k in ModelConfigV5.__dataclass_fields__})
            net = BinMLv5(cfg).to(device)
            net.load_state_dict(ck["model"])
            net.eval()
            self._net = net
            self._mag_scale = float(ck.get("mag_scale", 1.0))
            self.class_names = list(ck.get("class_names", CLASS_NAMES))

    # -- core: tokens -> probabilities (one or many events) -------------------------------
    def _forward(self, feats_np: Dict[str, np.ndarray], present_np: Dict[str, np.ndarray]):
        if self._onnx is not None:
            return self._onnx(feats_np, present_np)
        torch = self._torch
        feats, present = {}, {}
        for b, L in BAND_BINS.items():
            x = feats_np[b].astype(np.float32)                    # (B, L, 3) mean/min/max
            fr = present_np[b].astype(np.float32)                 # (B, L) frac
            obs = np.isfinite(x[:, :, 0]).astype(np.float32)      # mask BEFORE nan->0
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            t = np.concatenate([x / self._mag_scale, fr[:, :, None], obs[:, :, None]], axis=2)
            feats[b] = torch.tensor(t, dtype=torch.float32, device=self.device)
            present[b] = feats[b][..., 4].sum(dim=1) > 0
        with torch.inference_mode():
            logits = self._net(feats, present).float().cpu().numpy()
        z = logits - logits.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict_tokens(self, tok: Tokens) -> Prediction:
        feats = {b: tok.feat[b][None] for b in BAND_BINS}     # add batch dim
        frac = {b: tok.frac[b][None] for b in BAND_BINS}
        p = self._forward(feats, frac)[0]
        probs = {c: float(p[i]) for i, c in enumerate(self.class_names)}
        return Prediction(probabilities=probs,
                          label=self.class_names[int(p.argmax())],
                          n_points=tok.n_points)

    def predict_probs_batch(self, tokens_list: Sequence[Tokens],
                            batch_size: int = 256) -> np.ndarray:
        """Score a batch of :class:`Tokens` objects, returning ``(N, n_classes)`` float32 probs."""
        n = len(tokens_list)
        if n == 0:
            return np.empty((0, len(self.class_names)), dtype=np.float32)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        out = np.empty((n, len(self.class_names)), dtype=np.float32)
        for i in range(0, n, batch_size):
            chunk = tokens_list[i:i + batch_size]
            feats = {b: np.stack([tok.feat[b] for tok in chunk], axis=0) for b in BAND_BINS}
            frac = {b: np.stack([tok.frac[b] for tok in chunk], axis=0) for b in BAND_BINS}
            out[i:i + len(chunk)] = self._forward(feats, frac)
        return out

    def predict_tokens_batch(self, tokens_list: Sequence[Tokens],
                             batch_size: int = 256) -> List[Prediction]:
        """Score a sequence of :class:`Tokens` in batches and return :class:`Prediction` objects."""
        probs_mat = self.predict_probs_batch(tokens_list, batch_size=batch_size)
        preds: List[Prediction] = []
        for tok, p in zip(tokens_list, probs_mat):
            probs = {c: float(p[j]) for j, c in enumerate(self.class_names)}
            preds.append(Prediction(probabilities=probs,
                                    label=self.class_names[int(p.argmax())],
                                    n_points=tok.n_points))
        return preds

    def predict_batch(self,
                      events: Sequence[BandInput],
                      m_base_refs: Optional[Sequence[Optional[float]]] = None,
                      t_starts: Optional[Sequence[Optional[float]]] = None,
                      batch_size: int = 256) -> List[Prediction]:
        """Tokenise and classify a batch of multi-band events in one batched forward pass."""
        n = len(events)
        if n == 0:
            return []
        if m_base_refs is None:
            m_base_refs = [None] * n
        if t_starts is None:
            t_starts = [None] * n
        if len(m_base_refs) != n or len(t_starts) != n:
            raise ValueError("m_base_refs and t_starts must match len(events)")
        toks = [
            to_tokens(self._coerce_bands(ev), m_base_ref=mb, t_start=ts)
            for ev, mb, ts in zip(events, m_base_refs, t_starts)
        ]
        return self.predict_tokens_batch(toks, batch_size=batch_size)

    def predict(self,
                light_curve: Union[BandInput, np.ndarray],
                mag: Optional[np.ndarray] = None,
                mag_err: Optional[np.ndarray] = None,
                m_base_ref: Optional[float] = None,
                t_start: Optional[float] = None) -> Prediction:
        """Classify one event.

        ``predict({"F146": (t, mag), ...})`` for multi-band, or ``predict(t, mag)`` for
        F146-only. ``m_base_ref`` (the F146 baseline magnitude) is recommended; otherwise
        estimated (with a warning). NOTE: ``mag_err`` is accepted for call-signature convenience
        but IGNORED — the model is error-agnostic (it consumes binned magnitudes only).
        """
        if isinstance(light_curve, dict):
            bands = self._coerce_bands(light_curve)
        else:                                                 # single-band -> F146
            bands = {"F146": (np.asarray(light_curve, float), np.asarray(mag, float))}
        tok = to_tokens(bands, m_base_ref=m_base_ref, t_start=t_start)
        return self.predict_tokens(tok)

    @staticmethod
    def _coerce_bands(light_curve: BandInput) -> BandInput:
        """Normalise public band inputs and turn malformed tuples into useful errors."""
        bands = {}
        for band, values in light_curve.items():
            if not isinstance(values, (tuple, list)) or len(values) != 2:
                raise ValueError(f"{band}: expected a (time, magnitude) pair")
            bands[band] = (np.asarray(values[0], float), np.asarray(values[1], float))
        return bands

    def predict_evolution(self, light_curve: BandInput, m_base_ref=None, t_start=None,
                          n_steps: int = 16):
        """Class probabilities as a 72-day window is progressively revealed.

        Returns ``(days, probs)`` with ``probs`` shape ``(n_steps, 6)``. A row is NaN when
        no usable F146 observation has arrived by that cut; the model has no calibrated
        prior-only output, so an all-empty tensor is not scored.
        """
        try:
            n_steps = operator.index(n_steps)
        except TypeError as exc:
            raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}") from exc
        if n_steps <= 0:
            raise ValueError(f"n_steps must be a positive integer, got {n_steps!r}")

        bands = self._coerce_bands(light_curve)
        # Validate every band and both metadata fields once before any inference. Besides
        # providing consistent errors with predict(), this freezes the baseline estimate for
        # every prefix instead of re-estimating it as new points arrive.
        full = to_tokens(bands, m_base_ref=m_base_ref, t_start=t_start)
        t_start = full.t_start
        m_base_ref = full.m_base["ref"]
        fracs = np.linspace(1.0 / n_steps, 1.0, n_steps)
        out = np.full((n_steps, len(self.class_names)), np.nan, np.float32)
        step146 = 72.0 / (BAND_BINS["F146"] * 8)
        valid_idx: List[int] = []
        valid_toks: List[Tokens] = []
        for k, fr in enumerate(fracs):
            cut = t_start + fr * 72.0
            revealed = {b: (t[t <= cut], m[t <= cut]) for b, (t, m) in bands.items()}
            t146, m146 = revealed["F146"]
            ok146 = np.isfinite(t146) & np.isfinite(m146)
            if not np.any(ok146):
                continue
            ep146 = np.round((t146[ok146] - t_start) / step146).astype(int)
            if not np.any((ep146 >= 0) & (ep146 < BAND_BINS["F146"] * 8)):
                continue
            valid_idx.append(k)
            valid_toks.append(to_tokens(revealed, m_base_ref=m_base_ref, t_start=t_start))
        if valid_toks:
            probs = self.predict_probs_batch(valid_toks, batch_size=256)
            for k, row in zip(valid_idx, probs):
                out[k] = row
        return fracs * 72.0, out
