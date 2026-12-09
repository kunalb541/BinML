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
    energy: Optional[float] = None
    entropy: Optional[float] = None
    epistemic_std: Optional[float] = None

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


@dataclass
class BatchDiagnostics:
    """Rich per-batch inference outputs including OOD & epistemic uncertainty diagnostics."""
    probs: np.ndarray            # (N, C) calibrated probabilities
    logits: np.ndarray           # (N, C) raw (or ensemble-averaged) pre-softmax logits
    energy: np.ndarray           # (N,) Logit Energy E(x) = -T * logsumexp(z / T); higher => more OOD
    entropy: np.ndarray          # (N,) Shannon predictive entropy H(p)
    pooled: Optional[np.ndarray] # (N, D) penultimate pooled embedding (96-D for BinMLv5)
    epistemic_std: np.ndarray    # (N,) max-class std across ensemble members (0.0 for single model)


def _discover_gapaware_ensemble() -> List[str]:
    """Return available multi-seed gap-aware checkpoints (falls back to single gapaware)."""
    paths = [GAPAWARE_WEIGHTS]
    repo_root = os.path.abspath(os.path.join(_HERE, os.pardir))
    for seed_name in ("ft_fspl5s_seasons_g08_s2.pt", "ft_fspl5s_seasons_g08_s3.pt"):
        cand = os.path.join(repo_root, "validation", "gulls", "weights", seed_name)
        if os.path.isfile(cand):
            paths.append(cand)
    return paths


def _softmax_with_cal(
    logits: np.ndarray,
    temperature: float = 1.0,
    prior_bias: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply optional temperature & prior-bias calibration and return ``(probs, energy)``."""
    t = max(float(temperature), 1e-4)
    z = logits.astype(np.float64) / t
    if prior_bias is not None:
        z = z + prior_bias[None, :]
    z_max = z.max(axis=1, keepdims=True)
    shifted = z - z_max
    exp_z = np.exp(shifted)
    sum_exp = exp_z.sum(axis=1, keepdims=True)
    probs = (exp_z / sum_exp).astype(np.float32)
    # Logit energy E(x) = -T * log(sum_c exp(z_c / T)) on raw unshifted logits
    z_raw = logits.astype(np.float64) / t
    zm_raw = z_raw.max(axis=1)
    lse = zm_raw + np.log(np.exp(z_raw - zm_raw[:, None]).sum(axis=1))
    energy = (-t * lse).astype(np.float32)
    return probs, energy


class Classifier:
    """Load BinML (single checkpoint or multi-seed ensemble) and classify Roman light curves."""

    def __init__(
        self,
        weights: Optional[Union[str, Sequence[str]]] = None,
        device: str = "cpu",
        backend: str = "auto",
        intra_op_threads: Optional[int] = None,
        temperature: float = 1.0,
        prior_bias: Optional[Sequence[float]] = None,
    ):
        """``weights``: a checkpoint path (``.pt`` or ``.onnx``), ``"shipped"`` (default),
        ``"gapaware"``, ``"gapaware_ensemble"`` (3-seed ensemble when seed checkpoints are present),
        or a sequence of checkpoint paths for ensemble inference."""
        if backend not in ("auto", "torch", "onnx"):
            raise ValueError(f"backend must be 'auto', 'torch', or 'onnx', got {backend!r}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature!r}")

        if isinstance(weights, (list, tuple)):
            weight_paths = [_NAMED_WEIGHTS.get(w, w) or _DEFAULT_WEIGHTS for w in weights]
        elif weights == "gapaware_ensemble":
            weight_paths = _discover_gapaware_ensemble()
        else:
            weight_paths = [_NAMED_WEIGHTS.get(weights, weights) or _DEFAULT_WEIGHTS]

        use_onnx = backend == "onnx" or (
            backend == "auto" and all(str(p).lower().endswith(".onnx") for p in weight_paths)
        )
        self.device = device
        self.backend = "onnx" if use_onnx else "torch"
        self.weights_path = weight_paths[0]
        self.weights_paths = list(weight_paths)
        self.n_ensemble = len(weight_paths)
        self.temperature = float(temperature)
        self.prior_bias = (
            None if prior_bias is None else np.asarray(prior_bias, dtype=np.float64).ravel()
        )

        self._onnx_models = []
        self._nets = []
        if use_onnx:
            for p in weight_paths:
                if not str(p).lower().endswith(".onnx"):
                    raise ValueError(
                        f"backend='onnx' requires .onnx model path(s), got {p!r}. "
                        "Export first with `python -m binml.onnx_export --weights gapaware --out binml-gapaware.onnx`."
                    )
            from .onnx_export import OnnxForward
            self._onnx_models = [
                OnnxForward(p, intra_op_threads=intra_op_threads) for p in weight_paths
            ]
            self._onnx = self._onnx_models[0]
            self._torch = None
            self._net = None
            self._mag_scale = self._onnx.mag_scale
            self.class_names = list(self._onnx.class_names)
        else:
            import torch
            from pipeline.model import BinMLv5, ModelConfigV5
            if intra_op_threads is not None:
                torch.set_num_threads(int(intra_op_threads))
            self._torch = torch
            self._onnx = None
            for p in weight_paths:
                ck = torch.load(p, map_location="cpu")
                cfg = ModelConfigV5(**{k: v for k, v in ck["config"].items()
                                       if k in ModelConfigV5.__dataclass_fields__})
                net = BinMLv5(cfg).to(device)
                net.load_state_dict(ck["model"])
                net.eval()
                self._nets.append(net)
                self._mag_scale = float(ck.get("mag_scale", 1.0))
                self.class_names = list(ck.get("class_names", CLASS_NAMES))
            self._net = self._nets[0]

        if self.prior_bias is not None and self.prior_bias.size != len(self.class_names):
            raise ValueError(
                f"prior_bias length {self.prior_bias.size} != n_classes {len(self.class_names)}"
            )

    def _torch_forward_one(
        self, net, feats_np: Dict[str, np.ndarray], present_np: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run one PyTorch BinMLv5 member, returning ``(logits, pooled_96d)``."""
        torch = self._torch
        feats, present = {}, {}
        for b, L in BAND_BINS.items():
            x = feats_np[b].astype(np.float32)
            fr = present_np[b].astype(np.float32)
            obs = np.isfinite(x[:, :, 0]).astype(np.float32)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            t = np.concatenate([x / self._mag_scale, fr[:, :, None], obs[:, :, None]], axis=2)
            feats[b] = torch.tensor(t, dtype=torch.float32, device=self.device)
            present[b] = feats[b][..., 4].sum(dim=1) > 0
        with torch.inference_mode():
            toks, keypad = [], []
            for b in net.cfg.bands:
                t = net.stems[b](feats[b].transpose(1, 2)).transpose(1, 2)
                toks.append(t)
                keypad.append((~present[b]).unsqueeze(1).expand(-1, t.shape[1]))
            h = torch.cat(toks, dim=1) + net.pos
            pad = torch.cat(keypad, dim=1)
            attn_mask = (~pad)[:, None, None, :]
            for blk in net.blocks:
                h = blk(h, attn_mask)
            h = net.final_norm(h)
            all_masked = pad.all(dim=1, keepdim=True)
            eff_pad = pad & ~all_masked
            w = net.attn_pool(h).squeeze(-1).masked_fill(eff_pad, float("-inf"))
            w = torch.softmax(w, dim=1).unsqueeze(-1)
            pooled = (h * w).sum(dim=1)
            logits = net.head(pooled)
            return logits.float().cpu().numpy(), pooled.float().cpu().numpy()

    def _forward_diagnostics(
        self, feats_np: Dict[str, np.ndarray], present_np: Dict[str, np.ndarray]
    ) -> BatchDiagnostics:
        all_probs: List[np.ndarray] = []
        all_logits: List[np.ndarray] = []
        all_energy: List[np.ndarray] = []
        pooled_first: Optional[np.ndarray] = None

        if self._onnx_models:
            for idx, om in enumerate(self._onnx_models):
                p_raw, lg, pl = om.forward_diagnostics(feats_np, present_np)
                if lg is not None:
                    p_cal, en = _softmax_with_cal(lg, self.temperature, self.prior_bias)
                    all_logits.append(lg)
                    all_energy.append(en)
                    all_probs.append(p_cal)
                else:
                    # Legacy probs-only ONNX fallback
                    lg_approx = np.log(np.clip(p_raw, 1e-7, 1.0)).astype(np.float32)
                    p_cal, en = _softmax_with_cal(lg_approx, self.temperature, self.prior_bias)
                    all_logits.append(lg_approx)
                    all_energy.append(en)
                    all_probs.append(p_raw if (self.temperature == 1.0 and self.prior_bias is None) else p_cal)
                if idx == 0 and pl is not None:
                    pooled_first = pl
        else:
            for idx, net in enumerate(self._nets):
                lg, pl = self._torch_forward_one(net, feats_np, present_np)
                p_cal, en = _softmax_with_cal(lg, self.temperature, self.prior_bias)
                all_logits.append(lg)
                all_energy.append(en)
                all_probs.append(p_cal)
                if idx == 0:
                    pooled_first = pl

        probs_stack = np.stack(all_probs, axis=0)            # (M, B, C)
        mean_probs = probs_stack.mean(axis=0).astype(np.float32)
        mean_logits = np.stack(all_logits, axis=0).mean(axis=0).astype(np.float32)
        mean_energy = np.stack(all_energy, axis=0).mean(axis=0).astype(np.float32)
        epistemic_std = (
            probs_stack.std(axis=0).max(axis=1).astype(np.float32)
            if probs_stack.shape[0] > 1
            else np.zeros(mean_probs.shape[0], dtype=np.float32)
        )
        p_clip = np.clip(mean_probs, 1e-9, 1.0)
        entropy = (-np.sum(p_clip * np.log(p_clip), axis=1)).astype(np.float32)
        return BatchDiagnostics(
            probs=mean_probs,
            logits=mean_logits,
            energy=mean_energy,
            entropy=entropy,
            pooled=pooled_first,
            epistemic_std=epistemic_std,
        )

    # -- core: tokens -> probabilities (one or many events) -------------------------------
    def _forward(self, feats_np: Dict[str, np.ndarray], present_np: Dict[str, np.ndarray]):
        return self._forward_diagnostics(feats_np, present_np).probs

    def predict_diagnostics_batch(
        self, tokens_list: Sequence[Tokens], batch_size: int = 256
    ) -> BatchDiagnostics:
        """Score a batch of :class:`Tokens`, returning calibrated probs + logits + OOD diagnostics."""
        n = len(tokens_list)
        c = len(self.class_names)
        if n == 0:
            return BatchDiagnostics(
                probs=np.empty((0, c), dtype=np.float32),
                logits=np.empty((0, c), dtype=np.float32),
                energy=np.empty((0,), dtype=np.float32),
                entropy=np.empty((0,), dtype=np.float32),
                pooled=None,
                epistemic_std=np.empty((0,), dtype=np.float32),
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        chunks_out: List[BatchDiagnostics] = []
        for i in range(0, n, batch_size):
            chunk = tokens_list[i:i + batch_size]
            feats = {b: np.stack([tok.feat[b] for tok in chunk], axis=0) for b in BAND_BINS}
            frac = {b: np.stack([tok.frac[b] for tok in chunk], axis=0) for b in BAND_BINS}
            chunks_out.append(self._forward_diagnostics(feats, frac))
        pooled = (
            np.concatenate([x.pooled for x in chunks_out], axis=0)
            if all(x.pooled is not None for x in chunks_out)
            else None
        )
        return BatchDiagnostics(
            probs=np.concatenate([x.probs for x in chunks_out], axis=0),
            logits=np.concatenate([x.logits for x in chunks_out], axis=0),
            energy=np.concatenate([x.energy for x in chunks_out], axis=0),
            entropy=np.concatenate([x.entropy for x in chunks_out], axis=0),
            pooled=pooled,
            epistemic_std=np.concatenate([x.epistemic_std for x in chunks_out], axis=0),
        )

    def predict_tokens(self, tok: Tokens) -> Prediction:
        diag = self.predict_diagnostics_batch([tok], batch_size=1)
        p = diag.probs[0]
        probs = {c: float(p[i]) for i, c in enumerate(self.class_names)}
        return Prediction(
            probabilities=probs,
            label=self.class_names[int(p.argmax())],
            n_points=tok.n_points,
            energy=float(diag.energy[0]),
            entropy=float(diag.entropy[0]),
            epistemic_std=float(diag.epistemic_std[0]),
        )

    def predict_probs_batch(self, tokens_list: Sequence[Tokens],
                            batch_size: int = 256) -> np.ndarray:
        """Score a batch of :class:`Tokens` objects, returning ``(N, n_classes)`` float32 probs."""
        return self.predict_diagnostics_batch(tokens_list, batch_size=batch_size).probs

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
