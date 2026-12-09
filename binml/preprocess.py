"""Turn raw multi-band light curves into the model's binned input.

A scientist has ``(time, mag, mag_err)`` arrays per band. The model consumes fixed-length
per-band **token** tensors (per bin: baseline-relative mean/min/max, observed-fraction,
observed-mask). This module bridges the two, reproducing the *exact* binning the model was
trained on (``pipeline.cache.bin_curve``): F146 → 864 bins, F087/F213 → 96 bins over a 72-day
season, keeping bin min/max so caustic spikes survive.

Key inputs a user controls:
  * ``m_base`` — the source's baseline (quiescent) magnitude per band. Microlensing *brightens*
    the source, so the baseline is the faint out-of-event level. Provide it if you know it
    (from a catalogue); otherwise it is estimated from the faint tail, which is only reliable
    for short, well-sampled events.
  * ``t_start`` — the day the 72-day analysis window opens. Defaults to the first observation.
"""
from __future__ import annotations

import struct
import warnings
import zlib
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

# Grid sizes and epochs pooled per bin -- MUST equal pipeline.model.BAND_BINS and
# pipeline.cache.BIN_FACTORS (defined here so ONNX inference needs only numpy+onnxruntime,
# without importing torch or the h5py/scipy training stack).
BAND_BINS: Dict[str, int] = {"F146": 864, "F087": 96, "F213": 96}
BIN_FACTORS = {"F146": 8, "F087": 3, "F213": 3}

WINDOW_DAYS = 72.0
__all__ = ["BAND_BINS", "BIN_FACTORS", "WINDOW_DAYS", "estimate_baseline", "bin_band",
           "to_tokens", "Tokens", "IncrementalEventBins"]


@dataclass
class Tokens:
    """Binned, model-ready tokens for one event."""
    feat: Dict[str, np.ndarray]   # band -> (nbins, 3) baseline-relative mean/min/max, NaN = empty
    frac: Dict[str, np.ndarray]   # band -> (nbins,) observed fraction
    m_base: Dict[str, float]      # baseline magnitude used per band
    t_start: float
    n_points: Dict[str, int] = field(default_factory=dict)


def estimate_baseline(mag: np.ndarray) -> float:
    """Faint-tail baseline estimate (a FALLBACK; pass a catalogue value when you can).

    Microlensing brightens the source, so the quiescent level is the FAINT (large-magnitude)
    side. The 90th percentile is used rather than the median because a blended or long event
    keeps most epochs slightly brightened, so the median is biased bright — and a bright
    baseline error makes the whole (baseline-relative) curve read as slow variability, which
    can flip a real microlensing event to LongPeriodVar.

    The price is the opposite failure on a QUIESCENT source: for pure noise the 90th percentile
    sits 1.28 sigma faint of the true level, so the baseline-relative curve reads as a constant
    brightening of 1.28 sigma. At typical Roman noise (sigma ~ 0.02-0.1 mag) that straddles the
    0.02 mag amplitude floor the classes are defined on, and a flat star can come back PSPL or
    LongPeriodVar. There is no estimator that is unbiased for both cases from one 72-day window;
    provide ``m_base_ref`` (a catalogue or multi-season baseline) for anything that matters."""
    mag = np.asarray(mag, float)
    mag = mag[np.isfinite(mag)]
    return float(np.percentile(mag, 90)) if mag.size else 0.0


def bin_band(time: np.ndarray, mag: np.ndarray, band: str, m_base_ref: float,
             t_start: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """Bin one band's observations onto the model's fixed grid.

    Returns ``(feat[nbins,3], frac[nbins], n_used)``, where ``n_used`` counts distinct Roman
    epochs with an observation. Bin ``i`` covers ``[t_start + i·w, t_start + (i+1)·w)`` with
    ``w = 72/nbins`` days — the same partition the training cache produces by pooling epochs.
    Observations are first reduced to one value per 15-min Roman epoch (mean of any that share an
    epoch), then binned; for one-observation-per-epoch input this is bit-identical to binning the
    raw observations, and for denser input it reproduces the cache's representation instead of
    inflating the min/max and frac channels with the sampling density.
    """
    nbins = BAND_BINS[band]
    factor = BIN_FACTORS[band]             # epochs per bin (frac denominator, matches cache.py)
    n_epochs = nbins * factor              # Roman grid: F146 6912, colour 288
    step = WINDOW_DAYS / n_epochs          # epoch spacing in days
    t = np.asarray(time, float); m = np.asarray(mag, float)
    ok = np.isfinite(t) & np.isfinite(m)
    t, m = t[ok], m[ok]
    # Snap to the nearest Roman epoch, then bin by INTEGER epoch index (epoch // factor),
    # exactly as the training cache pools epochs. Float time/width division rounds points on
    # a bin boundary into the wrong bin; integer epoch indexing does not.
    epoch = np.round((t - t_start) / step).astype(int)
    inwin = (epoch >= 0) & (epoch < n_epochs)
    dm = m[inwin] - m_base_ref             # ONE reference baseline for all bands (colour survives)
    epoch = epoch[inwin]
    feat = np.full((nbins, 3), np.nan, np.float32)
    frac = np.zeros(nbins, np.float32)
    if epoch.size == 0:
        return feat, frac, 0
    # ONE VALUE PER ROMAN EPOCH FIRST. The training cache (pipeline.cache.bin_curve) holds exactly
    # one magnitude per epoch and pools at most `factor` of them per bin; its min/max are extrema
    # over <= factor epoch values and its frac is (observed epochs)/factor. Input sampled finer
    # than the grid (RMDC26's 12.1-min F146; any survey with repeat exposures) lands several
    # observations on one epoch index. Pooling those raw observations directly would inflate the
    # min/max channels with the sampling density and push frac past 1 -- the equivalence with the
    # cache holds only for on-grid input. Averaging the observations that share an epoch first
    # restores the cache's representation; for one-observation-per-epoch input (all training and
    # evaluation data) this is bit-identical to pooling the raw observations.
    uep, inv = np.unique(epoch, return_inverse=True)
    epval = np.bincount(inv, weights=dm) / np.bincount(inv)
    idx = uep // factor
    ubins, start_idx, counts = np.unique(idx, return_index=True, return_counts=True)
    sums = np.add.reduceat(epval, start_idx)
    mins = np.minimum.reduceat(epval, start_idx)
    maxs = np.maximum.reduceat(epval, start_idx)
    feat[ubins, 0] = sums / counts
    feat[ubins, 1] = mins
    feat[ubins, 2] = maxs
    frac[ubins] = np.minimum(counts / factor, 1.0)
    return feat, frac, int(uep.size)


def to_tokens(bands: Dict[str, Tuple[np.ndarray, np.ndarray]],
              m_base_ref: Optional[float] = None,
              t_start: Optional[float] = None) -> Tokens:
    """Bin a multi-band event.

    ``bands`` maps band name -> ``(time_days, mag)``. **F146 is required**; F087/F213 are
    optional (the model masks absent colour bands). Times are in days, shared zero point.

    ``m_base_ref`` is the SINGLE reference baseline (the F146 quiescent magnitude) subtracted
    from every band, exactly as the training cache does — this is what lets the colour bands
    carry the source colour. If omitted it is estimated from F146.
    """
    if "F146" not in bands:
        raise ValueError(
            f"F146 is required (the model always expects it present); got bands {sorted(bands)}. "
            f"Recognised bands are {sorted(BAND_BINS)}.")
    unknown = [b for b in bands if b not in BAND_BINS]
    if unknown:
        raise ValueError(f"unrecognised band(s) {unknown}; expected a subset of {sorted(BAND_BINS)}")
    for b, v in bands.items():
        ta, ma = np.asarray(v[0], float).ravel(), np.asarray(v[1], float).ravel()
        if ta.size != ma.size:
            raise ValueError(f"{b}: time and magnitude must have equal length, "
                             f"got {ta.size} and {ma.size}")
        # An empty COLOUR band is legitimate -- the model masks absent bands, and a partially
        # revealed season (predict_evolution) can genuinely contain no colour epochs yet. Only
        # F146, which the model always requires, may not be empty.
        if ta.size == 0 and b == "F146":
            raise ValueError("F146: empty light curve (no observations)")
    bands = {b: v for b, v in bands.items()
             if b == "F146" or np.asarray(v[0], float).size > 0}
    t146, m146 = bands["F146"]
    if not np.isfinite(np.asarray(t146, float)).any() or not np.isfinite(np.asarray(m146, float)).any():
        raise ValueError("F146 has no finite (time, magnitude) observations")
    if t_start is None:
        t_start = min(float(np.nanmin(np.asarray(t))) for t, _ in bands.values()
                      if np.isfinite(np.asarray(t, float)).any())
    elif not np.isfinite(t_start):
        raise ValueError(f"t_start must be finite, got {t_start!r}")
    if m_base_ref is None:
        m_base_ref = estimate_baseline(m146)
        warnings.warn(
            "m_base_ref not given; estimating the F146 baseline as the 90th percentile. This is "
            "biased in BOTH directions: a long or blended event biases it bright (microlensing "
            "-> LongPeriodVar), and a quiescent source biases it 1.28 sigma faint (Flat -> "
            "PSPL/LongPeriodVar). Pass the catalogue F146 baseline magnitude.",
            stacklevel=2)
    elif not np.isfinite(m_base_ref):
        raise ValueError(f"m_base_ref must be finite, got {m_base_ref!r}")
    feat, frac, npts = {}, {}, {}
    for b in BAND_BINS:
        if b in bands:
            t, m = bands[b]
            ta = np.asarray(t, float)
            n_out = int(((ta < t_start) | (ta > t_start + WINDOW_DAYS)).sum())
            if n_out and n_out > 0.05 * max(np.isfinite(ta).sum(), 1):
                warnings.warn(f"{b}: {n_out} observations fall outside the 72-day window from "
                              f"t_start={t_start:.1f} and are dropped; set t_start to window them.",
                              stacklevel=2)
            feat[b], frac[b], npts[b] = bin_band(t, m, b, m_base_ref, t_start)
        else:                                   # absent band -> all-empty (model masks it out)
            feat[b] = np.full((BAND_BINS[b], 3), np.nan, np.float32)
            frac[b] = np.zeros(BAND_BINS[b], np.float32)
            npts[b] = 0
    if npts.get("F146", 0) == 0:
        raise ValueError("no F146 observations fell inside the 72-day window from "
                         f"t_start={t_start:.1f}; check units (days) and t_start")
    return Tokens(feat=feat, frac=frac, m_base={"ref": float(m_base_ref)},
                  t_start=float(t_start), n_points=npts)


_INC_MAGIC = b"BMLB02"
_MAX_DECOMPRESS_BYTES = 256_000
_BAND_ORDER = ("F146", "F087", "F213")


class IncrementalEventBins:
    """Compact, incrementally updatable per-event bin state for streaming telemetry.

    Designed for Roman's ~2-day photometry downlink cadence: each new chunk updates only
    the newly arrived bins (~24 F146 bins and ~3 colour bins) instead of re-binning the
    full 72-day light curve. Retaining per-epoch accumulators for the trailing
    ``open_tail_bins`` bins guarantees bit-for-bit parity with :func:`bin_band` across
    arbitrary chronological chunk boundaries (including 12.1-min sub-epoch multi-hits
    that straddle a bin boundary). A 1-byte per-bin epoch occupancy bitmask also makes
    re-ingestion of overlapping/duplicate alert history (e.g. RAPID Kafka ``prv_candidates``)
    idempotent on closed bins without inflating ``frac`` or double-weighting means.
    """

    def __init__(self, m_base_ref: float, t_start: float, open_tail_bins: int = 4):
        if not np.isfinite(m_base_ref):
            raise ValueError(f"m_base_ref must be finite, got {m_base_ref!r}")
        if not np.isfinite(t_start):
            raise ValueError(f"t_start must be finite, got {t_start!r}")
        if not (0 <= open_tail_bins <= 65535):
            raise ValueError(f"open_tail_bins must be in [0, 65535], got {open_tail_bins!r}")
        self.m_base_ref = float(m_base_ref)
        self.t_start = float(t_start)
        self.open_tail_bins = int(open_tail_bins)
        self.feat: Dict[str, np.ndarray] = {
            b: np.full((BAND_BINS[b], 3), np.nan, np.float32) for b in _BAND_ORDER
        }
        self.frac: Dict[str, np.ndarray] = {
            b: np.zeros(BAND_BINS[b], np.float32) for b in _BAND_ORDER
        }
        self._bin_counts: Dict[str, np.ndarray] = {
            b: np.zeros(BAND_BINS[b], np.uint8) for b in _BAND_ORDER
        }
        # 1-byte per-bin bitmask tracking which epoch offsets (0..factor-1) are already occupied
        self._bin_epoch_mask: Dict[str, np.ndarray] = {
            b: np.zeros(BAND_BINS[b], np.uint8) for b in _BAND_ORDER
        }
        self.n_points: Dict[str, int] = {b: 0 for b in _BAND_ORDER}
        # band -> {epoch_idx: {ts_key: dm}} for currently open bins (deduplicates exact re-delivered
        # Kafka prv_candidates while still averaging distinct sub-epoch 12.1-min exposures!)
        self._open_epochs: Dict[str, Dict[int, Dict[int, float]]] = {
            b: {} for b in _BAND_ORDER
        }
        self._max_bin: Dict[str, int] = {b: -1 for b in _BAND_ORDER}

    def update(self, bands: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, int]:
        """Ingest a new chunk of multi-band ``(time_days, mag)`` arrays.

        Returns per-band count of newly added in-window observations (idempotent on
        duplicate re-delivery in BOTH open and closed bins while preserving exact
        epoch-first averaging of distinct sub-epoch 12.1-min exposures).
        """
        unknown = [b for b in bands if b not in BAND_BINS]
        if unknown:
            raise ValueError(f"unrecognised band(s) {unknown}; expected a subset of {sorted(BAND_BINS)}")
        added: Dict[str, int] = {}
        for b, (time, mag) in bands.items():
            nbins = BAND_BINS[b]
            factor = BIN_FACTORS[b]
            n_epochs = nbins * factor
            step = WINDOW_DAYS / n_epochs

            t = np.asarray(time, float).ravel()
            m = np.asarray(mag, float).ravel()
            if t.size != m.size:
                raise ValueError(f"{b}: time and magnitude must have equal length, got {t.size} and {m.size}")
            ok = np.isfinite(t) & np.isfinite(m)
            t, m = t[ok], m[ok]
            if t.size == 0:
                added[b] = 0
                continue

            rel_t = t - self.t_start
            epoch = np.round(rel_t / step).astype(int)
            inwin = (epoch >= 0) & (epoch < n_epochs)
            if not np.any(inwin):
                added[b] = 0
                continue

            rel_t = rel_t[inwin]
            epoch = epoch[inwin]
            dm = m[inwin] - self.m_base_ref
            # Quantize timestamp to 1-second resolution for exact open-bin duplicate detection
            ts_keys = np.round(rel_t * 86400.0).astype(np.int64)

            open_map = self._open_epochs[b]
            recompute_bins = set()
            fallback_by_bin: Dict[int, Dict[int, list]] = {}
            new_obs_count = 0

            open_bins = {ep // factor for ep in open_map}
            for ep_val, ts_k, dm_val in zip(epoch.tolist(), ts_keys.tolist(), dm.tolist()):
                bin_i = ep_val // factor
                bit = 1 << (ep_val % factor)
                if bin_i in open_bins or self._bin_counts[b][bin_i] == 0:
                    ep_dict = open_map.setdefault(ep_val, {})
                    if ts_k not in ep_dict:
                        new_obs_count += 1
                    ep_dict[ts_k] = dm_val
                    self._bin_epoch_mask[b][bin_i] |= bit
                    recompute_bins.add(bin_i)
                    open_bins.add(bin_i)
                else:
                    # Closed bin: ignore already-occupied epochs (idempotent on duplicate Kafka history)
                    if self._bin_epoch_mask[b][bin_i] & bit:
                        continue
                    fallback_by_bin.setdefault(bin_i, {}).setdefault(ep_val, []).append(dm_val)
                    new_obs_count += 1

            added[b] = new_obs_count

            if recompute_bins:
                bin_vals: Dict[int, list] = {bi: [] for bi in recompute_bins}
                for ep_val, ep_dict in open_map.items():
                    bi = ep_val // factor
                    if bi in bin_vals and ep_dict:
                        bin_vals[bi].append(sum(ep_dict.values()) / len(ep_dict))
                for bi, vals in bin_vals.items():
                    arr = np.asarray(vals, dtype=np.float64)
                    cnt = min(int(arr.size), factor)
                    self.feat[b][bi, 0] = arr.mean()
                    self.feat[b][bi, 1] = arr.min()
                    self.feat[b][bi, 2] = arr.max()
                    self._bin_counts[b][bi] = cnt
                    self.frac[b][bi] = min(cnt / factor, 1.0)
                max_touched = max(recompute_bins)
                if max_touched > self._max_bin[b]:
                    self._max_bin[b] = max_touched

            for bi, ep_lists in fallback_by_bin.items():
                for ep_val in ep_lists:
                    self._bin_epoch_mask[b][bi] |= (1 << (ep_val % factor))
                vals = [sum(v) / len(v) for v in ep_lists.values()]
                arr = np.asarray(vals, dtype=np.float64)
                old_cnt = int(self._bin_counts[b][bi])
                new_cnt = min(old_cnt + int(arr.size), factor)
                old_mean, old_min, old_max = self.feat[b][bi].astype(np.float64)
                denom = max(old_cnt + int(arr.size), 1)
                self.feat[b][bi, 0] = (old_mean * old_cnt + arr.sum()) / denom
                self.feat[b][bi, 1] = min(old_min, float(arr.min()))
                self.feat[b][bi, 2] = max(old_max, float(arr.max()))
                self._bin_counts[b][bi] = new_cnt
                self.frac[b][bi] = min(new_cnt / factor, 1.0)
                if bi > self._max_bin[b]:
                    self._max_bin[b] = bi

            self.n_points[b] = int(self._bin_counts[b].sum())

            if self._max_bin[b] >= 0:
                cutoff_bin = self._max_bin[b] - self.open_tail_bins + 1
                if cutoff_bin > 0:
                    stale = [ep for ep in open_map if (ep // factor) < cutoff_bin]
                    for ep in stale:
                        del open_map[ep]

        return added

    def shift_baseline(self, new_m_base_ref: float) -> None:
        """Adjust ``m_base_ref`` in O(1) without re-binning raw observations."""
        if not np.isfinite(new_m_base_ref):
            raise ValueError(f"new_m_base_ref must be finite, got {new_m_base_ref!r}")
        delta = self.m_base_ref - float(new_m_base_ref)
        if delta == 0.0:
            return
        for b in _BAND_ORDER:
            valid = np.isfinite(self.feat[b][:, 0])
            if np.any(valid):
                self.feat[b][valid] = (self.feat[b][valid].astype(np.float64) + delta).astype(np.float32)
            for ep_dict in self._open_epochs[b].values():
                for ts_k in list(ep_dict.keys()):
                    ep_dict[ts_k] += delta
        self.m_base_ref = float(new_m_base_ref)

    def to_tokens(self) -> Tokens:
        """Snapshot the current bin state as model-ready :class:`Tokens`."""
        if self.n_points.get("F146", 0) == 0:
            raise ValueError("no F146 observations in IncrementalEventBins yet")
        return Tokens(
            feat={b: self.feat[b].copy() for b in _BAND_ORDER},
            frac={b: self.frac[b].copy() for b in _BAND_ORDER},
            m_base={"ref": self.m_base_ref},
            t_start=self.t_start,
            n_points=dict(self.n_points),
        )

    def to_bytes(self) -> bytes:
        """Compact, pickle-free zlib-compressed binary serialization (~3-13 KB/star)."""
        parts = [b"BMLB03", struct.pack("<ddH", self.m_base_ref, self.t_start, self.open_tail_bins)]
        for b in _BAND_ORDER:
            parts.append(struct.pack("<h", self._max_bin[b]))
            parts.append(self.feat[b].astype("<f4", copy=False).tobytes())
            parts.append(self._bin_counts[b].astype(np.uint8, copy=False).tobytes())
            parts.append(self._bin_epoch_mask[b].astype(np.uint8, copy=False).tobytes())
            open_map = self._open_epochs[b]
            records = [(ep, ts_k, dm_v) for ep, d in open_map.items() for ts_k, dm_v in d.items()]
            parts.append(struct.pack("<H", len(records)))
            for ep, ts_k, dm_v in records:
                parts.append(struct.pack("<Iqd", ep, ts_k, dm_v))
        return zlib.compress(b"".join(parts), level=6)

    @classmethod
    def from_bytes(cls, blob: bytes) -> "IncrementalEventBins":
        """Restore from :meth:`to_bytes` with strict bounds and zip-bomb validation."""
        decomp = zlib.decompressobj()
        raw = decomp.decompress(blob, _MAX_DECOMPRESS_BYTES + 1)
        if len(raw) > _MAX_DECOMPRESS_BYTES or not decomp.eof:
            raise ValueError("IncrementalEventBins blob exceeds maximum allowed decompressed size")
        if raw.startswith(b"BMLB03"):
            ver = 3
            pos = 6
        elif raw.startswith(_INC_MAGIC):
            ver = 2
            pos = len(_INC_MAGIC)
        else:
            raise ValueError("invalid IncrementalEventBins blob header")
        hdr_sz = struct.calcsize("<ddH")
        if pos + hdr_sz > len(raw):
            raise ValueError("truncated IncrementalEventBins header")
        m_base_ref, t_start, open_tail_bins = struct.unpack_from("<ddH", raw, pos)
        pos += hdr_sz
        obj = cls(m_base_ref=m_base_ref, t_start=t_start, open_tail_bins=open_tail_bins)
        rec_sz = struct.calcsize("<Iqd" if ver == 3 else "<IdI")
        for b in _BAND_ORDER:
            nbins = BAND_BINS[b]
            factor = BIN_FACTORS[b]
            n_epochs = nbins * factor
            need = 2 + (nbins * 3 * 4) + nbins + nbins + 2
            if pos + need > len(raw):
                raise ValueError(f"truncated IncrementalEventBins payload for {b}")
            (max_bin,) = struct.unpack_from("<h", raw, pos)
            pos += 2
            if max_bin < -1 or max_bin >= nbins:
                raise ValueError(f"invalid max_bin {max_bin} for {b}")
            obj._max_bin[b] = max_bin

            feat_bytes = nbins * 3 * 4
            obj.feat[b] = np.frombuffer(raw, dtype="<f4", count=nbins * 3, offset=pos).reshape(nbins, 3).copy()
            pos += feat_bytes

            obj._bin_counts[b] = np.frombuffer(raw, dtype=np.uint8, count=nbins, offset=pos).copy()
            pos += nbins
            obj._bin_epoch_mask[b] = np.frombuffer(raw, dtype=np.uint8, count=nbins, offset=pos).copy()
            pos += nbins
            obj.frac[b] = np.minimum(obj._bin_counts[b].astype(np.float32) / factor, 1.0)
            obj.n_points[b] = int(obj._bin_counts[b].sum())

            (n_open,) = struct.unpack_from("<H", raw, pos)
            pos += 2
            if pos + n_open * rec_sz > len(raw):
                raise ValueError(f"truncated open epochs table for {b}")
            open_map: Dict[int, Dict[int, float]] = {}
            if ver == 3:
                for _ in range(n_open):
                    ep, ts_k, dm_v = struct.unpack_from("<Iqd", raw, pos)
                    pos += rec_sz
                    if ep >= n_epochs or not np.isfinite(dm_v):
                        raise ValueError(f"corrupt open epoch record in {b}: ep={ep}")
                    open_map.setdefault(ep, {})[ts_k] = dm_v
            else:
                for _ in range(n_open):
                    ep, s_val, c_val = struct.unpack_from("<IdI", raw, pos)
                    pos += rec_sz
                    if ep >= n_epochs or c_val == 0 or not np.isfinite(s_val):
                        raise ValueError(f"corrupt open epoch record in {b}: ep={ep}, c={c_val}")
                    open_map.setdefault(ep, {})[ep * 1000] = s_val / c_val
            obj._open_epochs[b] = open_map
        if pos != len(raw):
            raise ValueError(f"unexpected trailing bytes ({len(raw) - pos}) in IncrementalEventBins blob")
        return obj
