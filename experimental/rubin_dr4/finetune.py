"""Fine-tune the live Rubin network on independent labels, without the host fields it leaned on.

Why: in the real-sky set used to fine-tune and test the live network, "has a host match" separates AGN
from everything else almost perfectly, because AGN were labelled through host catalogues. The network
learned the flag. Here every sample has the host fields blank, so only the light curve can decide.

Labels are sets of allowed classes. An exact type allows one class. A transient that was reported but
never typed allows any transient class. A stellar variable outside the 20 classes allows any Galactic one.
"""
from __future__ import annotations

import io
import math
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import torch

from experimental.rubin_dr4.network import LONGITUDE, without_host
from pipeline.lsst.classes_lsst import LSST_BANDS
from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2 as LIVE
from pipeline.lsst.features_lsst import GLOBAL_FLUX_SCALE, tokenize_lsst_lightcurve
from pipeline.lsst.model_lsst_v2 import apply_lsst_v2_train_augmentations

GALACTIC = ("M-dwarf", "Dwarf-Nova", "Cepheid", "RRL", "Delta-Scuti", "EB")
TRANSIENT = tuple(c for c in LIVE if c not in GALACTIC + ("uLens-Single", "uLens-Binary", "AGN"))
NAMES = {"SLSN": "SLSN-I"}
SETS = {"transient": TRANSIENT, "other star": GALACTIC}


def allowed(label: str) -> np.ndarray:
    """Multi-hot row over the 20 live classes for a class name, "transient" or "other star"."""
    row = np.zeros(len(LIVE), dtype=np.float32)
    row[[LIVE.index(n) for n in SETS.get(label, (NAMES.get(label, label),))]] = 1.0
    return row


@dataclass
class Store:
    """Light curves of different lengths in one flat array."""

    obs: np.ndarray
    t: np.ndarray
    b: np.ndarray
    n: np.ndarray
    meta: np.ndarray
    bs: np.ndarray
    start: np.ndarray = field(init=False)

    def __post_init__(self):
        self.start = np.concatenate([[0], np.cumsum(self.n)])
        self.meta = without_host(self.meta)
        self.meta[:, list(LONGITUDE)] = 0.0  # Galactic longitude only says which survey field it is

    @classmethod
    def from_padded(cls, d, rows=None) -> "Store":
        rows = np.arange(len(d["obs_feats"])) if rows is None else np.asarray(rows)
        v = d["valid"][rows]
        n = np.where(v.any(1), v.shape[1] - np.argmax(v[:, ::-1], axis=1), 0)
        keep = np.arange(v.shape[1])[None] < n[:, None]
        if not (v == keep).all():
            raise ValueError("Expected valid points first, padding last")
        return cls(d["obs_feats"][rows][keep], d["times"][rows][keep], d["bands"][rows][keep].astype(np.int8), n,
                   d["meta"][rows], d["band_stats"][rows])

    @classmethod
    def join(cls, parts) -> "Store":
        return cls(*[np.concatenate([getattr(p, k) for p in parts]) for k in ("obs", "t", "b", "n", "meta", "bs")])

    def batch(self, idx, device="cpu"):
        n = self.n[idx]
        width = max(int(n.max()), 1)
        obs = np.zeros((len(idx), width, self.obs.shape[1]), np.float32)
        t = np.zeros((len(idx), width), np.float32)
        b = np.zeros((len(idx), width), np.int64)
        v = np.arange(width)[None] < n[:, None]
        for r, i in enumerate(idx):
            s = slice(self.start[i], self.start[i + 1])
            obs[r, :n[r]], t[r, :n[r]], b[r, :n[r]] = self.obs[s], self.t[s], self.b[s]
        clean = lambda a, lim: np.nan_to_num(a, nan=0.0, posinf=lim, neginf=-lim)
        out = (clean(obs, 30.0), clean(t, 1500.0), b, v, clean(self.meta[idx], 10.0), clean(self.bs[idx], 30.0))
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in out)

    def photometry(self, i: int):
        """Times, bands, flux, error and detection flag of one light curve, undoing the encoding."""
        s = slice(self.start[i], self.start[i + 1])
        x = self.obs[s].astype(np.float64)
        return self.t[s].astype(np.float64), self.b[s].astype(int), np.sinh(x[:, 0]) * GLOBAL_FLUX_SCALE, np.expm1(5 * x[:, 3]), x[:, 4] > 0.5


# ---------- fainter and younger versions of real objects ----------
# Typed supernovae are 3 mag brighter than the unlabelled ones they stand for, and labelled AGN have 300 days
# of history against 17 for transients. Left alone, a network can learn "bright and short means supernova".

def dimmer(t, b, f, e, det, factor: float, rng, detections_only: bool):
    """The same object `factor` times fainter with the noise it would have had. None below 3 detections."""
    if not 0 < factor <= 1:
        raise ValueError("factor must be in (0, 1]")
    f = factor * f + np.sqrt(1 - factor ** 2) * e * rng.standard_normal(len(f))
    det = det & (np.abs(f) >= 5 * e)
    if det.sum() < 3:
        return None
    k = det if detections_only else np.ones(len(f), bool)
    return t[k], b[k], f[k], e[k], det[k]


def window(t, b, f, e, det, days: float, rng, tries: int = 12):
    """A stretch of `days` starting at a detection, as if the object had only just been found."""
    starts = t[det]
    for t0 in rng.permutation(starts)[:tries]:
        k = (t >= t0 - 1e-9) & (t <= t0 + days)
        if (k & det).sum() >= 4:
            return t[k], b[k], f[k], e[k], det[k]
    return None


def read_shard(source: str) -> dict:
    """Arrays of one simulated shard, from a file or an expiring https link."""
    if not source.startswith("https://"):
        return dict(np.load(source))
    with urllib.request.urlopen(source, timeout=120) as r:
        return dict(np.load(io.BytesIO(r.read())))


def encode(curve, meta: np.ndarray) -> dict:
    t, b, f, e, det = curve
    return tokenize_lsst_lightcurve(mjd=t, bands=[LSST_BANDS[i] for i in b], flux=f, flux_err=e, detected=det, meta_vec=meta)


REAL_AUGMENT = dict(causal_prefix_prob=0.20, min_horizon_days=5.0, pre_crop_prob=0.10, band_subset_drop_prob=0.10, obs_drop_prob=0.08,
                    detect_only_prob=0.1, max_obs_cap_prob=0.15, max_obs_range=(4, 32))
SIM_AUGMENT = dict(causal_prefix_prob=0.5, min_horizon_days=5.0, pre_crop_prob=0.4, band_subset_drop_prob=0.3, obs_drop_prob=0.08,
                   detect_only_prob=0.5, max_obs_cap_prob=0.4, max_obs_range=(4, 40))
# Shards from `simulate.py` already have the real cadence and noise. Half of them lose their undetected points,
# because the live system gets no forced photometry for most objects.
RUBIN_AUGMENT = dict(causal_prefix_prob=0.30, min_horizon_days=5.0, pre_crop_prob=0.10, band_subset_drop_prob=0.10, obs_drop_prob=0.08,
                     detect_only_prob=0.5, max_obs_cap_prob=0.15, max_obs_range=(4, 32))
REAL, SURVEY, RUBIN = 0, 1, 2  # styles: real Rubin objects, finished surveys (ELAsTiCC, ZTF), Rubin-like simulations
AUGMENT = {REAL: REAL_AUGMENT, SURVEY: SIM_AUGMENT, RUBIN: RUBIN_AUGMENT}
NO_META_DROP = dict(photoz_drop_prob=0.0, mwebv_drop_prob=0.0, gal_l_drop_prob=0.0, host_offset_drop_prob=0.0, host_mag_drop_prob=0.0,
                    full_host_drop_prob=0.0, all_meta_drop_prob=0.0)


# Share of each batch by label source. Real light curves dominate. Simulations keep the classes the real sky
# has not labelled yet (microlensing, kilonovae), and AGN without a Gaia match weigh as much as matched ones.
SHARES = {"agn matched": 0.08, "agn unmatched": 0.08, "agn old": 0.02, "rrl": 0.07, "eb": 0.07, "dn": 0.05, "dsct": 0.03,
          "other": 0.03, "rare star": 0.005, "typed": 0.08, "named": 0.10, "ztf": 0.10}
SIM_SHARE = 0.285


def shares(names) -> dict:
    """Sampling share of every group. "x | derived" holds the fainter or younger copies of group x."""
    names = list(names)
    sims = [n for n in names if n.startswith(("sim ", "rubin "))]
    size = {n: 2.0 if n.endswith(("uLens-Single", "rubin SNIa", "rubin SNII")) else 1.0 for n in sims}
    out = {n: SIM_SHARE * size[n] / sum(size.values()) for n in sims}
    for g, v in SHARES.items():
        have = [n for n in (g, g + " | derived") if n in names]
        out.update({n: v / len(have) for n in have})
    return out


def partial_label_loss(logits: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """-log of the probability given to the allowed classes. Equals cross-entropy for an exact label."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    loss = -torch.logsumexp(logp.masked_fill(mask < 0.5, -1e9), dim=-1)
    return (loss * weight).sum() / weight.sum().clamp_min(1e-6)


def fit(model, store: Store, mask: np.ndarray, weight: np.ndarray, groups: dict, style: np.ndarray, *,
        steps: int = 1200, batch: int = 96, lr: float = 1.5e-4, warmup: int = 60, decay: float = 0.02, ema: float = 0.995,
        seed: int = 0, device: str = "cpu", amp: bool = False, log=None):
    """`groups` maps a name to (sampling share, row indices), `style` picks the augmentation of every row.

    Returns the averaged model on the CPU.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    names = [g for g in groups if len(groups[g][1])]
    share = np.array([groups[g][0] for g in names], float)
    share /= share.sum()
    average = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for step in range(steps):
        scale = min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr * max(scale, 0.01)
        count = rng.multinomial(batch, share)
        idx = np.concatenate([rng.choice(groups[g][1], c) for g, c in zip(names, count) if c])
        idx = idx[np.argsort(style[idx], kind="stable")]
        x = store.batch(idx, device)
        parts = [apply_lsst_v2_train_augmentations(*[a[np.flatnonzero(style[idx] == k)] for a in x], **AUGMENT[k], **NO_META_DROP)
                 for k in np.unique(style[idx])]
        x = tuple(torch.cat(a) for a in zip(*parts))
        m = torch.from_numpy(mask[idx]).to(device)
        w = torch.from_numpy(weight[idx].astype(np.float32)).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            logits = model(*x)
        loss = partial_label_loss(logits, m, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            keep = min(ema, (step + 1) / (step + 10))
            for k, v in model.state_dict().items():
                average[k].mul_(keep).add_(v, alpha=1 - keep) if v.dtype.is_floating_point else average[k].copy_(v)
        if log and (step % 100 == 0 or step == steps - 1):
            log(step, float(loss.detach().cpu()))
    model.load_state_dict(average)
    return model.to("cpu").eval()


@torch.no_grad()
def predict(model, store: Store, rows, device: str = "cpu", batch: int = 128) -> np.ndarray:
    """Class probabilities, batching light curves of similar length together."""
    model = model.to(device).eval()
    rows = np.asarray(rows)
    order = rows[np.argsort(store.n[rows], kind="stable")]
    out = np.zeros((len(rows), len(LIVE)), np.float32)
    where = {r: k for k, r in enumerate(rows)}
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        p = torch.softmax(model(*store.batch(idx, device)).float(), -1).cpu().numpy()
        out[[where[r] for r in idx]] = p
    return out
