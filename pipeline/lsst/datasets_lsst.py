"""Zero-leakage dataset splitters, shard I/O, and adapters for public Rubin/LSST datasets.

Supported public Rubin/LSST datasets:
  1. `lincc-frameworks/plasticc` (3.49M unblinded 6-band `ugrizy` PLAsTiCC objects + ~13.3k unseen Class-99 OOD)
  2. `MultimodalUniverse/plasticc` (7,848 official PLAsTiCC training objects incl. 102 KN; verified 0 object_id overlap)
  3. `Zenodo-ML/LSST-Light-Curves-Microlensing` (597,013 `rubin-sim` Galactic microlensing + variables)
  4. `ErneVizcaino/elasticc2-periodic-variables` (ELAsTiCC v2 6-band `ugrizy` periodic variables)

Strict anti-leakage guarantees:
  - Deterministic `blake2b` hash split by `object_id` -> 4 strictly disjoint splits:
    `train` (65%), `val_select` (10%), `val_cal` (15% for finite 95% Mondrian on rare KN!), `test` (10%).
  - `verify_disjoint_splits()` asserts BOTH zero intra-split duplicates AND zero inter-split overlap!
  - **Strict Class-99 OOD Firewall:** Any object with `true_target in OOD_TARGET_NAMES`
    (`991..995` or `99`) is UNCONDITIONALLY routed to `"ood_class99"` and NEVER allowed into
    `train`, `val_select`, or `val_cal`.
  - **Zero Spectroscopic Redshift Leakage:** `hostgal_specz`, `true_z`, and truth metadata are
    strictly ignored during tokenization.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from pipeline.lsst.classes_lsst import (
    CLASS_ALIAS_TO_IDX_LSST,
    LSST_BAND_TO_IDX,
    OOD_TARGET_NAMES,
    PLASTICC_ID_TO_IDX,
    PLASTICC_IDX_TO_ID,
)
from pipeline.lsst.features_lsst import (
    MAX_SEQ_LEN_LSST,
    causal_mag_to_lsst_relative_flux,
    encode_lsst_metadata,
    tokenize_lsst_lightcurve,
)

# Pinned public Rubin/LSST dataset URLs (streamable directly on Modal's 10 Gbps network)
LINCC_PLASTICC_BASE = "https://huggingface.co/datasets/lincc-frameworks/plasticc/resolve/3b5229ee/"
# Official LSST DESC PLAsTiCC Training Release (Zenodo DOI 10.5281/zenodo.2539456):
# ALL 7,848 official training objects (incl. 102 KN, 100 WFD / 2 DDF) with 100% complete
# (ra, decl, ddf_bool, hostgal_photoz, hostgal_photoz_err, mwebv, detected_bool) — ZERO missing-metadata shortcut!
ZENODO_PLASTICC_TRAIN_META_URL = "https://zenodo.org/api/records/2539456/files/plasticc_train_metadata.csv.gz/content"
ZENODO_PLASTICC_TRAIN_LC_URL = "https://zenodo.org/api/records/2539456/files/plasticc_train_lightcurves.csv.gz/content"
MMU_PLASTICC_URL = "https://huggingface.co/datasets/MultimodalUniverse/plasticc/resolve/1c626994/train_only/train-00000-of-00001.parquet"
ZENODO_LSST_ML_URL = "https://huggingface.co/datasets/Zenodo-ML/LSST-Light-Curves-Microlensing/resolve/646ede82/processed.parquet"
ELASTICC2_BASE = "https://huggingface.co/datasets/ErneVizcaino/elasticc2-periodic-variables/resolve/bf81a279/"

VALID_SPLITS_LSST: Tuple[str, ...] = ("train", "val_select", "val_cal", "test", "ood_class99")


def _normalize_object_id_key(object_id: Any) -> str:
    """Canonicalize integer / integer-valued float IDs so `12345.0` hashes identically to `12345`."""
    if isinstance(object_id, (int, np.integer)):
        return str(int(object_id))
    if isinstance(object_id, (float, np.floating)):
        fv = float(object_id)
        if np.isfinite(fv) and fv.is_integer():
            return str(int(fv))
    return str(object_id).strip()


def split_object_id(
    object_id: Any,
    true_target: Optional[int] = None,
    *,
    train_frac: float = 0.65,
    val_select_frac: float = 0.10,
    val_cal_frac: float = 0.15,
    salt: str = "binml-lsst-v1",
) -> str:
    """Deterministically assign an `object_id` to one of 4 disjoint splits (or `ood_class99`).

    Default `val_cal_frac = 0.15` ensures rare classes like KN (`235` total across lincc + Zenodo train)
    have `~35 >= 19` calibration samples so exact 95% Mondrian conformal quantiles are finite!
    Enforces the Class-99 OOD firewall unconditionally.
    """
    if true_target is not None and int(true_target) in OOD_TARGET_NAMES:
        return "ood_class99"
    if not (0.0 < train_frac < 1.0 and 0.0 < val_select_frac < 1.0 and 0.0 < val_cal_frac < 1.0):
        raise ValueError("Split fractions must lie strictly in (0, 1)")
    if train_frac + val_select_frac + val_cal_frac >= 0.999:
        raise ValueError("train + val_select + val_cal must leave non-zero test fraction")

    oid_key = _normalize_object_id_key(object_id)
    digest = hashlib.blake2b(f"{salt}:{oid_key}".encode("utf-8"), digest_size=8).digest()
    u = int.from_bytes(digest, "big") / float(1 << 64)
    if u < train_frac:
        return "train"
    if u < train_frac + val_select_frac:
        return "val_select"
    if u < train_frac + val_select_frac + val_cal_frac:
        return "val_cal"
    return "test"


def verify_disjoint_splits(split_ids: Dict[str, Any]) -> None:
    """Assert BOTH zero intra-split duplicates AND zero pairwise inter-split overlap.

    Uses memory-efficient `np.unique` / `np.intersect1d` on integer arrays (avoiding Python set
    RAM blowup on 3.5M objects!) and falls back to sets for string/object IDs.
    """
    keys = list(split_ids.keys())
    norm: Dict[str, Any] = {}
    is_int_mode = True
    for k in keys:
        vals = split_ids[k]
        arr = np.asarray(vals)
        if arr.size == 0:
            norm[k] = np.zeros((0,), dtype=np.int64)
            continue
        if np.issubdtype(arr.dtype, np.integer):
            u = np.unique(arr.astype(np.int64, copy=False))
            if u.size != arr.size:
                raise AssertionError(
                    f"INTRA-SPLIT DUPLICATE OBJECT_IDS in '{k}': {arr.size - u.size} duplicates detected!"
                )
            norm[k] = u
        else:
            is_int_mode = False
            lst = arr.tolist()
            s = set(lst)
            if len(s) != len(lst):
                raise AssertionError(
                    f"INTRA-SPLIT DUPLICATE OBJECT_IDS in '{k}': {len(lst) - len(s)} duplicates detected!"
                )
            norm[k] = s

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            ki, kj = keys[i], keys[j]
            if is_int_mode:
                ov = np.intersect1d(norm[ki], norm[kj], assume_unique=True)
                if ov.size > 0:
                    raise AssertionError(
                        f"DATA LEAKAGE: {ov.size} overlapping object_ids between '{ki}' and '{kj}' "
                        f"(sample: {ov[:5].tolist()})"
                    )
            else:
                si = norm[ki] if isinstance(norm[ki], set) else set(norm[ki].tolist())
                sj = norm[kj] if isinstance(norm[kj], set) else set(norm[kj].tolist())
                ov_s = si.intersection(sj)
                if ov_s:
                    raise AssertionError(
                        f"DATA LEAKAGE: {len(ov_s)} overlapping object_ids between '{ki}' and '{kj}' "
                        f"(sample: {sorted(list(ov_s))[:5]})"
                    )


def tokenize_plasticc_object(
    mjd: np.ndarray,
    passband: Sequence[Any],
    flux: np.ndarray,
    flux_err: np.ndarray,
    detected_bool: Optional[np.ndarray],
    meta_row: Dict[str, Any],
    *,
    horizon_days: Optional[float] = None,
    drop_photoz: bool = False,
    max_len: int = MAX_SEQ_LEN_LSST,
) -> Dict[str, np.ndarray]:
    """Tokenize one PLAsTiCC object dict (`lincc-frameworks/plasticc` or `MultimodalUniverse/plasticc`).

    Strictly ignores `hostgal_specz` and any `true_*` simulation metadata!
    """
    meta_vec = encode_lsst_metadata(
        hostgal_photoz=meta_row.get("hostgal_photoz"),
        hostgal_photoz_err=meta_row.get("hostgal_photoz_err"),
        mwebv=meta_row.get("mwebv"),
        ddf_bool=meta_row.get("ddf_bool"),
        ra_deg=meta_row.get("ra"),
        dec_deg=meta_row.get("decl", meta_row.get("dec")),
        drop_photoz=drop_photoz,
    )
    return tokenize_lsst_lightcurve(
        mjd=mjd,
        bands=passband,
        flux=flux,
        flux_err=flux_err,
        detected=detected_bool,
        meta_vec=meta_vec,
        horizon_days=horizon_days,
        max_len=max_len,
    )


def tokenize_zenodo_lsst_microlensing_row(
    timestamps: np.ndarray,
    mag: np.ndarray,
    magerr: np.ndarray,
    *,
    ra_deg: Optional[float] = None,
    dec_deg: Optional[float] = None,
    baseline_mag: Optional[float] = None,
    band_name: str = "r",
    horizon_days: Optional[float] = None,
    max_len: int = MAX_SEQ_LEN_LSST,
) -> Dict[str, np.ndarray]:
    """Strictly causal adapter for `Zenodo-ML/LSST-Light-Curves-Microlensing` (`597k` `rubin-sim` curves).

    When `horizon_days` is provided and `baseline_mag is None`, truncates causally FIRST before
    estimating baseline and FLUXCAL (ZP=27.5) relative flux — zero future leakage!
    """
    t_vis, fl_vis, fe_vis, det_vis = causal_mag_to_lsst_relative_flux(
        mjd=timestamps,
        mag=mag,
        mag_err=magerr,
        baseline_mag=baseline_mag,
        horizon_days=horizon_days,
    )
    bi = LSST_BAND_TO_IDX.get(band_name.lower(), 2)
    b = np.full(t_vis.shape, bi, dtype=np.int8)
    meta_vec = encode_lsst_metadata(
        hostgal_photoz=0.0,
        hostgal_photoz_err=0.0,
        mwebv=0.0,
        ddf_bool=0,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        drop_photoz=False,
    )
    # Already truncated causally when horizon_days is set -> pass horizon_days=None to avoid double cut
    return tokenize_lsst_lightcurve(
        mjd=t_vis,
        bands=b,
        flux=fl_vis,
        flux_err=fe_vis,
        detected=det_vis,
        meta_vec=meta_vec,
        horizon_days=None,
        max_len=max_len,
    )


_OOD_NAME_TO_ID: Dict[str, int] = {
    name.lower(): tid for tid, name in OOD_TARGET_NAMES.items()
}
_OOD_NAME_TO_ID.update({
    "mulens_binary": 991,
    "microlens-binary": 991,
    "binary_ml": 991,
    "mulens_string": 995,
    "microlens-string": 995,
})


def map_plasticc_label(target_val: Any) -> Tuple[int, int]:
    """Return `(class_idx, raw_plasticc_id)` where `class_idx == -1` for unseen OOD Class-99 (`991..995`)."""
    if isinstance(target_val, str):
        s = target_val.strip()
        if s in CLASS_ALIAS_TO_IDX_LSST:
            idx = CLASS_ALIAS_TO_IDX_LSST[s]
            return idx, PLASTICC_IDX_TO_ID[idx]
        if s.lower() in _OOD_NAME_TO_ID:
            return -1, _OOD_NAME_TO_ID[s.lower()]
        if s.isdigit():
            target_val = int(s)
        else:
            return -1, 99
    tid = int(target_val)
    if tid in PLASTICC_ID_TO_IDX:
        return PLASTICC_ID_TO_IDX[tid], tid
    if tid in OOD_TARGET_NAMES:
        return -1, tid
    raise ValueError(f"Unknown PLAsTiCC target ID: {target_val!r}")


def _encode_object_ids(raw_ids: Sequence[Any]) -> np.ndarray:
    """Convert integer IDs to `int64`, or string IDs (ANTARES/ZTF/ELAsTiCC) to Unicode array safely."""
    try:
        return np.asarray([int(x) for x in raw_ids], dtype=np.int64)
    except (TypeError, ValueError):
        return np.asarray([str(x) for x in raw_ids], dtype="U64")


def pack_lsst_records_to_shard(records: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Pack a list of tokenized object dicts into a compact contiguous shard dictionary."""
    if not records:
        raise ValueError("Cannot pack empty records list")
    return {
        "obs_feats": np.stack([r["obs_feats"] for r in records], axis=0).astype(np.float16),
        "times": np.stack([r["times"] for r in records], axis=0).astype(np.float32),
        "bands": np.stack([r["bands"] for r in records], axis=0).astype(np.int8),
        "valid": np.stack([r["valid"] for r in records], axis=0).astype(np.bool_),
        "meta": np.stack([r["meta"] for r in records], axis=0).astype(np.float32),
        "band_stats": np.stack([r["band_stats"] for r in records], axis=0).astype(np.float32),
        "label": np.asarray([int(r["label"]) for r in records], dtype=np.int16),
        "true_target": np.asarray([int(r["true_target"]) for r in records], dtype=np.int16),
        "object_id": _encode_object_ids([r["object_id"] for r in records]),
        "ddf": np.asarray([bool(r.get("ddf", False)) for r in records], dtype=np.bool_),
        "is_lincc": np.asarray([bool(r.get("is_lincc", True)) for r in records], dtype=np.bool_),
    }


def save_lsst_shard(path: str | Path, shard: Dict[str, np.ndarray]) -> Path:
    """Atomically write a compressed `.npz` LSST shard."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **shard)
    tmp.replace(p)
    return p


def load_lsst_shard(path: str | Path) -> Dict[str, np.ndarray]:
    """Load an LSST `.npz` shard cleanly into memory."""
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def assert_no_ood_in_training_shard(shard: Dict[str, np.ndarray], split_name: str) -> None:
    """Fail-closed guard ensuring unseen Class-99 OOD objects NEVER enter train/val_select/val_cal."""
    if split_name in ("train", "val_select", "val_cal"):
        labs = np.asarray(shard["label"])
        targs = np.asarray(shard["true_target"])
        bad = (labs < 0) | np.isin(targs, list(OOD_TARGET_NAMES.keys()))
        if np.any(bad):
            raise ValueError(
                f"OOD FIREWALL VIOLATION: {int(bad.sum())} unseen Class-99 OOD objects found in '{split_name}' shard!"
            )
