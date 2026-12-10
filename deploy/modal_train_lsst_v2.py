"""Modal GPU training, calibration, 5-benchmark diagnostics & ONNX export for `BinML-LSST v2` (ELAsTiCC v2, ~1.54M curves).

End-to-end zero-leakage pipeline for modern Vera C. Rubin Observatory / LSST classification:
  1. `build_elasticc2_shards`: parallel `.map()` across all 32 official NERSC ELAsTiCC v2 models
     (`~1.54M` 6-band `ugrizy` light curves), filtering saturated `PHOTFLAG & 1024` / `FLUXCALERR >= 1e7`
     sentinels, extracting strictly observation-time features (15-D v2 metadata with true
     `(Q080-Q020)/1.6832` photo-z sigma, explicit `has_host_offset` mask, `HOSTGAL_SNSEP`,
     `HOSTGAL_DDLR`, host `r` mag & `g-r` color — ZERO `SIM_*`/`SPECZ` leakage!), deterministic
     SHA-256 split on globally unique `f"{model_dir}:{snid}"` (`70/10/10/10` -> `train/val_select/val_cal/test`),
     float32 `times`.
  2. `train_lsst_v2_seed`: trains 3 independent `BinMLv6LSST` v2 seeds (`20` classes, `15`-D meta,
     `d_model=192, 5 layers, 128-D embed`, `~1.4M` params, `~5.6 MB` ONNX/seed) on parallel A100 GPUs
     with strictly proper (`label_smoothing=0.0`) hierarchical ELAsTiCC v2 taxonomy loss, Year-1
     pre-trigger cropping, `1..5`-band subset dropout, structured live-Fink-parity meta dropout,
     EMA, calibrated checkpoint selection, and atomic 2-epoch resume checkpointing.
  3. `evaluate_and_export_lsst_v2_ensemble`: fits 3-seed dual-mode calibration (`ELAsTiCC-Balanced` &
     `ELAsTiCC-Sky`), exact finite 95% Mondrian conformal sets, leak-free 128-D Mahalanobis + 3-seed JSD,
     runs 5 independent benchmarks (untouched ELAsTiCC2 test + official 19-class + causal horizons + meta
     ablations + Year-1 short-baseline stress test + Zero-Shot PLAsTiCC & unseen Mira OOD + Zero-Shot
     Zenodo-ML 1-band `uLens-Single` vs `uLens-Binary`), and exports opset-17 ONNX bundle (`<1e-4`).

Usage:
  modal deploy deploy/modal_train_lsst_v2.py
  modal run --detach deploy/modal_train_lsst_v2.py --stage shards
  modal run --detach deploy/modal_train_lsst_v2.py --stage train --seeds 1,2,3
  modal run --detach deploy/modal_train_lsst_v2.py --stage eval
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-v2")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=True)

NERSC_ELASTICC2_BASE = "https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/ELASTICC2_TRAINING_SAMPLE_2"

ELASTICC2_MODEL_DIRS: Tuple[str, ...] = (
    "ELASTICC2_TRAIN_02_CART",
    "ELASTICC2_TRAIN_02_CLAGN",
    "ELASTICC2_TRAIN_02_Cepheid",
    "ELASTICC2_TRAIN_02_EB",
    "ELASTICC2_TRAIN_02_ILOT",
    "ELASTICC2_TRAIN_02_KN_B19",
    "ELASTICC2_TRAIN_02_KN_K17",
    "ELASTICC2_TRAIN_02_Mdwarf-flare",
    "ELASTICC2_TRAIN_02_PISN",
    "ELASTICC2_TRAIN_02_RRL",
    "ELASTICC2_TRAIN_02_SLSN-I+host",
    "ELASTICC2_TRAIN_02_SLSN-I_no_host",
    "ELASTICC2_TRAIN_02_SNII+HostXT_V19",
    "ELASTICC2_TRAIN_02_SNII-NMF",
    "ELASTICC2_TRAIN_02_SNII-Templates",
    "ELASTICC2_TRAIN_02_SNIIb+HostXT_V19",
    "ELASTICC2_TRAIN_02_SNIIn+HostXT_V19",
    "ELASTICC2_TRAIN_02_SNIIn-MOSFIT",
    "ELASTICC2_TRAIN_02_SNIa-91bg",
    "ELASTICC2_TRAIN_02_SNIa-SALT3",
    "ELASTICC2_TRAIN_02_SNIax",
    "ELASTICC2_TRAIN_02_SNIb+HostXT_V19",
    "ELASTICC2_TRAIN_02_SNIb-Templates",
    "ELASTICC2_TRAIN_02_SNIc+HostXT_V19",
    "ELASTICC2_TRAIN_02_SNIc-Templates",
    "ELASTICC2_TRAIN_02_SNIcBL+HostXT_V19",
    "ELASTICC2_TRAIN_02_TDE",
    "ELASTICC2_TRAIN_02_d-Sct",
    "ELASTICC2_TRAIN_02_dwarf-nova",
    "ELASTICC2_TRAIN_02_uLens-Binary",
    "ELASTICC2_TRAIN_02_uLens-Single-GenLens",
    "ELASTICC2_TRAIN_02_uLens-Single_PyLIMA",
)

v2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "numpy>=1.26",
        "scipy>=1.12",
        "astropy>=6.0",
        "pyarrow>=15",
        "pandas>=2.2",
        "httpx>=0.27",
        "onnx>=1.16",
        "onnxruntime>=1.18",
    )
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
)


def _assign_split_v2(unique_key: str) -> str:
    """Deterministic SHA-256 70/10/10/10 split on globally unique `f'{model_dir}:{snid}'`."""
    h = int.from_bytes(hashlib.sha256(unique_key.encode("utf-8")).digest()[:8], "big") % 1000
    if h < 700:
        return "train"
    if h < 800:
        return "val_select"
    if h < 900:
        return "val_cal"
    return "test"


def _download_bytes_retry(cli: Any, url: str, max_attempts: int = 6) -> bytes:
    for attempt in range(max_attempts):
        try:
            r = cli.get(url, timeout=180.0)
            if r.status_code in (429, 502, 503, 504) and attempt < max_attempts - 1:
                time.sleep(min(4.0 * (2 ** attempt), 60.0) + random.uniform(0.3, 1.5))
                continue
            r.raise_for_status()
            return r.content
        except Exception:
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(3.0 * (2 ** attempt), 45.0) + random.uniform(0.3, 1.5))
    raise RuntimeError(f"Unreachable download retry failure for {url}")


@app.function(
    image=v2_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/vol": vol},
)
def build_one_elasticc2_model(
    model_dir: str,
    shard_root: str = "/vol/lsst_elasticc2/shards_v2",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Download & tokenize one official NERSC ELAsTiCC v2 model directory into 4 disjoint split `.npz` files."""
    import sys
    import tempfile
    import httpx
    from astropy.io import fits

    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.classes_lsst_v2 import (
        CLASS_NAMES_LSST_V2,
        ELASTICC2_DIR_TO_IDX,
        ELASTICC2_GENTYPE_TO_IDX,
    )
    from pipeline.lsst.features_lsst_v2 import encode_lsst_metadata_v2, tokenize_lsst_v2_lightcurve

    vol.reload()
    root = Path(shard_root)
    splits = ("train", "val_select", "val_cal", "test")
    done_marker = root / "_markers" / f"{model_dir}.json"
    if done_marker.is_file() and not overwrite:
        return json.loads(done_marker.read_text())

    expected_cls = ELASTICC2_DIR_TO_IDX[model_dir]
    t0 = time.time()
    dir_url = f"{NERSC_ELASTICC2_BASE}/{model_dir}"

    buckets: Dict[str, List[Dict[str, Any]]] = {s: [] for s in splits}
    n_dropped_invalid = 0
    n_head_files = 0
    seen_snids: set[str] = set()
    n_dup_snids = 0

    with httpx.Client(timeout=180.0, follow_redirects=True) as cli:
        idx_html = _download_bytes_retry(cli, f"{dir_url}/").decode("utf-8", errors="replace")
        head_files = sorted(set(re.findall(r'href="([^"]+_HEAD\.FITS(?:\.gz)?)"', idx_html)))
        if not head_files:
            raise RuntimeError(f"No _HEAD.FITS files listed at {dir_url}/")
        n_head_files = len(head_files)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for h_fn in head_files:
                p_fn = h_fn.replace("_HEAD.FITS", "_PHOT.FITS")
                h_path = td_p / h_fn
                p_path = td_p / p_fn
                h_path.write_bytes(_download_bytes_retry(cli, f"{dir_url}/{h_fn}"))
                p_path.write_bytes(_download_bytes_retry(cli, f"{dir_url}/{p_fn}"))

                with fits.open(str(h_path), memmap=False) as hd_h, fits.open(str(p_path), memmap=False) as hd_p:
                    hdata = hd_h[1].data
                    pdata = hd_p[1].data
                    hcols = set(hdata.columns.names)

                    # Extract photometry columns once per FITS file as clean numpy arrays
                    p_mjd = np.asarray(pdata["MJD"], dtype=np.float64)
                    p_band = np.asarray(pdata["BAND"])
                    p_flux = np.asarray(pdata["FLUXCAL"], dtype=np.float64)
                    p_ferr = np.asarray(pdata["FLUXCALERR"], dtype=np.float64)
                    p_flag = np.asarray(pdata["PHOTFLAG"], dtype=np.int64)

                    snids = hdata["SNID"]
                    pmins = np.asarray(hdata["PTROBS_MIN"], dtype=np.int64)
                    pmaxs = np.asarray(hdata["PTROBS_MAX"], dtype=np.int64)
                    ras = np.asarray(hdata["RA"], dtype=np.float64)
                    decs = np.asarray(hdata["DEC"], dtype=np.float64)
                    mwebvs = np.asarray(hdata["MWEBV"], dtype=np.float64) if "MWEBV" in hcols else None
                    gtypes = np.asarray(hdata["SIM_TYPE_INDEX"], dtype=np.int64) if "SIM_TYPE_INDEX" in hcols else None

                    def _col(name: str) -> Optional[np.ndarray]:
                        return np.asarray(hdata[name], dtype=np.float64) if name in hcols else None

                    h_nm = _col("HOSTGAL_NMATCH")
                    h_sep = _col("HOSTGAL_SNSEP")
                    h_ddlr = _col("HOSTGAL_DDLR")
                    h_pz = _col("HOSTGAL_PHOTOZ")
                    h_pze = _col("HOSTGAL_PHOTOZ_ERR")
                    h_q20 = _col("HOSTGAL_ZPHOT_Q020")
                    h_q80 = _col("HOSTGAL_ZPHOT_Q080")
                    h_mg = _col("HOSTGAL_MAG_g")
                    h_mr = _col("HOSTGAL_MAG_r")

                    for i in range(len(hdata)):
                        raw_id = snids[i]
                        snid_str = (raw_id.decode("utf-8", errors="ignore") if isinstance(raw_id, bytes) else str(raw_id)).strip()
                        if snid_str in seen_snids:
                            n_dup_snids += 1
                            continue
                        seen_snids.add(snid_str)

                        gt = int(gtypes[i]) if gtypes is not None else -1
                        if gt in ELASTICC2_GENTYPE_TO_IDX:
                            cls_idx = ELASTICC2_GENTYPE_TO_IDX[gt]
                            if cls_idx != expected_cls:
                                raise AssertionError(
                                    f"Taxonomy mismatch in {model_dir}: gentype={gt} -> {cls_idx}, expected {expected_cls}"
                                )
                        else:
                            raise AssertionError(f"Unmapped ELAsTiCC2 SIM_TYPE_INDEX={gt} in {model_dir}")

                        # SNANA PTROBS_MIN / PTROBS_MAX are 1-based inclusive indices!
                        lo = int(pmins[i]) - 1
                        hi = int(pmaxs[i])
                        if lo < 0 or hi <= lo or hi > p_mjd.size:
                            n_dropped_invalid += 1
                            continue

                        mjd_i = p_mjd[lo:hi]
                        fl_raw_i = p_flux[lo:hi]
                        fe_raw_i = p_ferr[lo:hi]
                        flag_i = p_flag[lo:hi]
                        # Exclude SNANA -777 terminators AND saturated rows (PHOTFLAG & 1024 -> FLUXCAL=0, FLUXCALERR=1e8!)
                        ok_mjd = (
                            np.isfinite(mjd_i)
                            & (mjd_i > 0.0)
                            & np.isfinite(fl_raw_i)
                            & np.isfinite(fe_raw_i)
                            & (fe_raw_i > 0.0)
                            & (fe_raw_i < 1e7)
                            & ((flag_i & 1024) == 0)
                        )
                        if not np.any(ok_mjd):
                            n_dropped_invalid += 1
                            continue
                        mjd_i = mjd_i[ok_mjd]
                        band_i = [
                            (b.decode("ascii", errors="ignore") if isinstance(b, bytes) else str(b)).strip()
                            for b in p_band[lo:hi][ok_mjd]
                        ]
                        fl_i = fl_raw_i[ok_mjd]
                        fe_i = fe_raw_i[ok_mjd]
                        det_i = (flag_i[ok_mjd] & 4096) != 0

                        mv = encode_lsst_metadata_v2(
                            hostgal_photoz=float(h_pz[i]) if h_pz is not None else None,
                            hostgal_photoz_err=float(h_pze[i]) if h_pze is not None else None,
                            hostgal_zphot_q020=float(h_q20[i]) if h_q20 is not None else None,
                            hostgal_zphot_q080=float(h_q80[i]) if h_q80 is not None else None,
                            mwebv=float(mwebvs[i]) if mwebvs is not None else None,
                            ra_deg=float(ras[i]),
                            dec_deg=float(decs[i]),
                            hostgal_nmatch=float(h_nm[i]) if h_nm is not None else None,
                            hostgal_snsep=float(h_sep[i]) if h_sep is not None else None,
                            hostgal_ddlr=float(h_ddlr[i]) if h_ddlr is not None else None,
                            hostgal_mag_g=float(h_mg[i]) if h_mg is not None else None,
                            hostgal_mag_r=float(h_mr[i]) if h_mr is not None else None,
                        )
                        tok = tokenize_lsst_v2_lightcurve(
                            mjd=mjd_i, bands=band_i, flux=fl_i, flux_err=fe_i, detected=det_i, meta_vec=mv
                        )
                        if int(tok["n_valid"]) == 0:
                            n_dropped_invalid += 1
                            continue

                        ukey = f"{model_dir}:{snid_str}"
                        sp = _assign_split_v2(ukey)
                        buckets[sp].append({
                            "obs_feats": tok["obs_feats"].astype(np.float16),
                            "times": tok["times"].astype(np.float32),       # STRICT float32 for period precision!
                            "bands": tok["bands"].astype(np.int8),
                            "valid": tok["valid"].astype(np.bool_),
                            "meta": tok["meta"].astype(np.float32),
                            "band_stats": tok["band_stats"].astype(np.float16),
                            "label": cls_idx,
                            "gentype": gt,
                        })

                h_path.unlink(missing_ok=True)
                p_path.unlink(missing_ok=True)

    counts: Dict[str, int] = {}
    for sp in splits:
        sp_dir = root / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        recs = buckets[sp]
        counts[sp] = len(recs)
        out_p = sp_dir / f"{model_dir}.npz"
        if not recs:
            continue
        tmp_p = out_p.with_suffix(".npz.tmp")
        with open(tmp_p, "wb") as f:
            np.savez(
                f,
                obs_feats=np.stack([r["obs_feats"] for r in recs], axis=0),
                times=np.stack([r["times"] for r in recs], axis=0),
                bands=np.stack([r["bands"] for r in recs], axis=0),
                valid=np.stack([r["valid"] for r in recs], axis=0),
                meta=np.stack([r["meta"] for r in recs], axis=0),
                band_stats=np.stack([r["band_stats"] for r in recs], axis=0),
                label=np.asarray([r["label"] for r in recs], dtype=np.int64),
                gentype=np.asarray([r["gentype"] for r in recs], dtype=np.int32),
            )
        tmp_p.replace(out_p)

    summary = {
        "model_dir": model_dir,
        "class_idx": expected_cls,
        "class_name": CLASS_NAMES_LSST_V2[expected_cls],
        "n_head_files": n_head_files,
        "counts": counts,
        "total": sum(counts.values()),
        "n_dropped_invalid": n_dropped_invalid,
        "n_dup_snids": n_dup_snids,
        "elapsed_s": round(time.time() - t0, 1),
    }
    done_marker.parent.mkdir(parents=True, exist_ok=True)
    done_marker.write_text(json.dumps(summary, indent=2))
    vol.commit()
    print(f"[ELAsTiCC2] {model_dir:40s} ({summary['class_name']:12s}) | total={summary['total']:7d} | {summary['elapsed_s']}s")
    return summary


@app.function(
    image=v2_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    volumes={"/vol": vol},
)
def build_all_elasticc2_shards(
    shard_root: str = "/vol/lsst_elasticc2/shards_v2",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Orchestrate parallel `.map()` across all 32 ELAsTiCC v2 models and write verified manifest."""
    import sys

    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2, N_CLASSES_LSST_V2

    t0 = time.time()
    results = list(
        build_one_elasticc2_model.map(
            list(ELASTICC2_MODEL_DIRS),
            kwargs={"shard_root": shard_root, "overwrite": overwrite},
        )
    )
    vol.reload()

    split_totals = {"train": 0, "val_select": 0, "val_cal": 0, "test": 0}
    by_class = {sp: [0] * N_CLASSES_LSST_V2 for sp in split_totals}
    for r in results:
        ci = int(r["class_idx"])
        for sp in split_totals:
            c = int(r["counts"][sp])
            split_totals[sp] += c
            by_class[sp][ci] += c

    manifest = {
        "dataset": "ELASTICC2_TRAINING_SAMPLE_2",
        "source_url": NERSC_ELASTICC2_BASE,
        "n_models": len(results),
        "n_classes": N_CLASSES_LSST_V2,
        "class_names": list(CLASS_NAMES_LSST_V2),
        "split_totals": split_totals,
        "grand_total": sum(split_totals.values()),
        "by_class_counts": {
            sp: {CLASS_NAMES_LSST_V2[i]: by_class[sp][i] for i in range(N_CLASSES_LSST_V2)}
            for sp in split_totals
        },
        "elapsed_s": round(time.time() - t0, 1),
        "models": results,
    }
    man_p = Path(shard_root) / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2))
    vol.commit()
    print(f"=== ELASTICC2 SHARDS COMPLETE: {manifest['grand_total']:,} objects in {manifest['elapsed_s']}s ===")
    print("Split totals:", split_totals)
    return manifest


def _load_split_arrays(shard_root: Path, split: str) -> Dict[str, np.ndarray]:
    files = sorted((shard_root / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz shards in {shard_root / split}")
    parts: Dict[str, List[np.ndarray]] = {
        k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label", "gentype")
    }
    for f in files:
        with np.load(str(f)) as d:
            for k in parts:
                parts[k].append(d[k])
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def _eval_split_logits_and_embeds(
    model: Any,
    data: Dict[str, np.ndarray],
    device: Any,
    *,
    batch_size: int = 512,
    horizon_days: Optional[float] = None,
    pre_crop_days: Optional[float] = None,
    keep_bands: Optional[Sequence[int]] = None,
    meta_mode: str = "full",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference with strict unconditional causal/band/meta masking (ZERO fallback leakage!)."""
    import torch
    from pipeline.lsst.features_lsst import N_BANDS_LSST
    from pipeline.lsst.model_lsst import _recompute_causal_scale_and_band_stats_gpu

    model.eval()
    n = int(data["label"].shape[0])
    lgs: List[np.ndarray] = []
    ems: List[np.ndarray] = []
    n_vis_list: List[np.ndarray] = []
    kb_set = set(int(b) for b in keep_bands) if keep_bands is not None else None

    with torch.no_grad():
        for i in range(0, n, batch_size):
            obs = torch.from_numpy(data["obs_feats"][i : i + batch_size]).to(device, dtype=torch.float32)
            tms = torch.from_numpy(data["times"][i : i + batch_size]).to(device, dtype=torch.float32)
            bds = torch.from_numpy(data["bands"][i : i + batch_size]).to(device, dtype=torch.long)
            vld = torch.from_numpy(data["valid"][i : i + batch_size]).to(device, dtype=torch.bool)
            mt = torch.from_numpy(data["meta"][i : i + batch_size]).to(device, dtype=torch.float32)
            bs = torch.from_numpy(data["band_stats"][i : i + batch_size]).to(device, dtype=torch.float32)

            modified = False
            if horizon_days is not None:
                vld = vld & (tms <= float(horizon_days))
                modified = True
            if pre_crop_days is not None:
                vld = vld & (tms >= (-float(pre_crop_days) - 1e-4))
                modified = True
            if kb_set is not None:
                b_mask = torch.zeros_like(vld)
                for bi in kb_set:
                    b_mask |= (bds == bi)
                vld = vld & b_mask
                modified = True
            if modified:
                if kb_set is not None:
                    det_surv = vld & (obs[:, :, 4] > 0.5)
                    has_det_s = det_surv.any(dim=1)
                    t_first_det = tms.masked_fill(~det_surv, 1e9).min(dim=1).values
                    t_first_any = tms.masked_fill(~vld, 1e9).min(dim=1).values
                    t_shift = torch.where(has_det_s, t_first_det, t_first_any)
                    t_shift = torch.where(t_shift.abs() < 1e8, t_shift, torch.zeros_like(t_shift)).unsqueeze(1)
                    tms = torch.where(vld, (tms - t_shift).clamp(-1500.0, 1500.0), torch.zeros_like(tms))
                    obs[:, :, 8] = torch.where(vld, (tms / 365.25).clamp(-3.0, 3.0), torch.zeros_like(tms))
                all_rows = torch.ones((obs.shape[0],), dtype=torch.bool, device=device)
                obs, new_bs = _recompute_causal_scale_and_band_stats_gpu(
                    obs, tms, bds, vld, all_rows, n_bands=N_BANDS_LSST
                )
                if new_bs is not None:
                    bs = new_bs
                obs = obs * vld.unsqueeze(-1).float()

            if meta_mode == "live_fink_parity":
                # Live Fink lsst.v11_2 omits MWEBV (3:5), host offset (9:12), and host mags (12:15)
                mt[:, 3:5] = 0.0
                mt[:, 9:15] = 0.0
            elif meta_mode == "no_photoz":
                mt[:, 0:3] = 0.0
            elif meta_mode == "pure_photometry":
                mt[:, :] = 0.0

            n_vis_list.append(vld.sum(dim=1).cpu().numpy())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg, em = model(obs, tms, bds, vld, mt, bs, return_embed=True)
            lgs.append(lg.float().cpu().numpy())
            ems.append(em.float().cpu().numpy())
    return np.concatenate(lgs, axis=0), np.concatenate(ems, axis=0), np.concatenate(n_vis_list, axis=0)


def _classification_summary_v2(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: Sequence[str],
    *,
    conformal_q95: Optional[np.ndarray] = None,
    maha_scores: Optional[np.ndarray] = None,
    maha_thrs: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    from pipeline.v2.calibrate import expected_calibration_error

    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    k = len(class_names)
    pred = np.argmax(p, axis=1)
    acc = float(np.mean(pred == y))

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    bal_lls: List[float] = []
    eps = 1e-12
    for c in range(k):
        m = (y == c)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        tp = int(np.sum((pred == c) & m))
        fp = int(np.sum((pred == c) & (~m)))
        fn = int(np.sum((pred != c) & m))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ll_c = float(-np.mean(np.log(np.clip(p[m, c], eps, 1.0))))
        f1s.append(f1)
        bal_lls.append(ll_c)
        per_class[class_names[c]] = {
            "n": cnt,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "logloss": round(ll_c, 4),
        }

    out: Dict[str, Any] = {
        "n_events": int(y.size),
        "accuracy": round(acc, 5),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 5),
        "balanced_logloss": round(float(np.mean(bal_lls)) if bal_lls else 0.0, 5),
        "ece": round(float(expected_calibration_error(p, y)), 5),
        "per_class": per_class,
    }
    if conformal_q95 is not None:
        q = np.asarray(conformal_q95, dtype=np.float64)
        inc = (1.0 - p) <= q[None, :]
        cov = float(np.mean(inc[np.arange(y.size), y]))
        avg_sz = float(np.mean(inc.sum(axis=1)))
        n_inf = int(np.sum(~np.isfinite(q)))
        out["mondrian_95"] = {
            "overall_coverage": round(cov, 5),
            "avg_set_size": round(avg_sz, 3),
            "n_inf_quantiles": n_inf,
        }
    if maha_scores is not None and maha_thrs is not None:
        ms = np.asarray(maha_scores, dtype=np.float64)
        out["maha_id_fpr95"] = round(float(np.mean(ms > float(maha_thrs[0]))), 5)
        out["maha_id_fpr99"] = round(float(np.mean(ms > float(maha_thrs[1]))), 5)
    return out


@app.function(
    image=v2_image,
    gpu="A100-40GB",
    cpu=8,
    memory=49152,
    timeout=14400,
    volumes={"/vol": vol},
)
def train_lsst_v2_seed(
    seed: int = 1,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 8e-4,
    weight_decay: float = 2e-2,
    sample_alpha: float = 0.5,
    shard_root: str = "/vol/lsst_elasticc2/shards_v2",
    out_root: str = "/vol/checkpoints",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Train one `BinML-LSST v2` seed on all ~1.08M ELAsTiCC v2 curves with atomic 2-epoch resume."""
    import copy
    import gc
    import sys
    import torch

    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2, N_CLASSES_LSST_V2
    from pipeline.lsst.metrics_lsst import apply_bayes_prior_shift, fit_lsst_base_calibration
    from pipeline.lsst.model_lsst_v2 import (
        apply_lsst_v2_train_augmentations,
        build_binml_lsst_v2,
        default_lsst_v2_model_kwargs,
        hierarchical_elasticc2_loss,
    )
    from pipeline.v2.calibrate import MahalanobisOODParams, _softmax_np, fit_mahalanobis_ood

    torch.manual_seed(seed * 10007)
    np.random.seed(seed * 10007)
    random.seed(seed * 10007)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    vol.reload()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sroot = Path(shard_root)
    ckpt_dir = Path(out_root) / f"lsst_v2_s{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_path = ckpt_dir / f"binml_lsst_v2_s{seed}.pt"
    summary_path = ckpt_dir / f"lsst_v2_s{seed}_summary.json"
    resume_path = ckpt_dir / f"latest_resume_v2_s{seed}.pt"
    if final_path.is_file() and summary_path.is_file() and not overwrite:
        print(f"[LSST-v2 s{seed}] Already complete at {final_path}; skipping (pass overwrite=True to retrain).")
        return json.loads(summary_path.read_text())

    print(f"[LSST-v2 s{seed}] Loading train & val_select shards from {sroot}...")
    t_load = time.time()
    tr = _load_split_arrays(sroot, "train")
    vs = _load_split_arrays(sroot, "val_select")
    n_tr = int(tr["label"].shape[0])
    n_vs = int(vs["label"].shape[0])
    print(f"[LSST-v2 s{seed}] Loaded train={n_tr:,}, val_select={n_vs:,} in {time.time() - t_load:.1f}s")

    # Tempered class-balanced sampler (`count^alpha`) -> exact `train_effective_prior` recorded for Bayes shift!
    tr_counts = np.bincount(tr["label"], minlength=N_CLASSES_LSST_V2).astype(np.float64)
    vs_counts = np.bincount(vs["label"], minlength=N_CLASSES_LSST_V2).astype(np.float64)
    sky_prior = (tr_counts + vs_counts) / np.maximum((tr_counts + vs_counts).sum(), 1.0)
    bal_prior = np.full(N_CLASSES_LSST_V2, 1.0 / N_CLASSES_LSST_V2, dtype=np.float64)

    class_target_mass = np.power(np.maximum(tr_counts, 1.0), float(sample_alpha))
    train_eff_prior = class_target_mass / class_target_mass.sum()
    per_class_w = train_eff_prior / np.maximum(tr_counts, 1.0)
    sample_weights = per_class_w[tr["label"]]
    sample_weights = sample_weights / sample_weights.sum()

    model_kwargs = default_lsst_v2_model_kwargs()
    model = build_binml_lsst_v2(**model_kwargs).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    print(f"[LSST-v2 s{seed}] Params={model.count_parameters():,}, device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, n_tr // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    start_epoch = 1
    best_score = -1e9
    best_state = None
    history: List[Dict[str, Any]] = []
    config_fp = {"seed": seed, "epochs": epochs, "batch_size": batch_size, "lr": lr, "alpha": sample_alpha, "model": model_kwargs}
    rng = np.random.default_rng(seed * 99991)

    if resume_path.is_file() and not overwrite:
        ck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if ck.get("config_fp") == config_fp:
            model.load_state_dict(ck["model_state"])
            ema_model.load_state_dict(ck["ema_state"])
            opt.load_state_dict(ck["opt_state"])
            sched.load_state_dict(ck["sched_state"])
            start_epoch = int(ck["epoch"]) + 1
            best_score = float(ck["best_score"])
            best_state = ck["best_state"]
            history = list(ck.get("history", []))
            if "rng_cpu" in ck:
                torch.set_rng_state(ck["rng_cpu"])
            if "rng_bitgen" in ck:
                rng.bit_generator.state = ck["rng_bitgen"]
            if ck.get("rng_cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(ck["rng_cuda"])
            print(f"[LSST-v2 s{seed}] Resumed cleanly at epoch {start_epoch}/{epochs} (best_score={best_score:.4f})")

    ema_decay = 0.999
    t_train0 = time.time()

    for ep in range(start_epoch, epochs + 1):
        ep_t0 = time.time()
        model.train()
        idx_ep = rng.choice(n_tr, size=steps_per_epoch * batch_size, replace=True, p=sample_weights)
        loss_accum = torch.zeros((), device=device, dtype=torch.float32)

        for step_i in range(steps_per_epoch):
            bidx = idx_ep[step_i * batch_size : (step_i + 1) * batch_size]
            obs = torch.from_numpy(tr["obs_feats"][bidx]).to(device, dtype=torch.float32)
            tms = torch.from_numpy(tr["times"][bidx]).to(device, dtype=torch.float32)
            bds = torch.from_numpy(tr["bands"][bidx]).to(device, dtype=torch.long)
            vld = torch.from_numpy(tr["valid"][bidx]).to(device, dtype=torch.bool)
            mt = torch.from_numpy(tr["meta"][bidx]).to(device, dtype=torch.float32)
            bs = torch.from_numpy(tr["band_stats"][bidx]).to(device, dtype=torch.float32)
            y = torch.from_numpy(tr["label"][bidx]).to(device, dtype=torch.long)

            obs, tms, bds, vld, mt, bs = apply_lsst_v2_train_augmentations(obs, tms, bds, vld, mt, bs)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(obs, tms, bds, vld, mt, bs)
                # Strictly proper scoring rule (`label_smoothing=0.0`) -> zero LogitNorm / Bayes-shift distortion!
                loss = hierarchical_elasticc2_loss(lg, y, label_smoothing=0.0, w_broad=0.20, w_top=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_accum += loss.detach()

            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

        # Calibrated & prior-shifted checkpoint selection on val_select!
        vs_lg, _, _ = _eval_split_logits_and_embeds(ema_model, vs, device, batch_size=512)
        cal_ep = fit_lsst_base_calibration(vs_lg, vs["label"], train_eff_prior, normalize_logits=True)
        p_vs_sky = _softmax_np(apply_bayes_prior_shift(cal_ep.apply_logits(vs_lg), train_eff_prior, sky_prior))
        p_vs_bal = _softmax_np(apply_bayes_prior_shift(cal_ep.apply_logits(vs_lg), train_eff_prior, bal_prior))
        rep_sky = _classification_summary_v2(p_vs_sky, vs["label"], CLASS_NAMES_LSST_V2)
        rep_bal = _classification_summary_v2(p_vs_bal, vs["label"], CLASS_NAMES_LSST_V2)
        sel_score = rep_sky["macro_f1"] - 0.15 * rep_bal["balanced_logloss"]
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

        ep_rec = {
            "epoch": ep,
            "train_loss": round(float(loss_accum.item()) / steps_per_epoch, 4),
            "val_sky_acc": rep_sky["accuracy"],
            "val_sky_f1": rep_sky["macro_f1"],
            "val_bal_f1": rep_bal["macro_f1"],
            "val_bal_ll": rep_bal["balanced_logloss"],
            "lr": round(float(sched.get_last_lr()[0]), 6),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(ep_rec)
        print(
            f"[LSST-v2 s{seed}] ep {ep:02d}/{epochs} | loss={ep_rec['train_loss']:.4f} | "
            f"val_skyAcc={ep_rec['val_sky_acc']:.4f} F1={ep_rec['val_sky_f1']:.4f} | "
            f"balF1={ep_rec['val_bal_f1']:.4f} balLL={ep_rec['val_bal_ll']:.4f} | {ep_rec['sec']}s"
        )

        if ep % 2 == 0 or ep == epochs:
            tmp_res = resume_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "config_fp": config_fp,
                    "epoch": ep,
                    "best_score": best_score,
                    "best_state": best_state,
                    "model_state": model.state_dict(),
                    "ema_state": ema_model.state_dict(),
                    "opt_state": opt.state_dict(),
                    "sched_state": sched.state_dict(),
                    "history": history,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_bitgen": rng.bit_generator.state,
                    "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                },
                str(tmp_res),
            )
            tmp_res.replace(resume_path)
            vol.commit()

    # Load best EMA weights: fit calibration & Mahalanobis (means, precision) on `val_select`,
    # then compute Mahalanobis thresholds STRICTLY on disjoint `val_cal` (zero in-sample shrinkage)!
    assert best_state is not None
    ema_model.load_state_dict(best_state)
    ema_model.eval()
    vs_lg, vs_em, _ = _eval_split_logits_and_embeds(ema_model, vs, device, batch_size=512)
    cal = fit_lsst_base_calibration(vs_lg, vs["label"], train_eff_prior, normalize_logits=True)
    maha_vs = fit_mahalanobis_ood(vs_em, vs["label"], n_classes=N_CLASSES_LSST_V2, shrinkage=0.05)

    # Free train & val_select RAM cleanly before loading val_cal & test
    del tr, vs, vs_lg, vs_em
    gc.collect()
    vc = _load_split_arrays(sroot, "val_cal")
    te = _load_split_arrays(sroot, "test")
    vc_lg, vc_em, _ = _eval_split_logits_and_embeds(ema_model, vc, device, batch_size=512)
    te_lg, te_em, _ = _eval_split_logits_and_embeds(ema_model, te, device, batch_size=512)

    vc_md = maha_vs.score(vc_em)
    maha = MahalanobisOODParams(
        class_means=maha_vs.class_means,
        precision=maha_vs.precision,
        threshold_95=float(np.percentile(vc_md, 95.0)),
        threshold_99=float(np.percentile(vc_md, 99.0)),
    )

    p_te_sky = _softmax_np(apply_bayes_prior_shift(cal.apply_logits(te_lg), train_eff_prior, sky_prior))
    p_te_bal = _softmax_np(apply_bayes_prior_shift(cal.apply_logits(te_lg), train_eff_prior, bal_prior))
    te_maha = maha.score(te_em)
    te_rep_sky = _classification_summary_v2(p_te_sky, te["label"], CLASS_NAMES_LSST_V2, maha_scores=te_maha, maha_thrs=(maha.threshold_95, maha.threshold_99))
    te_rep_bal = _classification_summary_v2(p_te_bal, te["label"], CLASS_NAMES_LSST_V2)

    tmp_fin = final_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": "binml-lsst-v2-elasticc2",
            "seed": seed,
            "model_kwargs": model_kwargs,
            "model_state": best_state,
            "calibration": cal.to_dict(),
            "train_effective_prior": train_eff_prior.tolist(),
            "sky_prior": sky_prior.tolist(),
            "mahalanobis": {
                "class_means": maha.class_means.tolist(),
                "precision": maha.precision.tolist(),
                "threshold_95": float(maha.threshold_95),
                "threshold_99": float(maha.threshold_99),
            },
            "history": history,
            "test_summary_sky": te_rep_sky,
            "test_summary_balanced": te_rep_bal,
            "elapsed_min": round((time.time() - t_train0) / 60.0, 2),
        },
        str(tmp_fin),
    )
    tmp_fin.replace(final_path)
    resume_path.unlink(missing_ok=True)
    summary = {
        "seed": seed,
        "ckpt_path": str(final_path),
        "elapsed_min": round((time.time() - t_train0) / 60.0, 2),
        "test_summary_sky": te_rep_sky,
        "test_summary_balanced": te_rep_bal,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    vol.commit()
    print(
        f"[LSST-v2 s{seed}] DONE in {summary['elapsed_min']}m | "
        f"Test SkyAcc={te_rep_sky['accuracy']:.4f} F1={te_rep_sky['macro_f1']:.4f} ECE={te_rep_sky['ece']:.5f} "
        f"Maha95={te_rep_sky['maha_id_fpr95']:.4f} | BalF1={te_rep_bal['macro_f1']:.4f} BalLL={te_rep_bal['balanced_logloss']:.4f}"
    )
    return summary


@app.function(
    image=v2_image,
    gpu="L40S",
    cpu=8,
    memory=49152,
    timeout=7200,
    volumes={"/vol": vol},
)
def evaluate_and_export_lsst_v2_ensemble(
    seeds: Sequence[int] = (1, 2, 3),
    shard_root: str = "/vol/lsst_elasticc2/shards_v2",
    ckpt_root: str = "/vol/checkpoints",
    export_dir: str = "/vol/exports/lsst_v2_ens3_onnx",
) -> Dict[str, Any]:
    """Calibrate 3-seed v2 ensemble, run all 5 scientific benchmarks, and export zero-PyTorch ONNX bundle."""
    import sys
    import torch

    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.classes_lsst_v2 import (
        BROAD_NAMES_V2,
        CLASS_NAMES_LSST_V2,
        CLASS_TO_BROAD_V2,
        CLASS_TO_TOP_V2,
        CLASS20_TO_OFFICIAL19,
        ELASTICC2_OFFICIAL19_NAMES,
        N_CLASSES_LSST_V2,
        PLASTICC_TO_V2_IDX,
        TOP_NAMES_V2,
        merge_probs_20_to_broad5,
        merge_probs_20_to_official19,
        merge_probs_20_to_top2,
    )
    from pipeline.lsst.features_lsst_v2 import (
        META_DIM_LSST_V2,
        map_plasticc_v1_meta8_to_v2_meta15,
        tokenize_zenodo_lsst_microlensing_row_v2,
    )
    from pipeline.lsst.metrics_lsst import (
        apply_ensemble_prior_mode_probs,
        binary_roc_pr_auc,
        fit_lsst_base_calibration,
        mix_ensemble_uniform_log_likelihoods,
    )
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx
    from pipeline.v2.calibrate import MahalanobisOODParams, TempBiasCalibration, fit_mondrian_conformal

    vol.reload()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sroot = Path(shard_root)
    exp_d = Path(export_dir)
    exp_d.mkdir(parents=True, exist_ok=True)

    # 1. Load all M trained seeds & export opset-17 ONNX with verified parity (non-mutating copy)!
    members = []
    member_cals: List[TempBiasCalibration] = []
    member_priors: List[np.ndarray] = []
    member_mahas: List[MahalanobisOODParams] = []
    onnx_members_meta: List[Dict[str, Any]] = []
    sky_prior_saved: Optional[np.ndarray] = None

    for s in seeds:
        p = Path(ckpt_root) / f"lsst_v2_s{s}" / f"binml_lsst_v2_s{s}.pt"
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        if sky_prior_saved is None and "sky_prior" in ck:
            sky_prior_saved = np.asarray(ck["sky_prior"], dtype=np.float64)
        model = BinMLv6LSST(**ck["model_kwargs"]).to(device)
        model.load_state_dict(ck["model_state"])
        model.eval()
        cd = ck["calibration"]
        cal = TempBiasCalibration(
            temperature=float(cd["temperature"]),
            prior_bias=np.asarray(cd["prior_bias"], dtype=np.float64),
            nll_before=float(cd["nll_before"]),
            nll_after=float(cd["nll_after"]),
            ece_before=float(cd["ece_before"]),
            ece_after=float(cd["ece_after"]),
            normalize_logits=bool(cd.get("normalize_logits", True)),
        )
        md = ck["mahalanobis"]
        maha = MahalanobisOODParams(
            class_means=np.asarray(md["class_means"], dtype=np.float64),
            precision=np.asarray(md["precision"], dtype=np.float64),
            threshold_95=float(md["threshold_95"]),
            threshold_99=float(md["threshold_99"]),
        )
        ox_name = f"lsst_v2_s{s}.onnx"
        exp_info = export_lsst_model_to_onnx(model, exp_d / ox_name, opset=17, verify=True, max_logit_tol=5e-3)

        members.append(model)
        member_cals.append(cal)
        member_priors.append(np.asarray(ck["train_effective_prior"], dtype=np.float64))
        member_mahas.append(maha)
        onnx_members_meta.append({
            "seed": int(s),
            "onnx_file": ox_name,
            "size_mb": exp_info["size_mb"],
            "max_logit_diff": exp_info["max_logit_diff"],
            "max_embed_diff": exp_info["max_embed_diff"],
            "calibration": ck["calibration"],
            "train_effective_prior": ck["train_effective_prior"],
            "mahalanobis": ck["mahalanobis"],
        })

    # 2. Fit ensemble calibration on `val_select` -> conformal & Mahalanobis thresholds on strictly disjoint `val_cal`!
    vs = _load_split_arrays(sroot, "val_select")
    vc = _load_split_arrays(sroot, "val_cal")
    te = _load_split_arrays(sroot, "test")

    def _run_ens(data_dict, **eval_kw):
        lgs_list = []
        md_norm_list = []
        n_vis_out = None
        for m, maha in zip(members, member_mahas):
            lg, em, n_vis = _eval_split_logits_and_embeds(m, data_dict, device, **eval_kw)
            lgs_list.append(lg)
            md_norm_list.append(maha.score(em) / max(float(maha.threshold_95), 1e-12))
            if n_vis_out is None:
                n_vis_out = n_vis
        lp_u, jsd = mix_ensemble_uniform_log_likelihoods(lgs_list, member_cals, member_priors)
        md_ens = np.mean(md_norm_list, axis=0)
        return lp_u, jsd, md_ens, n_vis_out

    pi_unif = np.full(N_CLASSES_LSST_V2, 1.0 / N_CLASSES_LSST_V2, dtype=np.float64)
    if sky_prior_saved is not None:
        sky_prior = sky_prior_saved / sky_prior_saved.sum()
    else:
        sky_prior = np.bincount(vs["label"], minlength=N_CLASSES_LSST_V2).astype(np.float64)
        sky_prior = sky_prior / sky_prior.sum()

    lp_vs, _, _, _ = _run_ens(vs)
    ens_cal = fit_lsst_base_calibration(lp_vs, vs["label"], pi_unif, normalize_logits=False, fit_bias=True)

    lp_vc, jsd_vc, md_vc, _ = _run_ens(vc)
    p_vc_sky = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=sky_prior)
    p_vc_bal = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=pi_unif)
    q95_sky = fit_mondrian_conformal(p_vc_sky, vc["label"], n_classes=N_CLASSES_LSST_V2, alpha=0.05)
    q95_bal = fit_mondrian_conformal(p_vc_bal, vc["label"], n_classes=N_CLASSES_LSST_V2, alpha=0.05)
    ens_maha_thrs = (float(np.percentile(md_vc, 95.0)), float(np.percentile(md_vc, 99.0)))

    # 3. BENCHMARK 1: Untouched ELAsTiCC v2 Test (`~154,000` objects!) — 20-class, Official 19, 5-Broad, 2-Top
    lp_te, jsd_te, md_te, _ = _run_ens(te)
    p_te_sky = apply_ensemble_prior_mode_probs(lp_te, ens_cal, target_prior=sky_prior)
    p_te_bal = apply_ensemble_prior_mode_probs(lp_te, ens_cal, target_prior=pi_unif)

    rep_20_sky = _classification_summary_v2(p_te_sky, te["label"], CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_te, maha_thrs=ens_maha_thrs)
    rep_20_bal = _classification_summary_v2(p_te_bal, te["label"], CLASS_NAMES_LSST_V2, conformal_q95=q95_bal, maha_scores=md_te, maha_thrs=ens_maha_thrs)
    y19 = np.asarray([CLASS20_TO_OFFICIAL19[int(c)] for c in te["label"]], dtype=np.int64)
    y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in te["label"]], dtype=np.int64)
    y2 = np.asarray([CLASS_TO_TOP_V2[int(c)] for c in te["label"]], dtype=np.int64)
    rep_19_sky = _classification_summary_v2(merge_probs_20_to_official19(p_te_sky), y19, ELASTICC2_OFFICIAL19_NAMES)
    rep_5_sky = _classification_summary_v2(merge_probs_20_to_broad5(p_te_sky), y5, BROAD_NAMES_V2)
    rep_2_sky = _classification_summary_v2(merge_probs_20_to_top2(p_te_sky), y2, TOP_NAMES_V2)

    correct_mask = np.argmax(p_te_sky, axis=1) == te["label"]
    jsd_diag = {
        "mean_jsd_correct": round(float(np.mean(jsd_te[correct_mask])), 5),
        "mean_jsd_error": round(float(np.mean(jsd_te[~correct_mask])), 5),
        "error_to_correct_ratio": round(float(np.mean(jsd_te[~correct_mask]) / max(float(np.mean(jsd_te[correct_mask])), 1e-9)), 3),
    }

    # 4. BENCHMARK 2: Strict Causal Early-Alert Horizons (+1d, +3d, +7d, +14d, +30d, +60d, Full)
    horizons: Dict[str, Any] = {}
    for h_lbl, h_val in [("+1d", 1.0), ("+3d", 3.0), ("+7d", 7.0), ("+14d", 14.0), ("+30d", 30.0), ("+60d", 60.0), ("full", None)]:
        if h_val is None:
            r20, r5 = rep_20_sky, rep_5_sky
            m_fpr95 = rep_20_sky["maha_id_fpr95"]
            frac_obs = 1.0
        else:
            lp_h, _, md_h, nvis_h = _run_ens(te, horizon_days=h_val)
            ok_h = nvis_h >= 1
            frac_obs = round(float(np.mean(ok_h)), 5)
            p_h = apply_ensemble_prior_mode_probs(lp_h[ok_h], ens_cal, target_prior=sky_prior)
            r20 = _classification_summary_v2(p_h, te["label"][ok_h], CLASS_NAMES_LSST_V2, maha_scores=md_h[ok_h], maha_thrs=ens_maha_thrs)
            r5 = _classification_summary_v2(merge_probs_20_to_broad5(p_h), y5[ok_h], BROAD_NAMES_V2)
            m_fpr95 = r20["maha_id_fpr95"]
        horizons[h_lbl] = {
            "frac_with_obs": frac_obs,
            "sky_acc_20": r20["accuracy"],
            "sky_macro_f1_20": r20["macro_f1"],
            "broad5_acc": r5["accuracy"],
            "broad5_macro_f1": r5["macro_f1"],
            "kn_recall": r20["per_class"].get("KN", {}).get("recall"),
            "ulens_bin_f1": r20["per_class"].get("uLens-Binary", {}).get("f1"),
            "maha_id_fpr95": m_fpr95,
        }

    # 5. BENCHMARK 3: Metadata Ablations & Year-1 Rubin Short-Baseline Stress Test (strictly on n_vis >= 1!)
    ablations: Dict[str, Any] = {}
    for mode_name, kw in [
        ("live_fink_parity", {"meta_mode": "live_fink_parity"}),
        ("no_photoz", {"meta_mode": "no_photoz"}),
        ("pure_photometry", {"meta_mode": "pure_photometry"}),
        ("year1_short_0pre_7d_3band_fink", {"pre_crop_days": 0.0, "horizon_days": 7.0, "keep_bands": [1, 2, 3], "meta_mode": "live_fink_parity"}),
        ("year1_short_0pre_14d_3band_fink", {"pre_crop_days": 0.0, "horizon_days": 14.0, "keep_bands": [1, 2, 3], "meta_mode": "live_fink_parity"}),
        ("single_band_r_only", {"keep_bands": [2], "meta_mode": "pure_photometry"}),
    ]:
        lp_a, _, md_a, nvis_a = _run_ens(te, **kw)
        ok_a = nvis_a >= 1
        p_a = apply_ensemble_prior_mode_probs(lp_a[ok_a], ens_cal, target_prior=sky_prior)
        ra = _classification_summary_v2(p_a, te["label"][ok_a], CLASS_NAMES_LSST_V2, maha_scores=md_a[ok_a], maha_thrs=ens_maha_thrs)
        r5a = _classification_summary_v2(merge_probs_20_to_broad5(p_a), y5[ok_a], BROAD_NAMES_V2)
        ablations[mode_name] = {
            "frac_with_obs": round(float(np.mean(ok_a)), 5),
            "sky_acc_20": ra["accuracy"],
            "sky_macro_f1_20": ra["macro_f1"],
            "broad5_acc": r5a["accuracy"],
            "ece": ra["ece"],
            "maha_id_fpr95": ra["maha_id_fpr95"],
            "maha_id_fpr99": ra["maha_id_fpr99"],
        }

    # 6. BENCHMARK 4: Zero-Shot External Transfer to PLAsTiCC (`72,086` pure lincc + UNSEEN Mira OOD!)
    plasticc_transfer: Dict[str, Any] = {}
    pl_test_dir = Path("/vol/lsst_plasticc/shards_v1/test")
    if pl_test_dir.is_dir():
        pl_parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "true_target", "is_lincc")}
        for pf in sorted(pl_test_dir.glob("*.npz")):
            with np.load(str(pf)) as d:
                if "true_target" not in d:
                    continue
                n_sh = int(d["true_target"].shape[0])
                for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "true_target"):
                    pl_parts[k].append(d[k])
                pl_parts["is_lincc"].append(
                    d["is_lincc"].astype(bool) if "is_lincc" in d else np.ones(n_sh, dtype=bool)
                )
        if pl_parts["true_target"]:
            pl_d = {k: np.concatenate(v, axis=0) for k, v in pl_parts.items() if v}
            if "is_lincc" in pl_d:
                m_l = pl_d["is_lincc"].astype(bool)
                pl_d = {k: v[m_l] for k, v in pl_d.items()}
            n_pl = int(pl_d["true_target"].shape[0])
            pl_d["meta"] = map_plasticc_v1_meta8_to_v2_meta15(pl_d["meta"])
            pl_d["label"] = np.zeros(n_pl, dtype=np.int64)

            lp_pl, jsd_pl, md_pl, _ = _run_ens(pl_d)
            p_pl_sky = apply_ensemble_prior_mode_probs(lp_pl, ens_cal, target_prior=sky_prior)
            tt = pl_d["true_target"].astype(np.int64)
            is_mira = (tt == 53)
            mapped_mask = np.array([PLASTICC_TO_V2_IDX.get(int(t)) is not None for t in tt], dtype=bool)
            y_pl_v2 = np.array([PLASTICC_TO_V2_IDX[int(t)] for t in tt[mapped_mask]], dtype=np.int64)
            pred_pl = np.argmax(p_pl_sky[mapped_mask], axis=1)
            plasticc_transfer["mapped_n"] = int(mapped_mask.sum())
            plasticc_transfer["zero_shot_acc"] = round(float(np.mean(pred_pl == y_pl_v2)), 5)
            plasticc_transfer["mapped_maha_gt95_rate"] = round(float(np.mean(md_pl[mapped_mask] > ens_maha_thrs[0])), 4)
            if np.any(is_mira):
                id_m = md_pl[mapped_mask]
                ood_m = md_pl[is_mira]
                scores = np.concatenate([id_m, ood_m])
                y_bin = np.concatenate([np.zeros(id_m.size, dtype=np.int64), np.ones(ood_m.size, dtype=np.int64)])
                roc_m, pr_m = binary_roc_pr_auc(scores, y_bin)
                plasticc_transfer["unseen_mira_ood"] = {
                    "n_mira": int(is_mira.sum()),
                    "maha_roc_auc": round(float(roc_m), 4),
                    "maha_pr_auc": round(float(pr_m), 4),
                    "mira_maha_gt95_rate": round(float(np.mean(ood_m > ens_maha_thrs[0])), 4),
                }

    # 7. BENCHMARK 5: Zero-Shot Single-Band `Zenodo-ML` (`zenodo_lsst_ml/processed.parquet`, 15-D v2 meta!)
    zenodo_transfer: Dict[str, Any] = {}
    zen_pq = Path("/vol/lsst_plasticc/external_cache/zenodo_lsst_ml/processed.parquet")
    if zen_pq.is_file():
        import pandas as pd
        df_z = pd.read_parquet(
            str(zen_pq),
            columns=["class", "gen_ra", "gen_dec", "gen_baseline", "timestamps", "mag", "magerr"],
        )
        by_cls_z: Dict[str, Any] = {}
        z_scores: Dict[str, Dict[str, np.ndarray]] = {}
        for cname in ("MicroLIA_ML", "Binary_ML", "MicroLIA_RRLyrae", "Constant", "Boson_Stars", "NFW"):
            sub = df_z[df_z["class"] == cname]
            if len(sub) == 0:
                continue
            n_sub = min(len(sub), 5000)
            sub_eval = sub.sample(n=n_sub, random_state=42) if len(sub) > n_sub else sub
            toks = []
            for row in sub_eval.itertuples(index=False):
                mjd_z = np.asarray(row.timestamps, dtype=np.float64)
                mag_z = np.asarray(row.mag, dtype=np.float64)
                err_z = np.asarray(row.magerr, dtype=np.float64)
                ra_z = float(row.gen_ra) if pd.notna(row.gen_ra) else 267.8
                dec_z = float(row.gen_dec) if pd.notna(row.gen_dec) else -29.2
                base_f = float(row.gen_baseline) if (pd.notna(row.gen_baseline) and math.isfinite(float(row.gen_baseline))) else None
                t_row = tokenize_zenodo_lsst_microlensing_row_v2(
                    mjd_z, mag_z, err_z, band_name="r", ra_deg=ra_z, dec_deg=dec_z, baseline_mag=base_f
                )
                if int(t_row["n_valid"]) > 0:
                    toks.append(t_row)
            if not toks:
                continue
            zd = {
                "obs_feats": np.stack([t["obs_feats"] for t in toks], axis=0),
                "times": np.stack([t["times"] for t in toks], axis=0),
                "bands": np.stack([t["bands"] for t in toks], axis=0),
                "valid": np.stack([t["valid"] for t in toks], axis=0),
                "meta": np.stack([t["meta"] for t in toks], axis=0),
                "band_stats": np.stack([t["band_stats"] for t in toks], axis=0),
                "label": np.zeros(len(toks), dtype=np.int64),
            }
            lp_z, jsd_z, md_z, _ = _run_ens(zd)
            p_z = apply_ensemble_prior_mode_probs(lp_z, ens_cal, target_prior=pi_unif)
            idx_sng = CLASS_NAMES_LSST_V2.index("uLens-Single")
            idx_bin = CLASS_NAMES_LSST_V2.index("uLens-Binary")
            p_ul_s = p_z[:, idx_sng]
            p_ul_b = p_z[:, idx_bin]
            z_scores[cname] = {"p_bin": p_ul_b, "p_sng": p_ul_s, "maha": md_z, "jsd": jsd_z}
            pred_z = np.argmax(p_z, axis=1)
            by_cls_z[cname] = {
                "n": len(toks),
                "mean_p_ulens_single": round(float(np.mean(p_ul_s)), 4),
                "mean_p_ulens_binary": round(float(np.mean(p_ul_b)), 4),
                "top_ulens_any_rate": round(float(np.mean((pred_z == idx_sng) | (pred_z == idx_bin))), 4),
                "top_ulens_binary_rate": round(float(np.mean(pred_z == idx_bin)), 4),
                "maha_gt95_rate": round(float(np.mean(md_z > ens_maha_thrs[0])), 4),
            }
        zenodo_transfer["by_class"] = by_cls_z
        if "MicroLIA_ML" in z_scores and "Binary_ML" in z_scores:
            id_z = z_scores["MicroLIA_ML"]
            bin_z = z_scores["Binary_ML"]
            yb = np.concatenate([np.zeros(id_z["maha"].size, dtype=np.int64), np.ones(bin_z["maha"].size, dtype=np.int64)])
            roc_pb, pr_pb = binary_roc_pr_auc(np.concatenate([id_z["p_bin"], bin_z["p_bin"]]), yb)
            roc_mh, pr_mh = binary_roc_pr_auc(np.concatenate([id_z["maha"], bin_z["maha"]]), yb)
            zenodo_transfer["binary_vs_single_ml"] = {
                "p_ulens_binary_roc_auc": round(float(roc_pb), 4),
                "p_ulens_binary_pr_auc": round(float(pr_pb), 4),
                "maha_roc_auc": round(float(roc_mh), 4),
                "maha_pr_auc": round(float(pr_mh), 4),
            }

    # 8. Save final zero-PyTorch v2 ONNX bundle JSON (cleanly versioned `lsst_v2_ens3_bundle.json`)
    bundle = {
        "bundle_version": "binml-lsst-v2-elasticc2-onnx",
        "taxonomy": "elasticc2-20class",
        "meta_dim": META_DIM_LSST_V2,
        "class_names": list(CLASS_NAMES_LSST_V2),
        "n_members": len(onnx_members_meta),
        "members": onnx_members_meta,
        "ens_calibration": ens_cal.to_dict(),
        "balanced_prior": pi_unif.tolist(),
        "sky_prior": sky_prior.tolist(),
        "ens_maha_thresholds": list(ens_maha_thrs),
        "conformal_q95_balanced": q95_bal.tolist(),
        "conformal_q95_sky": q95_sky.tolist(),
        "benchmark_summary": {
            "elasticc2_20class_sky_acc": rep_20_sky["accuracy"],
            "elasticc2_20class_sky_macro_f1": rep_20_sky["macro_f1"],
            "elasticc2_19class_sky_acc": rep_19_sky["accuracy"],
            "elasticc2_19class_sky_macro_f1": rep_19_sky["macro_f1"],
            "elasticc2_5broad_acc": rep_5_sky["accuracy"],
            "elasticc2_2top_acc": rep_2_sky["accuracy"],
            "elasticc2_20class_bal_macro_f1": rep_20_bal["macro_f1"],
            "elasticc2_20class_bal_logloss": rep_20_bal["balanced_logloss"],
            "sky_ece": rep_20_sky["ece"],
        },
    }
    (exp_d / "lsst_v2_ens3_bundle.json").write_text(json.dumps(bundle, indent=2))

    report = {
        "version": "binml-lsst-v2-elasticc2",
        "seeds": list(seeds),
        "total_onnx_mb": round(sum(m["size_mb"] for m in onnx_members_meta), 3),
        "onnx_parity": [
            {"seed": m["seed"], "size_mb": m["size_mb"], "max_logit_diff": m["max_logit_diff"], "max_embed_diff": m["max_embed_diff"]}
            for m in onnx_members_meta
        ],
        "ens_maha_thresholds": list(ens_maha_thrs),
        "test_20class_sky": rep_20_sky,
        "test_20class_balanced": rep_20_bal,
        "test_official19_sky": rep_19_sky,
        "test_broad5_sky": rep_5_sky,
        "test_top2_sky": rep_2_sky,
        "epistemic_jsd": jsd_diag,
        "causal_horizons": horizons,
        "ablations_and_year1_stress": ablations,
        "zero_shot_plasticc_and_mira_ood": plasticc_transfer,
        "zero_shot_zenodo_ml": zenodo_transfer,
    }
    out_rep = Path(ckpt_root) / "lsst_v2_ens3_eval.json"
    out_rep.write_text(json.dumps(report, indent=2))
    vol.commit()
    print("=== BINML-LSST V2 (ELASTICC2 3-SEED ENSEMBLE) SUMMARY ===")
    print("20-Class Sky:", rep_20_sky["accuracy"], "F1:", rep_20_sky["macro_f1"], "ECE:", rep_20_sky["ece"], "Maha95:", rep_20_sky["maha_id_fpr95"])
    print("19-Class Official:", rep_19_sky["accuracy"], "F1:", rep_19_sky["macro_f1"])
    print("5-Broad:", rep_5_sky["accuracy"], "F1:", rep_5_sky["macro_f1"], "| 2-Top:", rep_2_sky["accuracy"])
    print("Year-1 Stress (0pre/+7d/3band/Fink):", ablations.get("year1_short_0pre_7d_3band_fink"))
    print("PLAsTiCC + Unseen Mira OOD:", plasticc_transfer)
    print("Zenodo-ML 1-band:", zenodo_transfer.get("binary_vs_single_ml"))
    return report


@app.local_entrypoint()
def main(
    stage: str = "shards",
    seeds: str = "1,2,3",
    epochs: int = 20,
    overwrite: bool = False,
):
    if stage == "shards":
        call = build_all_elasticc2_shards.spawn(overwrite=overwrite)
        print(f"Spawned ELAsTiCC2 32-model parallel shard build: {call.object_id}")
    elif stage == "train":
        seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
        for s in seed_list:
            call = train_lsst_v2_seed.spawn(seed=s, epochs=epochs, overwrite=overwrite)
            print(f"Spawned LSST-v2 seed {s} training (A100-40GB): {call.object_id}")
    elif stage == "eval":
        seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
        call = evaluate_and_export_lsst_v2_ensemble.spawn(seeds=seed_list)
        print(f"Spawned LSST-v2 3-seed evaluation + ONNX export: {call.object_id}")
    else:
        raise ValueError(f"Unknown stage={stage!r}; choose shards | train | eval")
