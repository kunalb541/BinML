#!/usr/bin/env python3
"""Zero-Shot External Simulator Transfer Audit: BinML v2.2 (Single & Multi-Seed Ensemble) on RGES-PIT GULLS / RMDC26.

Tests `BinML v2.2` (`BinMLv6`, 10-class, 9-channel) strictly ZERO-SHOT on the independent
community microlensing simulation RGES-PIT RMDC26 (GULLS; pinned Hugging Face revision
`a338d5bab441b5caf551d2fea9469aadfdc81ec1`) — different simulator, stellar crowding, noise model,
and real 6-season GBTDS pause schedules!

Two-stage reproducible workflow:
  1. Fetch & bin strictly pinned GULLS events once via DuckDB/httpfs (`--fetch-cache`):
     - Contiguous blocks for `RMDC26_1S1L_ML`, `RMDC26_1S2L_ML`, `RMDC26_2S2L_ML` matching
       `validation/gulls_transfer.py` (`peak_amp >= 0.1 mag`, `tE in [1.0, 300.0] d`, dense seasons).
     - Dedicated `RMDC26_1S1L_SUBDAY` block (`peak_amp >= 0.1 mag`, `tE in [0.05, 1.0] d`) testing
       `BinML v2.2`'s brand-new `FFP` class zero-shot where `BinML v1` had no support!
     - Exact 9-channel `bin_band_v6` binning using measured `(flux_uJy, flux_err_uJy)` and per-band
       empirical off-event baselines (`|bjd - t0| > 5 * tE`).
  2. Score any single checkpoint OR multi-seed calibrated ensemble offline (`--score-cache`):
     - 10-class argmax distribution per RMDC26 group (`1S1L`, `1S1L [tE>=1.5d]`, `1S1L_subday`, `1S2L`, `2S2L`).
     - Exact tie-aware `1S2L vs 1S1L` and `2S2L vs 1S1L` ROC-AUC, PR-AUC, and Recall @ `1S1L` FPR `{1%, 5%, 10%}`.
     - Threshold-sweep `1S1L -> NonPSPL` FA rate vs `1S2L` / `2S2L` recall (including v1 threshold `0.9042`).
     - 95% Mondrian Conformal coverage, 128-D Mahalanobis OOD sim-to-sim distance shift, and
       multi-seed epistemic Jensen-Shannon divergence.
     - Publication-grade 4-panel comparison figure (`gulls_zero_shot_v22.png`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.v2.classes_v2 import BAND_BINS_V6, CLASS_NAMES_V2, IN_CH_V6, N_CLASSES_V2
from pipeline.v2.generators_v2 import ROMAN_BANDS_V22, WINDOW_DAYS_V2, bin_band_v6

REVISION = "a338d5bab441b5caf551d2fea9469aadfdc81ec1"
BASE_URL = f"https://huggingface.co/datasets/RGES-PIT/MachineLearning/resolve/{REVISION}/"
OBS_URL = BASE_URL + "RMDC26_ML_Data_obs.parquet"
EPOCH_URL = BASE_URL + "RMDC26_ML_Data_epoch.parquet"
META_URL = BASE_URL + "RMDC26_ML_Data_meta.parquet"
SEASON_GAP_D = 5.0
DENSE_MIN_F146 = 1000
MAG_ERR_COEFF = 2.5 / math.log(10.0)  # 1.0857362047581294
EXPECTED_PER_BIN = {
    b: (WINDOW_DAYS_V2 / BAND_BINS_V6[b]) / (ROMAN_BANDS_V22[b].cadence_minutes / 1440.0)
    for b in ("F146", "F087", "F213")
}
SWEEP_THRS = (0.50, 0.80, 0.90, 0.9042, 0.95, 0.99)


def _ensure_table(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        import urllib.request
        print(f"[download] {url} -> {path}", flush=True)
        urllib.request.urlretrieve(url, str(path))
    return path


def _flux_to_mag_err(flux: np.ndarray, flux_err: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = np.asarray(flux, dtype=np.float64)
    fe = np.asarray(flux_err, dtype=np.float64)
    ok = np.isfinite(f) & np.isfinite(fe) & (f > 0.0) & (fe > 0.0)
    mag = np.full(f.shape, np.nan, dtype=np.float64)
    merr = np.full(f.shape, np.nan, dtype=np.float64)
    mag[ok] = -2.5 * np.log10(f[ok]) + 23.9
    merr[ok] = MAG_ERR_COEFF * (fe[ok] / f[ok])
    return mag, merr, ok


def fetch_and_cache_gulls(
    cache_path: Path,
    per_class: int = 600,
    subday_n: int = 400,
    min_amp: float = 0.1,
    seed: int = 20260817,
    chunk: int = 250,
    table_dir: Path = Path("~/.cache/binml/rmdc26").expanduser(),
) -> Path:
    """Fetch pinned RGES-PIT RMDC26 GULLS curves via DuckDB and bin to exact 9-ch BinML v2.2 tensors."""
    import duckdb
    import pyarrow.parquet as pq

    ep_p = _ensure_table(EPOCH_URL, table_dir / f"rmdc26_epoch_{REVISION[:8]}.parquet")
    meta_p = _ensure_table(META_URL, table_dir / f"rmdc26_meta_{REVISION[:8]}.parquet")

    et = pq.read_table(str(ep_p), columns=["epoch_id", "bjd"]).to_pydict()
    ep_id = np.asarray(et["epoch_id"], dtype=np.int64)
    ep_bjd = np.asarray(et["bjd"], dtype=np.float64)
    ord_bjd = np.argsort(ep_bjd)
    ep_bjd_s = ep_bjd[ord_bjd]
    gaps = np.flatnonzero(np.diff(ep_bjd_s) > SEASON_GAP_D)
    seasons = list(zip(np.r_[ep_bjd_s[0], ep_bjd_s[gaps + 1]], np.r_[ep_bjd_s[gaps], ep_bjd_s[-1]]))

    id_ord = np.argsort(ep_id)
    ids_sorted, bjd_sorted = ep_id[id_ord], ep_bjd[id_ord]

    def bjd_lookup(q_ids: np.ndarray) -> np.ndarray:
        pos = np.clip(np.searchsorted(ids_sorted, q_ids), 0, ids_sorted.size - 1)
        return np.where(ids_sorted[pos] == q_ids, bjd_sorted[pos], np.nan)

    def season_of(t0: float):
        for a, b in seasons:
            if a <= t0 <= b:
                return float(a), float(b)
        return None

    m = pq.read_table(
        str(meta_p),
        columns=[
            "event_id", "sim_label", "t0lens1", "tE_ref", "u0lens1",
            "Source_F146", "fs_F146", "Planet_q", "final_weight",
        ],
    ).to_pydict()
    eid_arr = np.asarray(m["event_id"], dtype=np.int64)
    lab_arr = np.asarray(m["sim_label"])
    t0_arr = np.asarray(m["t0lens1"], dtype=np.float64)
    te_arr = np.asarray(m["tE_ref"], dtype=np.float64)
    u0_arr = np.abs(np.asarray(m["u0lens1"], dtype=np.float64))
    fs_arr = np.asarray(m["fs_F146"], dtype=np.float64)
    pq_arr = np.asarray([float(x) if x is not None else np.nan for x in m["Planet_q"]], dtype=np.float64)
    fw_arr = np.asarray([float(x) if x is not None else 1.0 for x in m["final_weight"]], dtype=np.float64)

    amax = (u0_arr ** 2 + 2.0) / np.maximum(u0_arr * np.sqrt(u0_arr ** 2 + 4.0), 1e-12)
    peak_amp = np.abs(-2.5 * np.log10(np.maximum(1.0 + fs_arr * (amax - 1.0), 1e-12)))

    # Select contiguous blocks matching validation/gulls_transfer.py (seed=20260817) + sub-day 1S1L FFP block
    rng = np.random.default_rng(seed)
    picks: List[Tuple[int, str]] = []
    windows: Dict[str, List[int]] = {}
    in_main_te = (te_arr >= 1.0) & (te_arr <= 300.0)
    amp_ok = peak_amp >= min_amp

    for lab in ("RMDC26_1S1L_ML", "RMDC26_1S2L_ML", "RMDC26_2S2L_ML"):
        cls = np.flatnonzero((lab_arr == lab) & amp_ok & in_main_te)
        cls = cls[np.argsort(eid_arr[cls], kind="stable")]
        start = int(rng.integers(0, max(1, cls.size - per_class + 1)))
        sel = cls[start : start + per_class]
        for j in sel:
            picks.append((int(j), lab))
        windows[lab] = [int(eid_arr[sel[0]]), int(eid_arr[sel[-1]])]
        print(f"[sample] {lab:18s}: {sel.size:4d} of {cls.size:6d} eligible, ids {windows[lab][0]}..{windows[lab][1]}", flush=True)

    # Sub-day 1S1L FFP benchmark (tE in [0.05, 1.0] d)
    if subday_n > 0:
        cls_sd = np.flatnonzero((lab_arr == "RMDC26_1S1L_ML") & amp_ok & (te_arr >= 0.05) & (te_arr < 1.0))
        cls_sd = cls_sd[np.argsort(eid_arr[cls_sd], kind="stable")]
        start_sd = int(rng.integers(0, max(1, cls_sd.size - subday_n + 1)))
        sel_sd = cls_sd[start_sd : start_sd + subday_n]
        for j in sel_sd:
            picks.append((int(j), "RMDC26_1S1L_SUBDAY"))
        windows["RMDC26_1S1L_SUBDAY"] = [int(eid_arr[sel_sd[0]]), int(eid_arr[sel_sd[-1]])]
        print(f"[sample] RMDC26_1S1L_SUBDAY: {sel_sd.size:4d} of {cls_sd.size:6d} eligible, ids {windows['RMDC26_1S1L_SUBDAY'][0]}..{windows['RMDC26_1S1L_SUBDAY'][1]}", flush=True)

    # Deduplicate by event_id while keeping group tag & sorting by event_id for contiguous Parquet row-group reads
    seen_eids = set()
    unique_picks = []
    for j, grp in picks:
        eid = int(eid_arr[j])
        if eid not in seen_eids:
            seen_eids.add(eid)
            unique_picks.append((j, grp))
    unique_picks.sort(key=lambda pair: int(eid_arr[pair[0]]))

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")

    f146_l, f087_l, f213_l, pres_l = [], [], [], []
    meta_rows: Dict[str, List[Any]] = {
        "event_id": [], "sim_label": [], "group": [], "tE": [], "u0": [],
        "peak_amp": [], "m_base_F146": [], "fs_F146": [], "planet_q": [],
        "final_weight": [], "n_f146": [], "dense": [],
    }
    skipped_reasons: Dict[str, int] = {}
    t0_wall = time.perf_counter()

    for c0 in range(0, len(unique_picks), chunk):
        blk = unique_picks[c0 : c0 + chunk]
        ids = [int(eid_arr[j]) for j, _ in blk]
        meta_of = {int(eid_arr[j]): (j, grp) for j, grp in blk}
        q = con.execute(
            f"SELECT event_id, epoch_id, filt, flux_uJy, flux_err_uJy "
            f"FROM read_parquet('{OBS_URL}') "
            f"WHERE event_id BETWEEN {ids[0]} AND {ids[-1]} "
            f"AND event_id IN ({','.join(map(str, ids))}) AND saturation_flag = 0"
        ).fetchnumpy()
        qe = np.asarray(q["event_id"], dtype=np.int64)
        srt = np.argsort(qe, kind="stable")
        qe = qe[srt]
        q_ep = np.asarray(q["epoch_id"], dtype=np.int64)[srt]
        q_ft = np.asarray(q["filt"])[srt]
        q_fl = np.asarray(q["flux_uJy"], dtype=np.float64)[srt]
        q_fe = np.asarray(q["flux_err_uJy"], dtype=np.float64)[srt]
        lo_i = np.searchsorted(qe, ids, "left")
        hi_i = np.searchsorted(qe, ids, "right")

        for k, eid in enumerate(ids):
            j, grp = meta_of[eid]
            seas = season_of(float(t0_arr[j]))
            if seas is None:
                skipped_reasons["inter_season_t0"] = skipped_reasons.get("inter_season_t0", 0) + 1
                continue
            a, b_ = int(lo_i[k]), int(hi_i[k])
            if a == b_:
                skipped_reasons["no_obs"] = skipped_reasons.get("no_obs", 0) + 1
                continue
            lo_t, hi_t = seas[0], min(seas[1], seas[0] + WINDOW_DAYS_V2)
            e_ep, e_ft, e_fl, e_fe = q_ep[a:b_], q_ft[a:b_], q_fl[a:b_], q_fe[a:b_]
            q_bjd = bjd_lookup(e_ep)
            in_win = (q_bjd >= lo_t) & (q_bjd <= hi_t)

            # Compute per-band empirical off-event baseline (|bjd - t0| > 5 tE) + 9-channel bin_band_v6!
            feats_ev: Dict[str, np.ndarray] = {}
            pres_ev = [False, False, False]
            mb_f146 = np.nan
            n_f146_win = 0
            bad_f146 = False

            for bi, bd in enumerate(("F146", "F087", "F213")):
                m_bd_all = e_ft == bd
                mag_all, merr_all, ok_all = _flux_to_mag_err(e_fl[m_bd_all], e_fe[m_bd_all])
                bjd_all = q_bjd[m_bd_all]
                off = (np.abs(bjd_all - float(t0_arr[j])) > 5.0 * float(te_arr[j])) & ok_all

                sb_win = in_win & m_bd_all
                mag_w, merr_w, ok_w = _flux_to_mag_err(e_fl[sb_win], e_fe[sb_win])
                t_w = q_bjd[sb_win][ok_w] - lo_t
                mag_w = mag_w[ok_w]
                merr_w = merr_w[ok_w]

                if bd == "F146":
                    if int(off.sum()) < 200 or t_w.size < 10:
                        bad_f146 = True
                        break
                    mb_bd = float(np.median(mag_all[off]))
                    mb_f146 = mb_bd
                    n_f146_win = int(t_w.size)
                else:
                    if t_w.size < 10:
                        feats_ev[bd] = np.zeros((BAND_BINS_V6[bd], IN_CH_V6), dtype=np.float16)
                        pres_ev[bi] = False
                        continue
                    if int(off.sum()) >= 20:
                        mb_bd = float(np.median(mag_all[off]))
                    else:
                        mb_bd = float(np.percentile(mag_w, 55.0))

                arr, ok_b = bin_band_v6(
                    t_w, mag_w, merr_w, mb_bd,
                    nbins=BAND_BINS_V6[bd],
                    expected_per_bin=EXPECTED_PER_BIN[bd],
                    window_days=WINDOW_DAYS_V2,
                    t_start=0.0,
                )
                feats_ev[bd] = arr.astype(np.float16)
                pres_ev[bi] = bool(ok_b)

            if bad_f146 or not pres_ev[0]:
                skipped_reasons["bad_f146_or_baseline"] = skipped_reasons.get("bad_f146_or_baseline", 0) + 1
                continue

            f146_l.append(feats_ev["F146"])
            f087_l.append(feats_ev["F087"])
            f213_l.append(feats_ev["F213"])
            pres_l.append(pres_ev)
            meta_rows["event_id"].append(eid)
            meta_rows["sim_label"].append(str(lab_arr[j]))
            meta_rows["group"].append(grp)
            meta_rows["tE"].append(float(te_arr[j]))
            meta_rows["u0"].append(float(u0_arr[j]))
            meta_rows["peak_amp"].append(float(peak_amp[j]))
            meta_rows["m_base_F146"].append(float(mb_f146))
            meta_rows["fs_F146"].append(float(fs_arr[j]))
            meta_rows["planet_q"].append(float(pq_arr[j]))
            meta_rows["final_weight"].append(float(fw_arr[j]))
            meta_rows["n_f146"].append(int(n_f146_win))
            meta_rows["dense"].append(bool(n_f146_win >= DENSE_MIN_F146))

        print(
            f"  fetched {min(c0 + chunk, len(unique_picks))}/{len(unique_picks)} "
            f"(kept={len(f146_l)}, skipped={skipped_reasons}) in {time.perf_counter() - t0_wall:.1f}s",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        F146=np.stack(f146_l, axis=0),
        F087=np.stack(f087_l, axis=0),
        F213=np.stack(f213_l, axis=0),
        present=np.asarray(pres_l, dtype=np.bool_),
        event_id=np.asarray(meta_rows["event_id"], dtype=np.int64),
        sim_label=np.asarray(meta_rows["sim_label"]),
        group=np.asarray(meta_rows["group"]),
        tE=np.asarray(meta_rows["tE"], dtype=np.float64),
        u0=np.asarray(meta_rows["u0"], dtype=np.float64),
        peak_amp=np.asarray(meta_rows["peak_amp"], dtype=np.float64),
        m_base_F146=np.asarray(meta_rows["m_base_F146"], dtype=np.float64),
        fs_F146=np.asarray(meta_rows["fs_F146"], dtype=np.float64),
        planet_q=np.asarray(meta_rows["planet_q"], dtype=np.float64),
        final_weight=np.asarray(meta_rows["final_weight"], dtype=np.float64),
        n_f146=np.asarray(meta_rows["n_f146"], dtype=np.int32),
        dense=np.asarray(meta_rows["dense"], dtype=np.bool_),
        meta_json=np.array(json.dumps({"revision": REVISION, "windows": windows, "skipped": skipped_reasons})),
    )
    tmp.replace(cache_path)
    print(f"Saved {len(f146_l)} binned RMDC26 GULLS events -> {cache_path}", flush=True)
    return cache_path


def _recall_at_fpr(y_bin: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    order = np.argsort(-scores, kind="mergesort")
    s_s = scores[order]
    y_s = y_bin[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_s)), s_s.size - 1]
    tp = np.cumsum(y_s)[distinct]
    fp = (1 + distinct) - tp
    n_pos = max(int((y_bin == 1).sum()), 1)
    n_neg = max(int((y_bin == 0).sum()), 1)
    tpr = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    out = {}
    for tf in (0.01, 0.05, 0.10):
        valid = np.flatnonzero(fpr <= tf)
        out[f"fpr<={tf:g}"] = round(float(tpr[valid[-1]]) if valid.size else 0.0, 4)
    return out


def _js_divergence(member_probs: Sequence[np.ndarray]) -> np.ndarray:
    """Jensen-Shannon divergence across ensemble members (epistemic uncertainty in nats)."""
    p_bar = np.mean(member_probs, axis=0)
    h_bar = -np.sum(p_bar * np.log(np.maximum(p_bar, 1e-12)), axis=1)
    h_mean = np.mean([-np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1) for p in member_probs], axis=0)
    return np.maximum(h_bar - h_mean, 0.0)


def score_gulls_cache(
    cache_path: Path,
    ckpts: Sequence[str],
    out_dir: Path,
    device_str: str = "auto",
    batch_size: int = 256,
) -> Dict[str, Any]:
    import torch
    from pipeline.v2.calibrate import _softmax_np
    from scripts.stress_test_v2 import load_v2_checkpoint
    from scripts.train_v2_local_ssd import _binary_roc_pr_auc

    if device_str == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        )
    else:
        device = torch.device(device_str)

    with np.load(cache_path, allow_pickle=False) as d:
        f146 = np.ascontiguousarray(d["F146"])
        f087 = np.ascontiguousarray(d["F087"])
        f213 = np.ascontiguousarray(d["F213"])
        pres = np.ascontiguousarray(d["present"], dtype=np.bool_)
        groups = np.asarray(d["group"])
        te = np.asarray(d["tE"], dtype=np.float64)
        dense = np.asarray(d["dense"], dtype=np.bool_)
        meta_blob = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}

    n = groups.size
    member_probs: List[np.ndarray] = []
    member_maha_gt95: List[np.ndarray] = []
    member_maha_gt99: List[np.ndarray] = []
    member_q95: List[np.ndarray] = []

    for ck in ckpts:
        model, cal, maha, q95, _ = load_v2_checkpoint(ck, device)
        lgs_l, pls_l = [], []
        with torch.inference_mode():
            for i in range(0, n, batch_size):
                j = min(n, i + batch_size)
                feats = {
                    "F146": torch.from_numpy(f146[i:j]).to(device, dtype=torch.float32),
                    "F087": torch.from_numpy(f087[i:j]).to(device, dtype=torch.float32),
                    "F213": torch.from_numpy(f213[i:j]).to(device, dtype=torch.float32),
                }
                pr = torch.from_numpy(pres[i:j]).to(device)
                lg, pl = model(feats, {"F146": pr[:, 0], "F087": pr[:, 1], "F213": pr[:, 2]}, return_pooled=True)
                lgs_l.append(lg.float().cpu().numpy())
                pls_l.append(pl.float().cpu().numpy())
        z_cal = cal.apply_logits(np.concatenate(lgs_l, axis=0))
        probs_m = _softmax_np(z_cal)
        pooled_m = np.concatenate(pls_l, axis=0)
        md = maha.score(pooled_m)
        member_probs.append(probs_m)
        member_maha_gt95.append(md > maha.threshold_95)
        member_maha_gt99.append(md > maha.threshold_99)
        member_q95.append(q95)

    probs = np.mean(member_probs, axis=0)
    preds = probs.argmax(axis=1)
    q95_mean = np.mean(member_q95, axis=0)
    inc = (1.0 - probs) <= q95_mean[None, :]
    set_sz = inc.sum(axis=1)
    maha95 = np.mean(member_maha_gt95, axis=0) >= 0.5
    maha99 = np.mean(member_maha_gt99, axis=0) >= 0.5
    jsd = _js_divergence(member_probs) if len(member_probs) > 1 else np.zeros(n, dtype=np.float64)

    p_nonpspl = probs[:, 3]
    p_ulens = probs[:, 1] + probs[:, 2] + probs[:, 3]
    # Conditional anomaly score within microlensing: P(NonPSPL) / P(PSPL + FFP + NonPSPL)
    p_nonpspl_cond = probs[:, 3] / np.maximum(p_ulens, 1e-12)

    slices = {
        "RMDC26_1S1L_ML_dense": (groups == "RMDC26_1S1L_ML") & dense,
        "RMDC26_1S1L_ML_dense_tE_ge_1p5": (groups == "RMDC26_1S1L_ML") & dense & (te >= 1.5),
        "RMDC26_1S1L_SUBDAY_dense": (groups == "RMDC26_1S1L_SUBDAY") & dense,
        "RMDC26_1S2L_ML_dense": (groups == "RMDC26_1S2L_ML") & dense,
        "RMDC26_2S2L_ML_dense": (groups == "RMDC26_2S2L_ML") & dense,
    }

    by_group: Dict[str, Any] = {}
    for gname, mask in slices.items():
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        dist = {CLASS_NAMES_V2[c]: round(float((preds[mask] == c).mean()), 4) for c in range(N_CLASSES_V2)}
        p_np_rates = {f"p>={t:g}": round(float((p_nonpspl[mask] >= t).mean()), 4) for t in SWEEP_THRS}
        by_group[gname] = {
            "n_dense": cnt,
            "argmax_distribution": dist,
            "ulens_superclass_frac": round(float(np.isin(preds[mask], [1, 2, 3]).mean()), 4),
            "p_nonpspl_over_thr": p_np_rates,
            "median_p_nonpspl": round(float(np.median(p_nonpspl[mask])), 4),
            "mondrian_mean_set_size": round(float(set_sz[mask].mean()), 3),
            "mondrian_covers_pspl_or_ffp": round(float((inc[mask, 1] | inc[mask, 2]).mean()), 4),
            "mondrian_covers_nonpspl": round(float(inc[mask, 3].mean()), 4),
            "mahalanobis_gt95_frac": round(float(maha95[mask].mean()), 4),
            "mahalanobis_gt99_frac": round(float(maha99[mask].mean()), 4),
            "mean_ensemble_jsd": round(float(jsd[mask].mean()), 5),
        }

    # Threshold-independent discrimination: 1S2L vs 1S1L & 2S2L vs 1S1L (both raw P(NonPSPL) and conditional!)
    pair_metrics: Dict[str, Any] = {}
    m_1s1l = slices["RMDC26_1S1L_ML_dense"]
    for pos_key, lbl in (("RMDC26_1S2L_ML_dense", "1S2L_vs_1S1L"), ("RMDC26_2S2L_ML_dense", "2S2L_vs_1S1L")):
        m_pos = slices[pos_key]
        if int(m_1s1l.sum()) > 0 and int(m_pos.sum()) > 0:
            y_bin = np.r_[np.ones(int(m_pos.sum()), dtype=np.int64), np.zeros(int(m_1s1l.sum()), dtype=np.int64)]
            s_raw = np.r_[p_nonpspl[m_pos], p_nonpspl[m_1s1l]]
            s_cnd = np.r_[p_nonpspl_cond[m_pos], p_nonpspl_cond[m_1s1l]]
            roc_r, pr_r = _binary_roc_pr_auc(s_raw, y_bin)
            roc_c, pr_c = _binary_roc_pr_auc(s_cnd, y_bin)
            pair_metrics[lbl] = {
                "n_pos": int(m_pos.sum()),
                "n_neg": int(m_1s1l.sum()),
                "raw_p_nonpspl": {"roc_auc": round(roc_r, 4), "pr_auc": round(pr_r, 4), "recall_at_1s1l_fpr": _recall_at_fpr(y_bin, s_raw)},
                "cond_p_nonpspl": {"roc_auc": round(roc_c, 4), "pr_auc": round(pr_c, 4), "recall_at_1s1l_fpr": _recall_at_fpr(y_bin, s_cnd)},
            }

    summary = {
        "dataset": "RGES-PIT/MachineLearning (RMDC26 GULLS simulator, strictly zero-shot)",
        "revision": meta_blob.get("revision", REVISION),
        "n_members": len(ckpts),
        "checkpoints": [Path(c).name for c in ckpts],
        "n_total_cached": int(n),
        "n_dense_total": int(dense.sum()),
        "windows": meta_blob.get("windows", {}),
        "by_group": by_group,
        "discrimination": pair_metrics,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"ens{len(ckpts)}" if len(ckpts) > 1 else Path(ckpts[0]).stem
    out_json = out_dir / f"gulls_zero_shot_{tag}.json"
    out_json.write_text(json.dumps(summary, indent=2))
    out_png = out_dir / f"gulls_zero_shot_{tag}.png"
    _save_gulls_plot(summary, out_png)
    print(f"\n=== GULLS/RMDC26 ZERO-SHOT AUDIT COMPLETE ({tag}, N_dense={int(dense.sum())}) -> {out_png} ===")
    print(json.dumps(summary, indent=2))
    return summary


def _save_gulls_plot(summary: Dict[str, Any], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg = summary["by_group"]
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), dpi=150)
    title_tag = f"{summary['n_members']}-Seed Ensemble" if summary["n_members"] > 1 else summary["checkpoints"][0]
    fig.suptitle(f"BinML v2.2 ({title_tag}) — Strictly Zero-Shot RGES-PIT GULLS / RMDC26 Transfer Audit", fontsize=13, fontweight="bold")

    # Panel 1: Stacked 10-class argmax breakdown per RMDC26 group
    ax = axes[0]
    gkeys = [k for k in ("RMDC26_1S1L_SUBDAY_dense", "RMDC26_1S1L_ML_dense", "RMDC26_1S1L_ML_dense_tE_ge_1p5", "RMDC26_1S2L_ML_dense", "RMDC26_2S2L_ML_dense") if k in bg]
    glabels = {
        "RMDC26_1S1L_SUBDAY_dense": "1S1L Sub-Day\n(tE<1d -> FFP)",
        "RMDC26_1S1L_ML_dense": "1S1L All\n(1-300d)",
        "RMDC26_1S1L_ML_dense_tE_ge_1p5": "1S1L PSPL\n(>=1.5d)",
        "RMDC26_1S2L_ML_dense": "1S2L Planet\n(-> NonPSPL)",
        "RMDC26_2S2L_ML_dense": "2S2L BinSrc\n(-> NonPSPL)",
    }
    colors = {
        "PSPL": "#0ea5e9", "FFP": "#06b6d4", "NonPSPL": "#ef4444", "Flat": "#94a3b8",
        "Other": "#a855f7",
    }
    x = np.arange(len(gkeys))
    bottom = np.zeros(len(gkeys))
    for cat in ("PSPL", "FFP", "NonPSPL", "Flat", "Other"):
        vals = []
        for gk in gkeys:
            d = bg[gk]["argmax_distribution"]
            if cat == "Other":
                vals.append(1.0 - (d["PSPL"] + d["FFP"] + d["NonPSPL"] + d["Flat"]))
            else:
                vals.append(d[cat])
        vals_a = np.asarray(vals)
        ax.bar(x, vals_a * 100.0, bottom=bottom * 100.0, label=cat, color=colors[cat], alpha=0.9)
        bottom += vals_a
    ax.set_xticks(x); ax.set_xticklabels([glabels[k] for k in gkeys], fontsize=8)
    ax.set_ylabel("Argmax Share (%)"); ax.set_ylim(0, 105)
    ax.set_title("1. Zero-Shot Argmax Breakdown on GULLS"); ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25, axis="y")

    # Panel 2: Threshold sweep (1S1L FA rate vs 1S2L & 2S2L Recall) + published v1 reference!
    ax = axes[1]
    tlabels = [f"{t:g}" for t in SWEEP_THRS]
    for gk, lbl, col in (
        ("RMDC26_1S1L_ML_dense", "v2.2: 1S1L FA -> NonPSPL", "#0ea5e9"),
        ("RMDC26_1S2L_ML_dense", "v2.2: 1S2L Planetary Recall", "#ef4444"),
        ("RMDC26_2S2L_ML_dense", "v2.2: 2S2L Planetary Recall", "#f59e0b"),
    ):
        if gk in bg:
            ys = [bg[gk]["p_nonpspl_over_thr"][f"p>={t:g}"] * 100.0 for t in SWEEP_THRS]
            ax.plot(tlabels, ys, "o-", lw=2.0, label=lbl, color=col)
    ax.axhline(6.25, color="#0ea5e9", ls=":", lw=1.2, label="v1 best (fspl5s_seasons) 1S1L FA: 6.25%")
    ax.axhline(42.36, color="#ef4444", ls=":", lw=1.2, label="v1 best 1S2L Rec: 42.36%")
    ax.set_xlabel("P(NonPSPL) Threshold"); ax.set_ylabel("Rate (%)"); ax.set_ylim(0, 100)
    ax.set_title("2. Zero-Shot NonPSPL Alert Rate vs. v1 Best Reference"); ax.legend(fontsize=7.5); ax.grid(alpha=0.25)

    # Panel 3: Zero-Shot Sim-to-Sim Mahalanobis OOD & Discrimination Summary
    ax = axes[2]
    disc = summary["discrimination"]
    metrics_lbl, metrics_val, cols3 = [], [], []
    if "1S2L_vs_1S1L" in disc:
        metrics_lbl += ["1S2L vs 1S1L\nROC-AUC", "1S2L Rec\n@5% 1S1L FPR", "1S2L Rec\n@10% 1S1L FPR"]
        d12 = disc["1S2L_vs_1S1L"]["raw_p_nonpspl"]
        metrics_val += [d12["roc_auc"], d12["recall_at_1s1l_fpr"]["fpr<=0.05"], d12["recall_at_1s1l_fpr"]["fpr<=0.1"]]
        cols3 += ["#ef4444", "#f97316", "#f59e0b"]
    if "2S2L_vs_1S1L" in disc:
        metrics_lbl += ["2S2L vs 1S1L\nROC-AUC"]
        metrics_val += [disc["2S2L_vs_1S1L"]["raw_p_nonpspl"]["roc_auc"]]
        cols3 += ["#ec4899"]
    if "RMDC26_1S1L_SUBDAY_dense" in bg:
        metrics_lbl += ["Sub-Day 1S1L\nFFP+PSPL Rec"]
        d_sd = bg["RMDC26_1S1L_SUBDAY_dense"]["argmax_distribution"]
        metrics_val += [d_sd["FFP"] + d_sd["PSPL"]]
        cols3 += ["#06b6d4"]
    if "RMDC26_1S1L_ML_dense" in bg:
        metrics_lbl += ["1S1L uLens\nSuperClass"]
        metrics_val += [bg["RMDC26_1S1L_ML_dense"]["ulens_superclass_frac"]]
        cols3 += ["#2563eb"]
    bars = ax.bar(metrics_lbl, metrics_val, color=cols3, alpha=0.88)
    for b, v in zip(bars, metrics_val):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylim(0, 1.12); ax.set_title("3. Zero-Shot GULLS Discrimination & Transfer"); ax.tick_params(axis="x", labelsize=7.5); ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot RGES-PIT GULLS/RMDC26 transfer audit for BinML v2.2.")
    ap.add_argument("--fetch-cache", default="", help="Fetch pinned GULLS curves via DuckDB and save 9-ch .npz cache")
    ap.add_argument("--score-cache", default="", help="Score existing 9-ch GULLS .npz cache offline")
    ap.add_argument("--ckpts", nargs="+", default=[], help="One or more calibrated binml_v22_s*.pt checkpoints")
    ap.add_argument("--out-dir", default="checkpoints/v22_gulls_zeroshot")
    ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--subday-n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20260817)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args()

    if args.fetch_cache:
        fetch_and_cache_gulls(Path(args.fetch_cache), per_class=args.per_class, subday_n=args.subday_n, seed=args.seed)
    if args.score_cache:
        if not args.ckpts:
            raise ValueError("--ckpts is required with --score-cache")
        score_gulls_cache(Path(args.score_cache), args.ckpts, Path(args.out_dir), device_str=args.device)


if __name__ == "__main__":
    main()
