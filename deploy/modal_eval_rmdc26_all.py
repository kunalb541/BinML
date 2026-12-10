"""Full-Scale Zero-Shot NASA Roman / WFIRST Time-Domain Benchmark on Modal.

Evaluates `BinML v2.2` (Seed 1 + Post-Calibrated 3-Seed Ensemble `T_ens`, `q95_ens`, calibrated
continuous Mahalanobis OOD + Epistemic JSD) strictly ZERO-SHOT across ALL FIVE publicly
available Roman / WFIRST time-domain light-curve datasets (~150,400 star-seasons total) in
parallel on Modal GPUs (10 Gbps datacenter link, ZERO local bulk downloads!):

  1. `RGES-PIT/MachineLearning` (`a338d5ba`, NASA/IPAC 2026 RMDC26 ML Tier, 174 GB Parquet):
     - 100% of ALL ~90,328 high-cadence detectable GULLS microlensing events (`amp >= 0.1`,
       `tE in [0.05, 300] d`): ALL 33,359 `1S1L`, 11,389 `1S2L`, 12,244 `2S2L`, plus ALL 33,336
       sub-day `tE < 1 d` (`FFP`) events!
     - Matched 1-to-1 against ALL 56,975 events in `validation/gulls/rmdc26_scores.csv.gz`!
  2. `RGES-PIT/FalsePositives` (`d0354dcc`, Oct 2026, Alexander Stephan & RGES-PIT WG6):
     - 100% of ALL 7,449 REAL OGLE + UKIRT + TESS stars GP-resampled & filter-translated to
       Roman `F146/F087/F213` across all 6 x 71-day seasons (~44,694 star-seasons!) across 10
       classes (`cep`, `t2cep`, `rrlyr`, `dsct`, `ecl`, `ell`, `lpv`, `cv`, `fl`, and unseen
       out-of-taxonomy OOD `hb` Heartbeat Stars!).
  3. `WFIRST/Roman 2018 Microlensing Data Challenge` (Zenodo 18041245 / `rges-pit/data-challenge-1`):
     - 100% of ALL 293 events x 6 x 72-day seasons (1,758 star-seasons!) with official ground truth
       (`Answers/master_file.txt`: 93 real OGLE `dccv` CVs, 83 `ombin` binary lenses, 43 `omcassan`
       bound planets, 74 `dcnormffp` single lenses [8 FFP + 66 PSPL]).
     - 2-band ONLY (`W149` + `Z087`, NO `F213`!) -> simultaneous cross-decade simulator shift AND
       real-world Band-Dropout (`F213` absent) invariance test!
  4. `RGES-PIT/Beginner` (`3d091e68`, official active blind RMDC26 Beginner Tier, 165 MB Parquet):
     - 100% of ALL 188 blind challenge events x 6 seasons (~1,128 seasons) -> operational blind
       dress rehearsal (off-peak Flat stability, peak-season predictions, OOD containment, JSD).
  5. `RGES-PIT/Experienced` (`ec43063d`, official active blind RMDC26 Experienced Tier, 3.14 GB):
     - 100% of ALL 2,087 blind challenge events x 6 seasons (~12,522 seasons) with real saturation
       flags and `SNR >= 3` flux-to-mag conversion!

Usage:
  modal run deploy/modal_eval_rmdc26_all.py \
      --out-dir checkpoints/v22_roman_all5
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import sys
import tarfile
import time
from typing import Any, Dict, List, Sequence, Tuple

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("roman-binml-v22-all5-datasets")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=True)

ML_REV = "a338d5bab441b5caf551d2fea9469aadfdc81ec1"
ML_BASE = f"https://huggingface.co/datasets/RGES-PIT/MachineLearning/resolve/{ML_REV}/"
ML_OBS_URL = ML_BASE + "RMDC26_ML_Data_obs.parquet"
ML_EPOCH_URL = ML_BASE + "RMDC26_ML_Data_epoch.parquet"
ML_META_URL = ML_BASE + "RMDC26_ML_Data_meta.parquet"

FP_REV = "d0354dcc2f9ed498e6eb62341e894614fac286e1"
FP_BASE = f"https://huggingface.co/datasets/RGES-PIT/FalsePositives/resolve/{FP_REV}/"
FP_FILES: Tuple[str, ...] = ("cep", "t2cep", "rrlyr", "dsct", "ecl", "ell", "lpv", "cv", "fl", "hb")

BEG_REV = "3d091e68"
BEG_URL = "https://huggingface.co/datasets/RGES-PIT/Beginner/resolve/main/RMDC26_Beginner_Tier_test.parquet"
EXP_REV = "ec43063d"
EXP_URL = "https://huggingface.co/datasets/RGES-PIT/Experienced/resolve/main/RMDC26_Experienced_Tier_test.parquet"

MDC2018_ZENODO_URL = "https://zenodo.org/api/records/18041245/files/microlensing-data-challenge-2018-dataset.tar/content"
MDC2018_EPOCH_BJD0 = 2458234.0

DEFAULT_CKPTS: Tuple[str, ...] = (
    "/vol/checkpoints/v22_ddp_s1/binml_v22_s1.pt",
    "/vol/checkpoints/v22_ddp_s2/binml_v22_s2.pt",
    "/vol/checkpoints/v22_ddp_s3/binml_v22_s3.pt",
)
DEFAULT_ENS_CAL = "/vol/checkpoints/v22_ens_cal/binml_v22_s1_binml_v22_s2_binml_v22_s3_cal.json"

rmdc_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "numpy>=1.26",
        "scipy>=1.12",
        "duckdb>=1.1",
        "pyarrow>=15",
        "pandas>=2.2",
        "matplotlib>=3.8",
        "httpx>=0.27",
    )
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
    .add_local_file(
        str(REPO_ROOT / "scripts" / "train_v2_local_ssd.py"),
        remote_path="/root/repo/scripts/train_v2_local_ssd.py",
    )
    .add_local_file(
        str(REPO_ROOT / "scripts" / "stress_test_v2.py"),
        remote_path="/root/repo/scripts/stress_test_v2.py",
    )
    .add_local_file(
        str(REPO_ROOT / "scripts" / "eval_gulls_v2.py"),
        remote_path="/root/repo/scripts/eval_gulls_v2.py",
    )
)


def _download_with_retries(url: str, dest: Path, chunk_mb: int = 2, retries: int = 4) -> None:
    import httpx

    last_err = None
    for attempt in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with httpx.stream("GET", url, timeout=300.0, follow_redirects=True) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in r.iter_bytes(chunk_size=chunk_mb * 1024 * 1024):
                        f.write(ch)
            tmp.replace(dest)
            return
        except Exception as exc:
            last_err = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Download failed for {url} after {retries} attempts: {last_err}")


def _load_members_and_cal(ckpt_paths: Sequence[str], ens_cal_path: str, device: Any):
    from scripts.stress_test_v2 import load_v2_checkpoint

    members, q95_s1 = [], None
    for p in ckpt_paths:
        model, cal, maha, q95_m, _ = load_v2_checkpoint(p, device)
        members.append((model, cal, maha))
        if q95_s1 is None:
            q95_s1 = q95_m
    assert q95_s1 is not None
    ens_cal = json.loads(Path(ens_cal_path).read_text())
    return members, q95_s1, ens_cal


def _score_tensors_s1_and_ens(
    f146: np.ndarray,
    f087: np.ndarray,
    f213: np.ndarray,
    pres: np.ndarray,
    members: Sequence[Tuple[Any, Any, Any]],
    q95_s1: np.ndarray,
    ens_cal: Dict[str, Any],
    device: Any,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """Score binned `(F146, F087, F213, present)` with BOTH Seed 1 and Post-Calibrated 3-Seed Ensemble."""
    from pipeline.v2.calibrate import _softmax_np
    from scripts.stress_test_v2 import _infer_member, _logsumexp

    log_p_list, md_norm_list, m95_s1_out, m99_s1_out = [], [], None, None
    s1_probs = None
    for idx, (model, cal, maha) in enumerate(members):
        z_m, md_m, m95_m, m99_m = _infer_member(model, cal, maha, f146, f087, f213, pres, device, batch_size)
        lp_m = z_m - _logsumexp(z_m, axis=1)[:, None]
        log_p_list.append(lp_m)
        md_norm_list.append(md_m / max(float(maha.threshold_95), 1e-12))
        if idx == 0:
            s1_probs = _softmax_np(z_m).astype(np.float32)
            m95_s1_out = m95_m.astype(np.bool_)
            m99_s1_out = m99_m.astype(np.bool_)

    m_cnt = len(members)
    log_p_stack = np.stack(log_p_list, axis=0)
    log_p_mix = _logsumexp(log_p_stack, axis=0) - math.log(m_cnt)
    probs_mix = _softmax_np(log_p_mix)
    p_stack = np.exp(log_p_stack)
    h_ens = -np.sum(np.where(probs_mix > 0.0, probs_mix * log_p_mix, 0.0), axis=1)
    h_mem = -np.sum(np.where(p_stack > 0.0, p_stack * log_p_stack, 0.0), axis=2)
    jsd = np.maximum(h_ens - np.mean(h_mem, axis=0), 0.0).astype(np.float32)

    t_ens = float(ens_cal["ens_temperature"])
    z_cal_ens = log_p_mix / t_ens
    ens_probs = _softmax_np(z_cal_ens)
    # Exact log-space conditional log-odds P(NonPSPL | Microlensing)
    ens_cond_l = (z_cal_ens[:, 3] - _logsumexp(z_cal_ens[:, 1:4], axis=1)).astype(np.float32)
    s1_z = log_p_list[0]
    s1_cond_l = (s1_z[:, 3] - _logsumexp(s1_z[:, 1:4], axis=1)).astype(np.float32)

    q95_s1_arr = np.asarray(q95_s1, dtype=np.float64)
    q95_ens_arr = np.asarray(ens_cal["conformal_q95"], dtype=np.float64)
    assert s1_probs is not None and m95_s1_out is not None and m99_s1_out is not None
    inc_s1 = (1.0 - s1_probs.astype(np.float64)) <= q95_s1_arr[None, :]
    inc_ens = (1.0 - ens_probs) <= q95_ens_arr[None, :]

    maha_thrs = ens_cal["ens_maha_thresholds"]
    md_ens = np.mean(md_norm_list, axis=0)
    ens_m95 = (md_ens > float(maha_thrs[0])).astype(np.bool_)
    ens_m99 = (md_ens > float(maha_thrs[1])).astype(np.bool_)

    return {
        "s1_probs": s1_probs,
        "s1_cond_l": s1_cond_l,
        "s1_m95": m95_s1_out,
        "s1_m99": m99_s1_out,
        "s1_set_sz": inc_s1.sum(axis=1).astype(np.int8),
        "s1_inc_pspl_ffp": (inc_s1[:, 1] | inc_s1[:, 2]).astype(np.bool_),
        "s1_inc_nonpspl": inc_s1[:, 3].astype(np.bool_),
        "ens_probs": ens_probs.astype(np.float32),
        "ens_cond_l": ens_cond_l,
        "ens_jsd": jsd,
        "ens_m95": ens_m95,
        "ens_m99": ens_m99,
        "ens_set_sz": inc_ens.sum(axis=1).astype(np.int8),
        "ens_inc_pspl_ffp": (inc_ens[:, 1] | inc_ens[:, 2]).astype(np.bool_),
        "ens_inc_nonpspl": inc_ens[:, 3].astype(np.bool_),
    }


@app.function(image=rmdc_image, volumes={"/vol": vol}, timeout=600, cpu=4)
def sync_rmdc26_meta() -> Dict[str, Any]:
    """Download pinned RMDC26 epoch (4 MB) & meta (149 MB) once onto Modal Volume."""
    vol.reload()
    mdir = Path("/vol/rmdc26_meta")
    mdir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, url in (("epoch", ML_EPOCH_URL), ("meta", ML_META_URL)):
        dest = mdir / f"rmdc26_{name}_{ML_REV[:8]}.parquet"
        if not dest.is_file():
            _download_with_retries(url, dest, chunk_mb=2)
        out[name] = str(dest)
    vol.commit()
    return out


@app.function(
    image=rmdc_image,
    gpu="A10G",
    cpu=4,
    memory=24576,
    volumes={"/vol": vol},
    timeout=3600,
)
def score_rmdc26_ml_partition(
    worker_idx: int,
    n_workers: int,
    ckpt_paths: List[str],
    ens_cal_path: str,
    query_chunk: int = 1600,
) -> Dict[str, Any]:
    """Stream contiguous 1/N slice of ALL ~90,328 high-cadence RMDC26 ML events & score on GPU."""
    import duckdb
    import pyarrow.parquet as pq
    import torch

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.v2.classes_v2 import BAND_BINS_V6, IN_CH_V6
    from pipeline.v2.generators_v2 import WINDOW_DAYS_V2, bin_band_v6
    from scripts.eval_gulls_v2 import DENSE_MIN_F146, EXPECTED_PER_BIN, SEASON_GAP_D, _flux_to_mag_err

    t_wall0 = time.perf_counter()
    mdir = Path("/vol/rmdc26_meta")
    ep_p = mdir / f"rmdc26_epoch_{ML_REV[:8]}.parquet"
    meta_p = mdir / f"rmdc26_meta_{ML_REV[:8]}.parquet"

    et = pq.read_table(str(ep_p), columns=["epoch_id", "bjd"]).to_pydict()
    ep_id = np.asarray(et["epoch_id"], dtype=np.int64)
    ep_bjd = np.asarray(et["bjd"], dtype=np.float64)
    ep_bjd_s = np.sort(ep_bjd)
    gaps = np.flatnonzero(np.diff(ep_bjd_s) > SEASON_GAP_D)
    all_seasons = list(zip(np.r_[ep_bjd_s[0], ep_bjd_s[gaps + 1]], np.r_[ep_bjd_s[gaps], ep_bjd_s[-1]]))
    dense_seasons = [(float(a), float(b)) for a, b in all_seasons if int(((ep_bjd_s >= a) & (ep_bjd_s <= b)).sum()) >= 3000]

    id_ord = np.argsort(ep_id)
    ids_sorted, bjd_sorted = ep_id[id_ord], ep_bjd[id_ord]

    def bjd_lookup(q_ids: np.ndarray) -> np.ndarray:
        pos = np.clip(np.searchsorted(ids_sorted, q_ids), 0, ids_sorted.size - 1)
        return np.where(ids_sorted[pos] == q_ids, bjd_sorted[pos], np.nan)

    def dense_season_of(t0_val: float):
        for a, b in dense_seasons:
            if a <= t0_val <= b:
                return a, b
        return None

    m = pq.read_table(
        str(meta_p),
        columns=["event_id", "sim_label", "t0lens1", "tE_ref", "u0lens1", "fs_F146", "Planet_q", "final_weight"],
    ).to_pydict()
    eid_arr = np.asarray(m["event_id"], dtype=np.int64)
    lab_arr = np.asarray(m["sim_label"], dtype=str)
    t0_arr = np.asarray(m["t0lens1"], dtype=np.float64)
    te_arr = np.asarray(m["tE_ref"], dtype=np.float64)
    u0_arr = np.abs(np.asarray(m["u0lens1"], dtype=np.float64))
    fs_arr = np.asarray(m["fs_F146"], dtype=np.float64)
    fw_arr = np.asarray([float(x) if x is not None else 1.0 for x in m["final_weight"]], dtype=np.float64)

    amax = (u0_arr ** 2 + 2.0) / np.maximum(u0_arr * np.sqrt(u0_arr ** 2 + 4.0), 1e-12)
    peak_amp = np.abs(-2.5 * np.log10(np.maximum(1.0 + fs_arr * (amax - 1.0), 1e-12)))

    in_dense = np.zeros(t0_arr.size, dtype=np.bool_)
    for a, b in dense_seasons:
        in_dense |= (t0_arr >= a) & (t0_arr <= b)

    eligible = np.flatnonzero(in_dense & (peak_amp >= 0.1) & (te_arr >= 0.05) & (te_arr <= 300.0))
    eligible = eligible[np.argsort(eid_arr[eligible], kind="stable")]

    n_el = eligible.size
    p0 = (n_el * worker_idx) // n_workers
    p1 = (n_el * (worker_idx + 1)) // n_workers
    my_idx = eligible[p0:p1]
    print(f"[ML w{worker_idx}/{n_workers}] Assigned {my_idx.size:,} events (event_id {eid_arr[my_idx[0]]}..{eid_arr[my_idx[-1]]})", flush=True)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    members, q95_s1, ens_cal = _load_members_and_cal(ckpt_paths, ens_cal_path, device)

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("SET threads = 3;")
    con.execute("SET http_retries = 8;")
    con.execute("SET http_retry_wait_ms = 2000;")
    con.execute("SET allow_asterisks_in_http_paths = true;")

    def _resolve_cdn_url() -> str:
        import httpx
        r = httpx.head(ML_OBS_URL, follow_redirects=True, timeout=30.0)
        r.raise_for_status()
        return str(r.url)

    # Check if this partition is already cached on Modal Volume (resumable!)
    part_dir = Path("/vol/rmdc26_ml_parts")
    part_dir.mkdir(parents=True, exist_ok=True)
    part_cache = part_dir / f"ml_part_{worker_idx:02d}_of_{n_workers:02d}_{ML_REV[:8]}.npz"
    if part_cache.is_file():
        print(f"[ML w{worker_idx}] Loaded cached partition {part_cache.name}", flush=True)
        d_c = np.load(part_cache)
        out_c: Dict[str, Any] = {k: d_c[k] for k in d_c.files}
        out_c["skipped"] = int(out_c.pop("skipped_scalar")[0]) if "skipped_scalar" in out_c else 0
        out_c["elapsed_s"] = 0.0
        return out_c

    cdn_url = _resolve_cdn_url()
    print(f"[ML w{worker_idx}] Resolved direct CDN host: {cdn_url.split('/')[2]}", flush=True)

    out_chunks: List[Dict[str, np.ndarray]] = []
    skipped = 0
    lab_to_code = {"RMDC26_1S1L_ML": 0, "RMDC26_1S2L_ML": 1, "RMDC26_2S2L_ML": 2}

    for c0 in range(0, my_idx.size, query_chunk):
        blk = my_idx[c0 : c0 + query_chunk]
        ids = [int(eid_arr[j]) for j in blk]
        j_of = {int(eid_arr[j]): int(j) for j in blk}

        q = None
        last_err = None
        for attempt in range(5):
            try:
                q = con.execute(
                    f"SELECT event_id, epoch_id, filt, flux_uJy, flux_err_uJy "
                    f"FROM read_parquet('{cdn_url}') "
                    f"WHERE event_id BETWEEN {ids[0]} AND {ids[-1]} "
                    f"AND event_id IN ({','.join(map(str, ids))}) AND saturation_flag = 0"
                ).fetchnumpy()
                break
            except Exception as exc:
                last_err = exc
                time.sleep(4 * (attempt + 1))
                try:
                    cdn_url = _resolve_cdn_url()
                except Exception:
                    pass
        if q is None:
            raise RuntimeError(f"[ML w{worker_idx}] DuckDB query failed after 5 retries: {last_err}")

        qe = np.asarray(q["event_id"], dtype=np.int64)
        srt = np.argsort(qe, kind="stable")
        qe = qe[srt]
        q_ep = np.asarray(q["epoch_id"], dtype=np.int64)[srt]
        q_ft = np.asarray(q["filt"], dtype=str)[srt]
        q_fl = np.asarray(q["flux_uJy"], dtype=np.float64)[srt]
        q_fe = np.asarray(q["flux_err_uJy"], dtype=np.float64)[srt]
        del q
        lo_i = np.searchsorted(qe, ids, "left")
        hi_i = np.searchsorted(qe, ids, "right")

        f146_l, f087_l, f213_l, pres_l = [], [], [], []
        keep_eids, keep_lcode, keep_te, keep_fw, keep_mb, keep_dense = [], [], [], [], [], []

        for k, eid in enumerate(ids):
            j = j_of[eid]
            seas = dense_season_of(float(t0_arr[j]))
            a, b_ = int(lo_i[k]), int(hi_i[k])
            if seas is None or a == b_:
                skipped += 1
                continue
            lo_t, hi_t = seas[0], min(seas[1], seas[0] + WINDOW_DAYS_V2)
            e_ep, e_ft, e_fl, e_fe = q_ep[a:b_], q_ft[a:b_], q_fl[a:b_], q_fe[a:b_]
            q_bjd = bjd_lookup(e_ep)
            in_win = (q_bjd >= lo_t) & (q_bjd <= hi_t)

            feats_ev: Dict[str, np.ndarray] = {}
            pres_ev = [False, False, False]
            mb_f146 = np.nan
            n_f146_win = 0
            bad_f146 = False

            for bi, bd in enumerate(("F146", "F087", "F213")):
                m_bd = e_ft == bd
                mag_all, merr_all, ok_all = _flux_to_mag_err(e_fl[m_bd], e_fe[m_bd])
                bjd_all = q_bjd[m_bd]
                off = (np.abs(bjd_all - float(t0_arr[j])) > 5.0 * float(te_arr[j])) & ok_all

                sb_w = in_win & m_bd
                mag_w, merr_w, ok_w = _flux_to_mag_err(e_fl[sb_w], e_fe[sb_w])
                t_w = q_bjd[sb_w][ok_w] - lo_t
                mag_w, merr_w = mag_w[ok_w], merr_w[ok_w]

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
                    mb_bd = float(np.median(mag_all[off])) if int(off.sum()) >= 20 else float(np.percentile(mag_w, 55.0))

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
                skipped += 1
                continue

            f146_l.append(feats_ev["F146"])
            f087_l.append(feats_ev["F087"])
            f213_l.append(feats_ev["F213"])
            pres_l.append(pres_ev)
            keep_eids.append(eid)
            keep_lcode.append(lab_to_code[str(lab_arr[j])])
            keep_te.append(float(te_arr[j]))
            keep_fw.append(float(fw_arr[j]))
            keep_mb.append(float(mb_f146))
            keep_dense.append(n_f146_win >= DENSE_MIN_F146)

        if not keep_eids:
            continue
        f146_b = np.stack(f146_l, axis=0)
        f087_b = np.stack(f087_l, axis=0)
        f213_b = np.stack(f213_l, axis=0)
        pres_b = np.asarray(pres_l, dtype=np.bool_)

        sc = _score_tensors_s1_and_ens(f146_b, f087_b, f213_b, pres_b, members, q95_s1, ens_cal, device, batch_size=512)
        sc["event_id"] = np.asarray(keep_eids, dtype=np.int64)
        sc["lab_code"] = np.asarray(keep_lcode, dtype=np.int8)
        sc["tE"] = np.asarray(keep_te, dtype=np.float32)
        sc["final_weight"] = np.asarray(keep_fw, dtype=np.float64)
        sc["m_base"] = np.asarray(keep_mb, dtype=np.float32)
        sc["dense"] = np.asarray(keep_dense, dtype=np.bool_)
        sc["present"] = pres_b
        out_chunks.append(sc)
        print(f"[ML w{worker_idx}] {min(c0+query_chunk, my_idx.size)}/{my_idx.size} ({time.perf_counter()-t_wall0:.1f}s)", flush=True)

    merged: Dict[str, Any] = {k: np.concatenate([c[k] for c in out_chunks], axis=0) for k in out_chunks[0]} if out_chunks else {}
    if merged:
        save_d = dict(merged)
        save_d["skipped_scalar"] = np.asarray([skipped], dtype=np.int64)
        np.savez_compressed(part_cache, **save_d)
        vol.commit()
    merged["skipped"] = skipped
    merged["elapsed_s"] = round(time.perf_counter() - t_wall0, 1)
    print(f"[ML w{worker_idx}] DONE: {len(merged.get('event_id', [])):,} scored, {skipped} skipped in {merged['elapsed_s']}s", flush=True)
    return merged


@app.function(
    image=rmdc_image,
    gpu="A10G",
    cpu=4,
    memory=24576,
    volumes={"/vol": vol},
    timeout=1800,
)
def score_rmdc26_fp_file(
    vartype_file: str,
    ckpt_paths: List[str],
    ens_cal_path: str,
) -> Dict[str, Any]:
    """Download ONE full RGES-PIT/FalsePositives Parquet file, bin ALL 6 seasons per star, and score on GPU."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import torch

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.v2.classes_v2 import BAND_BINS_V6, IN_CH_V6
    from pipeline.v2.generators_v2 import WINDOW_DAYS_V2, bin_band_v6
    from scripts.eval_gulls_v2 import DENSE_MIN_F146, EXPECTED_PER_BIN, MAG_ERR_COEFF, SEASON_GAP_D, SNR_THRESHOLD

    t0 = time.perf_counter()
    url = f"{FP_BASE}{vartype_file}.parquet"
    local_pq = Path(f"/tmp/{vartype_file}.parquet")
    _download_with_retries(url, local_pq, chunk_mb=2)

    tbl = pq.read_table(str(local_pq), columns=["name", "JD", "mag", "mag_error", "filter"])
    names = pc.fill_null(tbl["name"].cast("string"), "").to_numpy(zero_copy_only=False)
    jds = tbl["JD"].to_numpy(zero_copy_only=False).astype(np.float64)
    mags = tbl["mag"].to_numpy(zero_copy_only=False).astype(np.float64)
    merrs = tbl["mag_error"].to_numpy(zero_copy_only=False).astype(np.float64)
    filts = pc.fill_null(tbl["filter"].cast("string"), "").to_numpy(zero_copy_only=False)
    del tbl
    local_pq.unlink(missing_ok=True)

    ord_n = np.argsort(names, kind="mergesort")
    names, jds, mags, merrs, filts = names[ord_n], jds[ord_n], mags[ord_n], merrs[ord_n], filts[ord_n]
    u_names, starts, counts = np.unique(names, return_index=True, return_counts=True)

    max_err_snr3 = MAG_ERR_COEFF / SNR_THRESHOLD  # 0.36191 mag (exact SNR >= 3.0)
    f146_l, f087_l, f213_l, pres_l = [], [], [], []
    star_idx_l, seas_idx_l, mb_l, amp_mag_l, max_z_l = [], [], [], [], []

    for si, (st, cnt) in enumerate(zip(starts, counts)):
        a, b_ = int(st), int(st + cnt)
        s_jd, s_m, s_e, s_f = jds[a:b_], mags[a:b_], merrs[a:b_], filts[a:b_]
        ok_all = np.isfinite(s_jd) & np.isfinite(s_m) & np.isfinite(s_e) & (s_e > 1e-5) & (s_e <= max_err_snr3) & (s_m > 0.0) & (s_m < 40.0)
        if not np.any(ok_all):
            continue
        s_jd, s_m, s_e, s_f = s_jd[ok_all], s_m[ok_all], s_e[ok_all], s_f[ok_all]

        mb_band: Dict[str, float] = {}
        for bd in ("F146", "F087", "F213"):
            mbm = s_f == bd
            if int(mbm.sum()) >= 10:
                mb_band[bd] = float(np.median(s_m[mbm]))
        if "F146" not in mb_band:
            continue

        f146_jds = np.sort(s_jd[s_f == "F146"])
        if f146_jds.size < DENSE_MIN_F146:
            continue
        gp = np.flatnonzero(np.diff(f146_jds) > SEASON_GAP_D)
        s_starts = np.r_[f146_jds[0], f146_jds[gp + 1]]
        s_ends = np.r_[f146_jds[gp], f146_jds[-1]]

        for sei, (lo_t, hi_t) in enumerate(zip(s_starts, s_ends)):
            hi_clip = min(float(hi_t), float(lo_t) + WINDOW_DAYS_V2)
            in_w = (s_jd >= lo_t) & (s_jd <= hi_clip)
            m146_w = in_w & (s_f == "F146")
            if int(m146_w.sum()) < DENSE_MIN_F146:
                continue

            feats_ev: Dict[str, np.ndarray] = {}
            pres_ev = [False, False, False]
            for bi, bd in enumerate(("F146", "F087", "F213")):
                mbw = in_w & (s_f == bd)
                if bd not in mb_band or int(mbw.sum()) < 10:
                    feats_ev[bd] = np.zeros((BAND_BINS_V6[bd], IN_CH_V6), dtype=np.float16)
                    pres_ev[bi] = False
                    continue
                arr, ok_b = bin_band_v6(
                    s_jd[mbw] - float(lo_t), s_m[mbw], s_e[mbw], mb_band[bd],
                    nbins=BAND_BINS_V6[bd],
                    expected_per_bin=EXPECTED_PER_BIN[bd],
                    window_days=WINDOW_DAYS_V2,
                    t_start=0.0,
                )
                feats_ev[bd] = arr.astype(np.float16)
                pres_ev[bi] = bool(ok_b)

            if not pres_ev[0]:
                continue
            dm146 = np.abs(s_m[m146_w] - mb_band["F146"])
            z146 = dm146 / s_e[m146_w]
            f146_l.append(feats_ev["F146"])
            f087_l.append(feats_ev["F087"])
            f213_l.append(feats_ev["F213"])
            pres_l.append(pres_ev)
            star_idx_l.append(si)
            seas_idx_l.append(sei)
            mb_l.append(mb_band["F146"])
            amp_mag_l.append(float(np.percentile(dm146, 99.5)))
            max_z_l.append(float(np.percentile(z146, 99.5)))

    if not f146_l:
        raise RuntimeError(f"[FP {vartype_file}] No valid star-seasons extracted!")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    members, q95_s1, ens_cal = _load_members_and_cal(ckpt_paths, ens_cal_path, device)

    f146_b = np.stack(f146_l, axis=0)
    f087_b = np.stack(f087_l, axis=0)
    f213_b = np.stack(f213_l, axis=0)
    pres_b = np.asarray(pres_l, dtype=np.bool_)

    sc = _score_tensors_s1_and_ens(f146_b, f087_b, f213_b, pres_b, members, q95_s1, ens_cal, device, batch_size=512)
    sc["vartype"] = vartype_file
    sc["n_unique_stars"] = int(u_names.size)
    sc["star_idx"] = np.asarray(star_idx_l, dtype=np.int32)
    sc["season_idx"] = np.asarray(seas_idx_l, dtype=np.int8)
    sc["m_base"] = np.asarray(mb_l, dtype=np.float32)
    sc["amp_p995_mag"] = np.asarray(amp_mag_l, dtype=np.float32)
    sc["z_p995"] = np.asarray(max_z_l, dtype=np.float32)
    sc["present"] = pres_b
    sc["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(f"[FP {vartype_file:6s}] DONE: {u_names.size:4d} stars -> {len(star_idx_l):5d} seasons scored in {sc['elapsed_s']}s", flush=True)
    return sc


@app.function(
    image=rmdc_image,
    gpu="A10G",
    cpu=4,
    memory=16384,
    volumes={"/vol": vol},
    timeout=1800,
)
def score_mdc2018(
    ckpt_paths: List[str],
    ens_cal_path: str,
) -> Dict[str, Any]:
    """Score ALL 293 events x 6 seasons (1,758 2-band W149+Z087 seasons!) of the 2018 WFIRST/Roman Data Challenge."""
    import torch

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.v2.classes_v2 import BAND_BINS_V6, IN_CH_V6
    from pipeline.v2.generators_v2 import WINDOW_DAYS_V2, bin_band_v6
    from scripts.eval_gulls_v2 import DENSE_MIN_F146, EXPECTED_PER_BIN, MAG_ERR_COEFF, SEASON_GAP_D, SNR_THRESHOLD

    t0 = time.perf_counter()
    tar_p = Path("/tmp/mdc2018.tar")
    _download_with_retries(MDC2018_ZENODO_URL, tar_p, chunk_mb=2)

    with tarfile.open(str(tar_p), "r") as tf:
        mf_lines = tf.extractfile("microlensing-data-challenge-2018-dataset/Answers/master_file.txt").read().decode().splitlines()
        lc_bytes = tf.extractfile("microlensing-data-challenge-2018-dataset/lc.tar.gz").read()
    tar_p.unlink(missing_ok=True)

    meta_by_dc: Dict[int, Dict[str, Any]] = {}
    for ln in mf_lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        dc_num = int(toks[-1])
        typ = toks[-2].split("_")[0]
        t0_bjd = MDC2018_EPOCH_BJD0 + float(toks[32])
        te = float(toks[33])
        u0 = abs(float(toks[30]))
        dchi2_sl = float(toks[75]) if typ in ("ombin", "omcassan") else np.nan
        meta_by_dc[dc_num] = {"sim_type": typ, "t0_bjd": t0_bjd, "tE": te, "u0": u0, "dchi2_sl": dchi2_sl}

    max_err_snr3 = MAG_ERR_COEFF / SNR_THRESHOLD
    # WFIRST 2018 actual nominal survey cadence: W149 = 15.16 min -> 5.937 pts/90m bin; Z087 = 11.83 h -> 0.405 pts/4.8h bin
    wfirst_exp = {"F146": 5.937, "F087": 0.405}
    f146_l, f087_l, f213_l, pres_l = [], [], [], []
    f146_wf_l, f087_wf_l = [], []
    dc_l, seas_l, typ_l, te_l, dchi2_l = [], [], [], [], []
    is_t0_seas_l, is_offpeak_l, z_p995_l, amp_p995_l = [], [], [], []

    with tarfile.open(fileobj=io.BytesIO(lc_bytes), mode="r:gz") as ltf:
        for dc_num in sorted(meta_by_dc):
            info = meta_by_dc[dc_num]
            raw_w = ltf.extractfile(f"lc/ulwdc1_{dc_num:03d}_W149.txt").read().decode().splitlines()
            raw_z = ltf.extractfile(f"lc/ulwdc1_{dc_num:03d}_Z087.txt").read().decode().splitlines()
            aw = np.loadtxt([x for x in raw_w if x.strip() and not x.strip().startswith("#")])
            az = np.loadtxt([x for x in raw_z if x.strip() and not x.strip().startswith("#")])
            if aw.ndim == 1:
                aw = aw[None, :]
            if az.ndim == 1:
                az = az[None, :]

            ok_w = np.isfinite(aw[:, 0]) & np.isfinite(aw[:, 1]) & np.isfinite(aw[:, 2]) & (aw[:, 2] > 1e-5) & (aw[:, 2] <= max_err_snr3)
            ok_z = np.isfinite(az[:, 0]) & np.isfinite(az[:, 1]) & np.isfinite(az[:, 2]) & (az[:, 2] > 1e-5) & (az[:, 2] <= max_err_snr3)
            aw, az = aw[ok_w], az[ok_z]
            if aw.shape[0] < DENSE_MIN_F146:
                continue

            if info["sim_type"] != "dccv":
                off_w = np.abs(aw[:, 0] - info["t0_bjd"]) > 5.0 * info["tE"]
                mb_w = float(np.median(aw[off_w, 1])) if int(off_w.sum()) >= 200 else float(np.median(aw[:, 1]))
                off_z = np.abs(az[:, 0] - info["t0_bjd"]) > 5.0 * info["tE"]
                mb_z = float(np.median(az[off_z, 1])) if int(off_z.sum()) >= 20 else (float(np.median(az[:, 1])) if az.shape[0] >= 10 else np.nan)
            else:
                mb_w = float(np.median(aw[:, 1]))
                mb_z = float(np.median(az[:, 1])) if az.shape[0] >= 10 else np.nan

            tw = np.sort(aw[:, 0])
            gp = np.flatnonzero(np.diff(tw) > SEASON_GAP_D)
            s_starts = np.r_[tw[0], tw[gp + 1]]
            s_ends = np.r_[tw[gp], tw[-1]]

            for sei, (lo_t, hi_t) in enumerate(zip(s_starts, s_ends)):
                hi_clip = min(float(hi_t), float(lo_t) + WINDOW_DAYS_V2)
                mw = (aw[:, 0] >= lo_t) & (aw[:, 0] <= hi_clip)
                if int(mw.sum()) < DENSE_MIN_F146:
                    continue
                arr_w, ok_bw = bin_band_v6(
                    aw[mw, 0] - float(lo_t), aw[mw, 1], aw[mw, 2], mb_w,
                    nbins=BAND_BINS_V6["F146"], expected_per_bin=EXPECTED_PER_BIN["F146"],
                    window_days=WINDOW_DAYS_V2, t_start=0.0,
                )
                if not ok_bw:
                    continue
                arr_w_wf, _ = bin_band_v6(
                    aw[mw, 0] - float(lo_t), aw[mw, 1], aw[mw, 2], mb_w,
                    nbins=BAND_BINS_V6["F146"], expected_per_bin=wfirst_exp["F146"],
                    window_days=WINDOW_DAYS_V2, t_start=0.0,
                )

                mz = (az[:, 0] >= lo_t) & (az[:, 0] <= hi_clip)
                if np.isfinite(mb_z) and int(mz.sum()) >= 10:
                    arr_z, ok_bz = bin_band_v6(
                        az[mz, 0] - float(lo_t), az[mz, 1], az[mz, 2], mb_z,
                        nbins=BAND_BINS_V6["F087"], expected_per_bin=EXPECTED_PER_BIN["F087"],
                        window_days=WINDOW_DAYS_V2, t_start=0.0,
                    )
                    arr_z_wf, _ = bin_band_v6(
                        az[mz, 0] - float(lo_t), az[mz, 1], az[mz, 2], mb_z,
                        nbins=BAND_BINS_V6["F087"], expected_per_bin=wfirst_exp["F087"],
                        window_days=WINDOW_DAYS_V2, t_start=0.0,
                    )
                else:
                    arr_z = np.zeros((BAND_BINS_V6["F087"], IN_CH_V6), dtype=np.float32)
                    arr_z_wf = arr_z
                    ok_bz = False

                arr_k = np.zeros((BAND_BINS_V6["F213"], IN_CH_V6), dtype=np.float16)

                dm = np.abs(aw[mw, 1] - mb_w)
                z_val = dm / aw[mw, 2]
                t_mid = 0.5 * (float(lo_t) + hi_clip)
                is_t0 = (info["sim_type"] != "dccv") and (float(lo_t) <= info["t0_bjd"] <= hi_clip)
                is_off = (info["sim_type"] != "dccv") and (abs(t_mid - info["t0_bjd"]) > max(120.0, 5.0 * info["tE"]))

                f146_l.append(arr_w.astype(np.float16))
                f087_l.append(arr_z.astype(np.float16))
                f146_wf_l.append(arr_w_wf.astype(np.float16))
                f087_wf_l.append(arr_z_wf.astype(np.float16))
                f213_l.append(arr_k)
                pres_l.append([True, bool(ok_bz), False])
                dc_l.append(dc_num)
                seas_l.append(sei)
                typ_l.append(info["sim_type"])
                te_l.append(info["tE"])
                dchi2_l.append(info["dchi2_sl"])
                is_t0_seas_l.append(is_t0)
                is_offpeak_l.append(is_off)
                z_p995_l.append(float(np.percentile(z_val, 99.5)))
                amp_p995_l.append(float(np.percentile(dm, 99.5)))

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    members, q95_s1, ens_cal = _load_members_and_cal(ckpt_paths, ens_cal_path, device)

    f146_b = np.stack(f146_l, axis=0)
    f087_b = np.stack(f087_l, axis=0)
    f213_b = np.stack(f213_l, axis=0)
    pres_b = np.asarray(pres_l, dtype=np.bool_)

    # Score BOTH (a) survey-cadence-normalized WFIRST-2018 occupancy (5.94, 0.405) [PRIMARY]
    # and (b) raw Roman-2026 occupancy (7.4, 0.8) [unnormalized ablation]
    sc = _score_tensors_s1_and_ens(np.stack(f146_wf_l, axis=0), np.stack(f087_wf_l, axis=0), f213_b, pres_b, members, q95_s1, ens_cal, device, batch_size=512)
    sc_raw = _score_tensors_s1_and_ens(f146_b, f087_b, f213_b, pres_b, members, q95_s1, ens_cal, device, batch_size=512)
    sc["raw_roman_exp_ens_probs"] = sc_raw["ens_probs"]
    sc["dc_num"] = np.asarray(dc_l, dtype=np.int32)
    sc["season_idx"] = np.asarray(seas_l, dtype=np.int8)
    sc["sim_type"] = np.asarray(typ_l, dtype=str)
    sc["tE"] = np.asarray(te_l, dtype=np.float32)
    sc["dchi2_sl"] = np.asarray(dchi2_l, dtype=np.float64)
    sc["is_t0_season"] = np.asarray(is_t0_seas_l, dtype=np.bool_)
    sc["is_offpeak_season"] = np.asarray(is_offpeak_l, dtype=np.bool_)
    sc["z_p995"] = np.asarray(z_p995_l, dtype=np.float32)
    sc["amp_p995_mag"] = np.asarray(amp_p995_l, dtype=np.float32)
    sc["present"] = pres_b
    sc["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(f"[MDC2018] DONE: {len(meta_by_dc)} events -> {len(dc_l)} 2-band seasons scored in {sc['elapsed_s']}s", flush=True)
    return sc


@app.function(
    image=rmdc_image,
    gpu="A10G",
    cpu=4,
    memory=32768,
    volumes={"/vol": vol},
    timeout=1800,
)
def score_rmdc26_blind_tier(
    tier_name: str,
    url: str,
    is_flux: bool,
    ckpt_paths: List[str],
    ens_cal_path: str,
) -> Dict[str, Any]:
    """Score 100% of ALL blind RMDC26 Beginner (188 events) or Experienced (2,087 events) challenge tiers."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import torch

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.v2.classes_v2 import BAND_BINS_V6, IN_CH_V6
    from pipeline.v2.generators_v2 import WINDOW_DAYS_V2, bin_band_v6
    from scripts.eval_gulls_v2 import (
        DENSE_MIN_F146, EXPECTED_PER_BIN, MAG_ERR_COEFF, SEASON_GAP_D, SNR_THRESHOLD, _flux_to_mag_err,
    )

    t0 = time.perf_counter()
    local_pq = Path(f"/tmp/rmdc26_{tier_name}.parquet")
    _download_with_retries(url, local_pq, chunk_mb=4)

    cols = ["name", "bjd", "filt", "flux_uJy", "flux_err_uJy", "saturation_flag"] if is_flux else ["name", "bjd", "filt", "mag", "mag_err", "saturation_flag"]
    tbl = pq.read_table(str(local_pq), columns=cols)
    local_pq.unlink(missing_ok=True)

    # Filter unsaturated rows immediately in PyArrow to keep RAM compact
    unsat = pc.equal(tbl["saturation_flag"], 0)
    tbl = tbl.filter(unsat)

    names = pc.fill_null(tbl["name"].cast("string"), "").to_numpy(zero_copy_only=False)
    bjds = tbl["bjd"].to_numpy(zero_copy_only=False).astype(np.float64)
    filts = pc.fill_null(tbl["filt"].cast("string"), "").to_numpy(zero_copy_only=False)
    if is_flux:
        fl = tbl["flux_uJy"].to_numpy(zero_copy_only=False).astype(np.float64)
        fe = tbl["flux_err_uJy"].to_numpy(zero_copy_only=False).astype(np.float64)
        mags, merrs, ok_val = _flux_to_mag_err(fl, fe)
        del fl, fe
    else:
        mags = tbl["mag"].to_numpy(zero_copy_only=False).astype(np.float64)
        merrs = tbl["mag_err"].to_numpy(zero_copy_only=False).astype(np.float64)
        max_err_snr3 = MAG_ERR_COEFF / SNR_THRESHOLD
        ok_val = np.isfinite(mags) & np.isfinite(merrs) & (merrs > 1e-5) & (merrs <= max_err_snr3) & (mags > 0.0) & (mags < 40.0)
    del tbl

    ok_val &= np.isfinite(bjds)
    names, bjds, filts, mags, merrs = names[ok_val], bjds[ok_val], filts[ok_val], mags[ok_val], merrs[ok_val]

    ord_n = np.argsort(names, kind="mergesort")
    names, bjds, filts, mags, merrs = names[ord_n], bjds[ord_n], filts[ord_n], mags[ord_n], merrs[ord_n]
    u_names, starts, counts = np.unique(names, return_index=True, return_counts=True)

    f146_l, f087_l, f213_l, pres_l = [], [], [], []
    ev_name_l, ev_idx_l, seas_idx_l, mb_l, amp_l, z_l = [], [], [], [], [], []

    for si, (st, cnt) in enumerate(zip(starts, counts)):
        a, b_ = int(st), int(st + cnt)
        s_jd, s_m, s_e, s_f = bjds[a:b_], mags[a:b_], merrs[a:b_], filts[a:b_]

        mb_band: Dict[str, float] = {}
        for bd in ("F146", "F087", "F213"):
            mbm = s_f == bd
            if int(mbm.sum()) >= 10:
                mb_band[bd] = float(np.median(s_m[mbm]))
        if "F146" not in mb_band:
            continue

        f146_jds = np.sort(s_jd[s_f == "F146"])
        if f146_jds.size < DENSE_MIN_F146:
            continue
        gp = np.flatnonzero(np.diff(f146_jds) > SEASON_GAP_D)
        s_starts = np.r_[f146_jds[0], f146_jds[gp + 1]]
        s_ends = np.r_[f146_jds[gp], f146_jds[-1]]

        for sei, (lo_t, hi_t) in enumerate(zip(s_starts, s_ends)):
            hi_clip = min(float(hi_t), float(lo_t) + WINDOW_DAYS_V2)
            in_w = (s_jd >= lo_t) & (s_jd <= hi_clip)
            m146_w = in_w & (s_f == "F146")
            if int(m146_w.sum()) < DENSE_MIN_F146:
                continue

            feats_ev: Dict[str, np.ndarray] = {}
            pres_ev = [False, False, False]
            for bi, bd in enumerate(("F146", "F087", "F213")):
                mbw = in_w & (s_f == bd)
                if bd not in mb_band or int(mbw.sum()) < 10:
                    feats_ev[bd] = np.zeros((BAND_BINS_V6[bd], IN_CH_V6), dtype=np.float16)
                    pres_ev[bi] = False
                    continue
                arr, ok_b = bin_band_v6(
                    s_jd[mbw] - float(lo_t), s_m[mbw], s_e[mbw], mb_band[bd],
                    nbins=BAND_BINS_V6[bd], expected_per_bin=EXPECTED_PER_BIN[bd],
                    window_days=WINDOW_DAYS_V2, t_start=0.0,
                )
                feats_ev[bd] = arr.astype(np.float16)
                pres_ev[bi] = bool(ok_b)

            if not pres_ev[0]:
                continue
            dm = np.abs(s_m[m146_w] - mb_band["F146"])
            z_val = dm / s_e[m146_w]
            f146_l.append(feats_ev["F146"])
            f087_l.append(feats_ev["F087"])
            f213_l.append(feats_ev["F213"])
            pres_l.append(pres_ev)
            ev_name_l.append(str(u_names[si]))
            ev_idx_l.append(si)
            seas_idx_l.append(sei)
            mb_l.append(mb_band["F146"])
            amp_l.append(float(np.percentile(dm, 99.5)))
            z_l.append(float(np.percentile(z_val, 99.5)))

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    members, q95_s1, ens_cal = _load_members_and_cal(ckpt_paths, ens_cal_path, device)

    f146_b = np.stack(f146_l, axis=0)
    f087_b = np.stack(f087_l, axis=0)
    f213_b = np.stack(f213_l, axis=0)
    pres_b = np.asarray(pres_l, dtype=np.bool_)

    sc = _score_tensors_s1_and_ens(f146_b, f087_b, f213_b, pres_b, members, q95_s1, ens_cal, device, batch_size=512)
    sc["tier_name"] = tier_name
    sc["n_unique_events"] = int(u_names.size)
    sc["event_name"] = np.asarray(ev_name_l, dtype=str)
    sc["event_idx"] = np.asarray(ev_idx_l, dtype=np.int32)
    sc["season_idx"] = np.asarray(seas_idx_l, dtype=np.int8)
    sc["m_base"] = np.asarray(mb_l, dtype=np.float32)
    sc["amp_p995_mag"] = np.asarray(amp_l, dtype=np.float32)
    sc["z_p995"] = np.asarray(z_l, dtype=np.float32)
    sc["present"] = pres_b
    sc["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(f"[BLIND {tier_name}] DONE: {u_names.size:,} events -> {len(ev_idx_l):,} seasons scored in {sc['elapsed_s']}s", flush=True)
    return sc


def _peak_season_mask(group_ids: np.ndarray, score_metric: np.ndarray) -> np.ndarray:
    """Return boolean mask selecting the single highest-excursion season per unique star/event."""
    mask = np.zeros(group_ids.size, dtype=bool)
    best: Dict[int, Tuple[float, int]] = {}
    for idx, (gid, val) in enumerate(zip(group_ids, score_metric)):
        g = int(gid)
        v = float(val)
        if g not in best or v > best[g][0]:
            best[g] = (v, idx)
    for _, idx in best.values():
        mask[idx] = True
    return mask


@app.local_entrypoint()
def main(
    out_dir: str = "checkpoints/v22_roman_all5",
    ml_workers: int = 10,
    skip_ml: bool = False,
    skip_fp: bool = False,
    skip_mdc2018: bool = False,
    skip_blind: bool = False,
):
    import pandas as pd

    sys.path.insert(0, str(REPO_ROOT))
    from pipeline.v2.classes_v2 import CLASS_NAMES_V2, N_CLASSES_V2
    from scripts.eval_gulls_v2 import SWEEP_THRS, _recall_at_fpr, _weighted_mean
    from scripts.train_v2_local_ssd import _binary_roc_pr_auc

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    ckpt_list = list(DEFAULT_CKPTS)

    def _summarize_slice(res: Dict[str, Any], smask: np.ndarray, tag: str) -> Dict[str, Any]:
        p_key = "s1_probs" if tag == "seed1" else "ens_probs"
        m95_key = "s1_m95" if tag == "seed1" else "ens_m95"
        m99_key = "s1_m99" if tag == "seed1" else "ens_m99"
        sz_key = "s1_set_sz" if tag == "seed1" else "ens_set_sz"
        probs = res[p_key][smask]
        preds = probs.argmax(axis=1)
        p_np = probs[:, 3]
        p_ul = probs[:, 1] + probs[:, 2] + probs[:, 3]
        return {
            "n": int(smask.sum()),
            "argmax_distribution": {CLASS_NAMES_V2[c]: round(float((preds == c).mean()), 4) for c in range(N_CLASSES_V2)},
            "ulens_argmax_frac": round(float(np.isin(preds, [1, 2, 3]).mean()), 5),
            "p_ulens_ge_050": round(float((p_ul >= 0.50).mean()), 5),
            "p_nonpspl_ge_050": round(float((p_np >= 0.50).mean()), 5),
            "p_nonpspl_ge_09042": round(float((p_np >= 0.9042405486106873).mean()), 5),
            "p_nonpspl_ge_095": round(float((p_np >= 0.95).mean()), 5),
            "p_nonpspl_ge_099": round(float((p_np >= 0.99).mean()), 5),
            "mahalanobis_gt95_frac": round(float(res[m95_key][smask].mean()), 4),
            "mahalanobis_gt99_frac": round(float(res[m99_key][smask].mean()), 4),
            "mondrian_mean_set_size": round(float(res[sz_key][smask].mean()), 3),
            "mean_jsd": round(float(res["ens_jsd"][smask].mean()), 5) if tag == "ens3_postcal" else 0.0,
        }

    # =========================================================================
    # PHASE 1: FalsePositives (10 files) + MDC2018 (1) + Beginner (1) + Experienced (1)
    # Spawn ALL asynchronously so Modal schedules up to 10 A10G GPUs simultaneously!
    # =========================================================================
    fp_handles = []
    if not skip_fp:
        print(f"=== [Phase 1] Spawning 10 A10G jobs on ALL 10 RGES-PIT/FalsePositives files (7,449 real stars) ===")
        fp_handles = [score_rmdc26_fp_file.spawn(fn, ckpt_list, DEFAULT_ENS_CAL) for fn in FP_FILES]

    mdc_handle = None
    if not skip_mdc2018:
        print("=== [Phase 1] Spawning A10G job on 2018 WFIRST/Roman Data Challenge (293 events, 2-band) ===")
        mdc_handle = score_mdc2018.spawn(ckpt_list, DEFAULT_ENS_CAL)

    blind_handles: Dict[str, Any] = {}
    if not skip_blind:
        print("=== [Phase 1] Spawning 2 A10G jobs on Blind RMDC26 Beginner (188) + Experienced (2,087) ===")
        blind_handles["beginner"] = score_rmdc26_blind_tier.spawn("beginner", BEG_URL, False, ckpt_list, DEFAULT_ENS_CAL)
        blind_handles["experienced"] = score_rmdc26_blind_tier.spawn("experienced", EXP_URL, True, ckpt_list, DEFAULT_ENS_CAL)

    # Collect Dataset #2: RGES-PIT/FalsePositives
    fp_summary: Dict[str, Any] = {}
    if fp_handles:
        fp_results = [h.get() for h in fp_handles]
        for res in fp_results:
            vt = str(res["vartype"])
            n_win = int(res["ens_probs"].shape[0])
            s0 = res["season_idx"] == 0
            act = (res["amp_p995_mag"] >= 0.03) | (res["z_p995"] >= 5.0)
            pk = _peak_season_mask(res["star_idx"], res["z_p995"])
            entry: Dict[str, Any] = {
                "n_unique_stars": int(res["n_unique_stars"]),
                "n_star_seasons": n_win,
                "n_active_seasons": int(act.sum()),
                "n_peak_seasons": int(pk.sum()),
                "band_presence": {
                    "F146": round(float(res["present"][:, 0].mean()), 4),
                    "F087": round(float(res["present"][:, 1].mean()), 4),
                    "F213": round(float(res["present"][:, 2].mean()), 4),
                },
            }
            for tag in ("seed1", "ens3_postcal"):
                block: Dict[str, Any] = {}
                for sub_name, smask in (
                    ("all_seasons", np.ones(n_win, dtype=bool)),
                    ("season0_unique_stars", s0),
                    ("peak_season_per_star", pk),
                    ("active_seasons", act),
                ):
                    if int(smask.sum()) > 0:
                        block[sub_name] = _summarize_slice(res, smask, tag)
                entry[tag] = block
            fp_summary[vt] = entry
        (dest / "rmdc26_false_positives_all.json").write_text(json.dumps({
            "dataset": "RGES-PIT/FalsePositives (100% of ALL 7,449 REAL OGLE + UKIRT + TESS stars translated to Roman F146/F087/F213)",
            "revision": FP_REV,
            "by_vartype": fp_summary,
        }, indent=2))
        print(f"Saved Dataset #2 (FalsePositives) -> {dest / 'rmdc26_false_positives_all.json'}")

    # Collect Dataset #3: 2018 WFIRST/Roman Data Challenge (Zenodo 18041245)
    mdc_summary: Dict[str, Any] = {}
    if mdc_handle is not None:
        mres = mdc_handle.get()
        styp = mres["sim_type"]
        te = mres["tE"]
        dchi2 = mres["dchi2_sl"]
        is_t0 = mres["is_t0_season"]
        is_off = mres["is_offpeak_season"]
        pk_all = _peak_season_mask(mres["dc_num"], mres["z_p995"])

        mdc_slices = {
            "dccv_peak_season": (styp == "dccv") & pk_all,
            "dccv_all_seasons": (styp == "dccv"),
            "dcnormffp_ffp_tE_lt_1d_t0season": (styp == "dcnormffp") & (te < 1.0) & is_t0,
            "dcnormffp_pspl_tE_ge_1d_t0season": (styp == "dcnormffp") & (te >= 1.0) & is_t0,
            "ombin_t0season": (styp == "ombin") & is_t0,
            "ombin_dchi2_ge_500_t0season": (styp == "ombin") & is_t0 & (dchi2 >= 500.0),
            "omcassan_t0season": (styp == "omcassan") & is_t0,
            "omcassan_dchi2_ge_500_t0season": (styp == "omcassan") & is_t0 & (dchi2 >= 500.0),
            "ulens_offpeak_quiescent_seasons": is_off,
        }
        mdc_summary = {
            "dataset": "2018 WFIRST/Roman Microlensing Data Challenge (Zenodo 18041245, 2-band W149+Z087 ONLY, F213 absent)",
            "expected_per_bin_primary": {"F146_W149": 5.937, "F087_Z087": 0.405},
            "unnormalized_roman_exp_ablation": {
                "offpeak_flat_frac": round(float((mres["raw_roman_exp_ens_probs"][is_off].argmax(axis=1) == 0).mean()), 4),
                "offpeak_transit_frac": round(float((mres["raw_roman_exp_ens_probs"][is_off].argmax(axis=1) == 4).mean()), 4),
                "offpeak_nonpspl_ge_09042": round(float((mres["raw_roman_exp_ens_probs"][is_off, 3] >= 0.9042405486106873).mean()), 5),
            },
            "n_seasons_scored": int(mres["dc_num"].size),
            "band_presence": {
                "F146_W149": round(float(mres["present"][:, 0].mean()), 4),
                "F087_Z087": round(float(mres["present"][:, 1].mean()), 4),
                "F213": round(float(mres["present"][:, 2].mean()), 4),
            },
        }
        for tag, p_key, c_key in (("seed1", "s1_probs", "s1_cond_l"), ("ens3_postcal", "ens_probs", "ens_cond_l")):
            by_s = {sn: _summarize_slice(mres, sm, tag) for sn, sm in mdc_slices.items() if int(sm.sum()) > 0}
            disc = {}
            m_neg = mdc_slices["dcnormffp_pspl_tE_ge_1d_t0season"]
            p_np = mres[p_key][:, 3].astype(np.float64)
            c_l = mres[c_key].astype(np.float64)
            for pk_name, lbl in (
                ("ombin_t0season", "ombin_vs_pspl"),
                ("omcassan_t0season", "omcassan_vs_pspl"),
                ("omcassan_dchi2_ge_500_t0season", "omcassan_dchi2ge500_vs_pspl"),
            ):
                mp = mdc_slices[pk_name]
                if int(mp.sum()) > 0 and int(m_neg.sum()) > 0:
                    yb = np.r_[np.ones(int(mp.sum()), dtype=np.int64), np.zeros(int(m_neg.sum()), dtype=np.int64)]
                    rr, pr = _binary_roc_pr_auc(np.r_[p_np[mp], p_np[m_neg]], yb)
                    rc, pc_ = _binary_roc_pr_auc(np.r_[c_l[mp], c_l[m_neg]], yb)
                    disc[lbl] = {
                        "n_pos": int(mp.sum()), "n_neg": int(m_neg.sum()),
                        "raw_p_nonpspl": {"roc_auc": round(rr, 4), "pr_auc": round(pr, 4)},
                        "cond_p_nonpspl": {"roc_auc": round(rc, 4), "pr_auc": round(pc_, 4)},
                    }
            # Also Real OGLE CV (Eruptive, class 8) vs Microlensing discrimination on 2018 WFIRST data!
            m_cv = mdc_slices["dccv_peak_season"]
            m_ul = mdc_slices["dcnormffp_pspl_tE_ge_1d_t0season"] | mdc_slices["ombin_t0season"] | mdc_slices["omcassan_t0season"]
            if int(m_cv.sum()) > 0 and int(m_ul.sum()) > 0:
                yb_cv = np.r_[np.ones(int(m_cv.sum()), dtype=np.int64), np.zeros(int(m_ul.sum()), dtype=np.int64)]
                c_erup = CLASS_NAMES_V2.index("Eruptive")
                s_cv = np.r_[mres[p_key][m_cv, c_erup], mres[p_key][m_ul, c_erup]]
                rcv, pcv = _binary_roc_pr_auc(s_cv, yb_cv)
                disc["dccv_vs_ulens_pEruptive"] = {"n_pos": int(m_cv.sum()), "n_neg": int(m_ul.sum()), "roc_auc": round(rcv, 4), "pr_auc": round(pcv, 4)}
            mdc_summary[tag] = {"by_group": by_s, "discrimination": disc}
        (dest / "wfirst_mdc2018_all.json").write_text(json.dumps(mdc_summary, indent=2))
        print(f"Saved Dataset #3 (WFIRST 2018 Data Challenge) -> {dest / 'wfirst_mdc2018_all.json'}")

    # Collect Datasets #4 & #5: Blind RMDC26 Beginner & Experienced
    blind_summary: Dict[str, Any] = {}
    for tname, bh in blind_handles.items():
        bres = bh.get()
        n_win = int(bres["ens_probs"].shape[0])
        pk = _peak_season_mask(bres["event_idx"], bres["z_p995"])
        non_pk = ~pk
        entry = {
            "n_unique_events": int(bres["n_unique_events"]),
            "n_star_seasons": n_win,
            "n_peak_seasons": int(pk.sum()),
            "band_presence": {
                "F146": round(float(bres["present"][:, 0].mean()), 4),
                "F087": round(float(bres["present"][:, 1].mean()), 4),
                "F213": round(float(bres["present"][:, 2].mean()), 4),
            },
        }
        for tag in ("seed1", "ens3_postcal"):
            entry[tag] = {
                "all_seasons": _summarize_slice(bres, np.ones(n_win, dtype=bool), tag),
                "peak_season_per_event": _summarize_slice(bres, pk, tag),
                "non_peak_seasons": _summarize_slice(bres, non_pk, tag) if int(non_pk.sum()) > 0 else {},
            }
        # Save top-15 highest-confidence NonPSPL blind candidates (Ens3 Post-Cal)
        pk_idx = np.flatnonzero(pk)
        ep = bres["ens_probs"][pk_idx]
        ord_np = np.argsort(-ep[:, 3])[:15]
        entry["top15_blind_nonpspl_candidates"] = [
            {
                "event_name": str(bres["event_name"][pk_idx[i]]),
                "season_idx": int(bres["season_idx"][pk_idx[i]]),
                "p_nonpspl": round(float(ep[i, 3]), 5),
                "p_pspl": round(float(ep[i, 1]), 5),
                "p_ffp": round(float(ep[i, 2]), 5),
                "jsd": round(float(bres["ens_jsd"][pk_idx[i]]), 5),
                "maha_gt95": bool(bres["ens_m95"][pk_idx[i]]),
                "mondrian_set_sz": int(bres["ens_set_sz"][pk_idx[i]]),
            }
            for i in ord_np
        ]
        blind_summary[tname] = entry
    if blind_summary:
        (dest / "rmdc26_blind_tiers_all.json").write_text(json.dumps({
            "dataset": "Official Active Blind RMDC26 Competition Test Sets (Beginner 188 + Experienced 2,087)",
            "revisions": {"beginner": BEG_REV, "experienced": EXP_REV},
            "tiers": blind_summary,
        }, indent=2))
        print(f"Saved Datasets #4 & #5 (Blind Beginner & Experienced) -> {dest / 'rmdc26_blind_tiers_all.json'}")

    # =========================================================================
    # PHASE 2: Dataset #1 — 100% of ALL ~90,328 RGES-PIT/MachineLearning Events!
    # =========================================================================
    ml_summary: Dict[str, Any] = {}
    if not skip_ml:
        print("\n=== [Phase 2] Syncing RMDC26 meta/epoch tables once to Modal Volume ===")
        sync_rmdc26_meta.remote()
        print(f"=== [Phase 2] Launching {ml_workers} parallel Modal A10G GPUs on 100% of ALL ~90,328 RMDC26/MachineLearning events ===")
        parts = list(score_rmdc26_ml_partition.starmap([(i, ml_workers, ckpt_list, DEFAULT_ENS_CAL, 1600) for i in range(ml_workers)]))
        non_empty = [p for p in parts if "event_id" in p and len(p["event_id"]) > 0]
        arr_keys = [k for k in non_empty[0] if isinstance(non_empty[0][k], np.ndarray)]
        all_ml = {k: np.concatenate([p[k] for p in non_empty], axis=0) for k in arr_keys}
        total_skipped = sum(int(p.get("skipped", 0)) for p in parts)

        np.savez_compressed(dest / "rmdc26_ml_all_predictions.npz", **all_ml)

        dense = all_ml["dense"]
        lc = all_ml["lab_code"]  # 0=1S1L, 1=1S2L, 2=2S2L
        te = all_ml["tE"]
        fw = all_ml["final_weight"]
        eids = all_ml["event_id"]

        slices = {
            "RMDC26_1S1L_ML_all_dense": dense & (lc == 0) & (te >= 1.0),
            "RMDC26_1S1L_ML_tE_ge_1p5_dense": dense & (lc == 0) & (te >= 1.5),
            "RMDC26_1S1L_SUBDAY_all_dense": dense & (lc == 0) & (te < 1.0),
            "RMDC26_1S2L_ML_all_dense": dense & (lc == 1) & (te >= 1.0),
            "RMDC26_1S2L_SUBDAY_all_dense": dense & (lc == 1) & (te < 1.0),
            "RMDC26_2S2L_ML_all_dense": dense & (lc == 2) & (te >= 1.0),
            "RMDC26_2S2L_SUBDAY_all_dense": dense & (lc == 2) & (te < 1.0),
        }

        def _summarize_model(p_key: str, cond_key: str, m95_key: str, m99_key: str, sz_key: str, inc_pf_key: str, inc_np_key: str, is_ens: bool) -> Dict[str, Any]:
            probs = all_ml[p_key].astype(np.float64)
            cond_l = all_ml[cond_key].astype(np.float64)
            preds = probs.argmax(axis=1)
            p_np = probs[:, 3]
            by_g: Dict[str, Any] = {}
            for gname, mask in slices.items():
                cnt = int(mask.sum())
                if cnt == 0:
                    continue
                w_g = np.where(np.isfinite(fw[mask]) & (fw[mask] > 0.0), fw[mask], 0.0)
                n_eff = float((w_g.sum() ** 2) / max(float(np.sum(w_g ** 2)), 1e-30)) if w_g.sum() > 0 else 0.0
                dist = {CLASS_NAMES_V2[c]: round(float((preds[mask] == c).mean()), 4) for c in range(N_CLASSES_V2)}
                by_g[gname] = {
                    "n_dense": cnt,
                    "n_eff_weighted": round(n_eff, 1),
                    "band_presence": {
                        "F146": round(float(all_ml["present"][mask, 0].mean()), 4),
                        "F087": round(float(all_ml["present"][mask, 1].mean()), 4),
                        "F213": round(float(all_ml["present"][mask, 2].mean()), 4),
                    },
                    "argmax_distribution": dist,
                    "argmax_nonpspl_weighted": round(_weighted_mean((preds[mask] == 3).astype(float), w_g), 4),
                    "argmax_ffp_weighted": round(_weighted_mean((preds[mask] == 2).astype(float), w_g), 4),
                    "ulens_superclass_frac": round(float(np.isin(preds[mask], [1, 2, 3]).mean()), 4),
                    "p_nonpspl_over_thr": {f"p>={t:g}": round(float((p_np[mask] >= t).mean()), 5) for t in SWEEP_THRS},
                    "p_nonpspl_over_thr_weighted": {f"p>={t:g}": round(_weighted_mean((p_np[mask] >= t).astype(float), w_g), 5) for t in SWEEP_THRS},
                    "median_p_nonpspl": round(float(np.median(p_np[mask])), 4),
                    "mahalanobis_gt95_frac": round(float(all_ml[m95_key][mask].mean()), 4),
                    "mahalanobis_gt99_frac": round(float(all_ml[m99_key][mask].mean()), 4),
                    "mondrian_mean_set_size": round(float(all_ml[sz_key][mask].mean()), 3),
                    "mondrian_covers_pspl_or_ffp": round(float(all_ml[inc_pf_key][mask].mean()), 4),
                    "mondrian_covers_nonpspl": round(float(all_ml[inc_np_key][mask].mean()), 4),
                    "mean_ensemble_jsd": round(float(all_ml["ens_jsd"][mask].mean()), 5) if is_ens else 0.0,
                }
            disc: Dict[str, Any] = {}
            m1 = slices["RMDC26_1S1L_ML_all_dense"]
            for pk, lbl in (("RMDC26_1S2L_ML_all_dense", "1S2L_vs_1S1L"), ("RMDC26_2S2L_ML_all_dense", "2S2L_vs_1S1L")):
                mp = slices[pk]
                y_b = np.r_[np.ones(int(mp.sum()), dtype=np.int64), np.zeros(int(m1.sum()), dtype=np.int64)]
                s_r = np.r_[p_np[mp], p_np[m1]]
                s_c = np.r_[cond_l[mp], cond_l[m1]]
                rr, pr = _binary_roc_pr_auc(s_r, y_b)
                rc, pc_ = _binary_roc_pr_auc(s_c, y_b)
                disc[lbl] = {
                    "n_pos": int(mp.sum()), "n_neg": int(m1.sum()),
                    "raw_p_nonpspl": {"roc_auc": round(rr, 4), "pr_auc": round(pr, 4), "recall_at_1s1l_fpr": _recall_at_fpr(y_b, s_r)},
                    "cond_p_nonpspl": {"roc_auc": round(rc, 4), "pr_auc": round(pc_, 4), "recall_at_1s1l_fpr": _recall_at_fpr(y_b, s_c)},
                }
            return {"by_group": by_g, "discrimination": disc}

        # Exact 1-to-1 match against ALL 56,975 events in published validation/gulls/rmdc26_scores.csv.gz!
        v1_matched: Dict[str, Any] = {}
        csv_p = REPO_ROOT / "validation" / "gulls" / "rmdc26_scores.csv.gz"
        if csv_p.is_file():
            df = pd.read_csv(csv_p)
            df["v1_ens3"] = (df["fspl5s_seasons_g08"] + df["fspl5s_seasons_g08_s2"] + df["fspl5s_seasons_g08_s3"]) / 3.0
            v2_df = pd.DataFrame({
                "event_id": eids,
                "v22_s1_raw": all_ml["s1_probs"][:, 3].astype(np.float64),
                "v22_s1_cond": all_ml["s1_cond_l"].astype(np.float64),
                "v22_ens3_raw": all_ml["ens_probs"][:, 3].astype(np.float64),
                "v22_ens3_cond": all_ml["ens_cond_l"].astype(np.float64),
            })
            mg = df.merge(v2_df, on="event_id", how="inner")
            s1l = mg[mg["sim_label"] == "RMDC26_1S1L_ML"]
            s2l = mg[mg["sim_label"] == "RMDC26_1S2L_ML"]
            s22 = mg[mg["sim_label"] == "RMDC26_2S2L_ML"]
            v1_matched["n_exact_matched_total"] = int(len(mg))
            v1_matched["n_by_class"] = {"1S1L": int(len(s1l)), "1S2L": int(len(s2l)), "2S2L": int(len(s22))}
            comp: Dict[str, Any] = {}
            for col in ("shipped", "ft_g08e12", "fspl5s_seasons_g08", "v1_ens3", "v22_s1_raw", "v22_s1_cond", "v22_ens3_raw", "v22_ens3_cond"):
                c_res: Dict[str, Any] = {}
                if not col.endswith("_cond"):
                    c_res["fa_1s1l_at_09042"] = round(float((s1l[col] >= 0.9042405486106873).mean()), 5)
                    c_res["rec_1s2l_at_09042"] = round(float((s2l[col] >= 0.9042405486106873).mean()), 5)
                    c_res["rec_2s2l_at_09042"] = round(float((s22[col] >= 0.9042405486106873).mean()), 5)
                    # Also exact final_weight-weighted FA & Recall!
                    w1 = s1l["weight"].to_numpy(dtype=np.float64)
                    w2 = s2l["weight"].to_numpy(dtype=np.float64)
                    w22 = s22["weight"].to_numpy(dtype=np.float64)
                    c_res["fa_1s1l_at_09042_weighted"] = round(_weighted_mean((s1l[col].to_numpy() >= 0.9042405486106873).astype(float), w1), 5)
                    c_res["rec_1s2l_at_09042_weighted"] = round(_weighted_mean((s2l[col].to_numpy() >= 0.9042405486106873).astype(float), w2), 5)
                    c_res["rec_2s2l_at_09042_weighted"] = round(_weighted_mean((s22[col].to_numpy() >= 0.9042405486106873).astype(float), w22), 5)
                for lbl, pos_df in (("1S2L_vs_1S1L", s2l), ("2S2L_vs_1S1L", s22)):
                    yb = np.r_[np.ones(len(pos_df), dtype=np.int64), np.zeros(len(s1l), dtype=np.int64)]
                    scv = np.r_[pos_df[col].to_numpy(dtype=np.float64), s1l[col].to_numpy(dtype=np.float64)]
                    ra, pa = _binary_roc_pr_auc(scv, yb)
                    c_res[lbl] = {"roc_auc": round(ra, 4), "pr_auc": round(pa, 4), "recall_at_1s1l_fpr": _recall_at_fpr(yb, scv)}
                comp[col] = c_res
            v1_matched["matched_comparison"] = comp

        ml_summary = {
            "dataset": "RGES-PIT/MachineLearning (100% of ALL high-cadence detectable GULLS events, strictly zero-shot)",
            "revision": ML_REV,
            "n_scored_total": int(eids.size),
            "n_dense_total": int(dense.sum()),
            "n_skipped": int(total_skipped),
            "seed1": _summarize_model("s1_probs", "s1_cond_l", "s1_m95", "s1_m99", "s1_set_sz", "s1_inc_pspl_ffp", "s1_inc_nonpspl", False),
            "ens3_postcal": _summarize_model("ens_probs", "ens_cond_l", "ens_m95", "ens_m99", "ens_set_sz", "ens_inc_pspl_ffp", "ens_inc_nonpspl", True),
            "exact_56975_v1_comparison": v1_matched,
        }
        (dest / "rmdc26_ml_all_summary.json").write_text(json.dumps(ml_summary, indent=2))
        print(f"Saved Dataset #1 (MachineLearning 90k) -> {dest / 'rmdc26_ml_all_summary.json'}")

    # =========================================================================
    # PRINT EXECUTIVE SUMMARY ACROSS ALL 5 ROMAN DATASETS
    # =========================================================================
    print("\n===============================================================================")
    print("  ALL-5 ROMAN / WFIRST ZERO-SHOT BENCHMARK COMPLETE! (Ens3 Post-Calibrated)")
    print("===============================================================================")
    if fp_summary:
        print("\n[2] RGES-PIT/FalsePositives (7,449 REAL OGLE/UKIRT/TESS stars -> ~44,700 seasons):")
        for vt, blk in fp_summary.items():
            a = blk["ens3_postcal"]["all_seasons"]
            pk = blk["ens3_postcal"].get("peak_season_per_star", a)
            top3 = ", ".join(f"{k}:{v*100:.1f}%" for k, v in sorted(pk["argmax_distribution"].items(), key=lambda kv: -kv[1])[:3])
            print(f"  {vt:6s} ({blk['n_unique_stars']:4d}*, {a['n']:5d}s) | NonPSPL@0.904={a['p_nonpspl_ge_09042']*100:5.2f}% | Maha95={a['mahalanobis_gt95_frac']*100:5.1f}% | JSD={a['mean_jsd']:.4f} | PeakTop3: {top3}")
    if mdc_summary:
        print("\n[3] 2018 WFIRST/Roman Data Challenge (293 events, 2-band W149+Z087 ONLY, F213 ABSENT):")
        for gn, d in mdc_summary["ens3_postcal"]["by_group"].items():
            top2 = ", ".join(f"{k}:{v*100:.1f}%" for k, v in sorted(d["argmax_distribution"].items(), key=lambda kv: -kv[1])[:2])
            print(f"  {gn:35s} (N={d['n']:4d}) | NonPSPL@0.904={d['p_nonpspl_ge_09042']*100:5.1f}% | Maha95={d['mahalanobis_gt95_frac']*100:5.1f}% | Top2: {top2}")
        for dn, dd in mdc_summary["ens3_postcal"]["discrimination"].items():
            print(f"    disc {dn:28s}: {dd}")
    if blind_summary:
        print("\n[4-5] Official Active Blind RMDC26 Tiers (Beginner 188 + Experienced 2,087):")
        for tn, blk in blind_summary.items():
            pk = blk["ens3_postcal"]["peak_season_per_event"]
            npk = blk["ens3_postcal"]["non_peak_seasons"]
            top4 = ", ".join(f"{k}:{v*100:.1f}%" for k, v in sorted(pk["argmax_distribution"].items(), key=lambda kv: -kv[1])[:4])
            print(f"  {tn:12s} ({blk['n_unique_events']:4d} ev, {blk['n_star_seasons']:5d} seas) | NonPeak Flat={npk.get('argmax_distribution',{}).get('Flat',0)*100:.1f}% | Peak Maha95={pk['mahalanobis_gt95_frac']*100:.1f}% | PeakTop4: {top4}")
    if ml_summary and "exact_56975_v1_comparison" in ml_summary:
        mc = ml_summary["exact_56975_v1_comparison"].get("matched_comparison", {})
        print(f"\n[1] RGES-PIT/MachineLearning EXACT MATCHED {ml_summary['exact_56975_v1_comparison'].get('n_exact_matched_total', 0):,} EVENTS:")
        for col, d in mc.items():
            r12 = d["1S2L_vs_1S1L"]
            fa_s = f"FA@0.904={d['fa_1s1l_at_09042']*100:5.2f}% Rec1S2L={d['rec_1s2l_at_09042']*100:5.2f}%" if "fa_1s1l_at_09042" in d else " (cond score)                  "
            print(f"  {col:20s} | {fa_s} | 1S2L ROC={r12['roc_auc']:.4f} PR={r12['pr_auc']:.4f} Rec@1%={r12['recall_at_1s1l_fpr']['fpr<=0.01']*100:.1f}% Rec@5%={r12['recall_at_1s1l_fpr']['fpr<=0.05']*100:.1f}%")
        sd_ens = ml_summary["ens3_postcal"]["by_group"].get("RMDC26_1S1L_SUBDAY_all_dense", {})
        if sd_ens:
            print(f"  ALL {sd_ens['n_dense']:,} SUB-DAY 1S1L (tE < 1 d): FFP={sd_ens['argmax_distribution']['FFP']*100:.2f}% (wt {sd_ens['argmax_ffp_weighted']*100:.2f}%) | NonPSPL FA@0.904={sd_ens['p_nonpspl_over_thr']['p>=0.9042']*100:.3f}% | Maha95={sd_ens['mahalanobis_gt95_frac']*100:.2f}%")
