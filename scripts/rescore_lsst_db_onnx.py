"""Rescore all stored Rubin/LSST alerts in `lsst_broker.db` using an ONNX `BinML-LSST` bundle.

Zero PyTorch / SciPy dependencies — runs cleanly inside the lightweight production Lightsail container
(`onnxruntime-cpu`, `max_batch_size=4`, WAL-safe 250-row transactions so the live API never blocks).
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broker.lsst_scorer import OnnxLSSTEnsembleScorer
from pipeline.lsst.features_lsst import MAX_SEQ_LEN_LSST
from pipeline.lsst.features_lsst_v2 import encode_lsst_metadata_v2, tokenize_lsst_v2_lightcurve


def rescore_db(db_path: Path, bundle_dir: Path, *, batch_commit: int = 250, threads: int = 2, max_obs: int | None = None) -> Dict[str, Any]:
    t0 = time.time()
    scorer = OnnxLSSTEnsembleScorer(bundle_dir, intra_op_threads=threads, max_batch_size=4)
    print(f"[rescore] Loaded bundle: {scorer.info()['bundle_version']} ({scorer.n_members}x ONNX)", flush=True)

    con = sqlite3.connect(str(db_path), timeout=60.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")

    if max_obs is not None:
        rows = list(
            con.execute(
                "SELECT dia_object_id, ra_deg, dec_deg, hostgal_photoz, hostgal_photoz_err, lc_blob "
                "FROM lsst_alerts WHERE lc_blob IS NOT NULL AND n_valid_obs <= ?",
                (int(max_obs),),
            )
        )
    else:
        rows = list(
            con.execute(
                "SELECT dia_object_id, ra_deg, dec_deg, hostgal_photoz, hostgal_photoz_err, lc_blob "
                "FROM lsst_alerts WHERE lc_blob IS NOT NULL"
            )
        )
    total = len(rows)
    print(f"[rescore] Rescoring {total:,} alerts in {db_path}...", flush=True)

    cls_counts: collections.Counter[str] = collections.Counter()
    n_ood95 = 0
    n_ood99 = 0
    n_c99 = 0
    n_done = 0
    n_skip = 0

    tok_buf: List[Dict[str, np.ndarray]] = []
    oid_buf: List[str] = []
    pending_updates: List[tuple] = []

    def _flush_scores() -> None:
        nonlocal n_ood95, n_ood99, n_c99, n_done
        if not tok_buf:
            return
        res_list = scorer.score_batch(tok_buf)
        for oid, sc in zip(oid_buf, res_list):
            cls_counts[sc["top_class"]] += 1
            if sc["is_ood_95"]:
                n_ood95 += 1
            if sc["is_ood_99"]:
                n_ood99 += 1
            if sc["is_class99_anomaly_candidate"]:
                n_c99 += 1
            pending_updates.append((
                str(sc["top_class"]),
                float(sc["top_prob"]),
                str(sc["top_class_plasticc"]),
                float(sc["top_prob_plasticc"]),
                json.dumps(sc["probabilities"], separators=(",", ":")),
                json.dumps(sc["probabilities_plasticc"], separators=(",", ":")),
                json.dumps(sc["superclass_probabilities"], separators=(",", ":")),
                json.dumps(sc["conformal_set_95"], separators=(",", ":")),
                int(sc["conformal_set_size"]),
                json.dumps(sc["conformal_set_95_plasticc"], separators=(",", ":")),
                float(sc["mahalanobis_norm_score"]),
                1 if sc["is_ood_95"] else 0,
                1 if sc["is_ood_99"] else 0,
                float(sc["epistemic_jsd"]),
                1 if sc["is_class99_anomaly_candidate"] else 0,
                oid,
            ))
            n_done += 1
        tok_buf.clear()
        oid_buf.clear()

    def _commit_updates() -> None:
        if not pending_updates:
            return
        con.executemany(
            """
            UPDATE lsst_alerts SET
                top_class_sky = ?,
                top_prob_sky = ?,
                top_class_pl = ?,
                top_prob_pl = ?,
                probs_sky_json = ?,
                probs_pl_json = ?,
                superclass_sky_json = ?,
                conformal_set_sky_json = ?,
                conformal_set_size_sky = ?,
                conformal_set_pl_json = ?,
                mahalanobis_norm = ?,
                is_ood_95 = ?,
                is_ood_99 = ?,
                epistemic_jsd = ?,
                is_class99_anomaly = ?
            WHERE dia_object_id = ?
            """,
            pending_updates,
        )
        con.commit()
        pending_updates.clear()

    for r in rows:
        try:
            lc = json.loads(zlib.decompress(r["lc_blob"]))
            mjd = np.asarray(lc["mjd"], dtype=np.float64)
            if mjd.size == 0:
                n_skip += 1
                continue
            ra = float(r["ra_deg"]) if r["ra_deg"] is not None else 0.0
            dec = float(r["dec_deg"]) if r["dec_deg"] is not None else 0.0
            pz = float(r["hostgal_photoz"]) if r["hostgal_photoz"] is not None else None
            pze = float(r["hostgal_photoz_err"]) if r["hostgal_photoz_err"] is not None else None
            mv = encode_lsst_metadata_v2(
                ra_deg=ra,
                dec_deg=dec,
                hostgal_photoz=pz,
                hostgal_photoz_err=pze,
                mwebv=None,
                hostgal_nmatch=1 if (pz is not None and pz > 0.0) else 0,
            )
            tok = tokenize_lsst_v2_lightcurve(
                mjd=mjd,
                bands=lc["band"],
                flux=np.asarray(lc["flux_fluxcal"], dtype=np.float64),
                flux_err=np.asarray(lc["flux_err_fluxcal"], dtype=np.float64),
                detected=np.asarray(lc["detected"], dtype=np.bool_),
                meta_vec=mv,
                max_len=MAX_SEQ_LEN_LSST,
            )
            tok_buf.append(tok)
            oid_buf.append(str(r["dia_object_id"]))
            if len(tok_buf) >= 32:
                _flush_scores()
            if len(pending_updates) >= batch_commit:
                _commit_updates()
                if n_done % 1000 < batch_commit:
                    rate = n_done / max(time.time() - t0, 1e-3)
                    print(
                        f"  [{n_done:,}/{total:,}] {rate:.1f}/s | OOD>95%={n_ood95/max(n_done,1):.1%} | "
                        f"top={cls_counts.most_common(5)}",
                        flush=True,
                    )
        except Exception as exc:
            n_skip += 1
            if n_skip <= 5:
                print(f"  [warn] skipped {r['dia_object_id']}: {exc}", flush=True)

    _flush_scores()
    _commit_updates()
    con.close()

    elapsed = round(time.time() - t0, 1)
    summary = {
        "bundle_version": scorer.info()["bundle_version"],
        "n_rescored": n_done,
        "n_skipped": n_skip,
        "elapsed_sec": elapsed,
        "ood95_rate": round(n_ood95 / max(n_done, 1), 4),
        "ood99_rate": round(n_ood99 / max(n_done, 1), 4),
        "class99_rate": round(n_c99 / max(n_done, 1), 4),
        "top_classes": dict(cls_counts.most_common(20)),
    }
    print(f"[rescore] DONE in {elapsed}s: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-obs", type=int, default=None)
    args = ap.parse_args()
    rescore_db(args.db, args.bundle_dir, threads=args.threads, max_obs=args.max_obs)


if __name__ == "__main__":
    main()
