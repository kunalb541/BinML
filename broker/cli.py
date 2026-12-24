"""Command-line entry point for the BinML Roman Galactic Bulge Broker (`binml-broker`).

Supports both replay mode (synthetic 10-family bulge / RMDC26 / hybrid) and live Roman
operations (RAPID Kafka + MAST AWS S3 MSOS Parquet) ahead of GBTDS Season 1 (Feb 12, 2027).
"""
from __future__ import annotations

import argparse
import json
from typing import List, Optional

from .api import create_app
from .config import BrokerConfig
from .engine import BrokerEngine
from .ingest.rmdc26_replay import BulgeReplayIngestor
from .ingest.roman_live import MastS3ParquetIngestor, RapidKafkaIngestor


def _build_engine_from_args(args) -> BrokerEngine:
    cfg = BrokerConfig.from_env()
    for attr, cfg_field in (
        ("db", "db_path"),
        ("weights", "weights"),
        ("backend", "backend"),
        ("mode", "mode"),
        ("source", "replay_source"),
        ("replay_cache", "replay_cache_path"),
        ("host", "host"),
    ):
        val = getattr(args, attr, None)
        if val:
            setattr(cfg, cfg_field, val)
    for attr, cfg_field in (("n_events", "replay_n_events"), ("seed", "replay_seed"), ("port", "port")):
        val = getattr(args, attr, None)
        if val is not None:
            setattr(cfg, cfg_field, val)

    ingestor = None
    if cfg.mode == "replay":
        ingestor = BulgeReplayIngestor(
            source=cfg.replay_source,
            n_events=cfg.replay_n_events,
            seed=cfg.replay_seed,
            cache_path=cfg.replay_cache_path,
        )
    elif cfg.mode == "live":
        if cfg.live_source == "rapid_kafka" and cfg.kafka_bootstrap:
            topics = [t.strip() for t in cfg.kafka_topics.split(",") if t.strip()]
            ingestor = RapidKafkaIngestor(
                bootstrap_servers=cfg.kafka_bootstrap,
                topics=topics,
                group_id=cfg.kafka_group_id,
                season_start_mjd=cfg.season_start_mjd,
            )
        elif cfg.live_source == "mast_s3" and cfg.mast_lc_uri and cfg.mast_fiducial_uri:
            ingestor = MastS3ParquetIngestor(
                lightcurve_parquet_uri=cfg.mast_lc_uri,
                fiducial_catalog_uri=cfg.mast_fiducial_uri,
                season_start_mjd=cfg.season_start_mjd,
                aws_region=cfg.aws_region,
            )
    return BrokerEngine(config=cfg, ingestor=ingestor)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="binml-broker",
        description="BinML Roman Galactic Bulge Time-Domain Broker & Observatory Dashboard",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run the FastAPI broker API & observatory dashboard")
    p_serve.add_argument("--db", default=None)
    p_serve.add_argument("--weights", default=None, help="'gapaware', 'gapaware_ensemble', 'shipped', or .pt/.onnx path")
    p_serve.add_argument("--backend", default=None, choices=["auto", "torch", "onnx"])
    p_serve.add_argument("--mode", default=None, choices=["replay", "live"])
    p_serve.add_argument("--source", default=None, choices=["synthetic", "rmdc26", "hybrid"])
    p_serve.add_argument("--n-events", type=int, default=None)
    p_serve.add_argument("--seed", type=int, default=None)
    p_serve.add_argument("--replay-cache", default=None)
    p_serve.add_argument("--bootstrap-days", type=float, default=24.0)
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    p_step = sub.add_parser("step", help="Run one ingest & BinML scoring cycle (replay or live) and exit")
    p_step.add_argument("--db", default=None)
    p_step.add_argument("--weights", default=None)
    p_step.add_argument("--backend", default=None, choices=["auto", "torch", "onnx"])
    p_step.add_argument("--mode", default=None, choices=["replay", "live"])
    p_step.add_argument("--source", default=None, choices=["synthetic", "rmdc26", "hybrid"])
    p_step.add_argument("--n-events", type=int, default=None)
    p_step.add_argument("--seed", type=int, default=None)
    p_step.add_argument("--replay-cache", default=None)
    p_step.add_argument("--step-days", type=float, default=None)

    p_onnx = sub.add_parser("export-onnx", help="Export BinML weights to ONNX (with logits & 96-D pooled outputs)")
    p_onnx.add_argument("--weights", default="gapaware")
    p_onnx.add_argument("--out", default="deploy/binml-gapaware.onnx")
    p_onnx.add_argument("--opset", type=int, default=17)

    p_daemon = sub.add_parser("ingest-daemon", help="Dedicated worker daemon for Rubin/LSST & Roman live ingestion + v9.1 enrichment")
    p_daemon.add_argument("--db", default=None)
    p_daemon.add_argument("--lsst-db", default=None)
    p_daemon.add_argument("--mode", default=None, choices=["replay", "live"])
    p_daemon.add_argument("--poll-seconds", type=int, default=60)
    p_daemon.add_argument("--no-lsst-poll", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "export-onnx":
        from binml.onnx_export import export_onnx
        out = export_onnx(weights=args.weights, out_path=args.out, opset=args.opset, include_diagnostics=True)
        print(f"Exported ONNX model (with logits + pooled embeddings) to {out}")
        return 0

    if args.cmd == "step":
        engine = _build_engine_from_args(args)
        try:
            if engine.config.mode == "live":
                res = engine.step_live(step_days=args.step_days)
            else:
                res = engine.step_replay(step_days=args.step_days)
            print(json.dumps(res, indent=2))
        finally:
            if hasattr(engine.ingestor, "close"):
                engine.ingestor.close()
            engine.db.close()
        return 0

    if args.cmd == "serve":
        import uvicorn
        engine = _build_engine_from_args(args)
        cur_day = float(engine.db.get_meta("current_day", 0.0))
        if engine.config.mode == "replay" and cur_day == 0.0 and args.bootstrap_days > 0:
            print(f"[binml-broker] Bootstrapping {engine.config.replay_source} replay to Day {args.bootstrap_days:.1f}...", flush=True)
            info = engine.reset_replay(bootstrap_days=args.bootstrap_days)
            print(f"[binml-broker] Ready at Day {info['current_day']:.1f} ({info['steps_run']} x 2-day steps)", flush=True)
        app = create_app(engine)
        uvicorn.run(app, host=engine.config.host, port=engine.config.port, log_level="info")
        return 0

    if args.cmd == "ingest-daemon":
        return _run_ingest_daemon(args)

    return 1


def _run_ingest_daemon(args: argparse.Namespace) -> int:
    """Dedicated background ingestor + Stage-B v9.1 enricher sharing SQLite WAL storage with `web`."""
    import ctypes
    import gc
    import logging
    import os
    import signal
    import threading
    from pathlib import Path

    from .catalogs import CatalogMatcher
    from .ingest.antares_lsst import ALL_ANTARES_LSST_TAGS, poll_live_antares_lsst
    from .ingest.fink_lsst import DEFAULT_FINK_LSST_TAGS, poll_live_fink_lsst
    from .ingest.kafka_lsst import RubinKafkaIngestor
    from .lsst_db import LSSTAlertStore
    from .lsst_enrichment import enrich_batch_sync
    from .lsst_scorer import OnnxLSSTEnsembleScorer

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("binml.ingest_daemon")
    stop_evt = threading.Event()

    def _sig_handler(_signum, _frame) -> None:
        stop_evt.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    engine = _build_engine_from_args(args)
    cfg = engine.config
    lsst_db = getattr(args, "lsst_db", None) or cfg.lsst_db_path
    lsst_store = LSSTAlertStore(lsst_db)
    lsst_scorer: Optional[OnnxLSSTEnsembleScorer] = None
    try:
        lsst_scorer = OnnxLSSTEnsembleScorer(bundle_dir=cfg.lsst_onnx_dir, intra_op_threads=int(cfg.intra_op_threads or 1))
    except FileNotFoundError:
        log.warning("LSST ONNX bundle not found; LSST ingestion skipped in daemon.")

    kafka_boot = (os.environ.get("BINML_LSST_KAFKA_BOOTSTRAP") or "").strip()
    kafka_topics = [t.strip() for t in (os.environ.get("BINML_LSST_KAFKA_TOPICS") or "lsst-alerts").split(",") if t.strip()]
    kafka_ingestor: Optional[RubinKafkaIngestor] = None
    if kafka_boot and kafka_topics and lsst_scorer is not None:
        kafka_ingestor = RubinKafkaIngestor(
            bootstrap_servers=kafka_boot,
            topics=kafka_topics,
            group_id=os.environ.get("BINML_LSST_KAFKA_GROUP", "binml-lsst-ingestor"),
            sasl_username=os.environ.get("BINML_LSST_KAFKA_USER") or None,
            sasl_password=os.environ.get("BINML_LSST_KAFKA_PASS") or None,
            security_protocol=os.environ.get("BINML_LSST_KAFKA_PROTOCOL", "PLAINTEXT"),
        )

    cat_matcher = CatalogMatcher(timeout_s=7.0, max_concurrent=3)
    raw_max_obj = int(os.environ.get("BINML_LSST_MAX_OBJECTS", "250000"))
    max_obj = 0 if raw_max_obj <= 0 else max(500, raw_max_obj)
    poll_s = max(10, int(getattr(args, "poll_seconds", 60)))

    try:
        while not stop_evt.is_set():
            if kafka_ingestor is not None and lsst_scorer is not None:
                try:
                    k_res = kafka_ingestor.poll_once(lsst_store, lsst_scorer, stop_event=stop_evt)
                    if k_res.get("consumed", 0) > 0:
                        log.info("LSST Kafka batch: %s", k_res)
                except Exception as exc:
                    log.warning("LSST Kafka poll error: %s", exc)

            if not getattr(args, "no_lsst_poll", False) and lsst_scorer is not None and not stop_evt.is_set():
                try:
                    head_wm = lsst_store.get_state("antares_head_mjd_watermark", None)
                    res_h = poll_live_antares_lsst(
                        lsst_store,
                        lsst_scorer,
                        tags=ALL_ANTARES_LSST_TAGS,
                        per_tag=30,
                        max_total=90,
                        start_offset=0,
                        max_scan=1000,
                        mjd_lo=float(head_wm) if head_wm is not None else None,
                        mjd_lo_exclusive=head_wm is not None,
                        stop_event=stop_evt,
                    )
                    if res_h.get("newest_mjd_seen") is not None:
                        lsst_store.set_state("antares_head_mjd_watermark", float(res_h["newest_mjd_seen"]))
                    poll_live_fink_lsst(lsst_store, lsst_scorer, tags=DEFAULT_FINK_LSST_TAGS, per_tag=15, max_total=30, stop_event=stop_evt)
                    if max_obj == 0 or lsst_store.count_alerts() < max_obj:
                        sc_cur = lsst_store.get_state("antares_mjd_slice_cursor", None)
                        if isinstance(sc_cur, dict) and not sc_cur.get("done"):
                            res_b = poll_live_antares_lsst(
                                lsst_store, lsst_scorer, tags=("rubin_all",), per_tag=60, max_total=60,
                                start_offset=int(sc_cur.get("offset", 0)), max_scan=600,
                                mjd_lo=float(sc_cur["mjd_lo"]), mjd_hi=float(sc_cur["mjd_hi"]), stop_event=stop_evt,
                            )
                            next_off = int(res_b.get("next_offset", sc_cur.get("offset", 0)))
                            if res_b.get("reached_end") or next_off >= 9800:
                                new_hi = float(sc_cur["mjd_lo"])
                                lsst_store.set_state(
                                    "antares_mjd_slice_cursor",
                                    {"mjd_hi": new_hi, "mjd_lo": max(60500.0, new_hi - 14.0), "offset": 0, "done": new_hi <= 60500.01},
                                )
                            else:
                                lsst_store.set_state(
                                    "antares_mjd_slice_cursor",
                                    {"mjd_hi": sc_cur["mjd_hi"], "mjd_lo": sc_cur["mjd_lo"], "offset": next_off, "done": False},
                                )
                    enrich_batch_sync(lsst_store, lsst_scorer, cat_matcher, batch_size=24, stop_event=stop_evt)
                except Exception as exc:
                    log.warning("LSST daemon poll error: %s", exc)

            if cfg.mode == "live" and cfg.live_source in ("rapid_kafka", "mast_s3") and engine.ingestor is not None and not stop_evt.is_set():
                try:
                    engine.step_live()
                except Exception as exc:
                    log.warning("Roman live daemon poll error: %s", exc)

            gc.collect()
            if hasattr(ctypes, "CDLL"):
                try:
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except OSError:
                    pass
            stop_evt.wait(poll_s)
    finally:
        if kafka_ingestor is not None:
            kafka_ingestor.close()
        if hasattr(engine.ingestor, "close"):
            engine.ingestor.close()
        lsst_store.close()
        engine.db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
