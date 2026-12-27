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
        if cfg.live_source == "rapid_kafka" and (cfg.rapid_properties or cfg.kafka_bootstrap):
            topics = [t.strip() for t in cfg.kafka_topics.split(",") if t.strip()]
            ingestor = RapidKafkaIngestor(
                bootstrap_servers=cfg.kafka_bootstrap,
                topics=topics,
                group_id=cfg.kafka_group_id,
                season_start_mjd=cfg.season_start_mjd,
                properties_path=cfg.rapid_properties or None,
                accept_simulated=cfg.rapid_accept_simulated,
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
    p_serve.add_argument("--source", default=None, choices=["synthetic", "rmdc26", "hybrid", "commissioning"])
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
    p_step.add_argument("--source", default=None, choices=["synthetic", "rmdc26", "hybrid", "commissioning"])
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
    import time
    import logging
    import os
    import signal
    import threading
    from pathlib import Path

    from .catalogs import CatalogMatcher
    from .lsst_api import resolve_default_lsst_bundle_dir
    from .ingest.kafka_lsst import RubinKafkaIngestor
    from .lsst_db import LSSTAlertStore
    from .lsst_retries import retry_during_idle
    from .lsst_recovery import retry_one
    from .lsst_history import audit_during_idle
    from .lsst_sync import sync_once
    from .tns_catalog import run_worker
    from .lsst_scorer import OnnxLSSTEnsembleScorer

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("binml.ingest_daemon")
    stop_evt = threading.Event()

    def _sig_handler(_signum, _frame) -> None:
        stop_evt.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    cfg = BrokerConfig.from_env()
    if args.mode:
        cfg.mode = args.mode
    # The replay engine belongs to the web service. A Rubin worker needs
    # neither the Roman weights nor a second writer to Roman replay state.
    engine = _build_engine_from_args(args) if cfg.mode == "live" else None
    lsst_db = getattr(args, "lsst_db", None) or cfg.lsst_db_path
    lsst_store = LSSTAlertStore(lsst_db)
    lsst_scorer: Optional[OnnxLSSTEnsembleScorer] = None
    try:
        bundle = cfg.lsst_onnx_dir or resolve_default_lsst_bundle_dir()
        if bundle is None:
            raise FileNotFoundError("No LSST ONNX bundle")
        lsst_scorer = OnnxLSSTEnsembleScorer(bundle_dir=bundle, intra_op_threads=int(cfg.intra_op_threads or 1), max_batch_size=4)
    except FileNotFoundError:
        if engine is None:
            raise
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
    cat_matcher.scheduled_bulk = True
    raw_max_obj = int(os.environ.get("BINML_LSST_MAX_OBJECTS", "250000"))
    max_obj = 0 if raw_max_obj <= 0 else max(500, raw_max_obj)
    poll_s = max(10, int(getattr(args, "poll_seconds", 60)))
    second_opinion = None
    if os.environ.get("BINML_LSST_SECOND_OPINION") == "1" and lsst_scorer is not None:
        try:
            from .second_opinion.worker import SecondOpinionWorker
            second_opinion = SecondOpinionWorker(lsst_store)
        except Exception:
            log.exception("Optional second opinion unavailable")
    guest = os.environ.get("BINML_TNS_GUEST_NAME", "").strip()
    tns_thread = None
    if guest and lsst_store.db_path != ":memory:":
        tns_thread = threading.Thread(target=run_worker, name="tns-staging",
                                      args=(lsst_store.db_path, guest, stop_evt), daemon=True)
        tns_thread.start()

    try:
        while not stop_evt.is_set():
            cycle = {}
            if kafka_ingestor is not None and lsst_scorer is not None:
                try:
                    k_res = kafka_ingestor.poll_once(lsst_store, lsst_scorer, stop_event=stop_evt)
                    if k_res.get("consumed", 0) > 0:
                        log.info("LSST Kafka batch: %s", k_res)
                except Exception as exc:
                    log.warning("LSST Kafka poll error: %s", exc)

            if not getattr(args, "no_lsst_poll", False) and lsst_scorer is not None and not stop_evt.is_set():
                try:
                    cycle = sync_once(lsst_store, lsst_scorer, cat_matcher, stop_evt, max_obj)
                    if cycle.get("finished_utc"):
                        Path("/tmp/binml-lsst-cycle").touch()
                except Exception as exc:
                    log.warning("LSST daemon poll error: %s", exc)

            if engine is not None and cfg.live_source in ("rapid_kafka", "mast_s3") and engine.ingestor is not None and not stop_evt.is_set():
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
            deadline = time.monotonic() + poll_s
            if cycle.get("finished_utc") and not stop_evt.is_set():
                try:
                    retry_during_idle(lsst_store, cat_matcher, cycle.get("stage_b") or {},
                                      stop_evt, budget_s=min(12.0, poll_s - 2.0))
                except Exception:
                    log.exception("Catalog repair pass failed")
                # One targeted recovery uses only time left after catalog work.
                spare = deadline - time.monotonic() - 1
                if spare >= 6 and not stop_evt.is_set():
                    try:
                        retry_one(lsst_store, lsst_scorer, stop_evt, cap=max_obj,
                                  timeout=min(3.0, spare / 3))
                    except Exception:
                        log.exception("ANTARES repair pass failed")
                spare = deadline - time.monotonic() - 1
                if spare >= 2 and not stop_evt.is_set():
                    try:
                        audit_during_idle(lsst_store, stop_evt, budget_s=spare)
                    except Exception:
                        log.exception("Rubin history audit failed")
                if second_opinion is not None and not stop_evt.is_set():
                    try:
                        second_opinion.run(stop_evt, budget_s=deadline - time.monotonic() - 1)
                    except Exception:
                        log.exception("Second opinion pass failed")
            stop_evt.wait(max(0.0, deadline - time.monotonic()))
    finally:
        if second_opinion is not None:
            try:
                second_opinion.close()
            except Exception:
                log.warning("Second opinion cleanup failed")
        if tns_thread is not None:
            stop_evt.set()
            tns_thread.join(timeout=12)
        if kafka_ingestor is not None:
            kafka_ingestor.close()
        lsst_store.close()
        if engine is not None:
            if hasattr(engine.ingestor, "close"):
                engine.ingestor.close()
            engine.db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
