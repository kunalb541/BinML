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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
