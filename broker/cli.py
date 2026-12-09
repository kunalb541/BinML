"""Command-line entry point for the BinML Roman Microlensing Broker (`binml-broker`).

Examples:
    # Start live local observatory dashboard replaying a 6-class Galactic Bulge season
    binml-broker serve --source synthetic --n-events 120 --bootstrap-days 24 --port 8080

    # Replay real RGES-PIT RMDC26 (GULLS) Season 1 events with causal Season 0 baselines
    binml-broker serve --source rmdc26 --n-events 60 --bootstrap-days 24 --port 8080

    # Export BinML gapaware checkpoint to ONNX for low-RAM AWS Lightsail deployment
    binml-broker export-onnx --weights gapaware --out deploy/binml-gapaware.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .api import create_app
from .config import BrokerConfig
from .engine import BrokerEngine
from .ingest.rmdc26_replay import BulgeReplayIngestor


def _build_engine_from_args(args) -> BrokerEngine:
    cfg = BrokerConfig.from_env()
    if getattr(args, "db", None):
        cfg.db_path = args.db
    if getattr(args, "weights", None):
        cfg.weights = args.weights
    if getattr(args, "backend", None):
        cfg.backend = args.backend
    if getattr(args, "mode", None):
        cfg.mode = args.mode
    if getattr(args, "source", None):
        cfg.replay_source = args.source
    if getattr(args, "n_events", None) is not None:
        cfg.replay_n_events = args.n_events
    if getattr(args, "seed", None) is not None:
        cfg.replay_seed = args.seed
    if getattr(args, "replay_cache", None):
        cfg.replay_cache_path = args.replay_cache
    if getattr(args, "host", None):
        cfg.host = args.host
    if getattr(args, "port", None) is not None:
        cfg.port = args.port

    ingestor = None
    if cfg.mode == "replay":
        ingestor = BulgeReplayIngestor(
            source=cfg.replay_source,
            n_events=cfg.replay_n_events,
            seed=cfg.replay_seed,
            cache_path=cfg.replay_cache_path,
        )
    return BrokerEngine(config=cfg, ingestor=ingestor)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="binml-broker",
        description="BinML Roman Microlensing Alert Broker & Live Observatory Dashboard",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Run the FastAPI broker API & observatory dashboard")
    p_serve.add_argument("--db", default=None, help="SQLite DB path (default: data/roman_broker.db)")
    p_serve.add_argument("--weights", default=None, help="BinML weights: 'gapaware' (default), 'shipped', or .pt/.onnx path")
    p_serve.add_argument("--backend", default=None, choices=["auto", "torch", "onnx"])
    p_serve.add_argument("--mode", default=None, choices=["replay", "live"])
    p_serve.add_argument("--source", default=None, choices=["synthetic", "rmdc26", "hybrid"])
    p_serve.add_argument("--n-events", type=int, default=None, help="Number of stars to monitor in replay mode")
    p_serve.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed")
    p_serve.add_argument("--replay-cache", default=None, help="Local Parquet cache path for RMDC26 events")
    p_serve.add_argument("--bootstrap-days", type=float, default=24.0,
                         help="If DB is empty in replay mode, advance this many days in 2-day steps on startup")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)

    # step (for cron / systemd timer or CLI batch stepping; defaults None so BINML_BROKER_* env works)
    p_step = sub.add_parser("step", help="Run one 2-day ingest & BinML scoring batch and exit")
    p_step.add_argument("--db", default=None)
    p_step.add_argument("--weights", default=None)
    p_step.add_argument("--backend", default=None, choices=["auto", "torch", "onnx"])
    p_step.add_argument("--mode", default=None, choices=["replay", "live"])
    p_step.add_argument("--source", default=None, choices=["synthetic", "rmdc26", "hybrid"])
    p_step.add_argument("--n-events", type=int, default=None)
    p_step.add_argument("--seed", type=int, default=None)
    p_step.add_argument("--replay-cache", default=None)
    p_step.add_argument("--step-days", type=float, default=None)

    # export-onnx
    p_onnx = sub.add_parser("export-onnx", help="Export BinML weights to ONNX for low-RAM Lightsail CPU")
    p_onnx.add_argument("--weights", default="gapaware")
    p_onnx.add_argument("--out", default="deploy/binml-gapaware.onnx")
    p_onnx.add_argument("--opset", type=int, default=17)

    args = parser.parse_args(argv)

    if args.cmd == "export-onnx":
        from binml.onnx_export import export_onnx
        out = export_onnx(weights=args.weights, out_path=args.out, opset=args.opset)
        print(f"Exported ONNX model to {out}")
        return 0

    if args.cmd == "step":
        engine = _build_engine_from_args(args)
        try:
            res = engine.step_replay(step_days=args.step_days)
            print(json.dumps(res, indent=2))
        finally:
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
