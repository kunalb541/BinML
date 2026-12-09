"""Configuration & reproducibility provenance for the BinML Roman Broker."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Optional

from binml.classifier import GAPAWARE_THRESHOLD, GAPAWARE_WEIGHTS, _DEFAULT_WEIGHTS, _NAMED_WEIGHTS


def file_sha256(path: str) -> str:
    """Compute SHA-256 hex digest of a weights file for scientific provenance."""
    if not path or not os.path.isfile(path):
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class BrokerConfig:
    db_path: str = "data/roman_broker.db"
    replay_cache_path: str = "data/replay_dataset.parquet"
    weights: str = "gapaware"
    backend: str = "auto"                          # "auto" | "torch" | "onnx"
    device: str = "cpu"
    batch_size: int = 128
    anomaly_threshold: float = GAPAWARE_THRESHOLD  # 0.9563422799110413 (90% purity gapped)
    microlensing_threshold: float = 0.80
    persistence_required: int = 2                  # consecutive 2-day updates to confirm
    step_days: float = 2.0                         # Roman ~48h L2 photometry cadence
    mode: str = "replay"                           # "replay" | "live"
    replay_source: str = "synthetic"               # "synthetic" | "rmdc26" | "hybrid"
    replay_n_events: int = 120
    replay_seed: int = 20261210
    cors_origins: str = "*"
    host: str = "0.0.0.0"
    port: int = 8080
    public_url: str = "https://roman.bramhaand.com"
    brahmaand_url: str = "https://kunalb541.github.io/Brahmaand/"
    max_lc_points_per_band: int = 2000             # cap plotting table on huge watchlists

    @property
    def resolved_weights_path(self) -> str:
        return _NAMED_WEIGHTS.get(self.weights, self.weights) or _DEFAULT_WEIGHTS

    @property
    def weights_sha256(self) -> str:
        return file_sha256(self.resolved_weights_path)

    @classmethod
    def from_env(cls) -> "BrokerConfig":
        """Build configuration from ``BINML_BROKER_*`` environment variables."""
        def _env_float(key: str, default: float) -> float:
            v = os.environ.get(key)
            return float(v) if v is not None else default

        def _env_int(key: str, default: int) -> int:
            v = os.environ.get(key)
            return int(v) if v is not None else default

        def _env_bool(key: str, default: bool) -> bool:
            v = os.environ.get(key)
            if v is None:
                return default
            return v.strip().lower() in ("1", "true", "yes", "on")

        return cls(
            db_path=os.environ.get("BINML_BROKER_DB", cls.db_path),
            replay_cache_path=os.environ.get("BINML_BROKER_REPLAY_CACHE", cls.replay_cache_path),
            weights=os.environ.get("BINML_BROKER_WEIGHTS", cls.weights),
            backend=os.environ.get("BINML_BROKER_BACKEND", cls.backend),
            device=os.environ.get("BINML_BROKER_DEVICE", cls.device),
            batch_size=_env_int("BINML_BROKER_BATCH_SIZE", cls.batch_size),
            anomaly_threshold=_env_float("BINML_BROKER_THRESHOLD", cls.anomaly_threshold),
            microlensing_threshold=_env_float("BINML_BROKER_ML_THRESHOLD", cls.microlensing_threshold),
            persistence_required=_env_int("BINML_BROKER_PERSISTENCE", cls.persistence_required),
            step_days=_env_float("BINML_BROKER_STEP_DAYS", cls.step_days),
            mode=os.environ.get("BINML_BROKER_MODE", cls.mode),
            replay_source=os.environ.get("BINML_BROKER_REPLAY_SOURCE", cls.replay_source),
            replay_n_events=_env_int("BINML_BROKER_REPLAY_N", cls.replay_n_events),
            replay_seed=_env_int("BINML_BROKER_REPLAY_SEED", cls.replay_seed),
            cors_origins=os.environ.get("BINML_BROKER_CORS", cls.cors_origins),
            host=os.environ.get("BINML_BROKER_HOST", cls.host),
            port=_env_int("BINML_BROKER_PORT", cls.port),
            public_url=os.environ.get("BINML_BROKER_PUBLIC_URL", cls.public_url),
            brahmaand_url=os.environ.get("BINML_BROKER_BRAHMAAND_URL", cls.brahmaand_url),
            max_lc_points_per_band=_env_int("BINML_BROKER_MAX_LC_POINTS", cls.max_lc_points_per_band),
        )
