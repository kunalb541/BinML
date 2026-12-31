"""Configuration & cached reproducibility provenance for the BinML Roman Broker."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

from binml.classifier import GAPAWARE_THRESHOLD, _DEFAULT_WEIGHTS, _NAMED_WEIGHTS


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
    raw_archive_dir: Optional[str] = None          # optional un-decimated Parquet archive for Season-1 active learning
    season_id: str = "S1"                          # season namespace ("S1", "S2", ...) for clean rollover
    weights: str = "gapaware"                      # "gapaware" | "gapaware_ensemble" | "shipped" | .pt/.onnx path
    backend: str = "auto"                          # "auto" | "torch" | "onnx"
    device: str = "cpu"
    intra_op_threads: Optional[int] = None         # set to 1 on 2-vCPU Lightsail worker so HTTP stays snappy
    batch_size: int = 128
    micro_batch_size: int = 256                    # stream ingest in <=256-star chunks (<80 MB peak RAM at 100k stars)
    anomaly_threshold: float = GAPAWARE_THRESHOLD  # 0.9563422799110413 (90% purity gapped)
    microlensing_threshold: float = 0.80
    ood_energy_threshold: float = -5.5             # Logit Energy E(x) > -5.5 flags flares/FFPs/OOD
    faint_mag_guard: float = 24.5                  # cap alerts at WATCH for noise-dominated m > 24.5
    persistence_required: int = 2                  # consecutive independent updates to confirm
    min_persistence_gap_days: float = 1.5          # prevents 12-min live Kafka updates from double-confirming in minutes
    calibration_temperature: float = 1.0           # optional scalar temperature (e.g. 0.895)
    calibration_bias: Optional[List[float]] = None # optional 6-class prior log-bias vector
    step_days: float = 2.0                         # Roman ~48h L2 photometry cadence
    mode: str = "replay"                           # "replay" | "live"
    replay_source: str = "synthetic"               # "synthetic" | "rmdc26" | "hybrid" | "commissioning"
    replay_n_events: int = 120
    replay_seed: int = 20261210
    cors_origins: str = "*"
    admin_token: Optional[str] = None              # optional BINML_ADMIN_TOKEN guarding mutation/vetting/live-xmatch POSTs
    rate_limit_rpm: int = 30                       # per-IP requests/min on expensive compute/xmatch/export routes (0 = off)
    max_request_bytes: int = 3_145_728             # 3 MB hard request body cap (413 Payload Too Large)
    trust_proxy_headers: bool = True               # read X-Real-IP/X-Forwarded-For only from trusted_proxy_ips
    trusted_proxy_ips: str = "127.0.0.1,::1,testclient"  # comma-separated reverse-proxy peer IPs allowed to forward client IP
    host: str = "0.0.0.0"
    port: int = 8080
    public_url: str = "https://www.bramhaand.com"
    brahmaand_url: str = "https://kunalb541.github.io/Brahmaand/"
    max_lc_points_per_band: int = 1200             # global per-star compressed lc_blob cap
    # Live Vera C. Rubin / LSST co-hosted ONNX broker settings (zero PyTorch!)
    lsst_db_path: str = "data/lsst_broker.db"
    lsst_onnx_dir: Optional[str] = None            # optional BINML_LSST_ONNX_DIR override
    lsst_auto_poll_minutes: int = 0                # 0 = manual/API poll only; set 15 in production compose
    # Live Roman ingestion settings (for Jan-Feb 2027 operations)
    live_source: str = "none"                      # "none" | "rapid_kafka" | "mast_s3"
    kafka_bootstrap: str = ""
    rapid_properties: str = ""                     # path to the personal rapid.properties file RAPID issues
    rapid_accept_simulated: bool = False           # keep alerts RAPID marks as simulated (negative program)
    kafka_topics: str = ""                         # RAPID sends the topic names with access
    kafka_group_id: str = ""                       # default: the group in rapid.properties
    mast_lc_uri: str = ""
    mast_fiducial_uri: str = ""
    aws_region: str = "us-east-1"
    season_start_mjd: float = 61448.0              # Feb 12, 2027 (GBTDS Season 1)
    _cached_sha256: Optional[str] = field(default=None, init=False, repr=False, compare=False)

    @property
    def resolved_weights_path(self) -> str:
        if self.weights == "gapaware_ensemble":
            return _NAMED_WEIGHTS["gapaware"]
        return _NAMED_WEIGHTS.get(self.weights, self.weights) or _DEFAULT_WEIGHTS

    @property
    def weights_sha256(self) -> str:
        if self._cached_sha256 is None:
            self._cached_sha256 = file_sha256(self.resolved_weights_path)
        return self._cached_sha256

    @classmethod
    def from_env(cls) -> "BrokerConfig":
        """Build configuration from ``BINML_BROKER_*`` (and ``BINML_ADMIN_TOKEN``) env vars."""
        def _env_float(key: str, default: float) -> float:
            v = os.environ.get(key)
            return float(v) if v is not None and v.strip() != "" else default

        def _env_int(key: str, default: int) -> int:
            v = os.environ.get(key)
            return int(v) if v is not None and v.strip() != "" else default

        def _env_opt_int(key: str) -> Optional[int]:
            v = os.environ.get(key)
            return int(v) if v is not None and v.strip() != "" else None

        bias_raw = os.environ.get("BINML_BROKER_CAL_BIAS")
        cal_bias = json.loads(bias_raw) if bias_raw else None
        admin_tok = os.environ.get("BINML_ADMIN_TOKEN") or os.environ.get("BINML_BROKER_ADMIN_TOKEN")

        return cls(
            db_path=os.environ.get("BINML_BROKER_DB", cls.db_path),
            replay_cache_path=os.environ.get("BINML_BROKER_REPLAY_CACHE", cls.replay_cache_path),
            raw_archive_dir=os.environ.get("BINML_BROKER_RAW_ARCHIVE_DIR") or None,
            season_id=os.environ.get("BINML_BROKER_SEASON_ID", cls.season_id),
            weights=os.environ.get("BINML_BROKER_WEIGHTS", cls.weights),
            backend=os.environ.get("BINML_BROKER_BACKEND", cls.backend),
            device=os.environ.get("BINML_BROKER_DEVICE", cls.device),
            intra_op_threads=_env_opt_int("BINML_BROKER_THREADS"),
            batch_size=_env_int("BINML_BROKER_BATCH_SIZE", cls.batch_size),
            micro_batch_size=_env_int("BINML_BROKER_MICRO_BATCH", cls.micro_batch_size),
            anomaly_threshold=_env_float("BINML_BROKER_THRESHOLD", cls.anomaly_threshold),
            microlensing_threshold=_env_float("BINML_BROKER_ML_THRESHOLD", cls.microlensing_threshold),
            ood_energy_threshold=_env_float("BINML_BROKER_OOD_ENERGY", cls.ood_energy_threshold),
            faint_mag_guard=_env_float("BINML_BROKER_FAINT_GUARD", cls.faint_mag_guard),
            persistence_required=_env_int("BINML_BROKER_PERSISTENCE", cls.persistence_required),
            min_persistence_gap_days=_env_float("BINML_BROKER_PERSIST_GAP_DAYS", cls.min_persistence_gap_days),
            calibration_temperature=_env_float("BINML_BROKER_CAL_TEMP", cls.calibration_temperature),
            calibration_bias=cal_bias,
            step_days=_env_float("BINML_BROKER_STEP_DAYS", cls.step_days),
            mode=os.environ.get("BINML_BROKER_MODE", cls.mode),
            replay_source=os.environ.get("BINML_BROKER_REPLAY_SOURCE", cls.replay_source),
            replay_n_events=_env_int("BINML_BROKER_REPLAY_N", cls.replay_n_events),
            replay_seed=_env_int("BINML_BROKER_REPLAY_SEED", cls.replay_seed),
            cors_origins=os.environ.get("BINML_BROKER_CORS", cls.cors_origins),
            admin_token=admin_tok.strip() if admin_tok else None,
            rate_limit_rpm=_env_int("BINML_RATE_LIMIT_RPM", cls.rate_limit_rpm),
            max_request_bytes=_env_int("BINML_MAX_REQUEST_BYTES", cls.max_request_bytes),
            trust_proxy_headers=os.environ.get("BINML_TRUST_PROXY", "1").strip().lower() not in ("0", "false", "no"),
            trusted_proxy_ips=os.environ.get("BINML_TRUSTED_PROXY_IPS", cls.trusted_proxy_ips),
            host=os.environ.get("BINML_BROKER_HOST", cls.host),
            port=_env_int("BINML_BROKER_PORT", cls.port),
            public_url=os.environ.get("BINML_BROKER_PUBLIC_URL", cls.public_url),
            brahmaand_url=os.environ.get("BINML_BROKER_BRAHMAAND_URL", cls.brahmaand_url),
            max_lc_points_per_band=_env_int("BINML_BROKER_MAX_LC_POINTS", cls.max_lc_points_per_band),
            lsst_db_path=os.environ.get("BINML_LSST_DB", cls.lsst_db_path),
            lsst_onnx_dir=(os.environ.get("BINML_LSST_ONNX_DIR") or "").strip() or None,
            lsst_auto_poll_minutes=_env_int("BINML_LSST_AUTO_POLL_MINUTES", cls.lsst_auto_poll_minutes),
            live_source=os.environ.get("BINML_BROKER_LIVE_SOURCE", cls.live_source),
            kafka_bootstrap=os.environ.get("BINML_KAFKA_BOOTSTRAP", cls.kafka_bootstrap),
            rapid_properties=os.environ.get("BINML_RAPID_PROPERTIES", cls.rapid_properties).strip(),
            rapid_accept_simulated=os.environ.get("BINML_RAPID_ACCEPT_SIMULATED", "0").strip().lower() in ("1", "true", "yes"),
            kafka_topics=os.environ.get("BINML_KAFKA_TOPICS", cls.kafka_topics),
            kafka_group_id=os.environ.get("BINML_KAFKA_GROUP_ID", cls.kafka_group_id),
            mast_lc_uri=os.environ.get("BINML_MAST_LC_URI", cls.mast_lc_uri),
            mast_fiducial_uri=os.environ.get("BINML_MAST_FIDUCIAL_URI", cls.mast_fiducial_uri),
            aws_region=os.environ.get("BINML_AWS_REGION", cls.aws_region),
            season_start_mjd=_env_float("BINML_SEASON_START_MJD", cls.season_start_mjd),
        )
