"""Common ingestor contract for both RMDC26 replay and live Roman feeds."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TelemetryChunk:
    """New photometry observations arriving for a single monitored Roman star.

    ``bands`` maps ``"F146" | "F087" | "F213"`` -> ``(mjd_array, mag_array, mag_err_array)``.
    Times are MJD (days); ``t_start_mjd`` marks the start of the active 72-day high-cadence
    GBTDS season window so ``time_rel = mjd - t_start_mjd``.
    """
    oid: str
    name: str
    ra_deg: float
    dec_deg: float
    field: str
    m_base_ref: float
    baseline_source: str
    t_start_mjd: float
    bands: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = field(default_factory=dict)
    sim_truth: Optional[str] = None


class BaseIngestor(ABC):
    """Abstract interface for fetching a batch of newly arrived photometry chunks."""

    source_name: str = "base"
    season_start_mjd: float = 61448.0  # Feb 12, 2027 (GBTDS Season 1 start, MJD ~ 61448)

    @abstractmethod
    def fetch_window(self, day_lo: float, day_hi: float) -> List[TelemetryChunk]:
        """Return telemetry chunks for observations falling in ``[day_lo, day_hi)``."""
