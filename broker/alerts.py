"""Alert triage policy, persistence tracking, and ANTARES/Brahmaand tag assignment.

BinML is a research triage/vetting classifier, not an autonomous discovery trigger.
To suppress single-epoch false alerts under low real-world microlensing prevalence
(see README.md §Results / Streaming scope), anomalous alerts require consecutive
2-day threshold crossings (``persistence_required=2`` by default) before promotion
from ``ANOMALY_CANDIDATE`` to ``ANOMALY_CONFIRMED``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from binml.classifier import GAPAWARE_THRESHOLD

TIER_ORDER = {
    "ANOMALY_CONFIRMED": 6,
    "ANOMALY_CANDIDATE": 5,
    "ERUPTIVE_OUTBURST": 4,
    "MICROLENSING": 3,
    "VARIABLE_ACTIVE": 2,
    "WATCH": 1,
    "NONE": 0,
}


@dataclass(frozen=True)
class AlertEvaluation:
    label: str
    p_flat: float
    p_pspl: float
    p_nonpspl: float
    p_periodic: float
    p_lpv: float
    p_eruptive: float
    p_micro: float
    delta_p_nonpspl: float
    delta_p_micro: float
    persistence_nonpspl: int
    persistence_micro: int
    alert_tier: str
    tags: List[str]


def evaluate_alert(
    probs: Dict[str, float],
    prev_p_nonpspl: Optional[float] = None,
    prev_p_micro: Optional[float] = None,
    prev_persistence_nonpspl: int = 0,
    prev_persistence_micro: int = 0,
    anomaly_threshold: float = GAPAWARE_THRESHOLD,
    microlensing_threshold: float = 0.80,
    persistence_required: int = 2,
    weights_name: str = "gapaware",
) -> AlertEvaluation:
    """Compute alert tier, deltas, persistence counters, and tags from 6-class probabilities."""
    if persistence_required < 1:
        raise ValueError(f"persistence_required must be >= 1, got {persistence_required!r}")
    p_flat = float(probs.get("Flat", 0.0))
    p_pspl = float(probs.get("PSPL", 0.0))
    p_nonpspl = float(probs.get("NonPSPL", 0.0))
    p_periodic = float(probs.get("PeriodicVar", 0.0))
    p_lpv = float(probs.get("LongPeriodVar", 0.0))
    p_eruptive = float(probs.get("Eruptive", 0.0))
    p_micro = min(1.0, p_pspl + p_nonpspl)

    label = max(probs.items(), key=lambda kv: kv[1])[0]

    delta_p_nonpspl = 0.0 if prev_p_nonpspl is None else (p_nonpspl - float(prev_p_nonpspl))
    delta_p_micro = 0.0 if prev_p_micro is None else (p_micro - float(prev_p_micro))

    pers_nonpspl = (prev_persistence_nonpspl + 1) if p_nonpspl >= anomaly_threshold else 0
    pers_micro = (prev_persistence_micro + 1) if p_micro >= microlensing_threshold else 0

    if p_nonpspl >= anomaly_threshold and pers_nonpspl >= persistence_required:
        tier = "ANOMALY_CONFIRMED"
    elif p_nonpspl >= anomaly_threshold or (p_nonpspl >= 0.65 and delta_p_nonpspl >= 0.15):
        tier = "ANOMALY_CANDIDATE"
    elif p_eruptive >= 0.85:
        tier = "ERUPTIVE_OUTBURST"
    elif p_micro >= microlensing_threshold and (pers_micro >= persistence_required or p_micro >= 0.90):
        tier = "MICROLENSING"
    elif max(p_periodic, p_lpv) >= 0.85:
        tier = "VARIABLE_ACTIVE"
    elif p_micro >= 0.45 or p_nonpspl >= 0.35 or p_eruptive >= 0.50:
        tier = "WATCH"
    else:
        tier = "NONE"

    safe_w = "".join(c for c in str(weights_name) if c.isalnum() or c in ("-", "_")) or "custom"
    tags: List[str] = ["roman_gbtds", f"binml_{safe_w}"]
    if tier == "ANOMALY_CONFIRMED":
        tags.extend(["anomaly_confirmed", "binary_or_planet"])
    elif tier == "ANOMALY_CANDIDATE":
        tags.extend(["anomaly_candidate", "binary_or_planet"])
    elif tier == "ERUPTIVE_OUTBURST":
        tags.extend(["eruptive_outburst", "cv_or_be"])
    elif tier == "MICROLENSING":
        tags.append("single_lens_ml" if p_pspl >= p_nonpspl else "subthreshold_anomaly_ml")
    elif tier == "VARIABLE_ACTIVE":
        tags.append("periodic_variable" if p_periodic >= p_lpv else "long_period_variable")
    elif tier == "WATCH":
        tags.append("active_watch")

    if delta_p_nonpspl >= 0.15:
        tags.append("rising_anomaly")
    elif delta_p_micro >= 0.20:
        tags.append("rising_microlensing")

    if label in ("PeriodicVar", "LongPeriodVar", "Eruptive"):
        tags.append(f"variable_{label.lower()}")

    return AlertEvaluation(
        label=label,
        p_flat=p_flat,
        p_pspl=p_pspl,
        p_nonpspl=p_nonpspl,
        p_periodic=p_periodic,
        p_lpv=p_lpv,
        p_eruptive=p_eruptive,
        p_micro=p_micro,
        delta_p_nonpspl=delta_p_nonpspl,
        delta_p_micro=delta_p_micro,
        persistence_nonpspl=pers_nonpspl,
        persistence_micro=pers_micro,
        alert_tier=tier,
        tags=tags,
    )
