"""Alert triage policy, time-gated persistence, OOD novelty detection, and fast guardrails.

Operational safeguards grounded in empirical probes of ``binml-gapaware.pt``:
  1. **Time-gated 2-update persistence** (``min_persistence_gap_days=1.5``): suppresses
     single-epoch false alarms and prevents 12-min live Kafka deliveries from double-confirming
     a single spike in minutes.
  2. **Logit-Energy OOD Novelty tier (``OOD_NOVELTY``):** flags high-energy impulsive events
     (such as M-dwarf flares at E = -3.9..-5.2 and sub-day FFPs at E = -4.5) instead of blindly
     promoting them into ``ANOMALY_CONFIRMED`` (in-distribution anomalies sit at E < -7.5).
  3. **Faint-source guardrail (``m_base_ref > 24.5``):** caps promotion at ``WATCH`` because
     faint noise-dominated sources show a 12% false-anomaly rate in stress testing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from binml.classifier import GAPAWARE_THRESHOLD

TIER_ORDER = {
    "ANOMALY_CONFIRMED": 7,
    "ANOMALY_CANDIDATE": 6,
    "OOD_NOVELTY": 5,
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
    persistence_mjd: Optional[float]
    energy_score: Optional[float]
    entropy_score: Optional[float]
    epistemic_std: Optional[float]
    ood_flag: bool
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
    energy_score: Optional[float] = None,
    entropy_score: Optional[float] = None,
    epistemic_std: Optional[float] = None,
    ood_energy_threshold: float = -5.5,
    m_base_ref: Optional[float] = None,
    faint_mag_guard: float = 24.5,
    current_mjd: Optional[float] = None,
    prev_persistence_mjd: Optional[float] = None,
    min_persistence_gap_days: float = 1.5,
) -> AlertEvaluation:
    """Compute alert tier, time-gated persistence, OOD novelty flag, and tags."""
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

    # Time-gated persistence: only increment on an independent epoch >= min_persistence_gap_days
    can_advance_persist = True
    if current_mjd is not None and prev_persistence_mjd is not None and prev_persistence_nonpspl > 0:
        can_advance_persist = (float(current_mjd) - float(prev_persistence_mjd)) >= min_persistence_gap_days

    if p_nonpspl >= anomaly_threshold:
        if prev_persistence_nonpspl == 0:
            pers_nonpspl = 1
            pers_mjd = current_mjd
        elif can_advance_persist:
            pers_nonpspl = prev_persistence_nonpspl + 1
            pers_mjd = current_mjd
        else:
            pers_nonpspl = prev_persistence_nonpspl
            pers_mjd = prev_persistence_mjd
    else:
        pers_nonpspl = 0
        pers_mjd = None

    pers_micro = (prev_persistence_micro + 1) if p_micro >= microlensing_threshold else 0

    # OOD novelty detection via Logit Energy (high E(x) on active non-Flat star => flares/FFPs/novel)
    is_faint = (m_base_ref is not None and float(m_base_ref) > faint_mag_guard)
    ood_flag = (
        energy_score is not None
        and float(energy_score) > ood_energy_threshold
        and p_flat < 0.65
    )

    if is_faint:
        tier = "WATCH" if (p_micro >= 0.45 or p_nonpspl >= 0.35 or p_eruptive >= 0.50 or ood_flag) else "NONE"
    elif ood_flag and (p_nonpspl >= 0.50 or (epistemic_std is not None and epistemic_std >= 0.25)):
        # Route high-energy OOD anomalies (e.g. M-dwarf flares, sub-day FFPs) to OOD_NOVELTY
        # instead of falsely promoting them into ANOMALY_CONFIRMED
        tier = "OOD_NOVELTY"
    elif p_nonpspl >= anomaly_threshold and pers_nonpspl >= persistence_required:
        tier = "ANOMALY_CONFIRMED"
    elif p_nonpspl >= anomaly_threshold or (p_nonpspl >= 0.65 and delta_p_nonpspl >= 0.15):
        tier = "ANOMALY_CANDIDATE"
    elif p_eruptive >= 0.85:
        tier = "ERUPTIVE_OUTBURST"
    elif p_micro >= microlensing_threshold and (pers_micro >= persistence_required or p_micro >= 0.90):
        tier = "MICROLENSING"
    elif max(p_periodic, p_lpv) >= 0.85:
        tier = "VARIABLE_ACTIVE"
    elif ood_flag:
        tier = "OOD_NOVELTY"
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
    elif tier == "OOD_NOVELTY":
        tags.extend(["ood_novelty", "flare_ffp_or_novel"])
    elif tier == "ERUPTIVE_OUTBURST":
        tags.extend(["eruptive_outburst", "cv_or_be"])
    elif tier == "MICROLENSING":
        tags.append("single_lens_ml" if p_pspl >= p_nonpspl else "subthreshold_anomaly_ml")
    elif tier == "VARIABLE_ACTIVE":
        tags.append("periodic_variable" if p_periodic >= p_lpv else "long_period_variable")
    elif tier == "WATCH":
        tags.append("active_watch")

    if is_faint:
        tags.append("faint_source_caution")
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
        persistence_mjd=pers_mjd,
        energy_score=None if energy_score is None else round(float(energy_score), 4),
        entropy_score=None if entropy_score is None else round(float(entropy_score), 4),
        epistemic_std=None if epistemic_std is None else round(float(epistemic_std), 4),
        ood_flag=ood_flag,
        alert_tier=tier,
        tags=tags,
    )
