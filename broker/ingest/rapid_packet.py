"""Read RAPID (Roman Alerts Promptly from Image Differencing) alert packets.

Follows RAPID's published reader and schemas, 00.06 to 00.12
(https://github.com/Caltech-IPAC/rapid, ``rapid_alert_packet``). Three facts shape this module:

* A Kafka value is Avro behind a five-byte header that names the schema version. RAPID's own
  package ships every version, so decoding is left to it.
* ``psfFlux`` is a signed flux on the *difference* image, not the brightness of the star. BinML
  needs total brightness, which is ``scienceFlux`` (forced photometry on the science image).
* The stream covers every Roman survey and can carry simulations (negative ``program``).
"""
from __future__ import annotations

import io
import logging
import math
import os
import stat
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import TelemetryChunk

log = logging.getLogger(__name__)

AB_ZEROPOINT_NJY = 31.4
_MAG_PER_FRACTION = 2.5 / math.log(10.0)

# Only the filters BinML was trained on. Mapping F129 or F158 onto the F146 channel would turn
# colour into fake variability. RAPID wrote W146/Z087/K213 before schema 00.10.
_BANDS = {"F146": "F146", "W146": "F146", "F087": "F087", "Z087": "F087", "F213": "F213", "K213": "F213"}

# psfFitFlags bits that leave no usable forced flux: outside the image, no overlap, fully masked,
# too few pixels, non-finite position, non-finite flux, non-finite fit. Bit 4 (non-positive flux) is
# left out on purpose: the mask combines both fits, and a difference flux at or below zero is normal.
_UNUSABLE_FIT = 2 | 64 | 128 | 256 | 512 | 1024 | 65536


def decode_rapid_message(value: bytes) -> Dict[str, Any]:
    """Decode one Kafka value, or one single-alert Avro container file.

    Raises ``LookupError`` when the stream uses a newer schema than the installed
    ``rapid_alert_packet``, and ``ValueError`` when the value is not a RAPID alert.
    """
    if value[:4] == b"Obj\x01":
        import fastavro

        record = next(iter(fastavro.reader(io.BytesIO(value))), None)
        if not isinstance(record, dict):
            raise ValueError("Avro container holds no alert")
        return record
    if len(value) <= 5 or value[0] != 0:
        raise ValueError("not a RAPID alert message")
    return _reader()(value)


def _reader():
    try:
        from rapid_alert_packet import deserialize_alert
    except ImportError as exc:
        raise ImportError(
            "Reading the RAPID stream needs RAPID's own reader (Python 3.11+): pip install "
            '"git+https://github.com/Caltech-IPAC/rapid#subdirectory=rapid_alert_packet"'
        ) from exc
    return deserialize_alert


def load_rapid_properties(path: str) -> Dict[str, str]:
    """Read the ``rapid.properties`` file RAPID issues to each approved consumer."""
    if os.name == "posix" and stat.S_IMODE(os.stat(path).st_mode) & 0o077:
        log.warning("%s holds a personal RAPID password and is readable by others; run chmod 600", path)
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                out[key.strip()] = val.strip()
    if not out.get("bootstrap.servers"):
        raise ValueError("RAPID properties file has no bootstrap.servers")
    return out


def is_rapid_packet(packet: Any) -> bool:
    """True for a decoded RAPID alert, which unlike Rubin's carries ``schemaVersion``."""
    return (
        isinstance(packet, dict)
        and "schemaVersion" in packet
        and isinstance(packet.get("diaSource"), dict)
        and isinstance(packet.get("diaObject"), dict)
    )


def _number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _mag(flux_njy: float) -> float:
    return AB_ZEROPOINT_NJY - 2.5 * math.log10(flux_njy)


def is_simulated(packet: Dict[str, Any]) -> bool:
    """RAPID gives simulations negative program numbers."""
    program = _number(packet["diaSource"].get("program"))
    return program is not None and program < 0


def skip_reason(packet: Dict[str, Any], accept_simulated: bool = False) -> Optional[str]:
    """Why a live alert should not reach the classifier, or None."""
    source = packet["diaSource"]
    if is_simulated(packet) and not accept_simulated:
        return "simulated"
    if source.get("isSSCandidate"):
        return "solar_system"
    score, cut = _number(source.get("reliability")), _number(source.get("reliabilityThreshold"))
    if score is not None and cut is not None and score < cut:
        return "bogus"
    return None


def parse_rapid_packet(
    packet: Dict[str, Any],
    season_start_mjd: Optional[float] = None,
    baseline_lookup: Optional[Dict[str, float]] = None,
) -> Optional[TelemetryChunk]:
    """Build a total-brightness light curve from one RAPID alert.

    Returns None when the alert has no usable F146 total flux. Difference fluxes are never
    substituted: without the reference flux they say nothing about the star's magnitude.
    """
    source, obj = packet["diaSource"], packet["diaObject"]
    object_id = obj.get("diaObjectId") if obj.get("diaObjectId") is not None else source.get("diaObjectId")
    ra = _number(obj.get("ra") if obj.get("ra") is not None else source.get("ra"))
    dec = _number(obj.get("dec") if obj.get("dec") is not None else source.get("dec"))
    if object_id is None or ra is None or dec is None or not -90.0 <= dec <= 90.0:
        return None

    simulated = is_simulated(packet)
    # RAPID ids are unique only within a dataset, so simulations get their own namespace.
    oid = f"{'ROMANSIM' if simulated else 'ROMAN'}-{object_id}"

    rows: Dict[str, Dict[float, Tuple[float, float]]] = {}
    reference: List[float] = []
    # The trigger comes first so that its forced row, when present, takes precedence.
    trigger_flags = {**source, "psfFitFlags": source.get("sciencePsfFitFlags")}
    for row in [trigger_flags, *(packet.get("prvDiaForcedSources") or [])]:
        if not isinstance(row, dict):
            continue
        band = _BANDS.get(str(row.get("band") or "").strip().upper())
        mjd, flux = _number(row.get("midpointMjd")), _number(row.get("scienceFlux"))
        if band is None or mjd is None or flux is None or int(row.get("psfFitFlags") or 0) & _UNUSABLE_FIT:
            continue
        # Reference flux = science - difference, at the same position on the same exposure. The
        # trigger is left out: its two fluxes are fitted at different positions.
        difference = _number(row.get("psfFlux"))
        if band == "F146" and row is not trigger_flags and difference is not None:
            reference.append(flux - difference)
        if flux <= 0.0:
            continue
        flux_err = _number(row.get("scienceFluxErr"))
        err = _MAG_PER_FRACTION * flux_err / flux if flux_err is not None and flux_err >= 0.0 else math.nan
        rows.setdefault(band, {})[mjd] = (_mag(flux), err)
    if "F146" not in rows:
        return None

    bands: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    for band, points in rows.items():
        times = sorted(points)
        bands[band] = (
            np.array(times, dtype=np.float64),
            np.array([points[t][0] for t in times], dtype=np.float64),
            np.array([points[t][1] for t in times], dtype=np.float64),
        )

    baseline = _number((baseline_lookup or {}).get(oid))
    baseline_source = "msos_l4_fiducial"
    if baseline is None:
        ref_flux = None
        if _BANDS.get(str(source.get("band") or "").upper()) == "F146":
            if not int(source.get("refPsfFitFlags") or 0) & _UNUSABLE_FIT:
                ref_flux = _number(source.get("refFlux"))
        if (ref_flux is None or ref_flux <= 0.0) and reference:
            ref_flux = float(np.median(reference))
        if ref_flux is not None and ref_flux > 0.0:
            baseline, baseline_source = _mag(ref_flux), "rapid_ref_template"
        else:
            baseline, baseline_source = float(np.percentile(bands["F146"][1], 90)), "rapid_packet_fallback"

    all_times = np.concatenate([t for t, _m, _e in bands.values()])
    first, last = float(all_times.min()), float(all_times.max())
    start = first if last - first <= 72.0 else last - 72.0
    if season_start_mjd is not None and math.isfinite(season_start_mjd):
        if np.any((all_times >= season_start_mjd) & (all_times <= season_start_mjd + 72.0)):
            start = float(season_start_mjd)

    return TelemetryChunk(
        oid=oid,
        name=oid,
        ra_deg=ra % 360.0,
        dec_deg=dec,
        field="SIM" if simulated else str(source.get("survey") or source.get("programCategory") or "ROMAN"),
        m_base_ref=baseline,
        baseline_source=baseline_source,
        t_start_mjd=start,
        bands=bands,
    )
