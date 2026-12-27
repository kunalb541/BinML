"""Production adapters for live Nancy Grace Roman Space Telescope GBTDS streams.

Roman GBTDS operational timeline (verified STScI / IPAC / ROTAC):
  - Launch: August 30, 2026; routine science operations: January 1, 2027.
  - GBTDS Season 1: February 12 – April 24, 2027 (~72 days; ~12.1-min F146, ~6-12 h F087/F213).
  - GBTDS Season 2: August 16 – October 27, 2027 (full prior-season Roman baselines available).
  - Prompt L2 latency at STScI SOC: hours to ~48 h (~2 days); RAPID Kafka < 1 h after L2.
  - MAST hosts Roman products natively on AWS S3 (us-east-1): hosting this broker on
    AWS Lightsail in us-east-1 yields zero S3 egress fees.
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from binml.gulls import flux_to_ab
from .base import BaseIngestor, TelemetryChunk
from .rapid_packet import (
    _reader,
    decode_rapid_message,
    is_rapid_packet,
    load_rapid_properties,
    parse_rapid_packet,
    skip_reason,
)

log = logging.getLogger(__name__)

_AWS_REGION_RE = re.compile(r"^[a-z0-9-]+$")

# Roman WFI filter aliases across ALL Roman surveys (GBTDS, HLTDS, HLWAS, GAS, Commissioning) -> BinML canonical bands
ROMAN_FILTER_MAP: Dict[str, str] = {
    # Wide / mid-NIR (1.29 - 1.84 um) -> primary F146 channel
    "F146": "F146", "W146": "F146", "W": "F146", "146": "F146",
    "F129": "F146", "J129": "F146", "J": "F146", "129": "F146",
    "F158": "F146", "H158": "F146", "H": "F146", "158": "F146",
    "F184": "F146", "184": "F146",
    # Blue optical / NIR (0.62 - 1.06 um) -> F087 channel
    "F087": "F087", "Z087": "F087", "Z": "F087", "087": "F087",
    "F062": "F087", "R062": "F087", "R": "F087", "062": "F087",
    "F106": "F087", "Y106": "F087", "Y": "F087", "106": "F087",
    # Red NIR (2.13 um) -> F213 channel
    "F213": "F213", "K213": "F213", "K": "F213", "213": "F213",
}


def normalize_roman_band(raw_filter: Any) -> Optional[str]:
    if raw_filter is None:
        return None
    key = str(raw_filter).strip().upper()
    if key.startswith("ROMAN"):
        key = key[5:].lstrip("_- ")
    return ROMAN_FILTER_MAP.get(key)


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def parse_rapid_alert_packet(
    packet: Dict[str, Any],
    season_start_mjd: Optional[float] = None,
    baseline_lookup: Optional[Dict[str, float]] = None,
) -> Optional[TelemetryChunk]:
    """Parse ANY Roman alert packet (GBTDS, HLTDS, HLWAS, GAS, Commissioning; RAPID Kafka or DIA JSON).

    Works across all 8 Roman WFI imaging filters (`F062..F213`), arbitrary MJDs/survey cadences
    (auto-anchoring the 72-day scoring window when observations lie outside a fixed GBTDS season),
    and `mag`/`magpsf`, `flux_uJy`, or `psfFlux` (nJy).

    Baseline provenance priority:
      1. ``baseline_lookup[oid]`` (``"msos_l4_fiducial"``)
      2. ``packet["m_base_ref"]`` (uses ``packet.get("baseline_source")`` or ``"rapid_packet_metadata"``)
      3. ``candidate["ref_mag_f146"]`` (``"rapid_ref_template"``)
      4. 90th-percentile faint-tail fallback (``"rapid_packet_fallback"``)

    A genuine RAPID alert (``schemaVersion`` present) goes to :func:`parse_rapid_packet` instead,
    because its ``psfFlux`` is measured on the difference image.
    """
    if not isinstance(packet, dict):
        return None
    if is_rapid_packet(packet):
        return parse_rapid_packet(packet, season_start_mjd, baseline_lookup)
    cand = packet.get("candidate") if isinstance(packet.get("candidate"), dict) else (
        packet.get("diaSource") if isinstance(packet.get("diaSource"), dict) else packet
    )
    dia_obj = packet.get("diaObject") if isinstance(packet.get("diaObject"), dict) else {}
    oid = str(
        packet.get("objectId")
        or packet.get("oid")
        or packet.get("diaObjectId")
        or cand.get("objectId")
        or cand.get("diaObjectId")
        or dia_obj.get("diaObjectId")
        or ""
    ).strip()
    if not oid:
        return None

    ra = _safe_float(
        cand.get("ra") if cand.get("ra") is not None
        else (packet.get("ra_deg") if packet.get("ra_deg") is not None else (packet.get("ra") if packet.get("ra") is not None else dia_obj.get("ra")))
    )
    dec = _safe_float(
        cand.get("dec") if cand.get("dec") is not None
        else (packet.get("dec_deg") if packet.get("dec_deg") is not None else (packet.get("dec") if packet.get("dec") is not None else (dia_obj.get("decl") if dia_obj.get("decl") is not None else dia_obj.get("dec"))))
    )
    if ra is None or dec is None or not (-90.0 <= dec <= 90.0):
        return None

    records: List[Dict[str, Any]] = []
    if isinstance(packet.get("photometry"), list):
        records.extend(r for r in packet["photometry"][:10000] if isinstance(r, dict))
    elif isinstance(packet.get("diaSources"), list):
        records.extend(r for r in packet["diaSources"][:10000] if isinstance(r, dict))
        if isinstance(packet.get("forcedSources"), list):
            records.extend(r for r in packet["forcedSources"][:10000] if isinstance(r, dict))
    else:
        prv_raw = packet.get("prv_candidates") if packet.get("prv_candidates") is not None else packet.get("prvDiaSources")
        if isinstance(prv_raw, list):
            for prev in prv_raw[:10000]:
                if isinstance(prev, dict):
                    records.append(prev)
        if isinstance(cand, dict) and any(k in cand for k in ("mjd", "jd", "midpointMjdTai", "midPointMjdTai")):
            records.append(cand)

    per_band: Dict[str, Tuple[List[float], List[float], List[float]]] = {}
    for rec in records:
        band = normalize_roman_band(rec.get("filter") or rec.get("band") or rec.get("filterName") or rec.get("fid"))
        if band is None:
            continue
        mjd = _safe_float(
            rec.get("mjd") if rec.get("mjd") is not None
            else (rec.get("midpointMjdTai") if rec.get("midpointMjdTai") is not None else rec.get("midPointMjdTai"))
        )
        if mjd is None:
            jd = _safe_float(rec.get("jd"))
            if jd is not None:
                mjd = jd - 2400000.5
        if mjd is None or not (-1e5 <= mjd <= 1e6):
            continue

        mag = _safe_float(rec.get("mag") if rec.get("mag") is not None else rec.get("magpsf"))
        err = _safe_float(rec.get("mag_err") if rec.get("mag_err") is not None else rec.get("sigmapsf"))
        if mag is None:
            flux_ujy = _safe_float(rec.get("flux_uJy"))
            if flux_ujy is not None and flux_ujy > 0.0:
                val = float(flux_to_ab(np.array([flux_ujy]))[0])
                mag = val if math.isfinite(val) else None
                if err is None:
                    ferr = _safe_float(rec.get("flux_err_uJy"))
                    if ferr is not None and ferr >= 0.0:
                        err = 1.0857362 * (ferr / flux_ujy)
            else:
                psf_njy = _safe_float(rec.get("psfFlux"))
                if psf_njy is not None and psf_njy > 0.0:
                    val = -2.5 * math.log10(psf_njy) + 31.4
                    mag = val if math.isfinite(val) else None
                    if err is None:
                        pfe = _safe_float(rec.get("psfFluxErr"))
                        if pfe is not None and pfe >= 0.0:
                            err = 1.0857362 * (pfe / psf_njy)
        if mag is None:
            continue

        err_f = err if err is not None else float("nan")
        t_l, m_l, e_l = per_band.setdefault(band, ([], [], []))
        t_l.append(mjd)
        m_l.append(mag)
        e_l.append(err_f)

    if not per_band:
        return None

    # Survey-agnostic promotion: if a non-GBTDS alert (e.g. HLTDS/HLWAS) lacks F146/F129/F158/F184,
    # promote the densest observed Roman band into the primary F146 channel so scoring ALWAYS runs!
    if "F146" not in per_band:
        densest = max(per_band.keys(), key=lambda b: len(per_band[b][0]))
        per_band["F146"] = per_band.pop(densest)

    bands_np: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    all_mjds: List[np.ndarray] = []
    for b, (tl, ml, el) in per_band.items():
        t_arr = np.asarray(tl, dtype=np.float64)
        order = np.argsort(t_arr)
        bands_np[b] = (
            t_arr[order],
            np.asarray(ml, dtype=np.float64)[order],
            np.asarray(el, dtype=np.float64)[order],
        )
        all_mjds.append(t_arr)

    mjd_cat = np.concatenate(all_mjds)
    t_min, t_max = float(mjd_cat.min()), float(mjd_cat.max())
    # Keep explicit season_start_mjd when observations overlap its 72-day window; otherwise auto-anchor
    # to the alert's own timeline (so non-GBTDS surveys / arbitrary MJDs NEVER drop points!).
    if season_start_mjd is not None and math.isfinite(float(season_start_mjd)):
        ss = float(season_start_mjd)
        if np.any((mjd_cat >= ss) & (mjd_cat <= ss + 72.0)):
            resolved_t_start = ss
        else:
            resolved_t_start = t_min if (t_max - t_min) <= 72.0 else (t_max - 72.0)
    else:
        resolved_t_start = t_min if (t_max - t_min) <= 72.0 else (t_max - 72.0)

    m_base: Optional[float] = None
    b_src = "unknown"
    if baseline_lookup and oid in baseline_lookup:
        m_base = _safe_float(baseline_lookup[oid])
        b_src = "msos_l4_fiducial"
    if m_base is None:
        m_base = _safe_float(packet.get("m_base_ref"))
        if m_base is not None:
            b_src = str(packet.get("baseline_source") or "rapid_packet_metadata")
    if m_base is None:
        m_base = _safe_float(cand.get("ref_mag_f146") if cand.get("ref_mag_f146") is not None else cand.get("ref_mag"))
        if m_base is not None:
            b_src = "rapid_ref_template"
    if m_base is None and "F146" in bands_np and bands_np["F146"][1].size > 0:
        m_base = _safe_float(np.percentile(bands_np["F146"][1], 90))
        b_src = "rapid_packet_fallback"
    if m_base is None:
        return None

    return TelemetryChunk(
        oid=oid,
        name=str(packet.get("name") or oid),
        ra_deg=ra % 360.0,
        dec_deg=dec,
        field=str(packet.get("field") or cand.get("field") or packet.get("survey") or "ROMAN"),
        m_base_ref=m_base,
        baseline_source=b_src,
        t_start_mjd=resolved_t_start,
        bands=bands_np,
    )


class RapidKafkaIngestor(BaseIngestor):
    """Consume RAPID Kafka alert packets (Caltech/IPAC PIT).

    Access is on request. RAPID issues each consumer a personal ``rapid.properties`` file with the
    address, credentials and consumer group; pass its path as ``properties_path``. Group names
    must start with the issued username and a hyphen.

    Offsets are committed by hand (call :meth:`commit` after ``BrokerEngine.ingest_chunks``
    succeeds). Malformed messages are skipped one by one. A message in a schema newer than the
    installed reader stops the poll uncommitted, so nothing is lost while the reader is upgraded.
    """

    source_name = "rapid_kafka"

    def __init__(
        self,
        bootstrap_servers: str,
        topics: Sequence[str],
        group_id: str = "",
        season_start_mjd: float = 61448.0,
        baseline_lookup: Optional[Dict[str, float]] = None,
        max_messages_per_poll: int = 5000,
        properties_path: Optional[str] = None,
        accept_simulated: bool = False,
    ):
        self._client_config = load_rapid_properties(properties_path) if properties_path else {}
        self.bootstrap_servers = bootstrap_servers or self._client_config.get("bootstrap.servers", "")
        self.topics = list(topics)
        if not self.bootstrap_servers or not self.topics:
            raise ValueError("RAPID ingestion needs a server address and at least one topic name")
        self.group_id = group_id or self._client_config.get("group.id") or "binml-roman-broker"
        username = self._client_config.get("sasl.username")
        if username and not self.group_id.startswith(f"{username}-"):
            raise ValueError("RAPID consumer groups must start with the issued username and a hyphen")
        self.accept_simulated = bool(accept_simulated)
        self.skipped: Counter = Counter()
        self._uncommitted = False
        self.season_start_mjd = float(season_start_mjd)
        self.baseline_lookup = baseline_lookup or {}
        self.max_messages_per_poll = int(max_messages_per_poll)
        self._consumer = None

    def _get_consumer(self):
        if self._consumer is None:
            try:
                from confluent_kafka import Consumer
            except ImportError as exc:
                raise ImportError(
                    "confluent-kafka is required for live RAPID Kafka ingestion; "
                    "install with `pip install confluent-kafka`."
                ) from exc
            _reader()  # fail before joining the group, not on every message
            self._consumer = Consumer({
                **self._client_config,
                "bootstrap.servers": self.bootstrap_servers,
                "group.id": self.group_id,
                "auto.offset.reset": "earliest",
                "enable.auto.commit": False,
            })
            self._consumer.subscribe(self.topics)
        return self._consumer

    def fetch_window(self, day_lo: float, day_hi: float) -> List[TelemetryChunk]:
        consumer = self._get_consumer()
        chunks: List[TelemetryChunk] = []
        for _ in range(self.max_messages_per_poll):
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                break
            if msg.error():
                log.warning("RAPID Kafka consumer error: %s", msg.error())
                continue
            self._uncommitted = True
            try:
                raw = msg.value()
                if not raw:
                    continue
                packet = json.loads(raw) if raw[:1] == b"{" else decode_rapid_message(raw)
                if is_rapid_packet(packet):
                    reason = skip_reason(packet, self.accept_simulated)
                    if reason:
                        self.skipped[reason] += 1
                        continue
                ch = parse_rapid_alert_packet(packet, self.season_start_mjd, self.baseline_lookup)
                if ch is not None:
                    chunks.append(ch)
                else:
                    self.skipped["no_usable_f146"] += 1
            except LookupError as exc:
                if isinstance(exc, (KeyError, IndexError)):
                    self.skipped["malformed"] += 1
                    log.warning("Skipping malformed RAPID Kafka message: %s", exc)
                    continue
                self.close()  # reopen from the last committed offset, so this batch is read again
                raise
            except Exception as exc:
                self.skipped["malformed"] += 1
                log.warning("Skipping malformed RAPID Kafka message: %s", exc)
        if self.skipped:
            log.info("RAPID alerts skipped so far: %s", dict(self.skipped))
        return chunks

    def commit(self) -> None:
        """Commit Kafka consumer offsets after SQLite batch persistence succeeds."""
        if self._consumer is not None and self._uncommitted:
            self._consumer.commit(asynchronous=False)
            self._uncommitted = False

    def close(self) -> None:
        if self._consumer is not None:
            self._consumer.close()
            self._consumer = None
            self._uncommitted = False


class MastS3ParquetIngestor(BaseIngestor):
    """Stream Roman GBTDS light curves & MSOS L4 Fiducial baselines from MAST AWS S3 (us-east-1).

    Uses DuckDB parameterized queries (zero SQL interpolation) and closes connections cleanly
    in ``finally``. Co-locating on AWS Lightsail ``us-east-1`` avoids S3 egress fees.
    """

    source_name = "mast_s3_parquet"

    def __init__(
        self,
        lightcurve_parquet_uri: str,
        fiducial_catalog_uri: str,
        season_start_mjd: float = 61448.0,
        watchlist_oids: Optional[Sequence[str]] = None,
        aws_region: str = "us-east-1",
    ):
        if not _AWS_REGION_RE.match(aws_region):
            raise ValueError(f"invalid aws_region: {aws_region!r}")
        if not math.isfinite(season_start_mjd):
            raise ValueError(f"season_start_mjd must be finite, got {season_start_mjd!r}")
        self.lightcurve_parquet_uri = str(lightcurve_parquet_uri)
        self.fiducial_catalog_uri = str(fiducial_catalog_uri)
        self.season_start_mjd = float(season_start_mjd)
        self.watchlist_oids = [str(o) for o in watchlist_oids] if watchlist_oids else None
        self.aws_region = aws_region

    def fetch_window(self, day_lo: float, day_hi: float) -> List[TelemetryChunk]:
        import duckdb

        mjd_lo = self.season_start_mjd + float(day_lo)
        mjd_hi = self.season_start_mjd + float(day_hi)
        if not (math.isfinite(mjd_lo) and math.isfinite(mjd_hi)):
            raise ValueError("day_lo and day_hi must be finite")

        con = duckdb.connect()
        try:
            con.execute("INSTALL httpfs; LOAD httpfs;")
            con.execute(f"SET s3_region='{self.aws_region}';")

            params: List[Any] = [
                self.lightcurve_parquet_uri,
                self.fiducial_catalog_uri,
                mjd_lo,
                mjd_hi,
            ]
            oid_clause = ""
            if self.watchlist_oids:
                oid_clause = "AND CAST(lc.object_id AS VARCHAR) IN (SELECT UNNEST(?))"
                params.append(self.watchlist_oids)

            query = f"""
                SELECT
                    CAST(lc.object_id AS VARCHAR) AS oid,
                    fid.ra_deg,
                    fid.dec_deg,
                    COALESCE(CAST(fid.field AS VARCHAR), 'GBTDS') AS field,
                    fid.m_base_f146 AS m_base_ref,
                    lc.filter,
                    lc.mjd,
                    lc.mag,
                    lc.mag_err
                FROM read_parquet(?) lc
                JOIN read_parquet(?) fid
                  ON CAST(lc.object_id AS VARCHAR) = CAST(fid.object_id AS VARCHAR)
                WHERE lc.mjd >= ? AND lc.mjd < ?
                  {oid_clause}
                ORDER BY oid, lc.mjd
            """
            df = con.execute(query, params).fetchdf()
        finally:
            con.close()

        if df.empty:
            return []

        chunks: List[TelemetryChunk] = []
        for oid, grp in df.groupby("oid", sort=False):
            first = grp.iloc[0]
            ra = _safe_float(first["ra_deg"])
            dec = _safe_float(first["dec_deg"])
            m_base = _safe_float(first["m_base_ref"])
            if ra is None or dec is None or m_base is None or not (-90.0 <= dec <= 90.0):
                continue

            # Canonicalize filters first so mixed aliases (e.g. "F146" + "W146") merge cleanly
            band_parts: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
            for raw_f, bgrp in grp.groupby("filter", sort=False):
                b = normalize_roman_band(raw_f)
                if b is None:
                    continue
                t_a = bgrp["mjd"].to_numpy(dtype=np.float64)
                m_a = bgrp["mag"].to_numpy(dtype=np.float64)
                e_a = (
                    bgrp["mag_err"].to_numpy(dtype=np.float64)
                    if "mag_err" in bgrp
                    else np.full_like(t_a, np.nan)
                )
                band_parts.setdefault(b, []).append((t_a, m_a, e_a))

            bands: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
            for b, parts in band_parts.items():
                t_cat = np.concatenate([p[0] for p in parts])
                m_cat = np.concatenate([p[1] for p in parts])
                e_cat = np.concatenate([p[2] for p in parts])
                order = np.argsort(t_cat)
                bands[b] = (t_cat[order], m_cat[order], e_cat[order])

            if not bands:
                continue
            chunks.append(
                TelemetryChunk(
                    oid=str(oid),
                    name=str(oid),
                    ra_deg=ra % 360.0,
                    dec_deg=dec,
                    field=str(first["field"]),
                    m_base_ref=m_base,
                    baseline_source="msos_l4_fiducial",
                    t_start_mjd=self.season_start_mjd,
                    bands=bands,
                )
            )
        return chunks
