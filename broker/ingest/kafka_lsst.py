"""Real-time Kafka / AVRO + JSON firehose ingestor for Vera C. Rubin Observatory / LSST streams.

Connects to SCiMMA Hopskotch, NOIRLab ANTARES Kafka, or Fink LSST Kafka topics
when `confluent-kafka` (+ optional `fastavro`) are installed in the dedicated ingestor
worker container. Gracefully remains importable (without hard dependency failures) in the
lightweight `web` container and unit-test environments.
"""
from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from pipeline.lsst.broker_adapter import from_antares_locus, from_fink_alert, from_lsst_dia_packet
from pipeline.lsst.features_lsst_v2 import map_plasticc_v1_meta8_to_v2_meta15
from ..lsst_db import LSSTAlertStore
from ..lsst_scorer import OnnxLSSTEnsembleScorer

try:
    import confluent_kafka  # type: ignore
except ImportError:
    confluent_kafka = None  # type: ignore

try:
    import fastavro  # type: ignore
except ImportError:
    fastavro = None  # type: ignore

log = logging.getLogger(__name__)


def _is_pure_solar_system(pkt: Dict[str, Any]) -> bool:
    """Detect moving Solar System tracklets (`ssObjectId` without stationary `diaObjectId`)."""
    if not isinstance(pkt, dict):
        return False
    if pkt.get("ssObjectId") and not pkt.get("diaObjectId"):
        return True
    dobj = pkt.get("diaObject")
    if isinstance(dobj, dict) and dobj.get("ssObjectId") and not dobj.get("diaObjectId"):
        return True
    # ANTARES locus format
    props = pkt.get("properties") if isinstance(pkt.get("properties"), dict) else {}
    survey = props.get("survey") if isinstance(props.get("survey"), dict) else {}
    lsst_s = survey.get("lsst")
    if isinstance(lsst_s, dict) and lsst_s.get("ss_object_id") and not lsst_s.get("dia_object_id"):
        return True
    # Rubin DIA source fallback
    dsrc = pkt.get("diaSource")
    if isinstance(dsrc, dict) and dsrc.get("ssObjectId") and not dsrc.get("diaObjectId"):
        return True
    return False


def decode_lsst_kafka_payload(raw_payload: Any, avro_schema: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Decode raw Kafka message payload (dict, UTF-8 JSON, Avro OCF, or Confluent schemaless Avro)."""
    if raw_payload is None:
        return None
    if isinstance(raw_payload, dict):
        return raw_payload
    if isinstance(raw_payload, str):
        s = raw_payload.strip()
        if not s:
            return None
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    if not isinstance(raw_payload, (bytes, bytearray)):
        return None

    data = bytes(raw_payload)
    if not data:
        return None

    # Fast UTF-8 JSON path
    stripped = data.lstrip()
    if stripped.startswith(b"{"):
        obj = json.loads(stripped.decode("utf-8"))
        return obj if isinstance(obj, dict) else None

    # Avro OCF container ("Obj\x01") or Confluent Schema-Registry wire header (0x00 + 4-byte schema id)
    if fastavro is None:
        raise ImportError("fastavro is required to decode binary AVRO Kafka alert packets")

    if data[:4] == b"Obj\x01":
        bio = io.BytesIO(data)
        reader = fastavro.reader(bio)
        for rec in reader:
            return dict(rec) if isinstance(rec, dict) else None
        return None

    if data[0] == 0 and len(data) > 5 and avro_schema is not None:
        bio = io.BytesIO(data[5:])
        rec = fastavro.schemaless_reader(bio, avro_schema)
        return dict(rec) if isinstance(rec, dict) else None

    if avro_schema is not None:
        bio = io.BytesIO(data)
        rec = fastavro.schemaless_reader(bio, avro_schema)
        return dict(rec) if isinstance(rec, dict) else None

    raise ValueError("Unsupported binary Kafka message format (neither JSON nor decoded Avro OCF)")


def packet_to_lsst_tok(
    pkt: Dict[str, Any],
    *,
    use_v2_meta: bool = True,
    skip_solar_system: bool = True,
    topic: str = "",
) -> Optional[Dict[str, Any]]:
    """Convert an ANTARES, Fink, or Rubin DIA Alert Packet v7+ dict into a scorer-ready dict."""
    if not isinstance(pkt, dict):
        return None
    if skip_solar_system and _is_pure_solar_system(pkt):
        return None

    source_broker = "kafka"
    fink_tag = f"kafka:{topic}" if topic else "kafka:lsst"
    tok_v1: Optional[Dict[str, Any]] = None
    live_meta: Dict[str, Any] = {}
    ra_v = dec_v = mwebv_v = None
    oid = ""
    raw_mjds: List[float] = []
    raw_bands: List[str] = []
    raw_fluxes: List[float] = []
    raw_errs: List[float] = []
    raw_dets: List[bool] = []

    if "locus_id" in pkt or ("alerts" in pkt and "properties" in pkt):
        source_broker = "antares"
        tok_v1 = from_antares_locus(pkt)
        props = pkt.get("properties") or {}
        lid = str(pkt.get("locus_id") or "").strip()
        oid = str(
            ((props.get("survey") or {}).get("lsst") or {}).get("dia_object_id")
            or tok_v1.get("object_id")
            or lid
        )
        ra_v = pkt.get("ra") or props.get("ra")
        dec_v = pkt.get("dec") or props.get("dec")
        rows_a = pkt.get("alerts") or pkt.get("timeseries") or []
        for ra_item in rows_a:
            ap = ra_item.get("properties") if isinstance(ra_item.get("properties"), dict) else ra_item
            mjd_v = ap.get("lsst_diaSource_midpointMjdTai") or ap.get("ant_mjd") or ap.get("mjd")
            if mjd_v is not None:
                raw_mjds.append(float(mjd_v))
                raw_bands.append(str(ap.get("lsst_diaSource_band") or ap.get("ant_passband") or ap.get("band") or "r"))
                raw_fluxes.append(float(ap.get("psfFlux") or ap.get("flux") or 0.0))
                raw_errs.append(float(ap.get("psfFluxErr") or ap.get("flux_err") or 1.0))
                raw_dets.append(True)
        live_meta = {
            "dia_object_id": oid,
            "ra": ra_v,
            "dec": dec_v,
            "latest_mjd": max(raw_mjds) if raw_mjds else props.get("newest_alert_observation_time"),
            "first_mjd": min(raw_mjds) if raw_mjds else props.get("oldest_alert_observation_time"),
            "n_dia_sources": len(rows_a),
            "n_forced_sources": 0,
            "fink_main_label": f"ANTARES:{lid}" if lid else None,
        }
    elif any(k.startswith("r:") for k in pkt.keys()) or "prvDiaSources" in pkt or "diaSource" in pkt or "diaSources" in pkt:
        if any(k.startswith("r:") for k in pkt.keys()):
            source_broker = "fink"
            tok_v1 = from_fink_alert(pkt)
            dsrc = pkt.get("r:diaSource") or {}
            oid = str(pkt.get("r:diaObjectId") or dsrc.get("diaObjectId") or "")
            ra_v = dsrc.get("ra") or pkt.get("r:ra")
            dec_v = dsrc.get("dec") or pkt.get("r:dec")
            dsrcs = ([dsrc] if isinstance(dsrc, dict) and dsrc else []) + list(pkt.get("prvDiaSources") or [])
            fsrcs = list(pkt.get("prvDiaForcedSources") or [])
            fink_cls = pkt.get("finkclass") or pkt.get("classification")
        else:
            source_broker = "scimma"
            dsrcs = list(pkt.get("diaSources") or (
                ([pkt["diaSource"]] if isinstance(pkt.get("diaSource"), dict) else [])
                + list(pkt.get("prvDiaSources") or [])
            ))
            fsrcs = list(pkt.get("diaForcedSources") or pkt.get("prvDiaForcedSources") or [])
            dobj = pkt.get("diaObject") if isinstance(pkt.get("diaObject"), dict) else pkt
            tok_v1 = from_lsst_dia_packet(dsrcs, forced_sources=fsrcs, dia_object=dobj)
            oid = str((dobj or {}).get("diaObjectId") or pkt.get("diaObjectId") or "")
            ra_v = (dobj or {}).get("ra") or (dsrcs[0].get("ra") if dsrcs else None)
            dec_v = (dobj or {}).get("dec") or (dsrcs[0].get("dec") if dsrcs else None)
            fink_cls = pkt.get("finkclass") or pkt.get("classification")
        if not oid:
            return None
        for s in dsrcs:
            mjd_v = s.get("midpointMjdTai") or s.get("mjd")
            if mjd_v is not None:
                raw_mjds.append(float(mjd_v))
                raw_bands.append(str(s.get("band") or s.get("filterName") or "r"))
                raw_fluxes.append(float(s.get("psfFlux") or s.get("flux") or 0.0))
                raw_errs.append(float(s.get("psfFluxErr") or s.get("flux_err") or 1.0))
                raw_dets.append(True)
        live_meta = {
            "dia_object_id": oid,
            "ra": ra_v,
            "dec": dec_v,
            "latest_mjd": max(raw_mjds) if raw_mjds else None,
            "first_mjd": min(raw_mjds) if raw_mjds else None,
            "n_dia_sources": len(dsrcs),
            "n_forced_sources": len(fsrcs),
            "fink_main_label": fink_cls,
        }
    else:
        return None

    if tok_v1 is None or int(tok_v1.get("n_valid", 0)) == 0 or not oid:
        return None

    meta_vec = tok_v1["meta"]
    if use_v2_meta and len(meta_vec) == 8:
        meta_vec = map_plasticc_v1_meta8_to_v2_meta15(np.asarray(meta_vec, dtype=np.float32)[None, :])[0]

    raw_phot = tok_v1.get("raw_photometry") or {
        "mjd": raw_mjds,
        "band": raw_bands,
        "flux_fluxcal": raw_fluxes,
        "flux_err_fluxcal": raw_errs,
        "detected": raw_dets,
    }
    return {
        "obs_feats": tok_v1["obs_feats"],
        "times": tok_v1["times"],
        "bands": tok_v1["bands"],
        "valid": tok_v1["valid"],
        "meta": meta_vec,
        "band_stats": tok_v1["band_stats"],
        "n_valid": int(tok_v1["n_valid"]),
        "raw_photometry": raw_phot,
        "live_meta": live_meta,
        "source_broker": source_broker,
        "fink_tag": fink_tag,
    }


def _archive_accepted_batch(records: List[Dict[str, Any]], *, archive_dir: Optional[str] = None, s3_parquet_uri: Optional[str] = None) -> Optional[str]:
    """Optional archival hook writing accepted alert metadata summaries as Parquet or NDJSON."""
    if not records or (not archive_dir and not s3_parquet_uri):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if archive_dir:
        out_dir = Path(archive_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            p = out_dir / f"lsst_kafka_{stamp}.parquet"
            pq.write_table(pa.Table.from_pylist(records), p)
            return str(p)
        except Exception:
            p = out_dir / f"lsst_kafka_{stamp}.jsonl"
            with p.open("a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
            return str(p)
    if s3_parquet_uri and s3_parquet_uri.startswith("s3://"):
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.fs as pafs  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            fs, path = pafs.FileSystem.from_uri(s3_parquet_uri.rstrip("/") + f"/lsst_kafka_{stamp}.parquet")
            pq.write_table(pa.Table.from_pylist(records), path, filesystem=fs)
            return s3_parquet_uri.rstrip("/") + f"/lsst_kafka_{stamp}.parquet"
        except Exception as exc:
            log.warning("Optional LSST Parquet S3 archive skipped: %s", exc)
    return None


class RubinKafkaIngestor:
    """Stateless Kafka firehose consumer for SCiMMA Hopskotch / ANTARES / Fink LSST alerts."""

    def __init__(
        self,
        bootstrap_servers: str,
        topics: Sequence[str],
        *,
        group_id: str = "binml-lsst-broker",
        sasl_username: Optional[str] = None,
        sasl_password: Optional[str] = None,
        security_protocol: str = "PLAINTEXT",
        auto_offset_reset: str = "latest",
        max_messages_per_poll: int = 500,
        skip_solar_system: bool = True,
        avro_schema: Optional[Dict[str, Any]] = None,
        archive_dir: Optional[str] = None,
        s3_parquet_uri: Optional[str] = None,
        consumer: Any = None,
    ):
        self.bootstrap_servers = bootstrap_servers
        self.topics = [t.strip() for t in topics if t and t.strip()]
        self.group_id = group_id
        self.max_messages_per_poll = max(1, int(max_messages_per_poll))
        self.skip_solar_system = bool(skip_solar_system)
        self.avro_schema = avro_schema
        self.archive_dir = archive_dir or os.environ.get("BINML_LSST_ARCHIVE_DIR") or None
        self.s3_parquet_uri = s3_parquet_uri or os.environ.get("BINML_LSST_ARCHIVE_S3_URI") or None
        self._consumer = consumer
        self._sasl_username = sasl_username
        self._sasl_password = sasl_password
        self._security_protocol = security_protocol
        self._auto_offset_reset = auto_offset_reset

    def _ensure_consumer(self) -> Any:
        if self._consumer is not None:
            return self._consumer
        if confluent_kafka is None:
            raise ImportError(
                "confluent-kafka is not installed. Run inside `deploy/Dockerfile.ingestor` "
                "or `pip install confluent-kafka fastavro`."
            )
        if not self.bootstrap_servers or not self.topics:
            raise ValueError("Kafka bootstrap_servers and at least one topic are required")
        conf: Dict[str, Any] = {
            "bootstrap.servers": self.bootstrap_servers,
            "group.id": self.group_id,
            "auto.offset.reset": self._auto_offset_reset,
            "enable.auto.commit": False,  # Commit offsets strictly AFTER SQLite upsert commits!
        }
        if self._security_protocol and self._security_protocol != "PLAINTEXT":
            conf["security.protocol"] = self._security_protocol
        if self._sasl_username and self._sasl_password:
            conf["sasl.mechanisms"] = "SCRAM-SHA-512"
            conf["sasl.username"] = self._sasl_username
            conf["sasl.password"] = self._sasl_password
        consumer = confluent_kafka.Consumer(conf)
        consumer.subscribe(self.topics)
        self._consumer = consumer
        return consumer

    def poll_once(
        self,
        store: LSSTAlertStore,
        scorer: OnnxLSSTEnsembleScorer,
        *,
        max_messages: Optional[int] = None,
        poll_timeout_s: float = 1.0,
        stop_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Consume up to `max_messages`, classify Stage-A + filter SS tracklets, persist, and commit offsets."""
        consumer = self._ensure_consumer()
        limit = max(1, int(max_messages or self.max_messages_per_poll))
        use_v2_meta = bool(getattr(scorer, "is_v2", False))
        consumed = 0
        skipped_ss = 0
        errors = 0
        toks: List[Dict[str, Any]] = []

        for _ in range(limit):
            if stop_event is not None and stop_event.is_set():
                break
            msg = consumer.poll(poll_timeout_s if consumed == 0 else 0.05)
            if msg is None:
                break
            if msg.error():
                errors += 1
                continue
            consumed += 1
            try:
                pkt = decode_lsst_kafka_payload(msg.value(), avro_schema=self.avro_schema)
                if pkt is None:
                    errors += 1
                    continue
                if self.skip_solar_system and _is_pure_solar_system(pkt):
                    skipped_ss += 1
                    continue
                topic_name = msg.topic() if hasattr(msg, "topic") else ""
                tok = packet_to_lsst_tok(
                    pkt,
                    use_v2_meta=use_v2_meta,
                    skip_solar_system=self.skip_solar_system,
                    topic=str(topic_name or ""),
                )
                if tok is None:
                    errors += 1
                    continue
                toks.append(tok)
            except Exception as exc:
                log.debug("Kafka message decode/tokenize failed: %s", exc)
                errors += 1

        scored = 0
        archived_path: Optional[str] = None
        if toks:
            scores = scorer.score_batch(toks)
            arch_rows: List[Dict[str, Any]] = []
            for tok, sc in zip(toks, scores):
                lm = tok["live_meta"]
                store.upsert_alert(
                    dia_object_id=lm["dia_object_id"],
                    score=sc,
                    live_meta=lm,
                    raw_photometry=tok["raw_photometry"],
                    fink_tag=tok["fink_tag"],
                    source_broker=tok["source_broker"],
                )
                scored += 1
                if self.archive_dir or self.s3_parquet_uri:
                    arch_rows.append(
                        {
                            "dia_object_id": lm["dia_object_id"],
                            "ra_deg": lm.get("ra"),
                            "dec_deg": lm.get("dec"),
                            "latest_mjd": lm.get("latest_mjd"),
                            "source_broker": tok["source_broker"],
                            "top_class": sc.get("top_class"),
                            "top_prob": sc.get("top_prob"),
                            "is_ood_99": bool(sc.get("is_ood_99")),
                        }
                    )
            if arch_rows:
                archived_path = _archive_accepted_batch(
                    arch_rows,
                    archive_dir=self.archive_dir,
                    s3_parquet_uri=self.s3_parquet_uri,
                )

        # Commit Kafka offsets strictly AFTER SQLite WAL commit completes
        if consumed > 0 and hasattr(consumer, "commit"):
            consumer.commit(asynchronous=False)

        return {
            "source": "kafka_lsst",
            "consumed": consumed,
            "scored": scored,
            "skipped_solar_system": skipped_ss,
            "errors": errors,
            "archived_path": archived_path,
        }

    def close(self) -> None:
        if self._consumer is not None and hasattr(self._consumer, "close"):
            try:
                self._consumer.close()
            finally:
                self._consumer = None
