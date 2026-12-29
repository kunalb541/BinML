"""RAPID alert packets: wire format, flux meaning, stream access rules and offset safety."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from broker.config import BrokerConfig
from broker.engine import BrokerEngine
from broker.ingest.rapid_packet import decode_rapid_message, load_rapid_properties, skip_reason
from broker.ingest.roman_live import RapidKafkaIngestor, parse_rapid_alert_packet

T0 = 61450.0


def njy(mag):
    return 10 ** ((31.4 - mag) / 2.5)


def packet(n=6, **source):
    """A star at magnitude 20 that brightens by 0.1 mag per epoch, as schema 00.11 sends it."""
    ref = njy(20.0)
    forced = [
        dict(midpointMjd=T0 + i, band="F146", scienceFlux=njy(20.0 - 0.1 * i), scienceFluxErr=10.0,
             psfFlux=njy(20.0 - 0.1 * i) - ref, psfFluxErr=10.0, psfFitFlags=4 if i == 0 else 0)
        for i in range(n)
    ]
    return dict(
        schemaVersion="00.11", diaSourceId=1,
        diaSource=dict(dict(ra=268.0, dec=-28.0, band="F146", midpointMjd=T0 + n - 1, psfFlux=forced[-1]["psfFlux"],
                            isNegative=False, program=1049, survey="GBTDS"), **source),
        prvDiaSources=[dict(midpointMjd=T0 + i, band="F146", psfFlux=426.3) for i in range(n)],
        diaObject=dict(diaObjectId=42, ra=268.1, dec=-28.1),
        prvDiaForcedSources=forced,
    )


def test_uses_total_flux_and_recovers_the_reference_baseline():
    chunk = parse_rapid_alert_packet(packet(), season_start_mjd=61448.0)
    assert (chunk.oid, chunk.field, chunk.t_start_mjd) == ("ROMAN-42", "GBTDS", 61448.0)
    assert (chunk.ra_deg, chunk.dec_deg) == (268.1, -28.1)
    np.testing.assert_allclose(chunk.bands["F146"][1], 20.0 - 0.1 * np.arange(6), atol=1e-9)
    assert chunk.m_base_ref == pytest.approx(20.0)
    assert chunk.baseline_source == "rapid_ref_template"


def test_difference_flux_alone_is_never_read_as_brightness():
    pkt = packet()
    pkt["prvDiaForcedSources"] = None
    assert parse_rapid_alert_packet(pkt) is None
    for row in packet()["prvDiaForcedSources"]:
        row["scienceFlux"] = None  # a stub before schema 00.10
        assert parse_rapid_alert_packet({**pkt, "prvDiaForcedSources": [row]}) is None


def test_trigger_forced_photometry_from_schema_00_12():
    pkt = packet(scienceFlux=njy(18.0), refFlux=njy(21.0), sciencePsfFitFlags=0, refPsfFitFlags=0)
    pkt["prvDiaForcedSources"] = []
    chunk = parse_rapid_alert_packet(pkt)
    assert chunk.bands["F146"][1] == pytest.approx([18.0])
    assert chunk.m_base_ref == pytest.approx(21.0)
    pkt["diaSource"]["sciencePsfFitFlags"] = 65536
    assert parse_rapid_alert_packet(pkt) is None


def test_other_filters_and_failed_fits_are_dropped():
    pkt = packet()
    rows = pkt["prvDiaForcedSources"]
    rows[1]["band"], rows[2]["band"], rows[3]["psfFitFlags"], rows[4]["scienceFlux"] = "F129", "F087", 128, -5.0
    chunk = parse_rapid_alert_packet(pkt)
    assert {b: v[0].size for b, v in chunk.bands.items()} == {"F146": 2, "F087": 1}
    for row in rows:
        row["band"] = "F158"
    assert parse_rapid_alert_packet(pkt) is None


def test_simulated_moving_and_bogus_alerts_are_skipped():
    assert skip_reason(packet()) is None
    assert skip_reason(packet(program=-3)) == "simulated"
    assert skip_reason(packet(program=-3), accept_simulated=True) is None
    assert skip_reason(packet(isSSCandidate=True)) == "solar_system"
    assert skip_reason(packet(reliability=0.2, reliabilityThreshold=0.5)) == "bogus"
    assert skip_reason(packet(reliability=None, reliabilityThreshold=0.5)) is None
    chunk = parse_rapid_alert_packet(packet(program=-3))
    assert (chunk.oid, chunk.field) == ("ROMANSIM-42", "SIM")


def test_real_wire_format_round_trip():
    rap = pytest.importorskip("rapid_alert_packet")
    schema = rap.SchemaRegistry.from_filesystem().get_by_version("00.09")

    def fill(kind):
        kind = kind["type"] if isinstance(kind, dict) and isinstance(kind["type"], (dict, list)) else kind
        if isinstance(kind, list):
            return None if "null" in kind else fill(kind[0])
        name = kind["type"] if isinstance(kind, dict) else kind
        if name == "record":
            return {f["name"]: fill(f["type"]) for f in kind["fields"]}
        return {"string": "", "boolean": False, "array": [], "bytes": b""}.get(name, 0)

    record = fill(schema.definition)
    record["diaSource"] = record.get("diaSource") or {}
    value = rap.serialize_alert(record, schema)
    assert value[:5] == b"\x00\x00\x00\x00\x09"
    assert decode_rapid_message(value)["diaSourceId"] == 0
    with pytest.raises(LookupError):
        decode_rapid_message(b"\x00\x00\x00\x27\x0f" + value[5:])


def test_decoder_rejects_other_payloads():
    for bad in (b"", b"\x00\x00", b"\x01\x00\x00\x00\x09xx"):
        with pytest.raises(ValueError):
            decode_rapid_message(bad)


def properties(tmp_path, group="binml-main"):
    path = tmp_path / "rapid.properties"
    path.write_text("# issued by RAPID\nbootstrap.servers=host:9096\nsecurity.protocol=SASL_SSL\n"
                    f"sasl.username=binml\nsasl.password=a=b\ngroup.id={group}\n")
    path.chmod(0o600)
    return str(path)


def test_properties_file_and_group_rule(tmp_path, caplog):
    path = properties(tmp_path)
    assert load_rapid_properties(path)["sasl.password"] == "a=b"
    assert not caplog.records
    (tmp_path / "rapid.properties").chmod(0o644)
    load_rapid_properties(path)
    assert "chmod 600" in caplog.text and "a=b" not in caplog.text
    ing = RapidKafkaIngestor("", ["t"], properties_path=path)
    assert (ing.group_id, ing.bootstrap_servers) == ("binml-main", "host:9096")
    with pytest.raises(ValueError, match="issued username"):
        RapidKafkaIngestor("", ["t"], group_id="binml", properties_path=path)
    with pytest.raises(ValueError, match="topic"):
        RapidKafkaIngestor("", [], properties_path=path)


class FakeConsumer:
    """One partition with a committed offset that survives reconnects, as Kafka keeps it."""

    log, committed, commits, config = [], 0, 0, None

    def __init__(self, config):
        type(self).config, self.pos = config, type(self).committed

    def subscribe(self, topics):
        pass

    def poll(self, timeout):
        if self.pos >= len(self.log):
            return None
        value = self.log[self.pos]
        self.pos += 1
        return types.SimpleNamespace(error=lambda: None, value=lambda: value)

    def commit(self, asynchronous):
        type(self).committed, type(self).commits = self.pos, self.commits + 1

    def close(self):
        pass


@pytest.fixture
def stream(monkeypatch):
    class Consumer(FakeConsumer):
        pass

    good = {b"\x00good!!": packet(), b"\x00sim!!!": packet(program=-1)}

    def deserialize_alert(value):
        if value.startswith(b"\x00new"):
            raise LookupError("upgrade rapid_alert_packet")
        return good[value]

    monkeypatch.setitem(sys.modules, "confluent_kafka", types.SimpleNamespace(Consumer=Consumer))
    monkeypatch.setitem(sys.modules, "rapid_alert_packet", types.SimpleNamespace(deserialize_alert=deserialize_alert))
    return Consumer


def test_poll_counts_skips_and_commits_only_after_messages(stream, tmp_path):
    ing = RapidKafkaIngestor("", ["t"], properties_path=properties(tmp_path))
    assert ing.fetch_window(0, 2) == []
    ing.commit()
    assert stream.commits == 0
    stream.log = [b"\x00good!!", b"\x00sim!!!", b"garbage"]
    assert [c.oid for c in ing.fetch_window(0, 2)] == ["ROMAN-42"]
    ing.commit()
    assert (stream.committed, dict(ing.skipped)) == (3, {"simulated": 1, "malformed": 1})
    assert stream.config["security.protocol"] == "SASL_SSL"
    assert stream.config["auto.offset.reset"] == "earliest"


def test_newer_schema_stops_without_losing_alerts(stream):
    stream.log = [b"\x00good!!", b"\x00newer!"]
    ing = RapidKafkaIngestor("host:9096", ["t"])
    for _ in range(2):
        with pytest.raises(LookupError):
            ing.fetch_window(0, 2)
        ing.commit()
        assert stream.committed == 0


@pytest.mark.parametrize("fault", ["poll", "time"])
def test_failure_before_the_database_rereads_the_batch(stream, tmp_path, monkeypatch, fault):
    stream.log = [b"\x00good!!"]
    poll, failed = stream.poll, []

    def lost_connection(self, timeout):
        if self.pos == 1 and not failed:
            failed.append(True)
            raise RuntimeError("connection lost")
        return poll(self, timeout)

    def bad_time(*_a, **_k):
        raise RuntimeError("bad time")

    cfg = BrokerConfig(db_path=str(tmp_path / "roman.db"), mode="live", live_source="rapid_kafka")
    engine = BrokerEngine(config=cfg, ingestor=RapidKafkaIngestor("host:9096", ["t"]))
    try:
        with monkeypatch.context() as m:
            if fault == "poll":
                m.setattr(stream, "poll", lost_connection)
            else:
                m.setattr("broker.engine.np.max", bad_time)
            with pytest.raises(RuntimeError):
                engine.step_live()
        assert stream.committed == 0
        result = engine.step_live()
        assert (result["n_events_updated"], result["n_new_points"], stream.committed) == (1, 6, 1)
    finally:
        engine.db.close()


def test_failed_database_write_rereads_the_batch(stream, tmp_path, monkeypatch):
    stream.log = [b"\x00good!!"]
    cfg = BrokerConfig(db_path=str(tmp_path / "roman.db"), mode="live", live_source="rapid_kafka")
    engine = BrokerEngine(config=cfg, ingestor=RapidKafkaIngestor("host:9096", ["t"]))
    try:
        with monkeypatch.context() as m:
            m.setattr(engine, "_ingest_chunks_locked", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
            with pytest.raises(RuntimeError):
                engine.step_live()
        assert stream.committed == 0
        result = engine.step_live()
        assert (result["n_events_updated"], result["n_new_points"], stream.committed) == (1, 6, 1)
        assert result["day_hi"] == 7.0  # T0 + 5 days, counted from the season start
        assert engine.step_live()["day_hi"] == 7.0  # an empty poll leaves the clock alone
    finally:
        engine.db.close()
