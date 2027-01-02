"""Isolated SQLite WAL alert store for live Vera C. Rubin Observatory / LSST alerts (`lsst_broker.db`).

Completely decoupled from `roman_broker.db` (zero impact on Roman GBTDS schema or queries).
Applies identical production hardening: parameterized queries, lock-serialized writer + thread-local
`?mode=ro` read connections (`cache_size = -2000`), `PRAGMA journal_size_limit = 64 MB`, and 1 MB
zip-bomb cap on `lc_blob` decompression.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import zlib

from pipeline.lsst.tns_metadata import merged_tns_type

from .lsst_agreement import tns_agreement
from .lsst_domain import LSST_GALACTIC_CLASSES, LSST_EXTRAGALACTIC_CLASSES, domain_evidence
from .lsst_retries import init_retries, queue_missing
from .lsst_recovery import init_recovery
from .lsst_history import init_history
from .second_opinion import MICROLENSING, SUPERNOVA, VERSION as OPINION_VERSION
from .db import _ThreadReaders, angular_sep_deg


_DEC_COORD_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:[,\s]+)\s*([+-]?\d+(?:\.\d+)?)(?:\s*(?:[,\s]+)\s*(\d+(?:\.\d+)?)\s*(deg|d|arcmin|m|'|arcsec|s|\")?)?\s*$",
    re.IGNORECASE,
)
_SEXAG_COORD_RE = re.compile(
    r"^\s*(\d{1,2})\s*[:h\s]\s*(\d{1,2})\s*[:m\s]\s*(\d{1,2}(?:\.\d+)?)s?\s*[,;\s]+\s*([+-]?\d{1,2})\s*[:d°\s]\s*(\d{1,2})\s*[:m′'\s]\s*(\d{1,2}(?:\.\d+)?)[s″\"]?(?:\s*[,;\s]+\s*(\d+(?:\.\d+)?)\s*(deg|d|arcmin|m|'|arcsec|s|\")?)?\s*$",
    re.IGNORECASE,
)


def parse_coordinate_query(text: Optional[str]) -> Optional[Tuple[float, float, float]]:
    """Parse decimal (`150.1, +2.3[, 0.5]`) or sexagesimal (`10:00:29 +02:20:42`) sky coordinates -> `(ra_deg, dec_deg, radius_deg)`."""
    if not text:
        return None
    s = str(text).strip()
    if not s:
        return None

    def _to_radius_deg(val_s: Optional[str], unit_s: Optional[str]) -> float:
        if not val_s:
            return 0.5
        r = float(val_s)
        u = (unit_s or "deg").lower()
        if u in ("arcmin", "m", "'"):
            r /= 60.0
        elif u in ("arcsec", "s", '"'):
            r /= 3600.0
        return max(1e-4, min(r, 45.0))

    m_sex = _SEXAG_COORD_RE.match(s)
    if m_sex:
        rh, rm, rs = float(m_sex.group(1)), float(m_sex.group(2)), float(m_sex.group(3))
        dd_raw = m_sex.group(4)
        sign = -1.0 if dd_raw.startswith("-") else 1.0
        dd, dm, ds = abs(float(dd_raw)), float(m_sex.group(5)), float(m_sex.group(6))
        if rh <= 24 and rm < 60 and rs < 60 and dd <= 90 and dm < 60 and ds < 60:
            ra_d = (rh + rm / 60.0 + rs / 3600.0) * 15.0
            dec_d = sign * (dd + dm / 60.0 + ds / 3600.0)
            if 0.0 <= ra_d <= 360.0 and -90.0 <= dec_d <= 90.0:
                return (ra_d % 360.0, dec_d, _to_radius_deg(m_sex.group(7), m_sex.group(8)))

    m_dec = _DEC_COORD_RE.match(s)
    if m_dec:
        ra_d = float(m_dec.group(1))
        dec_d = float(m_dec.group(2))
        if -360.0 <= ra_d <= 360.0 and -90.0 <= dec_d <= 90.0:
            return (ra_d % 360.0, dec_d, _to_radius_deg(m_dec.group(3), m_dec.group(4)))
    return None

MAX_LC_BLOB_DECOMPRESSED = 1_048_576  # 1 MB zip-bomb cap
MAX_STORED_PHOTOMETRY_POINTS = 2000   # guarantees compressed lc_blob << 1 MB on every write!

def _cap_photometry(phot: Dict[str, Any], max_points: int = MAX_STORED_PHOTOMETRY_POINTS) -> Dict[str, Any]:
    """Bound raw_photometry to <= max_points (prioritizing detections) so lc_blob never exceeds 1 MB."""
    mjds = phot.get("mjd")
    if not isinstance(mjds, list) or len(mjds) <= max_points:
        return phot
    n = len(mjds)
    dets = phot.get("detected") if isinstance(phot.get("detected"), list) and len(phot["detected"]) == n else [False] * n
    det_idx = [i for i, d in enumerate(dets) if d]
    fp_idx = [i for i, d in enumerate(dets) if not d]
    if len(det_idx) >= max_points:
        step = max(1, len(det_idx) // max_points)
        keep = det_idx[::step][:max_points]
    else:
        rem = max_points - len(det_idx)
        step = max(1, len(fp_idx) // max(rem, 1))
        keep = sorted(det_idx + fp_idx[::step][:rem])
    out: Dict[str, Any] = {}
    for k, v in phot.items():
        if isinstance(v, list) and len(v) == n:
            out[k] = [v[i] for i in keep]
        else:
            out[k] = v
    return out

_ALERT_META_COLS = (
    "dia_object_id, ra_deg, dec_deg, latest_mjd, first_mjd, "
    "n_dia_sources, n_forced_sources, n_valid_obs, fink_tag, "
    "hostgal_photoz, hostgal_photoz_err, tns_name, tns_type, "
    "simbad_otype, vsx_type, gaia_name, fink_snn_score, fink_main_label, "
    "top_class_sky, top_prob_sky, top_class_pl, top_prob_pl, "
    "probs_sky_json, probs_pl_json, superclass_sky_json, "
    "conformal_set_sky_json, conformal_set_size_sky, conformal_set_pl_json, "
    "mahalanobis_norm, is_ood_95, is_ood_99, epistemic_jsd, "
    "is_class99_anomaly, model_stage, enriched_mjd, source_broker, updated_at"
)


# The public prediction can remain visible while a later observation awaits
# Stage B. Keep its independent input private, separate from the public columns.
_BASE_FIELDS = (
    "top_class", "top_prob", "top_class_plasticc", "top_prob_plasticc",
    "probabilities", "probabilities_plasticc", "superclass_probabilities",
    "conformal_set_95", "conformal_set_size", "conformal_set_95_plasticc",
    "mahalanobis_norm_score", "is_ood_95", "is_ood_99", "epistemic_jsd",
    "is_class99_anomaly_candidate",
)


def _dashboard_class_sql(column: str) -> str:
    """Return the same label for the stream, class filters, counts and export."""
    return (f"CASE WHEN n_valid_obs <= 3 OR {column} = 'Flat' THEN 'Flat' "
            f"WHEN enriched_mjd < latest_mjd THEN 'Earlier score' ELSE {column} END")


# Some counts have an index of their own, so they do not read the whole table. SQLite uses a partial
# index only for a query with the same condition, so both take it from here. If a condition or an index
# changes, give the index a new name: a database keeps the old index under the old name.

# The TNS filter of the list is worded differently on purpose. With this index, objects that tie in a
# sort would come in another order.
_TNS_NAMED = "COALESCE(tns_name, '') != ''"
_TNS_TYPED = "tns_type IS NOT NULL AND tns_type != ''"
_FROM_FINK = ("source_broker = 'fink' OR (COALESCE(source_broker, '') = '' "
              "AND COALESCE(fink_tag, '') NOT LIKE 'antares:%' AND COALESCE(fink_tag, '') != '')")
_REFINED = ("lc_blob IS NOT NULL AND model_stage LIKE 'v9%' AND enriched_mjd IS NOT NULL "
            "AND (latest_mjd IS NULL OR latest_mjd <= enriched_mjd)")
# COALESCE, because SQLite removes "model_stage IS NULL" from a query and then misses the index.
_PENDING = """lc_blob IS NOT NULL AND top_class_sky <> 'Flat'
              AND ra_deg IS NOT NULL AND dec_deg IS NOT NULL
              AND (COALESCE(model_stage, 'v2.1') = 'v2.1' OR base_score_json IS NOT NULL)
              AND (COALESCE(model_stage, '') NOT LIKE 'v9%'
                   OR enriched_mjd IS NULL OR latest_mjd > enriched_mjd)"""
_COUNT_INDEXES = {
    # Every column that the dashboard counts need.
    "idx_lsst_active": "(n_valid_obs, top_class_sky, top_class_pl, enriched_mjd, latest_mjd, "
                       "is_class99_anomaly) WHERE n_valid_obs > 3",
    "idx_lsst_source": "(source_broker)",
    "idx_lsst_tns_named": f"(tns_name) WHERE {_TNS_NAMED}",
    # Equal times keep the order that idx_lsst_latest_mjd gives them.
    "idx_lsst_tns_typed": f"(latest_mjd DESC) WHERE {_TNS_TYPED}",
    "idx_lsst_pending": f"(latest_mjd DESC) WHERE {_PENDING}",
    "idx_lsst_from_fink": f"(dia_object_id) WHERE {_FROM_FINK}",
    "idx_lsst_refined": f"(model_stage) WHERE {_REFINED}",
    "idx_lsst_no_curve": "(latest_mjd) WHERE lc_blob IS NULL",
}


# The physics stage only understands the current v9.1 sky vector. Keep
# the same fence for jobs, compare-and-save, reads and agreement filters.
_OPINION_ELIGIBLE = """model_stage = 'v9.1' AND enriched_mjd = latest_mjd
    AND n_valid_obs > 3 AND top_class_sky NOT IN ('Flat', 'Earlier score')
    AND ra_deg >= 0 AND ra_deg < 360 AND dec_deg BETWEEN -90 AND 90
    AND length(dia_object_id) BETWEEN 1 AND 30 AND dia_object_id GLOB '*[1-9]*'
    AND dia_object_id NOT GLOB '*[^0-9]*'"""


def _init_solar_system(con: sqlite3.Connection) -> None:
    con.executescript("""
        CREATE TABLE IF NOT EXISTS lsst_solar_system (
            ss_object_id TEXT PRIMARY KEY, name TEXT, ra_deg REAL, dec_deg REAL, first_mjd REAL, latest_mjd REAL,
            n_points INTEGER NOT NULL DEFAULT 0, seen_mjd REAL NOT NULL, due INTEGER,
            failures INTEGER NOT NULL DEFAULT 0, refused INTEGER NOT NULL DEFAULT 0, updated_at TEXT, lc_blob BLOB
        );
        CREATE INDEX IF NOT EXISTS idx_solar_due ON lsst_solar_system(due) WHERE due IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_solar_alone ON lsst_solar_system(due) WHERE refused = 1;
        CREATE INDEX IF NOT EXISTS idx_solar_behind ON lsst_solar_system(ss_object_id)
            WHERE due IS NULL AND n_points > 0 AND latest_mjd < seen_mjd - 0.001;
        CREATE INDEX IF NOT EXISTS idx_solar_latest ON lsst_solar_system(latest_mjd DESC, ss_object_id, name) WHERE n_points > 0;
        CREATE INDEX IF NOT EXISTS idx_solar_points ON lsst_solar_system(n_points DESC, ss_object_id, name) WHERE n_points > 0;
    """)


def _init_second_opinion(con: sqlite3.Connection) -> None:
    # Keep the index and advisory data separate from the primary score. A
    # legacy writer must invalidate the advisory even in a rolling upgrade.
    con.executescript(f"""
        CREATE TABLE IF NOT EXISTS lsst_second_opinion (
            oid TEXT PRIMARY KEY, model TEXT NOT NULL, answer TEXT, category TEXT,
            gaia TEXT, due INTEGER NOT NULL DEFAULT 0, failures INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_lsst_second_queue
            ON lsst_alerts(latest_mjd DESC, dia_object_id) WHERE {_OPINION_ELIGIBLE};
        CREATE INDEX IF NOT EXISTS idx_lsst_second_category
            ON lsst_second_opinion(model, category, oid) WHERE category IS NOT NULL;
        CREATE TRIGGER IF NOT EXISTS lsst_second_rescore
        AFTER UPDATE ON lsst_alerts WHEN
               OLD.probs_sky_json IS NOT NEW.probs_sky_json
            OR OLD.top_class_sky IS NOT NEW.top_class_sky OR OLD.top_prob_sky IS NOT NEW.top_prob_sky
            OR OLD.model_stage IS NOT NEW.model_stage OR OLD.n_valid_obs IS NOT NEW.n_valid_obs
            OR OLD.latest_mjd IS NOT NEW.latest_mjd OR OLD.enriched_mjd IS NOT NEW.enriched_mjd
            OR OLD.n_dia_sources IS NOT NEW.n_dia_sources OR OLD.n_forced_sources IS NOT NEW.n_forced_sources
        BEGIN
            UPDATE lsst_second_opinion SET answer=NULL, category=NULL, due=0, failures=0
            WHERE oid=OLD.dia_object_id;
        END;
        CREATE TRIGGER IF NOT EXISTS lsst_second_move
        AFTER UPDATE ON lsst_alerts WHEN
               OLD.ra_deg IS NOT NEW.ra_deg OR OLD.dec_deg IS NOT NEW.dec_deg
            OR OLD.dia_object_id IS NOT NEW.dia_object_id
        BEGIN
            DELETE FROM lsst_second_opinion WHERE oid=OLD.dia_object_id;
        END;
        CREATE TRIGGER IF NOT EXISTS lsst_second_delete AFTER DELETE ON lsst_alerts
        BEGIN
            DELETE FROM lsst_second_opinion WHERE oid=OLD.dia_object_id;
        END;
        -- INSERT OR REPLACE does not reliably fire a DELETE trigger.
        CREATE TRIGGER IF NOT EXISTS lsst_second_insert AFTER INSERT ON lsst_alerts
        BEGIN
            DELETE FROM lsst_second_opinion WHERE oid=NEW.dia_object_id;
        END;
    """)


def _category_score(item: Dict[str, Any], probs: dict) -> None:
    """Sum the category of the displayed class without choosing a new winner."""
    label = item["display_class"]
    group = SUPERNOVA if label in SUPERNOVA else MICROLENSING if label in MICROLENSING else ()
    # A legacy single-label record has no extra votes to combine.
    votes = [probs[k] for k in group if k in probs]
    if len(votes) > 1 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in votes):
        item["display_category_prob"] = min(1., math.fsum(votes))


def _alert_timestamp() -> str:
    # Two packets or a promotion can race within the same whole second.
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _base_json(score: Dict[str, Any]) -> str:
    return json.dumps({key: score[key] for key in _BASE_FIELDS}, separators=(",", ":"))


def _compress_json(obj: Any) -> bytes:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return zlib.compress(raw, level=6)


def _decompress_json(blob: Optional[bytes], limit: int = MAX_LC_BLOB_DECOMPRESSED) -> Any:
    if not blob:
        return {}
    dec = zlib.decompressobj()
    raw = dec.decompress(blob, limit + 1)
    if len(raw) > limit or not dec.eof:
        raise ValueError(f"LSST lc_blob exceeds {limit / 1_048_576:.0f} MB decompression safety limit")
    return json.loads(raw.decode("utf-8"))


def _detections(phot):
    n = len(phot["mjd"])
    columns = [phot[k] for k in ("mjd", "band", "flux_fluxcal", "flux_err_fluxcal")]
    columns.extend(phot.get(k, [None] * n) for k in ("point_dia_object_id", "dia_source_id"))
    if any(not isinstance(v, list) or len(v) != n for v in columns):
        raise ValueError("Misaligned Rubin photometry")
    for mjd, band, flux, error, oid, sid in zip(*columns):
        yield (mjd, band, flux, error), oid, sid


def _verified_legacy_curve(phot, points):
    """Match the original signed FLUXCAL and error at full time precision."""
    n = len(phot.get("mjd", []))
    if not n or phot.get("detected") != [True] * n:
        return False
    used = set()
    for key, oid, sid in _detections(phot):
        matches = {(o, s) for o, s in points.get(key, ())
                   if (oid is None or oid == o) and (sid is None or sid == s)}
        if len(matches) != 1 or used.intersection(matches):
            return False
        used.update(matches)
    return True


class _KnownLoci:
    """Look each locus up when asked. A complete list would outgrow the worker's memory."""

    def __init__(self, store):
        self._store = store

    def get(self, locus_id: str) -> Optional[float]:
        return self._store._exec_read(lambda con: con.execute(
            "SELECT MAX(COALESCE(latest_mjd, 0.0)) FROM lsst_alerts WHERE fink_main_label = ?",
            (f"ANTARES:{locus_id}",)).fetchone()[0])

    def __contains__(self, locus_id: str) -> bool:
        return self.get(locus_id) is not None

    def __getitem__(self, locus_id: str) -> float:
        mjd = self.get(locus_id)
        if mjd is None:
            raise KeyError(locus_id)
        return mjd


class LSSTAlertStore:
    """Thread-safe SQLite WAL store for scored live Rubin/LSST alerts."""

    def __init__(self, db_path: str | Path = "data/lsst_broker.db"):
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._stats: Tuple[float, Dict[str, Any]] = (0., {})
        self._readers = _ThreadReaders(self.db_path, timeout=30.0)
        self._mem_con: Optional[sqlite3.Connection] = None
        if self._is_memory:
            self._mem_con = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem_con.row_factory = sqlite3.Row
            self._mem_con.create_function("merged_tns_type", 4, merged_tns_type)
        self._init_schema()

    def _connect_rw(self, *, timeout: float = 30.0) -> sqlite3.Connection:
        if self._is_memory:
            assert self._mem_con is not None
            return self._mem_con
        con = sqlite3.connect(self.db_path, timeout=timeout, check_same_thread=False)
        try:
            con.create_function("merged_tns_type", 4, merged_tns_type)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
            con.execute("PRAGMA journal_size_limit=67108864;")
            con.execute("PRAGMA cache_size=-4000;")
        except Exception:
            con.close()
            raise
        return con

    def _ro(self) -> sqlite3.Connection:
        if self._is_memory:
            assert self._mem_con is not None
            return self._mem_con
        return self._readers.get()

    def _exec_read(self, fn):
        """Execute a read closure, serializing under `_write_lock` in `:memory:` mode (thread-safe!)."""
        if self._is_memory:
            with self._write_lock:
                return fn(self._ro())
        return fn(self._ro())

    def _exec_write(self, fn, *, opportunistic=False):
        """Never let optional opinion saves queue behind the primary writer."""
        if not self._write_lock.acquire(blocking=not opportunistic):
            return False
        try:
            con = self._connect_rw(timeout=0.0) if opportunistic else self._connect_rw()
            try:
                with con:
                    return fn(con)
            finally:
                if not self._is_memory:
                    con.close()
        except sqlite3.OperationalError as exc:
            # Python 3.10 has no sqlite_errorcode. Only defer lock contention.
            if opportunistic and str(exc).lower().startswith(
                ("database is locked", "database table is locked", "database schema is locked")
            ):
                return False
            raise
        finally:
            self._write_lock.release()

    def close(self) -> None:
        with self._write_lock:
            self._readers.close()
            if self._mem_con is not None:
                try:
                    self._mem_con.close()
                except Exception:
                    pass
                self._mem_con = None

    def _init_schema(self) -> None:
        with self._write_lock:
            con = self._connect_rw()
            try:
                con.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS lsst_alerts (
                        dia_object_id TEXT PRIMARY KEY,
                        ra_deg REAL,
                        dec_deg REAL,
                        latest_mjd REAL,
                        first_mjd REAL,
                        n_dia_sources INTEGER NOT NULL DEFAULT 0,
                        n_forced_sources INTEGER NOT NULL DEFAULT 0,
                        n_valid_obs INTEGER NOT NULL DEFAULT 0,
                        fink_tag TEXT DEFAULT '',
                        hostgal_photoz REAL,
                        hostgal_photoz_err REAL,
                        tns_name TEXT,
                        tns_type TEXT,
                        simbad_otype TEXT,
                        vsx_type TEXT,
                        gaia_name TEXT,
                        fink_snn_score REAL,
                        fink_main_label TEXT,
                        top_class_sky TEXT NOT NULL,
                        top_prob_sky REAL NOT NULL,
                        top_class_pl TEXT NOT NULL,
                        top_prob_pl REAL NOT NULL,
                        probs_sky_json TEXT NOT NULL,
                        probs_pl_json TEXT NOT NULL,
                        superclass_sky_json TEXT NOT NULL,
                        conformal_set_sky_json TEXT NOT NULL,
                        conformal_set_size_sky INTEGER NOT NULL DEFAULT 0,
                        conformal_set_pl_json TEXT NOT NULL,
                        mahalanobis_norm REAL NOT NULL DEFAULT 0.0,
                        is_ood_95 INTEGER NOT NULL DEFAULT 0,
                        is_ood_99 INTEGER NOT NULL DEFAULT 0,
                        epistemic_jsd REAL NOT NULL DEFAULT 0.0,
                        is_class99_anomaly INTEGER NOT NULL DEFAULT 0,
                        model_stage TEXT NOT NULL DEFAULT 'v2.1',
                        enriched_mjd REAL,
                        enrich_json TEXT,
                        base_score_json TEXT,
                        source_broker TEXT NOT NULL DEFAULT '',
                        lc_blob BLOB,
                        updated_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_lsst_latest_mjd ON lsst_alerts(latest_mjd DESC);
                    CREATE INDEX IF NOT EXISTS idx_lsst_top_sky ON lsst_alerts(top_class_sky);
                    CREATE INDEX IF NOT EXISTS idx_lsst_ood ON lsst_alerts(is_class99_anomaly, mahalanobis_norm DESC);
                    CREATE INDEX IF NOT EXISTS idx_lsst_n_obs ON lsst_alerts(n_valid_obs DESC, latest_mjd DESC);

                    CREATE TABLE IF NOT EXISTS lsst_state (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    """
                )
                existing_cols = {r[1] for r in con.execute("PRAGMA table_info(lsst_alerts)").fetchall()}
                for col_name, col_def in (
                    ("model_stage", "TEXT NOT NULL DEFAULT 'v2.1'"),
                    ("enriched_mjd", "REAL"),
                    ("enrich_json", "TEXT"),
                    ("base_score_json", "TEXT"),
                    ("source_broker", "TEXT NOT NULL DEFAULT ''"),
                ):
                    if col_name not in existing_cols:
                        con.execute(f"ALTER TABLE lsst_alerts ADD COLUMN {col_name} {col_def}")
                init_retries(con)
                init_recovery(con)
                init_history(con)
                _init_second_opinion(con)
                _init_solar_system(con)
                con.execute("""CREATE INDEX IF NOT EXISTS idx_lsst_vsx_review
                    ON lsst_alerts(latest_mjd DESC, dia_object_id)
                    WHERE vsx_type IS NOT NULL AND top_prob_sky >= 0.90
                    AND enrich_json IS NOT NULL AND latest_mjd = enriched_mjd""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_lsst_enrich ON lsst_alerts(model_stage, latest_mjd DESC)")
                for name, spec in _COUNT_INDEXES.items():
                    con.execute(f"CREATE INDEX IF NOT EXISTS {name} ON lsst_alerts{spec}")
                con.commit()
            finally:
                if not self._is_memory:
                    con.close()

    def set_state(self, key: str, value: Any) -> None:
        with self._write_lock:
            con = self._connect_rw()
            try:
                con.execute(
                    "INSERT INTO lsst_state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, json.dumps(value)),
                )
                con.commit()
            finally:
                if not self._is_memory:
                    con.close()

    def get_state(self, key: str, default: Any = None) -> Any:
        row = self._exec_read(lambda con: con.execute("SELECT value FROM lsst_state WHERE key = ?", (key,)).fetchone())
        return json.loads(row["value"]) if row is not None else default

    def upsert_alert(
        self,
        dia_object_id: str,
        score: Dict[str, Any],
        live_meta: Dict[str, Any],
        raw_photometry: Optional[Dict[str, Any]] = None,
        fink_tag: str = "",
        *,
        model_stage: Optional[str] = None,
        enriched_mjd: Optional[float] = None,
        enrich_payload: Optional[Dict[str, Any]] = None,
        source_broker: Optional[str] = None,
        only_if_newer: bool = False,
    ) -> Optional[bool]:
        return self._exec_write(lambda con: self._write_alert(
            con, dia_object_id, score, live_meta, raw_photometry, fink_tag,
            model_stage=model_stage, enriched_mjd=enriched_mjd, enrich_payload=enrich_payload,
            source_broker=source_broker, only_if_newer=only_if_newer,
        ))

    @staticmethod
    def _write_alert(con, dia_object_id, score, live_meta, raw_photometry, fink_tag,
                     *, model_stage=None, enriched_mjd=None, enrich_payload=None,
                     source_broker=None, only_if_newer=False):
        now = _alert_timestamp()
        blob = _compress_json(_cap_photometry(raw_photometry)) if raw_photometry is not None else None
        stage = str(model_stage or score.get("model_stage") or "v2.1")
        e_mjd = enriched_mjd
        if e_mjd is None and stage.startswith(("v9", "v5")):
            e_mjd = live_meta.get("latest_mjd")
        e_json = json.dumps(enrich_payload, separators=(",", ":")) if enrich_payload is not None else None
        broker_src = str(source_broker or "").strip()
        if not broker_src:
            fink_lbl = str(live_meta.get("fink_main_label") or "")
            tag_s = str(fink_tag or "")
            if tag_s.startswith("fink:") or tag_s in ("sn_near_galaxy_candidate", "extragalactic_new_candidate", "extragalactic_lt20mag_candidate"):
                broker_src = "fink"
            elif fink_lbl.startswith("ANTARES:") or tag_s.startswith("antares:") or tag_s:
                broker_src = "antares"
        # Never pair a score with a different curve. At the model token cap,
        # additional real visits can increase coverage without changing n_valid.
        accept_input = """(
            (excluded.lc_blob IS NOT NULL OR lsst_alerts.lc_blob IS NULL)
            -- An object can stand in several ANTARES records, and in one of them all points can carry an
            -- artifact flag. Usable points replace such a light curve at any time, and never the reverse.
            AND (excluded.n_valid_obs > 0 OR lsst_alerts.n_valid_obs = 0)
            AND (excluded.latest_mjd > COALESCE(lsst_alerts.latest_mjd, -1e9)
              OR (excluded.n_valid_obs > 0 AND lsst_alerts.n_valid_obs = 0)
              OR (excluded.latest_mjd IS lsst_alerts.latest_mjd AND (
                (lsst_alerts.lc_blob IS NULL AND excluded.lc_blob IS NOT NULL)
                OR excluded.n_valid_obs > lsst_alerts.n_valid_obs
                OR (excluded.n_valid_obs = lsst_alerts.n_valid_obs AND (
                    COALESCE(lsst_alerts.model_stage, 'v2.1') NOT LIKE 'v9%'
                    OR excluded.n_dia_sources + excluded.n_forced_sources
                       > lsst_alerts.n_dia_sources + lsst_alerts.n_forced_sources
                ))
              ))
            )
        )"""
        # Only retain an earlier physics result while a new *active* epoch
        # waits for fusion. Flat has no class vector. A richer history at
        # the same MJD must invalidate the old epoch-keyed payload immediately.
        update_score_cond = f"""({accept_input} AND (
            lsst_alerts.model_stage IS NOT 'v9.1'
            OR excluded.model_stage <> 'v2.1'
            OR excluded.top_class_sky = 'Flat'
            OR excluded.latest_mjd IS lsst_alerts.latest_mjd
        ))"""
        if only_if_newer:
            # Recheck under a write lock in case a newer alert arrived
            # between fetching a missing locus and completing its score.
            epoch = live_meta.get("latest_mjd")
            if epoch is None or not math.isfinite(float(epoch)):
                return False
            label = live_meta.get("fink_main_label") or ""
            if not label.startswith("ANTARES:"):
                label = None
            con.execute("BEGIN IMMEDIATE")
            if con.execute("""SELECT 1 FROM lsst_alerts
                    WHERE (dia_object_id=? OR fink_main_label=?) AND latest_mjd>=? AND (n_valid_obs > 0 OR ? = 0)
                    LIMIT 1""", (str(dia_object_id), label, float(epoch), int(score.get("n_valid_obs", 0)))).fetchone():
                con.rollback()
                return False
        written = con.execute(
            f"""
            INSERT INTO lsst_alerts (
                dia_object_id, ra_deg, dec_deg, latest_mjd, first_mjd,
                n_dia_sources, n_forced_sources, n_valid_obs, fink_tag,
                hostgal_photoz, hostgal_photoz_err, tns_name, tns_type,
                simbad_otype, vsx_type, gaia_name, fink_snn_score, fink_main_label,
                top_class_sky, top_prob_sky, top_class_pl, top_prob_pl,
                probs_sky_json, probs_pl_json, superclass_sky_json,
                conformal_set_sky_json, conformal_set_size_sky, conformal_set_pl_json,
                mahalanobis_norm, is_ood_95, is_ood_99, epistemic_jsd,
                is_class99_anomaly, model_stage, enriched_mjd, enrich_json,
                source_broker, lc_blob, updated_at, base_score_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dia_object_id) DO UPDATE SET
                ra_deg=COALESCE(excluded.ra_deg, lsst_alerts.ra_deg),
                dec_deg=COALESCE(excluded.dec_deg, lsst_alerts.dec_deg),
                latest_mjd=CASE WHEN {accept_input} THEN excluded.latest_mjd ELSE lsst_alerts.latest_mjd END,
                first_mjd=CASE
                    WHEN {accept_input} AND excluded.first_mjd IS NOT NULL AND (lsst_alerts.first_mjd IS NULL OR excluded.first_mjd <= lsst_alerts.first_mjd)
                    THEN excluded.first_mjd ELSE lsst_alerts.first_mjd END,
                n_dia_sources=CASE WHEN {accept_input} THEN excluded.n_dia_sources ELSE lsst_alerts.n_dia_sources END,
                n_forced_sources=CASE WHEN {accept_input} THEN excluded.n_forced_sources ELSE lsst_alerts.n_forced_sources END,
                n_valid_obs=CASE WHEN {accept_input} THEN excluded.n_valid_obs ELSE lsst_alerts.n_valid_obs END,
                fink_tag=CASE WHEN excluded.fink_tag != '' THEN excluded.fink_tag ELSE lsst_alerts.fink_tag END,
                source_broker=CASE WHEN excluded.source_broker != '' THEN excluded.source_broker ELSE lsst_alerts.source_broker END,
                hostgal_photoz=COALESCE(excluded.hostgal_photoz, lsst_alerts.hostgal_photoz),
                hostgal_photoz_err=COALESCE(excluded.hostgal_photoz_err, lsst_alerts.hostgal_photoz_err),
                tns_name=COALESCE(excluded.tns_name, lsst_alerts.tns_name),
                tns_type=merged_tns_type(lsst_alerts.tns_name, lsst_alerts.tns_type,
                                         excluded.tns_name, excluded.tns_type),
                simbad_otype=COALESCE(excluded.simbad_otype, lsst_alerts.simbad_otype),
                vsx_type=COALESCE(excluded.vsx_type, lsst_alerts.vsx_type),
                gaia_name=COALESCE(excluded.gaia_name, lsst_alerts.gaia_name),
                fink_snn_score=COALESCE(excluded.fink_snn_score, lsst_alerts.fink_snn_score),
                fink_main_label=CASE
                    WHEN excluded.fink_main_label LIKE 'ANTARES:%' THEN excluded.fink_main_label
                    WHEN lsst_alerts.fink_main_label LIKE 'ANTARES:%' THEN lsst_alerts.fink_main_label
                    ELSE COALESCE(excluded.fink_main_label, lsst_alerts.fink_main_label) END,
                top_class_sky=CASE WHEN {update_score_cond} THEN excluded.top_class_sky ELSE lsst_alerts.top_class_sky END,
                top_prob_sky=CASE WHEN {update_score_cond} THEN excluded.top_prob_sky ELSE lsst_alerts.top_prob_sky END,
                top_class_pl=CASE WHEN {update_score_cond} THEN excluded.top_class_pl ELSE lsst_alerts.top_class_pl END,
                top_prob_pl=CASE WHEN {update_score_cond} THEN excluded.top_prob_pl ELSE lsst_alerts.top_prob_pl END,
                probs_sky_json=CASE WHEN {update_score_cond} THEN excluded.probs_sky_json ELSE lsst_alerts.probs_sky_json END,
                probs_pl_json=CASE WHEN {update_score_cond} THEN excluded.probs_pl_json ELSE lsst_alerts.probs_pl_json END,
                superclass_sky_json=CASE WHEN {update_score_cond} THEN excluded.superclass_sky_json ELSE lsst_alerts.superclass_sky_json END,
                conformal_set_sky_json=CASE WHEN {update_score_cond} THEN excluded.conformal_set_sky_json ELSE lsst_alerts.conformal_set_sky_json END,
                conformal_set_size_sky=CASE WHEN {update_score_cond} THEN excluded.conformal_set_size_sky ELSE lsst_alerts.conformal_set_size_sky END,
                conformal_set_pl_json=CASE WHEN {update_score_cond} THEN excluded.conformal_set_pl_json ELSE lsst_alerts.conformal_set_pl_json END,
                mahalanobis_norm=CASE WHEN {update_score_cond} THEN excluded.mahalanobis_norm ELSE lsst_alerts.mahalanobis_norm END,
                is_ood_95=CASE WHEN {update_score_cond} THEN excluded.is_ood_95 ELSE lsst_alerts.is_ood_95 END,
                is_ood_99=CASE WHEN {update_score_cond} THEN excluded.is_ood_99 ELSE lsst_alerts.is_ood_99 END,
                epistemic_jsd=CASE WHEN {update_score_cond} THEN excluded.epistemic_jsd ELSE lsst_alerts.epistemic_jsd END,
                is_class99_anomaly=CASE WHEN {update_score_cond} THEN excluded.is_class99_anomaly ELSE lsst_alerts.is_class99_anomaly END,
                model_stage=CASE WHEN {update_score_cond} THEN excluded.model_stage ELSE COALESCE(lsst_alerts.model_stage, excluded.model_stage) END,
                enriched_mjd=CASE WHEN {update_score_cond} THEN excluded.enriched_mjd ELSE lsst_alerts.enriched_mjd END,
                enrich_json=CASE WHEN {update_score_cond} THEN excluded.enrich_json ELSE lsst_alerts.enrich_json END,
                lc_blob=CASE WHEN {accept_input} THEN excluded.lc_blob ELSE lsst_alerts.lc_blob END,
                base_score_json=CASE WHEN {accept_input} THEN excluded.base_score_json ELSE lsst_alerts.base_score_json END,
                updated_at=excluded.updated_at
            -- An older packet or a different same-coverage replay must not
            -- move the source. Allow metadata corrections on identical inputs.
            WHERE {accept_input} OR (
                excluded.latest_mjd IS lsst_alerts.latest_mjd
                AND excluded.first_mjd IS lsst_alerts.first_mjd
                AND excluded.n_valid_obs = lsst_alerts.n_valid_obs
                AND excluded.n_dia_sources = lsst_alerts.n_dia_sources
                AND excluded.n_forced_sources = lsst_alerts.n_forced_sources
                AND excluded.source_broker IN ('', lsst_alerts.source_broker)
                AND excluded.base_score_json = lsst_alerts.base_score_json
                AND excluded.lc_blob = lsst_alerts.lc_blob
            )
            """,
            (
                str(dia_object_id),
                live_meta.get("ra"),
                live_meta.get("dec"),
                live_meta.get("latest_mjd"),
                live_meta.get("first_mjd"),
                int(live_meta.get("n_dia_sources", 0)),
                int(live_meta.get("n_forced_sources", 0)),
                int(score.get("n_valid_obs", 0)),
                str(fink_tag or ""),
                live_meta.get("hostgal_photoz"),
                live_meta.get("hostgal_photoz_err"),
                str(live_meta.get("tns_name") or "").strip() or None,
                merged_tns_type(None, None, live_meta.get("tns_name"), live_meta.get("tns_type")),
                live_meta.get("simbad_otype"),
                live_meta.get("vsx_type"),
                live_meta.get("gaia_name"),
                live_meta.get("fink_snn_score"),
                live_meta.get("fink_main_label"),
                str(score["top_class"]),
                float(score["top_prob"]),
                str(score["top_class_plasticc"]),
                float(score["top_prob_plasticc"]),
                json.dumps(score["probabilities"]),
                json.dumps(score["probabilities_plasticc"]),
                json.dumps(score["superclass_probabilities"]),
                json.dumps(score["conformal_set_95"]),
                int(score["conformal_set_size"]),
                json.dumps(score["conformal_set_95_plasticc"]),
                float(score["mahalanobis_norm_score"]),
                int(bool(score["is_ood_95"])),
                int(bool(score["is_ood_99"])),
                float(score["epistemic_jsd"]),
                int(bool(score["is_class99_anomaly_candidate"])),
                stage,
                e_mjd,
                e_json,
                broker_src,
                blob,
                now,
                _base_json(score) if stage == "v2.1" and blob is not None else None,
            ),
        )
        if only_if_newer:
            return written.rowcount > 0
        # A shorter ANTARES light curve can supply a missing portal link or
        # photo-z at the same epoch. Never replace the accepted curve, score,
        # position, or catalog identities with those of the rejected packet.
        link = live_meta.get("fink_main_label")
        if (written.rowcount == 0 and isinstance(link, str) and link.startswith("ANTARES:ANT")
                and blob is not None and score.get("n_valid_obs", 0) > 0):
            z, err = live_meta.get("hostgal_photoz"), live_meta.get("hostgal_photoz_err")
            if type(z) not in (int, float) or not math.isfinite(z) or z < 0:
                z = None
            if type(err) not in (int, float) or not math.isfinite(err) or err < 0:
                err = None
            con.execute("""
                UPDATE lsst_alerts SET fink_main_label = :link, updated_at = :now,
                    hostgal_photoz = COALESCE(hostgal_photoz, :z),
                    hostgal_photoz_err = CASE WHEN hostgal_photoz IS NULL AND :z IS NOT NULL
                                              THEN :err ELSE hostgal_photoz_err END
                WHERE dia_object_id = :oid AND latest_mjd = :epoch
                  AND ra_deg = :ra AND dec_deg = :dec AND n_valid_obs > :n
                  AND (COALESCE(fink_main_label, '') NOT LIKE 'ANTARES:%'
                       OR (fink_main_label = :link AND hostgal_photoz IS NULL AND :z IS NOT NULL))
            """, dict(link=link, now=now, z=z, err=err, oid=str(dia_object_id),
                      epoch=live_meta.get("latest_mjd"), ra=live_meta.get("ra"),
                      dec=live_meta.get("dec"), n=int(score["n_valid_obs"])))

    def mixed_antares_complete(self, lid, snapshot):
        """Only skip a mixed locus after checking this exact membership and history."""
        def check(con):
            row = con.execute("SELECT value FROM lsst_state WHERE key=?",
                              ("antares_split:" + lid,)).fetchone()
            return bool(row and json.loads(row[0]) == snapshot and all(
                con.execute("SELECT 1 FROM lsst_alerts WHERE dia_object_id=?", (oid,)).fetchone()
                for oid in snapshot["ids"]))
        return self._exec_read(check)

    def save_antares_split(self, lid, snapshot, objects, tag):
        """Commit all verified Rubin histories and their checkpoint together.

        Compare under the writer lock. A legacy curve may have the latest time
        of a different object. Replace it only if *all* its detections can be
        identified in this complete upstream snapshot. A partial write or a
        failed score must leave both the data and the retry checkpoint intact.
        """
        if sorted(objects) != snapshot["ids"]:
            raise ValueError("Incomplete ANTARES split")
        points = {}
        for oid, (tok, _) in objects.items():
            phot = tok["raw_photometry"]
            if (tok["live_meta"]["dia_object_id"] != oid
                    or tok["live_meta"]["antares_locus_id"] != lid
                    or phot["point_dia_object_id"] != [oid] * len(phot["mjd"])):
                raise ValueError("Mixed Rubin object history")
            for key, _, sid in _detections(phot):
                if not sid:
                    raise ValueError("Unverified Rubin source")
                points.setdefault(key, set()).add((oid, sid))

        def write(con):
            con.execute("BEGIN IMMEDIATE")
            written = 0
            for oid, (tok, score) in objects.items():
                meta = tok["live_meta"]
                row = con.execute("""SELECT latest_mjd, n_dia_sources, source_broker, fink_main_label,
                    fink_tag, n_forced_sources, lc_blob FROM lsst_alerts WHERE dia_object_id=?""",
                    (oid,)).fetchone()
                if row:
                    if (row["source_broker"] not in ("", "antares")
                            or row["fink_main_label"] != "ANTARES:" + lid
                            or not (row["fink_tag"] or "").startswith("antares:")
                            or row["n_forced_sources"]):
                        # Leave independent Fink and other providers' data intact.
                        if (row["latest_mjd"] or 0) >= meta["latest_mjd"]:
                            continue
                        raise ValueError("Independent Rubin history needs review")
                    if (row["latest_mjd"] or 0) > snapshot["latest"]:
                        raise ValueError("Stale ANTARES snapshot")
                    old = _decompress_json(row["lc_blob"])
                    if (row["latest_mjd"] == meta["latest_mjd"]
                            and row["n_dia_sources"] == meta["n_dia_sources"]
                            and old == _cap_photometry(tok["raw_photometry"])):
                        continue
                    # A light curve of flagged points only came from a single object. Nothing is mixed in it.
                    if (old.get("mjd") or "flagged" not in old) and not _verified_legacy_curve(old, points):
                        raise ValueError("Unverified legacy photometry")
                    # A normal merge preserves a longer curve and its v9 score.
                    # Reset these together. Deletion also clears stale catalog jobs.
                    con.execute("DELETE FROM lsst_alerts WHERE dia_object_id=?", (oid,))
                self._write_alert(con, oid, score, meta, tok["raw_photometry"], tag,
                                  source_broker="antares")
                written += 1
            con.execute("INSERT OR REPLACE INTO lsst_state(key,value) VALUES(?,?)",
                        ("antares_split:" + lid, json.dumps(snapshot)))
            return written
        return self._exec_write(write)

    def update_enrichment(
        self,
        dia_object_id: str,
        *,
        score: Dict[str, Any],
        model_stage: str,
        enriched_mjd: Optional[float],
        enrich_payload: Optional[Dict[str, Any]] = None,
        catalog_meta: Optional[Dict[str, Any]] = None,
        expected_alert: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """A split can move the epoch backwards or change membership at the same epoch."""
        now = _alert_timestamp()
        meta = catalog_meta or {}
        expected = expected_alert or {}
        e_json = json.dumps(enrich_payload, separators=(",", ":")) if enrich_payload is not None else None
        with self._write_lock:
            con = self._connect_rw()
            try:
                # A legacy raw row already has its exact base in the public
                # columns. Save it on first promotion, never from fused rows.
                con.execute("BEGIN IMMEDIATE")
                legacy = con.execute(f"""
                    SELECT {_ALERT_META_COLS} FROM lsst_alerts
                    WHERE dia_object_id=? AND base_score_json IS NULL
                        AND COALESCE(model_stage, 'v2.1') = 'v2.1'
                """, (str(dia_object_id),)).fetchone()
                base = _base_json(self._row_to_dict(legacy)) if legacy else None
                result = con.execute(
                    """
                    UPDATE lsst_alerts SET
                        base_score_json = COALESCE(base_score_json, ?),
                        top_class_sky = ?,
                        top_prob_sky = ?,
                        top_class_pl = ?,
                        top_prob_pl = ?,
                        probs_sky_json = ?,
                        probs_pl_json = ?,
                        superclass_sky_json = ?,
                        conformal_set_sky_json = ?,
                        conformal_set_size_sky = ?,
                        conformal_set_pl_json = ?,
                        mahalanobis_norm = ?,
                        is_ood_95 = ?,
                        is_ood_99 = ?,
                        epistemic_jsd = ?,
                        is_class99_anomaly = ?,
                        model_stage = ?,
                        enriched_mjd = COALESCE(?, latest_mjd),
                        enrich_json = COALESCE(?, enrich_json),
                        tns_name = COALESCE(?, tns_name),
                        tns_type = merged_tns_type(tns_name, tns_type, ?, ?),
                        simbad_otype = COALESCE(?, simbad_otype),
                        vsx_type = COALESCE(?, vsx_type),
                        gaia_name = COALESCE(?, gaia_name),
                        updated_at = ?
                    WHERE dia_object_id = ?
                      AND latest_mjd IS ?
                      AND (? OR (ra_deg IS ? AND dec_deg IS ? AND n_dia_sources IS ?
                                 AND n_valid_obs IS ? AND n_forced_sources IS ?
                                 AND first_mjd IS ? AND updated_at IS ?))
                      AND NOT (model_stage = 'v9.1' AND enriched_mjd >= latest_mjd
                               AND ? <> 'v9.1' AND enriched_mjd IS NOT NULL AND latest_mjd IS NOT NULL)
                    """,
                    (
                        base,
                        str(score["top_class"]),
                        float(score["top_prob"]),
                        str(score["top_class_plasticc"]),
                        float(score["top_prob_plasticc"]),
                        json.dumps(score["probabilities"]),
                        json.dumps(score["probabilities_plasticc"]),
                        json.dumps(score["superclass_probabilities"]),
                        json.dumps(score["conformal_set_95"]),
                        int(score["conformal_set_size"]),
                        json.dumps(score["conformal_set_95_plasticc"]),
                        float(score["mahalanobis_norm_score"]),
                        int(bool(score["is_ood_95"])),
                        int(bool(score["is_ood_99"])),
                        float(score["epistemic_jsd"]),
                        int(bool(score["is_class99_anomaly_candidate"])),
                        str(model_stage),
                        enriched_mjd,
                        e_json,
                        str(meta.get("tns_name") or "").strip() or None,
                        meta.get("tns_name"),
                        meta.get("tns_type"),
                        meta.get("simbad_otype"),
                        meta.get("vsx_type"),
                        meta.get("gaia_name"),
                        now,
                        str(dia_object_id), enriched_mjd, expected_alert is None,
                        expected.get("ra_deg"), expected.get("dec_deg"), expected.get("n_dia_sources"),
                        expected.get("n_valid_obs"), expected.get("n_forced_sources"),
                        expected.get("first_mjd"), expected.get("updated_at"), str(model_stage),
                    ),
                )
                if result.rowcount and enrich_payload is not None:
                    queue_missing(con, str(dia_object_id), enrich_payload)
                con.commit()
                return result.rowcount == 1
            except Exception:
                con.rollback()
                raise
            finally:
                if not self._is_memory:
                    con.close()

    def pending_second_opinions(self, limit: int, now: int) -> List[Dict[str, Any]]:
        """Take a small batch from both ends of the eligible sky-prior queue."""
        cap = max(0, min(int(limit), 100))

        def read(con):
            def select(direction, tie, n):
                return con.execute(f"""
                    SELECT dia_object_id AS oid, ra_deg AS ra, dec_deg AS dec, latest_mjd AS epoch,
                           probs_sky_json AS live, model_stage, n_valid_obs, n_dia_sources,
                           n_forced_sources, top_class_sky AS top_class, top_prob_sky AS top_prob,
                           s.gaia, COALESCE(s.failures, 0) AS failures
                    FROM lsst_alerts LEFT JOIN lsst_second_opinion s
                        ON s.oid=dia_object_id AND s.model=?
                    WHERE {_OPINION_ELIGIBLE} AND s.answer IS NULL AND COALESCE(s.due, 0)<=?
                    ORDER BY latest_mjd {direction}, dia_object_id {tie} LIMIT ?
                """, (OPINION_VERSION, int(now), n)).fetchall()

            rows = select("DESC", "ASC", cap)
            if len(rows) == cap and cap >= 2:
                oldest = select("ASC", "DESC", max(1, cap // 4))
                ids = {r["oid"] for r in oldest}
                rows = [r for r in rows if r["oid"] not in ids][:cap-len(oldest)] + oldest
            return [dict(row) for row in rows]

        return self._exec_read(read)

    def save_second_opinion(self, row: dict, answer: Optional[dict], gaia: Optional[str] = None,
                            due: int = 0, failures: int = 0) -> bool:
        """Write only if the original inputs still match, even after a long remote lookup.

        SQL NULL means a Gaia request is needed. JSON null means it succeeded without a match.
        A retry never replaces a completed answer.
        """
        text = category = None
        if answer is not None:
            state = answer["state"]
            if answer["model"] != OPINION_VERSION or state not in ("ready", "not_possible"):
                raise ValueError("Invalid second opinion version or state")
            if state == "ready":
                category = answer["category"]
                if not category or not 0 <= answer["category_prob"] <= 1:
                    raise ValueError("Invalid second opinion category or score")
            elif not answer.get("reason"):
                raise ValueError("Missing reason for an unavailable second opinion")
            text = json.dumps(answer, separators=(",", ":"), allow_nan=False)
        params = dict(row, model=OPINION_VERSION, answer=text, category=category, gaia=gaia,
                      due=int(due), retries=int(failures))
        return self._exec_write(lambda con: con.execute(f"""
            INSERT INTO lsst_second_opinion(oid,model,answer,category,gaia,due,failures)
            SELECT dia_object_id, :model, :answer, :category, :gaia, :due, :retries
            FROM lsst_alerts WHERE dia_object_id=:oid AND {_OPINION_ELIGIBLE}
                AND ra_deg=:ra AND dec_deg=:dec AND latest_mjd=:epoch AND probs_sky_json=:live
                AND top_class_sky=:top_class AND top_prob_sky=:top_prob AND n_valid_obs=:n_valid_obs
                AND n_dia_sources=:n_dia_sources AND n_forced_sources=:n_forced_sources
            ON CONFLICT(oid) DO UPDATE SET
                model=excluded.model, answer=excluded.answer, category=excluded.category,
                gaia=COALESCE(excluded.gaia, gaia), due=excluded.due, failures=excluded.failures
            WHERE model<>excluded.model OR answer IS NULL
        """, params).rowcount == 1, opportunistic=True)

    def pending_enrichment_count(self) -> int:
        return self._exec_read(lambda con: con.execute(
            f"SELECT count(*) FROM lsst_alerts WHERE {_PENDING}").fetchone()[0])

    def list_alerts_needing_enrichment(
        self,
        limit: int = 30,
        target_stage_prefix: str = "v9",
        antares: bool = True,
    ) -> List[Dict[str, Any]]:
        """Return rows with stored photometry needing Stage-B enrichment or re-enrichment after new epochs.

        Without `antares`, only those whose refinement asks ANTARES for nothing."""
        cap = max(1, min(int(limit), 500))
        # The index of _PENDING is for v9, the stage in use. Any other prefix reads the table.
        pending, params = _PENDING, []
        if target_stage_prefix != "v9":
            pending, params = _PENDING.replace("'v9%'", "?"), [f"{target_stage_prefix}%"]
        if not antares:
            pending += " AND COALESCE(fink_main_label, '') NOT LIKE 'ANTARES:%'"
        def _q(con: sqlite3.Connection) -> List[Dict[str, Any]]:
            # The Flat/Active guard emits no class vector for the fusion models.
            # Keep these objects searchable and reconsider on the next observation.
            def select(direction, n):
                return con.execute(
                    f"""
                    SELECT {_ALERT_META_COLS}, base_score_json FROM lsst_alerts
                    WHERE {pending}
                    ORDER BY latest_mjd {direction} LIMIT ?
                    """, (*params, n),
                ).fetchall()

            # Read both ends of the observation-time index. No unbounded sort.
            rows = select("DESC", cap)
            if len(rows) == cap and cap >= 4:
                oldest = select("ASC", cap // 4)
                ids = {r["dia_object_id"] for r in oldest}
                rows = [r for r in rows if r["dia_object_id"] not in ids][:cap-len(oldest)] + oldest
            return [base for r in rows if (base := self._base_alert(r)) is not None]
        return self._exec_read(_q)

    @classmethod
    def _base_alert(cls, record: sqlite3.Row) -> Optional[Dict[str, Any]]:
        row = cls._row_to_dict(record)
        if (row["model_stage"] or "v2.1") != "v2.1":
            if record["base_score_json"] is None:
                return None
            base = json.loads(record["base_score_json"])
            row.update({key: base[key] for key in _BASE_FIELDS})
        row["model_stage"] = "v2.1"
        return row

    def get_base_alert(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Get the raw score for this exact alert snapshot, never a previous refinement."""
        record = self._exec_read(lambda con: con.execute(
            f"SELECT {_ALERT_META_COLS}, base_score_json FROM lsst_alerts WHERE dia_object_id=?",
            (str(row["dia_object_id"]),),
        ).fetchone())
        if record is None or any(record[key] != row.get(key) for key in (
            "latest_mjd", "first_mjd", "updated_at", "ra_deg", "dec_deg",
            "n_dia_sources", "n_forced_sources", "n_valid_obs", "enriched_mjd",
        )):
            return None
        return self._base_alert(record)

    def get_enrich_payload(self, dia_object_id: str) -> Optional[Dict[str, Any]]:
        """Return persisted Stage-B enrichment bundle JSON if available."""
        def _q(con: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = con.execute(
                "SELECT enrich_json, model_stage, enriched_mjd FROM lsst_alerts WHERE dia_object_id = ?",
                (str(dia_object_id),),
            ).fetchone()
            if row is None or not row["enrich_json"]:
                return None
            try:
                payload = json.loads(row["enrich_json"])
            except Exception:
                return None
            if isinstance(payload, dict):
                payload.setdefault("model_stage", row["model_stage"])
                payload["enriched_mjd"] = row["enriched_mjd"]
            return payload
        return self._exec_read(_q)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "dia_object_id": row["dia_object_id"],
            "ra_deg": row["ra_deg"],
            "dec_deg": row["dec_deg"],
            "latest_mjd": row["latest_mjd"],
            "first_mjd": row["first_mjd"],
            "n_dia_sources": row["n_dia_sources"],
            "n_forced_sources": row["n_forced_sources"],
            "n_valid_obs": row["n_valid_obs"],
            "fink_tag": row["fink_tag"],
            "hostgal_photoz": row["hostgal_photoz"],
            "hostgal_photoz_err": row["hostgal_photoz_err"],
            "tns_name": row["tns_name"],
            "tns_type": row["tns_type"],
            "simbad_otype": row["simbad_otype"],
            "vsx_type": row["vsx_type"],
            "gaia_name": row["gaia_name"],
            "fink_snn_score": row["fink_snn_score"],
            "fink_main_label": row["fink_main_label"],
            "top_class": row["top_class_sky"],
            "top_prob": row["top_prob_sky"],
            "top_class_plasticc": row["top_class_pl"],
            "top_prob_plasticc": row["top_prob_pl"],
            "probabilities": json.loads(row["probs_sky_json"]),
            "probabilities_plasticc": json.loads(row["probs_pl_json"]),
            "superclass_probabilities": json.loads(row["superclass_sky_json"]),
            "conformal_set_95": json.loads(row["conformal_set_sky_json"]),
            "conformal_set_size": row["conformal_set_size_sky"],
            "conformal_set_95_plasticc": json.loads(row["conformal_set_pl_json"]),
            "mahalanobis_norm_score": row["mahalanobis_norm"],
            "is_ood_95": bool(row["is_ood_95"]),
            "is_ood_99": bool(row["is_ood_99"]),
            "epistemic_jsd": row["epistemic_jsd"],
            "is_class99_anomaly_candidate": bool(row["is_class99_anomaly"]),
            "model_stage": row["model_stage"] if "model_stage" in row.keys() else "v2.1",
            "enriched_mjd": row["enriched_mjd"] if "enriched_mjd" in row.keys() else None,
            "source_broker": row["source_broker"] if "source_broker" in row.keys() else "",
            "updated_at": row["updated_at"],
        }

    def _build_filter_sql(
        self,
        *,
        prior_mode: str = "sky",
        dashboard: bool = False,
        top_class: Optional[str] = None,
        domain: Optional[str] = None,
        prior_flip: bool = False,
        ood_only: bool = False,
        tns_only: bool = False,
        sn_only: bool = False,
        sn_agreement: bool = False,
        uncatalogued_only: bool = False,
        min_prob: Optional[float] = None,
        tag: Optional[str] = None,
        search: Optional[str] = None,
        ra: Optional[float] = None,
        dec: Optional[float] = None,
        radius: Optional[float] = None,
    ) -> Tuple[str, List[Any], Optional[Tuple[float, float, float]], str]:
        cls_col = "top_class_pl" if prior_mode in ("plasticc", "balanced") else "top_class_sky"
        if dashboard:
            # Apply before filtering and pagination, without changing the stored prediction.
            cls_col = _dashboard_class_sql(cls_col)
        prob_col = "top_prob_pl" if prior_mode in ("plasticc", "balanced") else "top_prob_sky"
        clauses = ["1=1"]
        params: List[Any] = []
        cone: Optional[Tuple[float, float, float]] = None

        if ra is not None and dec is not None:
            r_deg = max(1e-4, min(float(radius if radius is not None else 0.5), 45.0))
            cone = (float(ra) % 360.0, max(-90.0, min(90.0, float(dec))), r_deg)
        elif search:
            parsed_cone = parse_coordinate_query(search)
            if parsed_cone is not None:
                cone = parsed_cone

        if top_class:
            clauses.append(f"{cls_col} = ?")
            params.append(top_class)
        if sn_only or sn_agreement:
            ph_sn = ",".join("?" for _ in SUPERNOVA)
            clauses.append(f"{cls_col} IN ({ph_sn})")
            params.extend(SUPERNOVA)
        if sn_agreement:
            if prior_mode != "sky":
                raise ValueError("Second opinions are available only with the sky prior")
            clauses.extend((_OPINION_ELIGIBLE, """dia_object_id IN (
                SELECT oid FROM lsst_second_opinion WHERE model=? AND category='Supernova')"""))
            params.append(OPINION_VERSION)
        if domain == "galactic":
            ph = ",".join("?" for _ in LSST_GALACTIC_CLASSES)
            clauses.append(f"{cls_col} IN ({ph})")
            params.extend(LSST_GALACTIC_CLASSES)
        elif domain == "extragalactic":
            ph = ",".join("?" for _ in LSST_EXTRAGALACTIC_CLASSES)
            clauses.append(f"{cls_col} IN ({ph})")
            params.extend(LSST_EXTRAGALACTIC_CLASSES)
        if prior_flip:
            # The two class assignments must be current and from opposite domains.
            # Apply this before pagination, including for non-dashboard API calls.
            gal = ",".join("?" for _ in LSST_GALACTIC_CLASSES)
            extra = ",".join("?" for _ in LSST_EXTRAGALACTIC_CLASSES)
            clauses.append(f"""n_valid_obs >= 4
                AND (enriched_mjd IS NULL OR latest_mjd IS NULL OR enriched_mjd >= latest_mjd)
                AND ((top_class_sky IN ({gal}) AND top_class_pl IN ({extra}))
                  OR (top_class_pl IN ({gal}) AND top_class_sky IN ({extra})))""")
            params.extend((LSST_GALACTIC_CLASSES + LSST_EXTRAGALACTIC_CLASSES) * 2)
        if dashboard and (ood_only or min_prob is not None):
            clauses.append(f"{cls_col} NOT IN ('Flat', 'Earlier score')")
        if ood_only:
            clauses.append("is_class99_anomaly = 1")
        if tns_only:
            clauses.append("tns_name IS NOT NULL AND tns_name != ''")
        if uncatalogued_only:
            clauses.append(
                "(tns_name IS NULL OR tns_name = '') "
                "AND (vsx_type IS NULL OR vsx_type = '') "
                "AND (gaia_name IS NULL OR gaia_name = '')"
            )
        if min_prob is not None and math.isfinite(float(min_prob)) and float(min_prob) > 0.0:
            clauses.append(f"{prob_col} >= ?")
            params.append(max(0.0, min(1.0, float(min_prob))))
        if tag:
            clauses.append("fink_tag = ?")
            params.append(tag)
        if cone is not None:
            c_ra, c_dec, c_rad = cone
            dec_lo = max(-90.0, c_dec - c_rad)
            dec_hi = min(90.0, c_dec + c_rad)
            clauses.append("ra_deg IS NOT NULL AND dec_deg IS NOT NULL AND dec_deg BETWEEN ? AND ?")
            params.extend([dec_lo, dec_hi])
            cos_dec = math.cos(math.radians(c_dec))
            if cos_dec > 0.05 and (c_rad / cos_dec) < 179.0:
                dra = c_rad / cos_dec
                ra_lo = (c_ra - dra) % 360.0
                ra_hi = (c_ra + dra) % 360.0
                if ra_lo <= ra_hi:
                    clauses.append("ra_deg BETWEEN ? AND ?")
                    params.extend([ra_lo, ra_hi])
                else:
                    clauses.append("(ra_deg >= ? OR ra_deg <= ?)")
                    params.extend([ra_lo, ra_hi])
        elif search:
            like = f"%{search.strip()}%"
            clauses.append("(dia_object_id LIKE ? OR COALESCE(tns_name, '') LIKE ? OR COALESCE(tns_type, '') LIKE ? OR COALESCE(simbad_otype, '') LIKE ? OR COALESCE(fink_main_label, '') LIKE ?)")
            params.extend([like, like, like, like, like])

        return " AND ".join(clauses), params, cone, cls_col

    def sky_points(self, prior_mode: str = "sky") -> List[Dict[str, Any]]:
        """One snapshot of recent positions, with the same public labels as the queue."""
        suffix = "pl" if prior_mode in ("plasticc", "balanced") else "sky"
        label = _dashboard_class_sql(f"top_class_{suffix}")
        query = f"""
            SELECT dia_object_id AS id, ra_deg AS ra, dec_deg AS dec,
                   {label} AS label, top_prob_{suffix} AS score, tns_name AS tns
            FROM lsst_alerts
            WHERE ra_deg >= 0 AND ra_deg < 360 AND dec_deg BETWEEN -90 AND 90
            ORDER BY latest_mjd DESC, dia_object_id ASC LIMIT 5000
        """
        rows = self._exec_read(lambda con: con.execute(query).fetchall())
        points = []
        for row in rows:
            point = dict(row)
            if point["label"] in ("Flat", "Earlier score"):
                point["score"] = None
            points.append(point)
        return points

    def list_alerts(
        self,
        *,
        prior_mode: str = "sky",
        dashboard: bool = False,
        compact: bool = False,
        with_opinion: bool = False,
        top_class: Optional[str] = None,
        domain: Optional[str] = None,
        prior_flip: bool = False,
        ood_only: bool = False,
        tns_only: bool = False,
        sn_only: bool = False,
        sn_agreement: bool = False,
        uncatalogued_only: bool = False,
        min_prob: Optional[float] = None,
        tag: Optional[str] = None,
        search: Optional[str] = None,
        ra: Optional[float] = None,
        dec: Optional[float] = None,
        radius: Optional[float] = None,
        sort: str = "latest_mjd",
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        prob_col = "top_prob_pl" if prior_mode in ("plasticc", "balanced") else "top_prob_sky"
        where_sql, params, cone, cls_col = self._build_filter_sql(
            prior_mode=prior_mode, dashboard=dashboard, top_class=top_class, domain=domain, prior_flip=prior_flip,
            ood_only=ood_only, tns_only=tns_only, sn_only=sn_only, sn_agreement=sn_agreement,
            uncatalogued_only=uncatalogued_only, min_prob=min_prob,
            tag=tag, search=search, ra=ra, dec=dec, radius=radius,
        )
        columns = _ALERT_META_COLS
        projection_params = []
        opinion_category = with_opinion and prior_mode == "sky"
        if compact:
            # Queue rows never send the large vectors or prediction sets.
            columns = (
                "dia_object_id, ra_deg, dec_deg, latest_mjd, enriched_mjd, n_dia_sources, "
                "n_valid_obs, tns_name, tns_type, simbad_otype, vsx_type, fink_tag, "
                "top_class_sky AS top_class, top_prob_sky AS top_prob, "
                "top_class_pl AS top_class_plasticc, top_prob_pl AS top_prob_plasticc"
            )
        if dashboard:
            columns += f", {cls_col} AS display_class"
            if opinion_category:
                columns += f""", CASE WHEN {_OPINION_ELIGIBLE} THEN
                    (SELECT category FROM lsst_second_opinion WHERE oid=dia_object_id AND model=?)
                    END AS second_opinion_category"""
                projection_params.append(OPINION_VERSION)
            if compact:
                # Decode one vector only for displayed classes that share a category.
                grouped = SUPERNOVA + MICROLENSING
                vector = "probs_sky_json" if prior_mode == "sky" else "probs_pl_json"
                columns += f", CASE WHEN {cls_col} IN ({','.join('?' for _ in grouped)}) THEN {vector} END AS _group"
                projection_params.extend(grouped)
        params = projection_params + params

        def serialize(row: sqlite3.Row) -> Dict[str, Any]:
            item = dict(row) if compact else self._row_to_dict(row)
            if dashboard:
                item["display_class"] = row["display_class"]
                if opinion_category and row["second_opinion_category"] is not None:
                    item["second_opinion_category"] = row["second_opinion_category"]
                elif compact:
                    item.pop("second_opinion_category", None)
                if compact:
                    text = item.pop("_group")
                    if text:
                        _category_score(item, json.loads(text))
                else:
                    _category_score(item, item["probabilities" if prior_mode == "sky" else "probabilities_plasticc"])
            return item

        sort_map = {
            "latest_mjd": "latest_mjd DESC",
            "n_obs": "n_valid_obs DESC, latest_mjd DESC",
            "n_alerts": "n_dia_sources DESC, latest_mjd DESC, dia_object_id ASC",
            "top_prob": (f"CASE WHEN display_class NOT IN ('Flat', 'Earlier score') THEN {prob_col} END DESC, "
                         "latest_mjd DESC, dia_object_id ASC" if dashboard else f"{prob_col} DESC"),
            "ood": "mahalanobis_norm DESC, epistemic_jsd DESC",
            "jsd": "epistemic_jsd DESC",
        }
        order_sql = sort_map.get(sort, "latest_mjd DESC")
        lim = max(1, min(int(limit), 500))
        off = max(0, int(offset))
        if cone is not None:
            c_ra, c_dec, c_rad = cone
            sql = f"SELECT {columns} FROM lsst_alerts WHERE {where_sql} ORDER BY {order_sql}"
            rows = self._exec_read(lambda con: con.execute(sql, params).fetchall())
            matched = []
            for r in rows:
                sep = angular_sep_deg(c_ra, c_dec, float(r["ra_deg"]), float(r["dec_deg"]))
                if sep <= c_rad:
                    d = serialize(r)
                    d["sep_arcsec"] = round(sep * 3600.0, 2)
                    matched.append(d)
            return matched[off : off + lim]
        sql = f"SELECT {columns} FROM lsst_alerts WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?"
        params_q = list(params) + [lim, off]
        rows = self._exec_read(lambda con: con.execute(sql, params_q).fetchall())
        return [serialize(r) for r in rows]

    def count_alerts(
        self,
        *,
        prior_mode: str = "sky",
        dashboard: bool = False,
        top_class: Optional[str] = None,
        domain: Optional[str] = None,
        prior_flip: bool = False,
        ood_only: bool = False,
        tns_only: bool = False,
        sn_only: bool = False,
        sn_agreement: bool = False,
        uncatalogued_only: bool = False,
        min_prob: Optional[float] = None,
        tag: Optional[str] = None,
        search: Optional[str] = None,
        ra: Optional[float] = None,
        dec: Optional[float] = None,
        radius: Optional[float] = None,
    ) -> int:
        where_sql, params, cone, _ = self._build_filter_sql(
            prior_mode=prior_mode, dashboard=dashboard, top_class=top_class, domain=domain, prior_flip=prior_flip,
            ood_only=ood_only, tns_only=tns_only, sn_only=sn_only, sn_agreement=sn_agreement,
            uncatalogued_only=uncatalogued_only, min_prob=min_prob,
            tag=tag, search=search, ra=ra, dec=dec, radius=radius,
        )
        if cone is not None:
            c_ra, c_dec, c_rad = cone
            sql = f"SELECT ra_deg, dec_deg FROM lsst_alerts WHERE {where_sql}"
            rows = self._exec_read(lambda con: con.execute(sql, params).fetchall())
            return sum(
                1 for r in rows
                if angular_sep_deg(c_ra, c_dec, float(r["ra_deg"]), float(r["dec_deg"])) <= c_rad
            )
        sql = f"SELECT COUNT(*) FROM lsst_alerts WHERE {where_sql}"
        return int(self._exec_read(lambda con: con.execute(sql, params).fetchone()[0]))

    def get_alert(self, dia_object_id: str, *, with_domain: bool = False,
                  with_opinion: bool = False) -> Optional[Dict[str, Any]]:
        cols = _ALERT_META_COLS + (", enrich_json" if with_domain else "")
        # Read the verdict and primary prediction from one SQLite snapshot.
        params = [str(dia_object_id)]
        if with_opinion:
            cols += f""", ({_OPINION_ELIGIBLE}) AS eligible,
                (SELECT answer FROM lsst_second_opinion WHERE oid=dia_object_id AND model=?) AS answer"""
            params.insert(0, OPINION_VERSION)
        row = self._exec_read(lambda con: con.execute(
            f"SELECT {cols} FROM lsst_alerts WHERE dia_object_id=?", params
        ).fetchone())
        if row is None:
            return None
        item = self._row_to_dict(row)
        if with_opinion and row["eligible"]:
            item["second_opinion"] = json.loads(row["answer"]) if row["answer"] else {"state": "waiting"}
        if with_domain:
            try:
                payload = json.loads(row["enrich_json"] or "null")
            except (TypeError, ValueError):
                payload = None
            item["domain_evidence"] = domain_evidence(item, payload)
        return item

    def get_lightcurve(self, dia_object_id: str) -> Optional[Dict[str, Any]]:
        row = self._exec_read(
            lambda con: con.execute(
                "SELECT lc_blob FROM lsst_alerts WHERE dia_object_id = ?", (str(dia_object_id),)
            ).fetchone()
        )
        if row is None:
            return None
        return _decompress_json(row["lc_blob"])

    @staticmethod
    def _tns_type_to_expected_classes(tns_type: Optional[str]) -> Optional[tuple[str, ...]]:
        """Legacy loose family mapping retained for older clients and archived reports."""
        if not tns_type:
            return None
        s = str(tns_type).strip().lower()
        if not s or s in ("at", "unknown", "none", "other", "varstar", "supernova"):
            return None
        if re.search(r"\b91bg\b|91bg", s):
            return ("SNIa-91bg", "SNIa")
        if re.search(r"iax|02cx", s):
            return ("SNIax", "SNIa")
        if re.search(r"\bslsn[- ]?ii\b", s):
            return ("SNII",)
        if re.search(r"\bslsn[- ]?i\b", s):
            return ("SLSN-I",)
        if re.search(r"\bsn\s*ia\b|^snia$|^ia(?:-\w+)?$", s):
            return ("SNIa", "SNIa-91bg", "SNIax")
        if re.search(r"\bsn\s*iib\b|\biib\b", s):
            return ("SNII", "SNIbc")
        if re.search(r"\bsn\s*ib\b|\bsn\s*ic\b|\bib/c\b|\bibc\b|\bic-bl\b|^snibc$", s):
            return ("SNIbc",)
        if re.search(r"\bsn\s*ii[npbl]?\b|^ii[npbl]?$", s):
            return ("SNII",)
        if re.search(r"\btde\b|tidal\s+disruption", s):
            return ("TDE",)
        if re.search(r"\bkn\b|\bkilonova\b", s):
            return ("KN",)
        if re.search(r"\b(?:luminous\s+)?red\s+nova\b|\bilot\b|\blrn\b", s):
            return ("ILOT",)
        if re.search(r"\bcv\b|\bcataclysmic\b|\bdwarf\s+nova\b|\bnova\b", s):
            return ("Dwarf-Nova",)
        if re.search(r"\bagn\b|\bqso\b|\bquasar\b|\bblazar\b", s):
            return ("AGN",)
        if re.search(r"microlens|\bulens\b", s):
            return ("uLens-Single", "uLens-Binary", "muLens-Single")
        return None

    def prospective_tns_summary(self) -> Dict[str, Any]:
        """Keep legacy counters and separately report retrospective named-class agreement."""
        def _q(con: sqlite3.Connection) -> List[sqlite3.Row]:
            return con.execute(
                "SELECT dia_object_id, tns_name, tns_type, top_class_sky, top_prob_sky, conformal_set_sky_json, "
                f"model_stage, {_dashboard_class_sql('top_class_sky')} AS display_class "
                f"FROM lsst_alerts WHERE {_TNS_TYPED} ORDER BY latest_mjd DESC"
            ).fetchall()

        rows = self._exec_read(_q)
        n_eval = 0
        n_top1 = 0
        n_c95 = 0
        items: List[Dict[str, Any]] = []
        for r in rows:
            exp = self._tns_type_to_expected_classes(r["tns_type"])
            if not exp:
                continue
            n_eval += 1
            pred = str(r["top_class_sky"])
            cset = json.loads(r["conformal_set_sky_json"]) if r["conformal_set_sky_json"] else []
            hit_top1 = pred in exp
            hit_c95 = any(c in exp for c in cset)
            if hit_top1:
                n_top1 += 1
            if hit_c95:
                n_c95 += 1
            items.append({
                "dia_object_id": r["dia_object_id"],
                "tns_name": r["tns_name"],
                "tns_type": r["tns_type"],
                "pred": pred,
                "prob": round(float(r["top_prob_sky"]), 4),
                "top1_match": hit_top1,
                "conformal95_match": hit_c95,
            })
        return {
            "interpretation": "Legacy retrospective counters include broad labels and deferred scores. "
                              "Use named_agreement for the current dashboard comparison.",
            "named_agreement": tns_agreement(rows),
            "n_classified_tns": n_eval,
            "top1_match_count": n_top1,
            "top1_match_rate": round(n_top1 / n_eval, 4) if n_eval > 0 else None,
            "conformal95_match_count": n_c95,
            "conformal95_match_rate": round(n_c95 / n_eval, 4) if n_eval > 0 else None,
            "recent": items[:20],
        }

    def get_known_antares_loci(self) -> "_KnownLoci":
        """Latest saved time by ANTARES locus ID, for fast incremental deduplication during polling."""
        return _KnownLoci(self)

    def get_known_fink_objects(self) -> set[str]:
        """Return `dia_object_id`s already fetched from Fink (still allows Fink to enrich ANTARES-only rows)."""
        def _q(con: sqlite3.Connection) -> set[str]:
            rows = con.execute(f"SELECT dia_object_id FROM lsst_alerts WHERE {_FROM_FINK}").fetchall()
            return {str(r[0]) for r in rows}
        return self._exec_read(_q)

    def link_antares_locus(self, dia_object_id: str, locus_id: str) -> None:
        """Persist a resolved `ANTARES:<locus_id>` portal link on an existing Rubin alert row."""
        lid = str(locus_id or "").strip()
        if not lid:
            return
        with self._write_lock:
            con = self._connect_rw()
            try:
                con.execute(
                    "UPDATE lsst_alerts SET fink_main_label = ? "
                    "WHERE dia_object_id = ? AND COALESCE(fink_main_label, '') NOT LIKE 'ANTARES:%'",
                    (f"ANTARES:{lid}", str(dia_object_id)),
                )
                con.commit()
            finally:
                if not self._is_memory:
                    con.close()

    def summary_stats(self) -> Dict[str, Any]:
        """The public counts. They grow with the number of objects, so concurrent visits share one result."""
        with self._stats_lock:
            if self._stats[0] <= time.monotonic():
                started = time.monotonic()
                counts = self._summary_stats()
                took = time.monotonic() - started
                # A quick count stays live. A slow one is kept for up to 30 seconds.
                self._stats = (time.monotonic() + (30 if took > .5 else 0), counts)
            return dict(self._stats[1])

    def _summary_stats(self) -> Dict[str, Any]:
        gal_set = set(LSST_GALACTIC_CLASSES)
        exg_set = set(LSST_EXTRAGALACTIC_CLASSES)

        def _q(con: sqlite3.Connection) -> Dict[str, Any]:
            # Group both priors together. Sparse rows need only the n_valid_obs
            # index, and the total and display counts share one SQLite snapshot.
            dashboard_counts = {
                prior: dict(galactic_count=0, extragalactic_count=0, class99_ood_candidates=0, flat_count=0)
                for prior in ("sky", "plasticc")
            }
            tot = 0
            for sky, pl, n, anomalies in con.execute(f"""
                SELECT {_dashboard_class_sql('top_class_sky')}, {_dashboard_class_sql('top_class_pl')},
                       COUNT(*), SUM(is_class99_anomaly = 1)
                FROM lsst_alerts WHERE n_valid_obs > 3 GROUP BY 1, 2
                UNION ALL
                SELECT 'Flat', 'Flat', COUNT(*), 0 FROM lsst_alerts WHERE n_valid_obs <= 3
            """):
                tot += n
                for prior, label in (("sky", sky), ("plasticc", pl)):
                    counts = dashboard_counts[prior]
                    if label == "Flat":
                        counts["flat_count"] += n
                        continue
                    if label == "Earlier score":
                        continue
                    counts["class99_ood_candidates"] += anomalies
                    if label in gal_set:
                        counts["galactic_count"] += n
                    elif label in exg_set:
                        counts["extragalactic_count"] += n
            c99 = int(con.execute("SELECT COUNT(*) FROM lsst_alerts WHERE is_class99_anomaly = 1").fetchone()[0])
            tns = int(con.execute(f"SELECT COUNT(*) FROM lsst_alerts WHERE {_TNS_NAMED}").fetchone()[0])
            max_mjd = con.execute("SELECT MAX(latest_mjd) FROM lsst_alerts").fetchone()[0]
            by_cls = {
                r[0]: int(r[1])
                for r in con.execute("SELECT top_class_sky, COUNT(*) FROM lsst_alerts GROUP BY top_class_sky ORDER BY COUNT(*) DESC").fetchall()
            }
            by_stage = {
                (r[0] or "v2.1"): int(r[1])
                for r in con.execute("SELECT COALESCE(model_stage, 'v2.1'), COUNT(*) FROM lsst_alerts GROUP BY model_stage").fetchall()
            }
            # v9.1-base and v9.1-v5 record a completed attempt, not a physics score.
            # One statement, so that the four numbers belong together while the worker writes.
            progress = con.execute(f"""
                SELECT (SELECT COUNT(*) FROM lsst_alerts) - (SELECT COUNT(*) FROM lsst_alerts WHERE lc_blob IS NULL),
                    COUNT(CASE WHEN model_stage = 'v9.1' THEN 1 END), COUNT(*),
                    (SELECT COUNT(*) FROM lsst_alerts WHERE {_PENDING})
                FROM lsst_alerts WHERE {_REFINED}
            """).fetchone()
            by_broker = {
                (r[0] or "unknown"): int(r[1])
                for r in con.execute("SELECT COALESCE(source_broker, ''), COUNT(*) FROM lsst_alerts GROUP BY source_broker").fetchall()
            }
            gal_cnt = sum(v for k, v in by_cls.items() if k in gal_set)
            exg_cnt = sum(v for k, v in by_cls.items() if k in exg_set)
            return {
                "total_objects": tot,
                "class99_ood_candidates": c99,
                "tns_crossmatched": tns,
                "galactic_count": gal_cnt,
                "extragalactic_count": exg_cnt,
                "dashboard_counts": dashboard_counts,
                "latest_mjd": max_mjd,
                "by_class_sky": by_cls,
                "by_model_stage": by_stage,
                "enrichment": {
                    "with_photometry": progress[0],
                    "v91_current": progress[1],
                    "fallback": progress[2] - progress[1],
                    "waiting_for_data": progress[0] - progress[2] - progress[3],
                    "pending": progress[3],
                },
                "by_source_broker": by_broker,
            }

        res = self._exec_read(_q)
        res["last_sync_cycle"] = self.get_state("last_sync_cycle")
        res["last_poll_utc"] = self.get_state("last_poll_utc")
        res["backfill_phase"] = self.get_state("antares_backfill_phase", "live")
        res["backfill_offset"] = self.get_state("antares_backfill_offset", 0)
        res["head_mjd_watermark"] = self.get_state("antares_head_mjd_watermark")
        res["mjd_slice_cursor"] = self.get_state("antares_mjd_slice_cursor")
        return res
