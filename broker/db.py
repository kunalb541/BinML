"""SQLite (WAL) persistence layer engineered for 10k-100k+ Roman GBTDS stars on AWS Lightsail.

Key scalability upgrades:
  - Replaces 200M+ row relational ``lightcurve_points`` with compact zlib-compressed
    columnar ``lc_blobs`` (~5-9 KB/star, preserving BOTH brightest spikes AND faintest
    transit/eclipse dips) + automatic fallback reconstruction from ``bin_state`` (0 B extra
    for quiescent stars).
  - ``WITHOUT ROWID`` on ``prob_history`` and ``lc_blobs`` (eliminating duplicate B-trees).
  - Per-thread read-only WAL SQLite connections for concurrent web reads (zero write lock
    contention during ingest commits).
  - First-class ``vetting_records`` table for reproducible human/collaborator annotations.
  - Cached ``get_summary_counts()`` and bounded 2D-density + alerted-star ``get_skymap_summary()``.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import struct
import threading
import weakref
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from binml.preprocess import BAND_BINS, IncrementalEventBins, WINDOW_DAYS

_LC_MAGIC = b"BMLC01"
_BAND_ORDER = ("F146", "F087", "F213")

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA journal_size_limit = 67108864;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 30000;
PRAGMA cache_size = -64000;
PRAGMA temp_store = MEMORY;
PRAGMA wal_autocheckpoint = 1000;

CREATE TABLE IF NOT EXISTS meta_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    oid                  TEXT PRIMARY KEY,
    season_id            TEXT NOT NULL DEFAULT 'S1',
    name                 TEXT NOT NULL,
    ra_deg               REAL NOT NULL,
    dec_deg              REAL NOT NULL,
    galactic_l           REAL,
    galactic_b           REAL,
    field                TEXT DEFAULT '',
    m_base_ref           REAL NOT NULL,
    baseline_source      TEXT DEFAULT 'unknown',
    t_start_bjd          REAL NOT NULL,
    first_mjd            REAL,
    last_mjd             REAL,
    ndet                 INTEGER DEFAULT 0,
    n_f146               INTEGER DEFAULT 0,
    n_f087               INTEGER DEFAULT 0,
    n_f213               INTEGER DEFAULT 0,
    latest_label         TEXT DEFAULT 'Flat',
    p_flat               REAL DEFAULT 1.0,
    p_pspl               REAL DEFAULT 0.0,
    p_nonpspl            REAL DEFAULT 0.0,
    p_periodic           REAL DEFAULT 0.0,
    p_lpv                REAL DEFAULT 0.0,
    p_eruptive           REAL DEFAULT 0.0,
    p_micro              REAL DEFAULT 0.0,
    delta_p_nonpspl      REAL DEFAULT 0.0,
    delta_p_micro        REAL DEFAULT 0.0,
    persistence_nonpspl  INTEGER DEFAULT 0,
    persistence_micro    INTEGER DEFAULT 0,
    persistence_mjd      REAL,
    energy_score         REAL,
    entropy_score        REAL,
    epistemic_std        REAL DEFAULT 0.0,
    ood_flag             INTEGER DEFAULT 0,
    alert_tier           TEXT DEFAULT 'NONE',
    tier_rank            INTEGER DEFAULT 0,
    tags_json            TEXT DEFAULT '[]',
    sim_truth            TEXT,
    xmatch_summary       TEXT DEFAULT 'UNMATCHED',
    human_disposition    TEXT DEFAULT '',
    vetting_count        INTEGER DEFAULT 0,
    updated_utc          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_nonpspl   ON events (p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_micro     ON events (p_micro DESC);
CREATE INDEX IF NOT EXISTS idx_events_tier      ON events (tier_rank DESC, p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_alerttier ON events (alert_tier, p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_label     ON events (latest_label, p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_coords    ON events (ra_deg, dec_deg);
CREATE INDEX IF NOT EXISTS idx_events_delta     ON events (delta_p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_lastmjd   ON events (last_mjd DESC);
CREATE INDEX IF NOT EXISTS idx_events_persist   ON events (persistence_nonpspl DESC, p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_vetting   ON events (human_disposition);

CREATE TABLE IF NOT EXISTS bin_state (
    oid         TEXT PRIMARY KEY REFERENCES events(oid) ON DELETE CASCADE,
    state_blob  BLOB NOT NULL,
    updated_utc TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS lc_blobs (
    oid         TEXT PRIMARY KEY REFERENCES events(oid) ON DELETE CASCADE,
    lc_blob     BLOB NOT NULL,
    n_pts       INTEGER NOT NULL DEFAULT 0,
    updated_utc TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS prob_history (
    oid         TEXT NOT NULL REFERENCES events(oid) ON DELETE CASCADE,
    day         REAL NOT NULL,
    mjd         REAL NOT NULL,
    ndet        INTEGER NOT NULL,
    label       TEXT NOT NULL,
    p_flat      REAL NOT NULL,
    p_pspl      REAL NOT NULL,
    p_nonpspl   REAL NOT NULL,
    p_periodic  REAL NOT NULL,
    p_lpv       REAL NOT NULL,
    p_eruptive  REAL NOT NULL,
    p_micro     REAL NOT NULL,
    PRIMARY KEY (oid, day)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS catalog_matches (
    oid          TEXT NOT NULL REFERENCES events(oid) ON DELETE CASCADE,
    catalog      TEXT NOT NULL,
    matched      INTEGER NOT NULL DEFAULT 0,
    match_name   TEXT,
    otype        TEXT,
    sep_arcsec   REAL,
    period_days  REAL,
    mag_g        REAL,
    bp_rp        REAL,
    parallax_mas REAL,
    pmra         REAL,
    pmdec        REAL,
    status       TEXT NOT NULL DEFAULT 'ok',
    raw_json     TEXT DEFAULT '{}',
    queried_utc  TEXT NOT NULL,
    PRIMARY KEY (oid, catalog)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS vetting_records (
    vet_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    oid               TEXT NOT NULL REFERENCES events(oid) ON DELETE CASCADE,
    reviewer          TEXT NOT NULL,
    disposition       TEXT NOT NULL,
    note              TEXT DEFAULT '',
    p_nonpspl_at_vet  REAL,
    p_micro_at_vet    REAL,
    label_at_vet      TEXT,
    weights_sha256    TEXT,
    created_utc       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vetting_oid ON vetting_records (oid, created_utc DESC);

CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    started_utc       TEXT NOT NULL,
    source            TEXT NOT NULL,
    day_lo            REAL NOT NULL,
    day_hi            REAL NOT NULL,
    n_events_updated  INTEGER NOT NULL,
    n_new_points      INTEGER NOT NULL,
    n_confirmed       INTEGER NOT NULL,
    n_candidates      INTEGER NOT NULL,
    inference_ms      REAL NOT NULL,
    total_ms          REAL NOT NULL,
    backend           TEXT NOT NULL,
    weights_sha256    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roman_v2_scores (
    oid                  TEXT PRIMARY KEY REFERENCES events(oid) ON DELETE CASCADE,
    model_version        TEXT NOT NULL,
    top_class_v2         TEXT NOT NULL,
    top_prob_v2          REAL NOT NULL,
    probs_v2_json        TEXT NOT NULL,
    conformal_set_95_json TEXT NOT NULL,
    mahalanobis_distance REAL NOT NULL DEFAULT 0.0,
    is_ood_95            INTEGER NOT NULL DEFAULT 0,
    is_ood_99            INTEGER NOT NULL DEFAULT 0,
    updated_utc          TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Exact great-circle angular separation in degrees (haversine)."""
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    sd = math.sin(0.5 * (d2 - d1))
    sr = math.sin(0.5 * (r2 - r1))
    a = sd * sd + math.cos(d1) * math.cos(d2) * sr * sr
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


def ra_dec_to_galactic(ra_deg: float, dec_deg: float) -> Tuple[float, float]:
    """Convert ICRS (RA, Dec) in degrees to Galactic (l, b) in degrees (IAU 1958 / J2000)."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    ra_gp = math.radians(192.85948)
    dec_gp = math.radians(27.12825)
    l_ncp = math.radians(122.93192)
    sin_b = math.sin(dec) * math.sin(dec_gp) + math.cos(dec) * math.cos(dec_gp) * math.cos(ra - ra_gp)
    b = math.asin(max(-1.0, min(1.0, sin_b)))
    y = math.cos(dec) * math.sin(ra - ra_gp)
    x = math.sin(dec) * math.cos(dec_gp) - math.cos(dec) * math.sin(dec_gp) * math.cos(ra - ra_gp)
    l_deg = (math.degrees(l_ncp - math.atan2(y, x))) % 360.0
    if l_deg > 180.0:
        l_deg -= 360.0
    return l_deg, math.degrees(b)


# -- Compact columnar light-curve blob pack / unpack (dip- AND spike-preserving!) ---------
def _decimate_band_arrays(
    rel: np.ndarray, mag: np.ndarray, err: np.ndarray, cap: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rel.size == 0:
        return rel, mag, err
    # Deduplicate by rounded 1-second timestamp and sort ascending
    ts_key = np.round(rel * 86400.0).astype(np.int64)
    _, uniq_idx = np.unique(ts_key, return_index=True)
    rel, mag, err = rel[uniq_idx], mag[uniq_idx], err[uniq_idx]
    order = np.argsort(rel)
    rel, mag, err = rel[order], mag[order], err[order]

    if rel.size <= cap:
        return rel, mag, err
    stride = max(1, math.ceil(rel.size / max(cap - 52, 16)))
    kept = set(range(0, rel.size, stride))
    kept.add(rel.size - 1)
    # Preserve BOTH brightest spikes (caustics/flares) AND faintest dips (transits/eclipses)!
    mag_ord = np.argsort(mag)
    kept.update(int(i) for i in mag_ord[:25])
    kept.update(int(i) for i in mag_ord[-25:])
    idx = np.array(sorted(kept), dtype=np.int64)
    return rel[idx], mag[idx], err[idx]


def pack_lc_blob(
    bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_points_per_band: int = 1200,
) -> Tuple[bytes, int]:
    """Pack per-band ``(rel_day, mag, mag_err)`` into a compact zlib-compressed binary blob."""
    parts = [_LC_MAGIC]
    total_pts = 0
    for b in _BAND_ORDER:
        if b in bands:
            r, m, e = _decimate_band_arrays(
                np.asarray(bands[b][0], dtype=np.float64),
                np.asarray(bands[b][1], dtype=np.float64),
                np.asarray(bands[b][2], dtype=np.float64),
                cap=max_points_per_band,
            )
            n = int(r.size)
            total_pts += n
            parts.append(struct.pack("<I", n))
            if n > 0:
                parts.append(r.astype("<f4").tobytes())
                parts.append(m.astype("<f4").tobytes())
                parts.append(e.astype("<f4").tobytes())
        else:
            parts.append(struct.pack("<I", 0))
    return zlib.compress(b"".join(parts), level=5), total_pts


_MAX_LC_BLOB_BYTES = 1_048_576


def unpack_lc_blob_arrays(blob: bytes) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Unpack ``lc_blob`` into ``band -> (rel_day_f64, mag_f64, mag_err_f64)`` with zip-bomb cap."""
    dobj = zlib.decompressobj()
    raw = dobj.decompress(blob, _MAX_LC_BLOB_BYTES + 1)
    if len(raw) > _MAX_LC_BLOB_BYTES or not dobj.eof:
        raise ValueError("lc_blob exceeds maximum decompressed size")
    if not raw.startswith(_LC_MAGIC):
        raise ValueError("invalid lc_blob header")
    pos = len(_LC_MAGIC)
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for b in _BAND_ORDER:
        if pos + 4 > len(raw):
            raise ValueError("truncated lc_blob band count")
        (n,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if n == 0:
            out[b] = (np.empty(0, np.float64), np.empty(0, np.float64), np.empty(0, np.float64))
            continue
        nb = n * 4
        if pos + 3 * nb > len(raw):
            raise ValueError("truncated lc_blob payload")
        r = np.frombuffer(raw, dtype="<f4", count=n, offset=pos).astype(np.float64)
        pos += nb
        m = np.frombuffer(raw, dtype="<f4", count=n, offset=pos).astype(np.float64)
        pos += nb
        e = np.frombuffer(raw, dtype="<f4", count=n, offset=pos).astype(np.float64)
        pos += nb
        out[b] = (r, m, e)
    return out


class _ThreadReader:
    """A thread owns its reader. The store only tracks live readers for shutdown."""

    def __init__(self, db_path: str, timeout: float):
        uri = f"file:{os.path.abspath(db_path)}?mode=ro"
        # The owning worker executes queries. Store shutdown may close it from
        # another thread after workers have drained.
        self.conn = sqlite3.connect(uri, uri=True, timeout=timeout, check_same_thread=False)
        # Finalize the holder, not the connection (SQLite can retain cycles).
        # This also makes explicit close at shutdown idempotent.
        self.close = weakref.finalize(self, self.conn.close)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA query_only=ON;")
        self.conn.execute("PRAGMA cache_size=-2000;")


class _ThreadReaders:
    """Reuse one WAL reader per active thread, including short-lived batch workers."""

    def __init__(self, db_path: str, timeout: float):
        self._path = db_path
        self._timeout = timeout
        self._local = threading.local()
        self._live: weakref.WeakSet[_ThreadReader] = weakref.WeakSet()
        self._lock = threading.Lock()

    def get(self) -> sqlite3.Connection:
        reader = getattr(self._local, "reader", None)
        if reader is None:
            with self._lock:
                reader = _ThreadReader(self._path, self._timeout)
                self._live.add(reader)
                self._local.reader = reader
        return reader.conn

    def close(self) -> None:
        with self._lock:
            for reader in list(self._live):
                reader.close()
            self._live.clear()
            self._local = threading.local()


class BrokerDB:
    """Thread-safe SQLite (WAL) store with per-thread read-only connections for fast web reads."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._is_memory = (db_path == ":memory:")
        if not self._is_memory:
            parent = os.path.dirname(os.path.abspath(db_path))
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._readers = _ThreadReaders(self.db_path, timeout=15.0)
        self._summary_cache_key: Optional[str] = None
        self._skymap_cache_key: Optional[Tuple[str, int]] = None
        self._summary_cache: Optional[Dict[str, Any]] = None
        self._skymap_cache: Optional[Dict[str, Any]] = None
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def _get_read_conn(self) -> sqlite3.Connection:
        """Return a per-thread read-only WAL connection (avoids blocking HTTP reads on writes)."""
        if self._is_memory:
            return self._conn
        return self._readers.get()

    def _invalidate_caches(self) -> None:
        self._summary_cache_key = None
        self._skymap_cache_key = None
        self._summary_cache = None
        self._skymap_cache = None

    def close(self) -> None:
        with self._lock:
            self._readers.close()
            self._conn.close()

    @contextmanager
    def transaction(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
                self._invalidate_caches()
            except Exception:
                self._conn.rollback()
                raise

    # -- meta_state -----------------------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO meta_state(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )

    def set_meta_many(self, mapping: Dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.executemany(
                "INSERT INTO meta_state(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [(k, json.dumps(v)) for k, v in mapping.items()],
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        conn = self._get_read_conn()
        if self._is_memory:
            with self._lock:
                row = conn.execute("SELECT value FROM meta_state WHERE key = ?", (key,)).fetchone()
        else:
            row = conn.execute("SELECT value FROM meta_state WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    def get_all_meta(self) -> Dict[str, Any]:
        conn = self._get_read_conn()
        if self._is_memory:
            with self._lock:
                rows = conn.execute("SELECT key, value FROM meta_state").fetchall()
        else:
            rows = conn.execute("SELECT key, value FROM meta_state").fetchall()
        return {r["key"]: json.loads(r["value"]) for r in rows}

    def reset_season_data(self) -> None:
        """Atomically clear all event / bin / history / run rows while keeping schema intact."""
        with self.transaction() as conn:
            for tbl in (
                "vetting_records",
                "catalog_matches",
                "lc_blobs",
                "prob_history",
                "bin_state",
                "events",
                "ingest_runs",
            ):
                conn.execute(f"DELETE FROM {tbl}")

    # -- bin_state, lc_blobs & event look-ups ---------------------------------------------
    def get_bin_states(self, oids: Sequence[str]) -> Dict[str, bytes]:
        if not oids:
            return {}
        out: Dict[str, bytes] = {}
        with self._lock:
            for i in range(0, len(oids), 500):
                chunk = list(oids[i:i + 500])
                q = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT oid, state_blob FROM bin_state WHERE oid IN ({q})", chunk
                ).fetchall()
                for r in rows:
                    out[r["oid"]] = bytes(r["state_blob"])
        return out

    def get_lc_blobs(self, oids: Sequence[str]) -> Dict[str, bytes]:
        if not oids:
            return {}
        out: Dict[str, bytes] = {}
        with self._lock:
            for i in range(0, len(oids), 500):
                chunk = list(oids[i:i + 500])
                q = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT oid, lc_blob FROM lc_blobs WHERE oid IN ({q})", chunk
                ).fetchall()
                for r in rows:
                    out[r["oid"]] = bytes(r["lc_blob"])
        return out

    def get_event_prev_state(self, oids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        if not oids:
            return {}
        out: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            for i in range(0, len(oids), 500):
                chunk = list(oids[i:i + 500])
                q = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT oid, first_mjd, last_mjd, m_base_ref, baseline_source, "
                    f"p_nonpspl, p_micro, persistence_nonpspl, persistence_micro, persistence_mjd, "
                    f"xmatch_summary, human_disposition, vetting_count "
                    f"FROM events WHERE oid IN ({q})",
                    chunk,
                ).fetchall()
                for r in rows:
                    out[r["oid"]] = dict(r)
        return out

    # -- batch persistence ----------------------------------------------------------------
    def commit_micro_batch(
        self,
        event_rows: Sequence[Tuple[Any, ...]],
        bin_rows: Sequence[Tuple[str, bytes, str]],
        prob_rows: Sequence[Tuple[Any, ...]],
        lc_blob_rows: Sequence[Tuple[str, bytes, int, str]],
    ) -> None:
        """Atomically persist one 256-star micro-batch (short WAL lock < 50 ms)."""
        with self.transaction() as conn:
            if event_rows:
                conn.executemany(
                    """
                    INSERT INTO events (
                        oid, season_id, name, ra_deg, dec_deg, galactic_l, galactic_b, field,
                        m_base_ref, baseline_source, t_start_bjd, first_mjd, last_mjd,
                        ndet, n_f146, n_f087, n_f213, latest_label,
                        p_flat, p_pspl, p_nonpspl, p_periodic, p_lpv, p_eruptive, p_micro,
                        delta_p_nonpspl, delta_p_micro,
                        persistence_nonpspl, persistence_micro, persistence_mjd,
                        energy_score, entropy_score, epistemic_std, ood_flag,
                        alert_tier, tier_rank, tags_json, sim_truth, xmatch_summary, updated_utc
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    ON CONFLICT(oid) DO UPDATE SET
                        season_id           = excluded.season_id,
                        m_base_ref          = excluded.m_base_ref,
                        baseline_source     = excluded.baseline_source,
                        first_mjd           = COALESCE(MIN(events.first_mjd, excluded.first_mjd), events.first_mjd, excluded.first_mjd),
                        last_mjd            = COALESCE(MAX(events.last_mjd, excluded.last_mjd), events.last_mjd, excluded.last_mjd),
                        ndet                = excluded.ndet,
                        n_f146              = excluded.n_f146,
                        n_f087              = excluded.n_f087,
                        n_f213              = excluded.n_f213,
                        latest_label        = excluded.latest_label,
                        p_flat              = excluded.p_flat,
                        p_pspl              = excluded.p_pspl,
                        p_nonpspl           = excluded.p_nonpspl,
                        p_periodic          = excluded.p_periodic,
                        p_lpv               = excluded.p_lpv,
                        p_eruptive          = excluded.p_eruptive,
                        p_micro             = excluded.p_micro,
                        delta_p_nonpspl     = excluded.delta_p_nonpspl,
                        delta_p_micro       = excluded.delta_p_micro,
                        persistence_nonpspl = excluded.persistence_nonpspl,
                        persistence_micro   = excluded.persistence_micro,
                        persistence_mjd     = excluded.persistence_mjd,
                        energy_score        = excluded.energy_score,
                        entropy_score       = excluded.entropy_score,
                        epistemic_std       = excluded.epistemic_std,
                        ood_flag            = excluded.ood_flag,
                        alert_tier          = excluded.alert_tier,
                        tier_rank           = excluded.tier_rank,
                        tags_json           = excluded.tags_json,
                        sim_truth           = COALESCE(events.sim_truth, excluded.sim_truth),
                        updated_utc         = excluded.updated_utc
                    """,
                    event_rows,
                )
            if bin_rows:
                conn.executemany(
                    "INSERT INTO bin_state(oid, state_blob, updated_utc) VALUES (?, ?, ?) "
                    "ON CONFLICT(oid) DO UPDATE SET state_blob=excluded.state_blob, updated_utc=excluded.updated_utc",
                    bin_rows,
                )
            if prob_rows:
                conn.executemany(
                    """
                    INSERT INTO prob_history(
                        oid, day, mjd, ndet, label,
                        p_flat, p_pspl, p_nonpspl, p_periodic, p_lpv, p_eruptive, p_micro
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(oid, day) DO UPDATE SET
                        mjd=excluded.mjd, ndet=excluded.ndet, label=excluded.label,
                        p_flat=excluded.p_flat, p_pspl=excluded.p_pspl, p_nonpspl=excluded.p_nonpspl,
                        p_periodic=excluded.p_periodic, p_lpv=excluded.p_lpv,
                        p_eruptive=excluded.p_eruptive, p_micro=excluded.p_micro
                    """,
                    prob_rows,
                )
            if lc_blob_rows:
                conn.executemany(
                    "INSERT INTO lc_blobs(oid, lc_blob, n_pts, updated_utc) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(oid) DO UPDATE SET lc_blob=excluded.lc_blob, n_pts=excluded.n_pts, updated_utc=excluded.updated_utc",
                    lc_blob_rows,
                )

    def record_ingest_run(self, run_row: Tuple[Any, ...], meta_updates: Dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ingest_runs(
                    started_utc, source, day_lo, day_hi, n_events_updated, n_new_points,
                    n_confirmed, n_candidates, inference_ms, total_ms, backend, weights_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                run_row,
            )
            if meta_updates:
                conn.executemany(
                    "INSERT INTO meta_state(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    [(k, json.dumps(v)) for k, v in meta_updates.items()],
                )

    # -- query API (uses per-thread WAL read-only connections) ----------------------------
    def query_alerts(
        self,
        tier: Optional[str] = None,
        label: Optional[str] = None,
        vetting: Optional[str] = None,
        min_p_nonpspl: float = 0.0,
        min_p_micro: float = 0.0,
        min_persistence: int = 0,
        search: Optional[str] = None,
        ra_deg: Optional[float] = None,
        dec_deg: Optional[float] = None,
        radius_deg: Optional[float] = None,
        sort: str = "priority",
        limit: int = 200,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        where = ["p_nonpspl >= ?", "p_micro >= ?", "persistence_nonpspl >= ?"]
        params: List[Any] = [min_p_nonpspl, min_p_micro, min_persistence]

        if tier and tier.upper() not in ("ALL", "ALL_MONITORED"):
            t_up = tier.upper()
            if t_up == "ALERTS":
                where.append("tier_rank >= 1")
            elif t_up == "ANOMALIES":
                where.append("alert_tier IN ('ANOMALY_CONFIRMED', 'ANOMALY_CANDIDATE')")
            elif t_up == "OOD":
                where.append("(alert_tier = 'OOD_NOVELTY' OR ood_flag = 1)")
            elif t_up == "ERUPTIVE":
                where.append("(alert_tier = 'ERUPTIVE_OUTBURST' OR latest_label = 'Eruptive')")
            elif t_up == "PERIODIC":
                where.append("latest_label = 'PeriodicVar'")
            elif t_up == "LPV":
                where.append("latest_label = 'LongPeriodVar'")
            elif t_up == "VARIABLES":
                where.append("latest_label IN ('PeriodicVar', 'LongPeriodVar', 'Eruptive')")
            else:
                where.append("alert_tier = ?")
                params.append(t_up)

        if label and label.upper() != "ALL":
            where.append("latest_label = ?")
            params.append(label)

        if vetting and vetting.upper() != "ALL":
            v_up = vetting.upper()
            if v_up == "UNVETTED":
                where.append("(human_disposition = '' OR human_disposition IS NULL)")
            elif v_up == "VETTED":
                where.append("human_disposition != ''")
            else:
                where.append("human_disposition = ?")
                params.append(v_up)

        if search:
            pat = f"%{search.strip()}%"
            where.append("(oid LIKE ? OR name LIKE ? OR field LIKE ? OR xmatch_summary LIKE ?)")
            params.extend([pat, pat, pat, pat])

        cone_filter = (ra_deg is not None and dec_deg is not None and radius_deg is not None)
        if cone_filter:
            r_deg = max(float(radius_deg), 1e-5)
            d0 = float(dec_deg)
            ra_norm = float(ra_deg) % 360.0
            dec_lo = max(-90.0, d0 - r_deg)
            dec_hi = min(90.0, d0 + r_deg)
            where.append("dec_deg BETWEEN ? AND ?")
            params.extend([dec_lo, dec_hi])
            if dec_lo > -90.0 and dec_hi < 90.0 and r_deg < 90.0:
                cos_d = math.cos(math.radians(d0))
                ratio = math.sin(math.radians(r_deg)) / max(1e-12, cos_d)
                if ratio < 1.0:
                    dra = math.degrees(math.asin(ratio)) + 1e-5
                    ra_lo = ra_norm - dra
                    ra_hi = ra_norm + dra
                    if ra_lo >= 0.0 and ra_hi <= 360.0:
                        where.append("ra_deg BETWEEN ? AND ?")
                        params.extend([ra_lo, ra_hi])
                    else:
                        where.append("(ra_deg >= ? OR ra_deg <= ?)")
                        params.extend([ra_lo % 360.0, ra_hi % 360.0])

        order_map = {
            "priority": "tier_rank DESC, p_nonpspl DESC, p_micro DESC",
            "n_obs": "ndet DESC, p_nonpspl DESC",
            "p_nonpspl": "p_nonpspl DESC, p_micro DESC",
            "p_micro": "p_micro DESC, p_nonpspl DESC",
            "delta_p": "delta_p_nonpspl DESC, p_nonpspl DESC",
            "persistence": "persistence_nonpspl DESC, p_nonpspl DESC",
            "ood": "ood_flag DESC, energy_score DESC",
            "latest": "last_mjd DESC, p_nonpspl DESC",
        }
        order_sql = order_map.get(sort, order_map["priority"])
        where_sql = " AND ".join(where)

        conn = self._get_read_conn()
        def _exec():
            if cone_filter:
                rows = conn.execute(
                    f"SELECT * FROM events WHERE {where_sql} ORDER BY {order_sql} LIMIT 25000", params
                ).fetchall()
                matched = []
                for r in rows:
                    sep = angular_sep_deg(float(ra_deg), float(dec_deg), r["ra_deg"], r["dec_deg"])
                    if sep <= float(radius_deg):
                        d = self._row_to_event(r)
                        d["sep_arcsec"] = round(sep * 3600.0, 2)
                        matched.append(d)
                return matched[offset:offset + limit], len(matched)

            total = int(conn.execute(f"SELECT COUNT(*) FROM events WHERE {where_sql}", params).fetchone()[0])
            rows = conn.execute(
                f"SELECT * FROM events WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                params + [int(limit), int(offset)],
            ).fetchall()
            return [self._row_to_event(r) for r in rows], total

        if self._is_memory:
            with self._lock:
                return _exec()
        return _exec()

    def get_event(self, oid: str) -> Optional[Dict[str, Any]]:
        conn = self._get_read_conn()
        if self._is_memory:
            with self._lock:
                row = conn.execute("SELECT * FROM events WHERE oid = ?", (oid,)).fetchone()
        else:
            row = conn.execute("SELECT * FROM events WHERE oid = ?", (oid,)).fetchone()
        return None if row is None else self._row_to_event(row)

    def get_prob_history(self, oid: str) -> List[Dict[str, Any]]:
        conn = self._get_read_conn()
        if self._is_memory:
            with self._lock:
                rows = conn.execute("SELECT * FROM prob_history WHERE oid = ? ORDER BY day ASC", (oid,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM prob_history WHERE oid = ? ORDER BY day ASC", (oid,)).fetchall()
        return [dict(r) for r in rows]

    def get_lightcurve(self, oid: str, max_points_per_band: Optional[int] = None) -> Dict[str, List[Dict[str, Any]]]:
        """Return multi-band photometry from ``lc_blobs``, or reconstruct from ``bin_state``."""
        conn = self._get_read_conn()
        def _fetch():
            ev_r = conn.execute("SELECT t_start_bjd, m_base_ref FROM events WHERE oid = ?", (oid,)).fetchone()
            lc_r = conn.execute("SELECT lc_blob FROM lc_blobs WHERE oid = ?", (oid,)).fetchone()
            bin_r = None if lc_r is not None else conn.execute(
                "SELECT state_blob FROM bin_state WHERE oid = ?", (oid,)
            ).fetchone()
            return ev_r, lc_r, bin_r

        if self._is_memory:
            with self._lock:
                ev_r, lc_r, bin_r = _fetch()
        else:
            ev_r, lc_r, bin_r = _fetch()

        out: Dict[str, List[Dict[str, Any]]] = {"F146": [], "F087": [], "F213": []}
        if ev_r is None:
            return out
        t_start_mjd = float(ev_r["t_start_bjd"]) - 2400000.5

        if lc_r is not None:
            arrs = unpack_lc_blob_arrays(bytes(lc_r["lc_blob"]))
            for b, (rel, mag, err) in arrs.items():
                if max_points_per_band and rel.size > max_points_per_band:
                    rel, mag, err = _decimate_band_arrays(rel, mag, err, cap=max_points_per_band)
                out[b] = [
                    {
                        "mjd": round(t_start_mjd + float(r_v), 6),
                        "mag": round(float(m_v), 4),
                        "mag_err": None if not np.isfinite(e_v) else round(float(e_v), 4),
                    }
                    for r_v, m_v, e_v in zip(rel.tolist(), mag.tolist(), err.tolist())
                ]
            return out

        # Zero-extra-storage fallback: reconstruct plotting curve from IncrementalEventBins
        if bin_r is not None:
            inc = IncrementalEventBins.from_bytes(bytes(bin_r["state_blob"]))
            for b in _BAND_ORDER:
                nbins = BAND_BINS[b]
                bin_w = WINDOW_DAYS / nbins
                feat = inc.feat[b]
                valid = np.where(np.isfinite(feat[:, 0]))[0]
                pts = []
                for bi in valid.tolist():
                    day_c = (bi + 0.5) * bin_w
                    mag_c = inc.m_base_ref + float(feat[bi, 0])
                    spread = 0.5 * abs(float(feat[bi, 2]) - float(feat[bi, 1]))
                    pts.append({
                        "mjd": round(t_start_mjd + day_c, 6),
                        "mag": round(mag_c, 4),
                        "mag_err": round(max(spread, 0.005), 4),
                    })
                out[b] = pts
        return out

    # -- catalog cross-matches ------------------------------------------------------------
    def save_catalog_matches(self, oid: str, matches: Sequence[Dict[str, Any]], summary: str) -> None:
        now = utc_now_iso()
        with self.transaction() as conn:
            for m in matches:
                conn.execute(
                    """
                    INSERT INTO catalog_matches(
                        oid, catalog, matched, match_name, otype, sep_arcsec,
                        period_days, mag_g, bp_rp, parallax_mas, pmra, pmdec,
                        status, raw_json, queried_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(oid, catalog) DO UPDATE SET
                        matched=excluded.matched, match_name=excluded.match_name,
                        otype=excluded.otype, sep_arcsec=excluded.sep_arcsec,
                        period_days=excluded.period_days, mag_g=excluded.mag_g,
                        bp_rp=excluded.bp_rp, parallax_mas=excluded.parallax_mas,
                        pmra=excluded.pmra, pmdec=excluded.pmdec,
                        status=excluded.status, raw_json=excluded.raw_json,
                        queried_utc=excluded.queried_utc
                    """,
                    (
                        oid, m["catalog"], 1 if m.get("matched") else 0,
                        m.get("match_name"), m.get("otype"), m.get("sep_arcsec"),
                        m.get("period_days"), m.get("mag_g"), m.get("bp_rp"),
                        m.get("parallax_mas"), m.get("pmra"), m.get("pmdec"),
                        m.get("status", "ok"), json.dumps(m.get("raw", {})), now,
                    ),
                )
            conn.execute("UPDATE events SET xmatch_summary = ? WHERE oid = ?", (summary, oid))

    def get_catalog_matches(self, oid: str) -> List[Dict[str, Any]]:
        conn = self._get_read_conn()
        if self._is_memory:
            with self._lock:
                rows = conn.execute("SELECT * FROM catalog_matches WHERE oid = ? ORDER BY catalog ASC", (oid,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM catalog_matches WHERE oid = ? ORDER BY catalog ASC", (oid,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["matched"] = bool(d["matched"])
            d["raw"] = json.loads(d.pop("raw_json", "{}") or "{}")
            out.append(d)
        return out

    # -- collaborator vetting records -----------------------------------------------------
    def add_vetting_record(
        self,
        oid: str,
        reviewer: str,
        disposition: str,
        note: str,
        weights_sha256: str,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as conn:
            ev = conn.execute(
                "SELECT p_nonpspl, p_micro, latest_label FROM events WHERE oid = ?", (oid,)
            ).fetchone()
            if ev is None:
                raise KeyError(oid)
            cur = conn.execute(
                """
                INSERT INTO vetting_records(
                    oid, reviewer, disposition, note,
                    p_nonpspl_at_vet, p_micro_at_vet, label_at_vet, weights_sha256, created_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (oid, reviewer, disposition, note, ev["p_nonpspl"], ev["p_micro"], ev["latest_label"], weights_sha256, now),
            )
            conn.execute(
                "UPDATE events SET human_disposition = ?, vetting_count = vetting_count + 1 WHERE oid = ?",
                (disposition, oid),
            )
            vet_id = cur.lastrowid
        return {
            "vet_id": vet_id, "oid": oid, "reviewer": reviewer, "disposition": disposition,
            "note": note, "created_utc": now,
        }

    def get_vetting_records(self, oid: Optional[str] = None, limit: int = 500) -> List[Dict[str, Any]]:
        conn = self._get_read_conn()
        def _q():
            if oid is not None:
                return conn.execute(
                    "SELECT * FROM vetting_records WHERE oid = ? ORDER BY created_utc DESC LIMIT ?",
                    (oid, limit),
                ).fetchall()
            return conn.execute(
                """
                SELECT v.*, e.ra_deg, e.dec_deg, e.field, e.m_base_ref, e.alert_tier
                FROM vetting_records v
                JOIN events e ON v.oid = e.oid
                ORDER BY v.created_utc DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()

        if self._is_memory:
            with self._lock:
                rows = _q()
        else:
            rows = _q()
        return [dict(r) for r in rows]

    # -- cached skymap & summary counts ---------------------------------------------------
    def get_skymap(self, max_stars: int = 3000) -> Dict[str, Any]:
        """Bounded skymap payload: individual active/alerted stars + 2D background density grid."""
        req_max = max(1, min(int(max_stars), 10_000))
        cache_cap = max(req_max, 3000)
        key = (str(self.get_meta("last_ingest_utc", "")), cache_cap)
        with self._lock:
            if self._skymap_cache is not None and self._skymap_cache_key == key:
                cached = self._skymap_cache
                return {
                    "total": cached["total"],
                    "stars": cached["stars"][:req_max],
                    "background_grid": cached["background_grid"],
                }

        conn = self._get_read_conn()
        def _q():
            total = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            if total <= cache_cap:
                rows = conn.execute(
                    "SELECT oid, name, ra_deg, dec_deg, galactic_l, galactic_b, field, "
                    "latest_label, p_nonpspl, p_micro, alert_tier, tier_rank, ndet, ood_flag "
                    "FROM events ORDER BY tier_rank ASC, p_nonpspl ASC"
                ).fetchall()
                return [dict(r) for r in rows], [], total
            rows = conn.execute(
                "SELECT oid, name, ra_deg, dec_deg, galactic_l, galactic_b, field, "
                "latest_label, p_nonpspl, p_micro, alert_tier, tier_rank, ndet, ood_flag "
                "FROM events ORDER BY tier_rank DESC, p_nonpspl DESC LIMIT ?",
                (cache_cap,),
            ).fetchall()
            grid_rows = conn.execute(
                "SELECT ROUND(ra_deg, 2) AS ra_bin, ROUND(dec_deg, 2) AS dec_bin, COUNT(*) AS n "
                "FROM events WHERE tier_rank = 0 GROUP BY ra_bin, dec_bin"
            ).fetchall()
            return [dict(r) for r in rows], [dict(g) for g in grid_rows], total

        if self._is_memory:
            with self._lock:
                stars, bg_grid, total = _q()
        else:
            stars, bg_grid, total = _q()

        payload = {"total": total, "stars": stars, "background_grid": bg_grid}
        with self._lock:
            self._skymap_cache_key = key
            self._skymap_cache = payload
        return {"total": total, "stars": stars[:req_max], "background_grid": bg_grid}

    def get_summary_counts(self) -> Dict[str, Any]:
        key = str(self.get_meta("last_ingest_utc", ""))
        with self._lock:
            if self._summary_cache is not None and self._summary_cache_key == key:
                return self._summary_cache

        conn = self._get_read_conn()
        def _q():
            counts = conn.execute("""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN alert_tier = 'ANOMALY_CONFIRMED' THEN 1 ELSE 0 END) AS anomaly_confirmed,
                    SUM(CASE WHEN alert_tier = 'ANOMALY_CANDIDATE' THEN 1 ELSE 0 END) AS anomaly_candidate,
                    SUM(CASE WHEN alert_tier = 'OOD_NOVELTY' OR ood_flag = 1 THEN 1 ELSE 0 END) AS ood_novelty,
                    SUM(CASE WHEN alert_tier = 'ERUPTIVE_OUTBURST' OR latest_label = 'Eruptive' THEN 1 ELSE 0 END) AS eruptive_outburst,
                    SUM(CASE WHEN alert_tier = 'MICROLENSING' THEN 1 ELSE 0 END) AS microlensing,
                    SUM(CASE WHEN alert_tier = 'VARIABLE_ACTIVE' THEN 1 ELSE 0 END) AS variable_active,
                    SUM(CASE WHEN alert_tier = 'WATCH' THEN 1 ELSE 0 END) AS watch,
                    SUM(CASE WHEN delta_p_nonpspl >= 0.10 THEN 1 ELSE 0 END) AS rising_anomaly,
                    SUM(CASE WHEN latest_label = 'NonPSPL' THEN 1 ELSE 0 END) AS label_nonpspl,
                    SUM(CASE WHEN latest_label = 'PSPL' THEN 1 ELSE 0 END) AS label_pspl,
                    SUM(CASE WHEN latest_label = 'PeriodicVar' THEN 1 ELSE 0 END) AS periodic_var,
                    SUM(CASE WHEN latest_label = 'LongPeriodVar' THEN 1 ELSE 0 END) AS long_period_var,
                    SUM(CASE WHEN latest_label = 'Eruptive' THEN 1 ELSE 0 END) AS eruptive,
                    SUM(CASE WHEN latest_label = 'Flat' THEN 1 ELSE 0 END) AS label_flat,
                    SUM(CASE WHEN latest_label IN ('PeriodicVar', 'LongPeriodVar', 'Eruptive') THEN 1 ELSE 0 END) AS variables,
                    SUM(CASE WHEN human_disposition != '' THEN 1 ELSE 0 END) AS vetted
                FROM events
            """).fetchone()
            runs = conn.execute("SELECT * FROM ingest_runs ORDER BY run_id DESC LIMIT 12").fetchall()
            return counts, runs

        if self._is_memory:
            with self._lock:
                counts, runs = _q()
        else:
            counts, runs = _q()

        res = {
            "counts": {k: int(counts[k] or 0) for k in counts.keys()},
            "recent_runs": [dict(r) for r in runs],
        }
        with self._lock:
            self._summary_cache_key = key
            self._summary_cache = res
        return res

    def upsert_roman_v2_score(self, oid: str, res: Dict[str, Any]) -> None:
        """Persist 10-class ROTAC-2025 BinML v2.2 sidecar score for an existing Roman event."""
        now = utc_now_iso()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO roman_v2_scores (
                    oid, model_version, top_class_v2, top_prob_v2,
                    probs_v2_json, conformal_set_95_json,
                    mahalanobis_distance, is_ood_95, is_ood_99, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(oid) DO UPDATE SET
                    model_version=excluded.model_version,
                    top_class_v2=excluded.top_class_v2,
                    top_prob_v2=excluded.top_prob_v2,
                    probs_v2_json=excluded.probs_v2_json,
                    conformal_set_95_json=excluded.conformal_set_95_json,
                    mahalanobis_distance=excluded.mahalanobis_distance,
                    is_ood_95=excluded.is_ood_95,
                    is_ood_99=excluded.is_ood_99,
                    updated_utc=excluded.updated_utc
                """,
                (
                    str(oid),
                    str(res.get("model_version") or "binml-roman-v2.2"),
                    str(res["top_class_v2"]),
                    float(res["top_prob_v2"]),
                    json.dumps(res["probabilities_v2"]),
                    json.dumps(res.get("conformal_set_95") or []),
                    float(res.get("mahalanobis_distance") or 0.0),
                    int(bool(res.get("is_ood_95", False))),
                    int(bool(res.get("is_ood_99", False))),
                    now,
                ),
            )

    def get_roman_v2_score(self, oid: str) -> Optional[Dict[str, Any]]:
        """Fetch persisted BinML v2.2 10-class sidecar score for a Roman event if present."""
        def _q():
            return self._get_read_conn().execute(
                "SELECT * FROM roman_v2_scores WHERE oid = ?",
                (str(oid),),
            ).fetchone()

        if self._is_memory:
            with self._lock:
                row = _q()
        else:
            row = _q()
        if row is None:
            return None
        return {
            "oid": row["oid"],
            "model_version": row["model_version"],
            "top_class_v2": row["top_class_v2"],
            "top_prob_v2": row["top_prob_v2"],
            "probabilities_v2": json.loads(row["probs_v2_json"]),
            "conformal_set_95": json.loads(row["conformal_set_95_json"]),
            "mahalanobis_distance": row["mahalanobis_distance"],
            "is_ood_95": bool(row["is_ood_95"]),
            "is_ood_99": bool(row["is_ood_99"]),
            "updated_utc": row["updated_utc"],
        }

    def check_health(self) -> Dict[str, Any]:
        try:
            conn = self._get_read_conn()
            if self._is_memory:
                with self._lock:
                    n = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
                return {"db_ok": True, "n_events": n, "db_bytes": 0, "wal_bytes": 0}
            n = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
            db_b = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
            wal_p = self.db_path + "-wal"
            wal_b = os.path.getsize(wal_p) if os.path.exists(wal_p) else 0
            return {"db_ok": True, "n_events": n, "db_bytes": db_b, "wal_bytes": wal_b}
        except Exception:
            return {"db_ok": False, "n_events": 0, "db_bytes": 0, "wal_bytes": 0}

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        d["ood_flag"] = bool(d.get("ood_flag", 0))
        return d
