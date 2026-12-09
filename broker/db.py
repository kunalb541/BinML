"""SQLite (WAL) persistence layer for the BinML Roman Microlensing Broker.

Stores:
  - ``meta_state``: broker provenance, season state, model SHA-256, alert policy
  - ``events``: current per-star coordinates, baseline, probabilities, deltas, persistence, tier
  - ``bin_state``: compact zlib-compressed ``IncrementalEventBins`` blobs (~3-12 KB/star)
  - ``prob_history``: streaming 6-class probability evolution at every 2-day update
  - ``lightcurve_points``: multi-band photometry for instant dashboard plotting & API export
  - ``catalog_matches``: cached SIMBAD / AAVSO VSX / Gaia DR3 cross-matches (queried once/star)
  - ``ingest_runs``: telemetry audit log of every ingest/scoring cycle
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    oid                  TEXT PRIMARY KEY,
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
    alert_tier           TEXT DEFAULT 'NONE',
    tier_rank            INTEGER DEFAULT 0,
    tags_json            TEXT DEFAULT '[]',
    sim_truth            TEXT,
    xmatch_summary       TEXT DEFAULT 'UNMATCHED',
    updated_utc          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_nonpspl   ON events (p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_micro     ON events (p_micro DESC);
CREATE INDEX IF NOT EXISTS idx_events_tier      ON events (tier_rank DESC, p_nonpspl DESC);
CREATE INDEX IF NOT EXISTS idx_events_coords    ON events (ra_deg, dec_deg);
CREATE INDEX IF NOT EXISTS idx_events_delta     ON events (delta_p_nonpspl DESC);

CREATE TABLE IF NOT EXISTS bin_state (
    oid         TEXT PRIMARY KEY REFERENCES events(oid) ON DELETE CASCADE,
    state_blob  BLOB NOT NULL,
    updated_utc TEXT NOT NULL
);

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
);

CREATE INDEX IF NOT EXISTS idx_prob_history_oid ON prob_history (oid, day ASC);

CREATE TABLE IF NOT EXISTS lightcurve_points (
    oid     TEXT NOT NULL REFERENCES events(oid) ON DELETE CASCADE,
    band    TEXT NOT NULL,
    mjd     REAL NOT NULL,
    mag     REAL NOT NULL,
    mag_err REAL,
    PRIMARY KEY (oid, band, mjd)
);

CREATE INDEX IF NOT EXISTS idx_lc_oid_band ON lightcurve_points (oid, band, mjd ASC);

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
);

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
        l_deg -= 360.0  # Galactic Bulge convention: l in [-180, +180]
    return l_deg, math.degrees(b)


class BrokerDB:
    """Thread-safe SQLite (WAL) store for Roman broker state & query endpoints."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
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
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta_state WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    def get_all_meta(self) -> Dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM meta_state").fetchall()
        return {r["key"]: json.loads(r["value"]) for r in rows}

    def reset_season_data(self) -> None:
        """Atomically clear all event / bin / history / run rows while keeping schema intact."""
        with self.transaction() as conn:
            for tbl in (
                "catalog_matches",
                "lightcurve_points",
                "prob_history",
                "bin_state",
                "events",
                "ingest_runs",
            ):
                conn.execute(f"DELETE FROM {tbl}")

    # -- bin_state & event look-ups -------------------------------------------------------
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
                    f"p_nonpspl, p_micro, persistence_nonpspl, persistence_micro, xmatch_summary "
                    f"FROM events WHERE oid IN ({q})",
                    chunk,
                ).fetchall()
                for r in rows:
                    out[r["oid"]] = dict(r)
        return out

    # -- batch persistence ----------------------------------------------------------------
    def commit_ingest_batch(
        self,
        event_rows: Sequence[Tuple[Any, ...]],
        bin_rows: Sequence[Tuple[str, bytes, str]],
        prob_rows: Sequence[Tuple[Any, ...]],
        lc_rows: Sequence[Tuple[Any, ...]],
        run_row: Tuple[Any, ...],
        meta_updates: Dict[str, Any],
    ) -> None:
        with self.transaction() as conn:
            if event_rows:
                conn.executemany(
                    """
                    INSERT INTO events (
                        oid, name, ra_deg, dec_deg, galactic_l, galactic_b, field,
                        m_base_ref, baseline_source, t_start_bjd, first_mjd, last_mjd,
                        ndet, n_f146, n_f087, n_f213, latest_label,
                        p_flat, p_pspl, p_nonpspl, p_periodic, p_lpv, p_eruptive, p_micro,
                        delta_p_nonpspl, delta_p_micro, persistence_nonpspl, persistence_micro,
                        alert_tier, tier_rank, tags_json, sim_truth, xmatch_summary, updated_utc
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    ON CONFLICT(oid) DO UPDATE SET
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
            if lc_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO lightcurve_points(oid, band, mjd, mag, mag_err) "
                    "VALUES (?, ?, ?, ?, ?)",
                    lc_rows,
                )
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

    # -- query API ------------------------------------------------------------------------
    def query_alerts(
        self,
        tier: Optional[str] = None,
        label: Optional[str] = None,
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
            # Exact spherical tangent RA half-width; omit RA prefilter near poles or huge cones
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
            "p_nonpspl": "p_nonpspl DESC, p_micro DESC",
            "p_micro": "p_micro DESC, p_nonpspl DESC",
            "delta_p": "delta_p_nonpspl DESC, p_nonpspl DESC",
            "persistence": "persistence_nonpspl DESC, p_nonpspl DESC",
            "latest": "last_mjd DESC, p_nonpspl DESC",
        }
        order_sql = order_map.get(sort, order_map["priority"])
        where_sql = " AND ".join(where)

        with self._lock:
            if cone_filter:
                # Exact great-circle post-filter after bounding box
                rows = self._conn.execute(
                    f"SELECT * FROM events WHERE {where_sql} ORDER BY {order_sql}", params
                ).fetchall()
                matched = []
                for r in rows:
                    sep = angular_sep_deg(float(ra_deg), float(dec_deg), r["ra_deg"], r["dec_deg"])
                    if sep <= float(radius_deg):
                        d = self._row_to_event(r)
                        d["sep_arcsec"] = round(sep * 3600.0, 2)
                        matched.append(d)
                total = len(matched)
                return matched[offset:offset + limit], total

            total = int(
                self._conn.execute(f"SELECT COUNT(*) FROM events WHERE {where_sql}", params).fetchone()[0]
            )
            rows = self._conn.execute(
                f"SELECT * FROM events WHERE {where_sql} ORDER BY {order_sql} LIMIT ? OFFSET ?",
                params + [int(limit), int(offset)],
            ).fetchall()
            return [self._row_to_event(r) for r in rows], total

    def get_event(self, oid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM events WHERE oid = ?", (oid,)).fetchone()
        return None if row is None else self._row_to_event(row)

    def get_prob_history(self, oid: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM prob_history WHERE oid = ? ORDER BY day ASC", (oid,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_lightcurve(self, oid: str, max_points_per_band: Optional[int] = None) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {"F146": [], "F087": [], "F213": []}
        with self._lock:
            rows = self._conn.execute(
                "SELECT band, mjd, mag, mag_err FROM lightcurve_points WHERE oid = ? ORDER BY mjd ASC",
                (oid,),
            ).fetchall()
        for r in rows:
            b = r["band"]
            if b not in out:
                out[b] = []
            out[b].append({
                "mjd": float(r["mjd"]),
                "mag": float(r["mag"]),
                "mag_err": None if r["mag_err"] is None else float(r["mag_err"]),
            })
        if max_points_per_band:
            for b, pts in out.items():
                if len(pts) > max_points_per_band:
                    # Peak-preserving stride decimation (keep brightest + uniform stride)
                    step = max(1, math.ceil(len(pts) / max_points_per_band))
                    kept_idx = set(range(0, len(pts), step))
                    kept_idx.add(len(pts) - 1)
                    # Always preserve the 25 brightest epochs (caustic spikes!)
                    brightest = sorted(range(len(pts)), key=lambda i: pts[i]["mag"])[:25]
                    kept_idx.update(brightest)
                    out[b] = [pts[i] for i in sorted(kept_idx)]
        return out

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
                        oid,
                        m["catalog"],
                        1 if m.get("matched") else 0,
                        m.get("match_name"),
                        m.get("otype"),
                        m.get("sep_arcsec"),
                        m.get("period_days"),
                        m.get("mag_g"),
                        m.get("bp_rp"),
                        m.get("parallax_mas"),
                        m.get("pmra"),
                        m.get("pmdec"),
                        m.get("status", "ok"),
                        json.dumps(m.get("raw", {})),
                        now,
                    ),
                )
            conn.execute("UPDATE events SET xmatch_summary = ? WHERE oid = ?", (summary, oid))

    def get_catalog_matches(self, oid: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM catalog_matches WHERE oid = ? ORDER BY catalog ASC", (oid,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["matched"] = bool(d["matched"])
            d["raw"] = json.loads(d.pop("raw_json", "{}") or "{}")
            out.append(d)
        return out

    def get_skymap(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT oid, name, ra_deg, dec_deg, galactic_l, galactic_b, field, "
                "latest_label, p_nonpspl, p_micro, alert_tier, tier_rank, ndet "
                "FROM events ORDER BY tier_rank ASC, p_nonpspl ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_summary_counts(self) -> Dict[str, Any]:
        with self._lock:
            counts = self._conn.execute("""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN alert_tier = 'ANOMALY_CONFIRMED' THEN 1 ELSE 0 END) AS anomaly_confirmed,
                    SUM(CASE WHEN alert_tier = 'ANOMALY_CANDIDATE' THEN 1 ELSE 0 END) AS anomaly_candidate,
                    SUM(CASE WHEN alert_tier = 'ERUPTIVE_OUTBURST' THEN 1 ELSE 0 END) AS eruptive_outburst,
                    SUM(CASE WHEN alert_tier = 'MICROLENSING' THEN 1 ELSE 0 END) AS microlensing,
                    SUM(CASE WHEN alert_tier = 'VARIABLE_ACTIVE' THEN 1 ELSE 0 END) AS variable_active,
                    SUM(CASE WHEN alert_tier = 'WATCH' THEN 1 ELSE 0 END) AS watch,
                    SUM(CASE WHEN delta_p_nonpspl >= 0.10 THEN 1 ELSE 0 END) AS rising_anomaly,
                    SUM(CASE WHEN latest_label = 'PeriodicVar' THEN 1 ELSE 0 END) AS periodic_var,
                    SUM(CASE WHEN latest_label = 'LongPeriodVar' THEN 1 ELSE 0 END) AS long_period_var,
                    SUM(CASE WHEN latest_label = 'Eruptive' THEN 1 ELSE 0 END) AS eruptive,
                    SUM(CASE WHEN latest_label IN ('PeriodicVar', 'LongPeriodVar', 'Eruptive') THEN 1 ELSE 0 END) AS variables
                FROM events
            """).fetchone()
            runs = self._conn.execute(
                "SELECT * FROM ingest_runs ORDER BY run_id DESC LIMIT 12"
            ).fetchall()
        return {
            "counts": {k: int(counts[k] or 0) for k in counts.keys()},
            "recent_runs": [dict(r) for r in runs],
        }

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        return d
