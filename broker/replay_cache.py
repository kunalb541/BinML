"""Store complete catalog-free Rubin probability plots beside the replay queue."""
from __future__ import annotations

from contextlib import nullcontext
from contextvars import ContextVar
import hashlib
import json
import logging
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import zlib

from .replay_queue import ReplayQueue, _RESERVE

log = logging.getLogger(__name__)
warming = ContextVar("warming", default=False)
_MAX_RAW = 4 * 1024 * 1024
_MAX_STORED = 1024 * 1024
_ID = re.compile(r"[A-Za-z0-9_:-][A-Za-z0-9_.:-]{0,63}")


def scorer_key(scorer, threads):
    """Invalidate derived points when the loaded model, scorer or input processing changes."""
    import numpy
    import onnxruntime
    from pipeline.lsst import classes_lsst, classes_lsst_v2, features_lsst, features_lsst_v2, metrics_lsst
    from pipeline.v2 import calibrate
    from . import lsst_api, lsst_scorer, tns_match

    runtime = (platform.machine(), numpy.__version__, onnxruntime.__version__, threads, scorer.info())
    digest = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode())
    inputs = [Path(module.__file__) for module in (lsst_api, lsst_scorer, tns_match, classes_lsst,
              classes_lsst_v2, features_lsst, features_lsst_v2, metrics_lsst, calibrate)]
    inputs += sorted(p for p in scorer.bundle_dir.iterdir() if p.suffix in (".onnx", ".json"))
    for path in inputs:
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(262144), b""):
                digest.update(chunk)
    return digest.hexdigest()


class ReplayArchive(ReplayQueue):
    """Only complete, revision-matched, catalog-free curves can cross process boundaries."""

    @staticmethod
    def _complete(data, oid, revision, times):
        pts = data["points"]
        return (data["dia_object_id"] == oid and data["revision"] == revision
                and data["page"] == 0 and data["next_page"] is None
                and (len(pts) <= 72 or data["through_page"] >= 1)
                and data["total_epochs"] == len(pts) == len(times) > 0
                and data["tns_report"] is None and data["timeline_deferred"] is True
                and all(p["epoch"] == i and p["mjd"] == times[i] and isinstance(p["probs"], dict)
                        and (not i or p["mjd"] > times[i - 1]) for i, p in enumerate(pts)))

    def load(self, oid, revision, times, scope, defer_timeline=True):
        if not _ID.fullmatch(oid) or ".." in oid:
            return None
        try:
            with self.lock:
                row = self.db.execute("SELECT data FROM plots WHERE oid=? AND model=? AND revision=?",
                                      (oid, self.model, revision)).fetchone()
            if row is None:
                return None
            decoder = zlib.decompressobj()
            raw = decoder.decompress(row[0], _MAX_RAW + 1)
            if len(raw) > _MAX_RAW or not decoder.eof:
                raise ValueError("Invalid plot")
            data = json.loads(raw)
            archived_times = [p["mjd"] for p in data["points"]]
            if not self._complete(data, oid, revision, archived_times):
                raise ValueError("Invalid epoch sequence")
            if len(times) != len(archived_times) or any(a != b for a, b in zip(times, archived_times)):
                return None
            if not defer_timeline:
                data.pop("timeline_deferred")
            data["replay_scope"] = scope
            return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        except sqlite3.Error:
            log.warning("Could not read replay archive", exc_info=True)
        except (zlib.error, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            # A bad record must not permanently claim completion or take the chart down.
            try:
                with self.lock, self.db:
                    removed = self.db.execute(
                        "DELETE FROM plots WHERE oid=? AND model=? AND revision=? AND data=?",
                        (oid, self.model, revision, row[0]))
                    if removed.rowcount:
                        self.db.execute("UPDATE jobs SET state='pending', epochs=0, revision=NULL "
                                        "WHERE oid=? AND revision=? AND state='ready'", (oid, revision))
            except sqlite3.Error:
                log.warning("Could not invalidate damaged replay", exc_info=True)
        return None

    def save(self, data, times):
        oid = data["dia_object_id"]
        if not _ID.fullmatch(oid) or ".." in oid or not self._complete(data, oid, data["revision"], times):
            return False
        record = dict(data)
        record.pop("replay_scope", None)
        raw = json.dumps(record, separators=(",", ":"), allow_nan=False).encode()
        if len(raw) > _MAX_RAW:
            return False
        payload = zlib.compress(raw, level=2)
        try:
            if len(payload) > _MAX_STORED or shutil.disk_usage(self.directory).free < _RESERVE:
                return False
            with self.lock, (nullcontext() if self.db.in_transaction else self.db):
                self.db.execute("INSERT OR REPLACE INTO plots VALUES(?,?,?,?)",
                                (oid, self.model, data["revision"], payload))
            return True
        except (OSError, sqlite3.Error):
            log.warning("Unable to store a Rubin replay", exc_info=True)
            return False
