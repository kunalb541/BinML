"""Small on-disk cache and single-consumer warmer for public Rubin probability charts."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import re
import tempfile
import time
import zlib

log = logging.getLogger(__name__)
warming = ContextVar("warming", default=False)
_MAX_RAW = 4 * 1024 * 1024
_MAX_STORED = 1024 * 1024
_MAX_FILES = 128
_TTL = 14 * 86400
_ID = re.compile(r"[0-9]{1,24}")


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


class ReplayArchive:
    """Only complete, revision-matched, catalog-free curves can cross process boundaries."""

    def __init__(self, directory, model):
        self.directory = Path(directory) / "rubin-replay-v1"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.model = model

    @staticmethod
    def _complete(data, oid, revision, times):
        pts = data["points"]
        return (data["dia_object_id"] == oid and data["revision"] == revision
                and data["page"] == 0 and data["next_page"] is None and data["through_page"] >= 1
                and data["total_epochs"] == len(pts) == len(times) > 120
                and data["tns_report"] is None and data["timeline_deferred"] is True
                and all(p["epoch"] == i and p["mjd"] == times[i] and isinstance(p["probs"], dict)
                        for i, p in enumerate(pts)))

    def _paths(self):
        return sorted((p.stat().st_mtime, p) for p in self.directory.glob("*.json.gz")
                      if _ID.fullmatch(p.name[:-8]))

    def recent(self, limit):
        return [p.name[:-8] for _, p in reversed(self._paths()[-limit:])]

    def load(self, oid, revision, times, scope, defer_timeline=True):
        if not _ID.fullmatch(oid):
            return None
        path = self.directory / (oid + ".json.gz")
        try:
            stat = path.stat()
            if stat.st_size > _MAX_STORED or time.time() - stat.st_mtime >= _TTL:
                return None
            with gzip.open(path, "rb") as stream:
                raw = stream.read(_MAX_RAW + 1)
            if len(raw) > _MAX_RAW:
                return None
            data = json.loads(raw)
            if data.pop("model") != self.model or not self._complete(data, oid, revision, times):
                return None
            if not defer_timeline:
                data.pop("timeline_deferred")
            data["replay_scope"] = scope
            return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return None

    def save(self, data, times):
        oid = data["dia_object_id"]
        if not _ID.fullmatch(oid) or not self._complete(data, oid, data["revision"], times):
            return False
        record = dict(data, model=self.model)
        record.pop("replay_scope", None)
        raw = json.dumps(record, separators=(",", ":"), allow_nan=False).encode()
        if len(raw) > _MAX_RAW:
            return False
        payload = gzip.compress(raw, compresslevel=2)
        if len(payload) > _MAX_STORED:
            return False
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                try:
                    tmp.write(payload)
                    tmp.close()
                    os.replace(tmp.name, self.directory / (oid + ".json.gz"))
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
            for mtime, path in self._paths()[:-_MAX_FILES]:
                if path.stat().st_mtime == mtime:
                    path.unlink(missing_ok=True)
            return True
        except OSError:
            log.warning("Unable to store a Rubin replay", exc_info=True)
            return False


async def prepare_curve(oid, fetch, pause=10):
    """Use the exact dashboard paging contract, with no remote catalog requests."""
    page, revision = 0, None
    for _ in range(128):
        part = await fetch(oid, page, revision)
        if part.get("total_epochs", 0) > 4096:
            raise ValueError("History exceeds scheduled preparation limit")
        if not part.get("points"):
            return 0
        if (part["dia_object_id"] != oid or part["page"] != page or
                (revision is not None and revision != part["revision"])):
            raise ValueError("Replay changed during preparation")
        revision = part["revision"]
        if part["next_page"] is None:
            return part["total_epochs"]
        if part["next_page"] <= page:
            raise ValueError("Non-advancing replay cursor")
        page = part["next_page"]
        await asyncio.sleep(pause)
    raise ValueError("Exceeded warm replay budget")


async def warm_loop(targets, fetch):
    """One curve at a time. Refresh priorities every five minutes or after a long chart."""
    warming.set(True)
    await asyncio.sleep(15)
    log.info("Rubin replay preparation started")
    attempted = set()
    retry_after = {}
    while True:
        start = time.monotonic()
        try:
            candidates = await asyncio.to_thread(targets)
            retry_after = {k: v for k, v in retry_after.items() if v > start}
            # Rotate through one full list even when a single cold chart takes
            # longer than the refresh interval. A broken first item cannot starve later ones.
            attempted.intersection_update(candidates)
            if not any(oid not in attempted and oid not in retry_after for oid in candidates):
                attempted.clear()
            for target in candidates:
                if target in attempted or target in retry_after:
                    continue
                attempted.add(target)
                try:
                    await prepare_curve(target, fetch)
                except Exception:
                    retry_after[target] = time.monotonic() + 3600
                    log.info("Postponing a changed or unavailable Rubin replay", exc_info=True)
                if time.monotonic() - start >= 300:
                    break
                await asyncio.sleep(1)
        except Exception:
            log.warning("Rubin replay sweep interrupted", exc_info=True)
        await asyncio.sleep(max(5, 300 - (time.monotonic() - start)))
