"""Core broker orchestration engine: incremental binning + batched BinML scoring + alert triage."""
from __future__ import annotations

import json
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import binml
from binml.preprocess import IncrementalEventBins, Tokens
from .alerts import TIER_ORDER, evaluate_alert
from .catalogs import CatalogMatcher
from .config import BrokerConfig
from .db import BrokerDB, ra_dec_to_galactic, utc_now_iso
from .ingest.base import BaseIngestor, TelemetryChunk

# Baseline provenance precedence: never silently downgrade an authoritative catalogue/prior-season
# baseline to an uncalibrated packet fallback estimate.
BASELINE_PRIORITY: Dict[str, int] = {
    "msos_l4_fiducial": 4,
    "season0_causal_median": 4,
    "msos_l4_fiducial_sim": 4,
    "rapid_ref_template": 3,
    "rapid_packet_metadata": 2,
    "rapid_packet_fallback": 1,
    "unknown": 0,
}


def _merge_chunks_by_oid(chunks: Sequence[TelemetryChunk]) -> List[TelemetryChunk]:
    """Merge multiple TelemetryChunks for the same OID within one batch.

    Prevents silent photometry loss and double-counted persistence when Kafka polls return
    multiple alert packets for the same star in a single batch window.
    """
    merged: Dict[str, TelemetryChunk] = {}
    order: List[str] = []
    for ch in chunks:
        if ch.oid not in merged:
            merged[ch.oid] = TelemetryChunk(
                oid=ch.oid,
                name=ch.name,
                ra_deg=ch.ra_deg,
                dec_deg=ch.dec_deg,
                field=ch.field,
                m_base_ref=ch.m_base_ref,
                baseline_source=ch.baseline_source,
                t_start_mjd=ch.t_start_mjd,
                bands={b: (np.asarray(t, float), np.asarray(m, float),
                           None if e is None else np.asarray(e, float))
                       for b, (t, m, e) in ch.bands.items()},
                sim_truth=ch.sim_truth,
            )
            order.append(ch.oid)
        else:
            cur = merged[ch.oid]
            if BASELINE_PRIORITY.get(ch.baseline_source, 0) >= BASELINE_PRIORITY.get(cur.baseline_source, 0):
                cur.m_base_ref = ch.m_base_ref
                cur.baseline_source = ch.baseline_source
            for b, (t, m, e) in ch.bands.items():
                t_new = np.asarray(t, float)
                m_new = np.asarray(m, float)
                e_new = np.full_like(t_new, np.nan) if e is None else np.asarray(e, float)
                if b in cur.bands:
                    t0, m0, e0 = cur.bands[b]
                    e0_arr = np.full_like(t0, np.nan) if e0 is None else e0
                    cur.bands[b] = (
                        np.concatenate([t0, t_new]),
                        np.concatenate([m0, m_new]),
                        np.concatenate([e0_arr, e_new]),
                    )
                else:
                    cur.bands[b] = (t_new, m_new, e_new)
    return [merged[oid] for oid in order]


class BrokerEngine:
    """Stateful Roman Galactic Bulge 6-class time-domain broker engine.

    Serialized via an internal lock so concurrent HTTP requests or cron steps never race
    on ``current_day``, ``bin_state``, or ``reset_season_data()``.
    """

    def __init__(
        self,
        config: BrokerConfig,
        db: Optional[BrokerDB] = None,
        classifier: Optional[binml.Classifier] = None,
        ingestor: Optional[BaseIngestor] = None,
        matcher: Optional[CatalogMatcher] = None,
    ):
        self.config = config
        self.db = db or BrokerDB(config.db_path)
        self.clf = classifier or binml.Classifier(
            weights=config.weights, device=config.device, backend=config.backend
        )
        self.ingestor = ingestor
        self.matcher = matcher or CatalogMatcher()
        self._ingest_lock = threading.Lock()
        self._record_provenance()

    def _record_provenance(self) -> None:
        self.db.set_meta_many({
            "binml_version": binml.__version__,
            "weights_name": self.config.weights,
            "weights_sha256": self.config.weights_sha256,
            "backend": self.clf.backend,
            "anomaly_threshold": self.config.anomaly_threshold,
            "microlensing_threshold": self.config.microlensing_threshold,
            "persistence_required": self.config.persistence_required,
            "step_days": self.config.step_days,
            "mode": self.config.mode,
            "replay_source": self.config.replay_source,
            "replay_seed": self.config.replay_seed,
            "public_url": self.config.public_url,
            "brahmaand_url": self.config.brahmaand_url,
        })
        if self.db.get_meta("current_day") is None:
            self.db.set_meta("current_day", 0.0)

    def ingest_chunks(
        self,
        chunks: Sequence[TelemetryChunk],
        day_lo: float,
        day_hi: float,
        source_name: str = "live",
    ) -> Dict[str, Any]:
        """Incrementally update bin states, batch-score with BinML, and persist alerts."""
        with self._ingest_lock:
            return self._ingest_chunks_locked(chunks, day_lo, day_hi, source_name)

    def _ingest_chunks_locked(
        self,
        chunks: Sequence[TelemetryChunk],
        day_lo: float,
        day_hi: float,
        source_name: str,
    ) -> Dict[str, Any]:
        t0_total = time.perf_counter()
        now = utc_now_iso()
        merged = _merge_chunks_by_oid(chunks)

        if not merged:
            total_ms = (time.perf_counter() - t0_total) * 1000.0
            run_row = (
                now, source_name, float(day_lo), float(day_hi),
                0, 0, 0, 0, 0.0, round(total_ms, 2),
                self.clf.backend, self.config.weights_sha256,
            )
            meta_updates = {
                "current_day": round(float(day_hi), 3),
                "last_ingest_utc": now,
                "last_source": source_name,
            }
            self.db.commit_ingest_batch([], [], [], [], run_row, meta_updates)
            return {
                "day_lo": round(float(day_lo), 3),
                "day_hi": round(float(day_hi), 3),
                "n_events_updated": 0,
                "n_new_points": 0,
                "n_confirmed": 0,
                "n_candidates": 0,
                "inference_ms": 0.0,
                "ms_per_event": 0.0,
                "total_ms": round(total_ms, 2),
                "backend": self.clf.backend,
            }

        oids = [c.oid for c in merged]
        existing_blobs = self.db.get_bin_states(oids)
        prev_states = self.db.get_event_prev_state(oids)

        updated_items: List[Tuple[TelemetryChunk, IncrementalEventBins, Tokens, float, float, float, str]] = []
        lc_rows: List[Tuple[Any, ...]] = []
        n_new_points = 0

        for ch in merged:
            prev = prev_states.get(ch.oid)
            # Enforce baseline provenance priority (never downgrade authoritative baseline)
            eff_base = float(ch.m_base_ref)
            eff_base_src = ch.baseline_source
            if prev is not None and prev.get("m_base_ref") is not None:
                prev_src = str(prev.get("baseline_source") or "unknown")
                if BASELINE_PRIORITY.get(eff_base_src, 0) < BASELINE_PRIORITY.get(prev_src, 0):
                    eff_base = float(prev["m_base_ref"])
                    eff_base_src = prev_src

            blob = existing_blobs.get(ch.oid)
            if blob is not None:
                inc = IncrementalEventBins.from_bytes(blob)
                if inc.m_base_ref != eff_base:
                    inc.shift_baseline(eff_base)
            else:
                inc = IncrementalEventBins(m_base_ref=eff_base, t_start=0.0)

            rel_bands: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            staged_lc: List[Tuple[Any, ...]] = []
            chunk_first_mjd = float("inf")
            chunk_last_mjd = float("-inf")
            for b, (mjd_arr, mag_arr, err_arr) in ch.bands.items():
                mjd_a = np.asarray(mjd_arr, dtype=np.float64).ravel()
                mag_a = np.asarray(mag_arr, dtype=np.float64).ravel()
                err_a = (
                    np.asarray(err_arr, dtype=np.float64).ravel()
                    if err_arr is not None
                    else np.full_like(mjd_a, np.nan)
                )
                ok = np.isfinite(mjd_a) & np.isfinite(mag_a)
                if not np.any(ok):
                    continue
                mjd_a, mag_a, err_a = mjd_a[ok], mag_a[ok], err_a[ok]
                rel_t = mjd_a - ch.t_start_mjd
                in_win = (rel_t >= -0.02) & (rel_t <= 72.02)
                if not np.any(in_win):
                    continue
                mjd_a, mag_a, err_a, rel_t = mjd_a[in_win], mag_a[in_win], err_a[in_win], rel_t[in_win]
                rel_bands[b] = (rel_t, mag_a)
                chunk_first_mjd = min(chunk_first_mjd, float(mjd_a.min()))
                chunk_last_mjd = max(chunk_last_mjd, float(mjd_a.max()))

                # Peak-preserving decimation for plotting table
                cap_chunk = max(32, self.config.max_lc_points_per_band // 12)
                stride = max(1, math.ceil(mjd_a.size / cap_chunk)) if (b == "F146" and mjd_a.size > cap_chunk) else 1
                idx_keep = set(range(0, mjd_a.size, stride))
                idx_keep.add(mjd_a.size - 1)
                if b == "F146" and mjd_a.size > 6:
                    bright = np.argsort(mag_a)[:6]
                    idx_keep.update(int(i) for i in bright)
                for i in sorted(idx_keep):
                    e_val = None if not np.isfinite(err_a[i]) else round(float(err_a[i]), 4)
                    staged_lc.append((ch.oid, b, round(float(mjd_a[i]), 6), round(float(mag_a[i]), 4), e_val))

            if not rel_bands:
                continue
            added = inc.update(rel_bands)
            n_added_ev = int(sum(added.values()))
            # Skip scoring if no F146 observations exist yet OR if duplicate re-delivery added 0 new epochs
            if inc.n_points.get("F146", 0) == 0:
                continue
            if prev is not None and n_added_ev == 0:
                continue

            lc_rows.extend(staged_lc)
            n_new_points += n_added_ev
            updated_items.append((ch, inc, inc.to_tokens(), chunk_first_mjd, chunk_last_mjd, eff_base, eff_base_src))

        # Batched CPU / ONNX inference
        t0_inf = time.perf_counter()
        tokens_list = [item[2] for item in updated_items]
        probs_mat = self.clf.predict_probs_batch(tokens_list, batch_size=self.config.batch_size)
        inference_ms = (time.perf_counter() - t0_inf) * 1000.0

        event_rows: List[Tuple[Any, ...]] = []
        bin_rows: List[Tuple[str, bytes, str]] = []
        prob_rows: List[Tuple[Any, ...]] = []
        n_confirmed = 0
        n_candidates = 0

        for (ch, inc, tok, c_first, c_last, eff_base, eff_base_src), p_vec in zip(updated_items, probs_mat):
            probs = {cls_name: float(p_vec[j]) for j, cls_name in enumerate(self.clf.class_names)}
            prev = prev_states.get(ch.oid)
            ev_alert = evaluate_alert(
                probs=probs,
                prev_p_nonpspl=None if prev is None else prev["p_nonpspl"],
                prev_p_micro=None if prev is None else prev["p_micro"],
                prev_persistence_nonpspl=0 if prev is None else int(prev["persistence_nonpspl"]),
                prev_persistence_micro=0 if prev is None else int(prev["persistence_micro"]),
                anomaly_threshold=self.config.anomaly_threshold,
                microlensing_threshold=self.config.microlensing_threshold,
                persistence_required=self.config.persistence_required,
                weights_name=self.config.weights,
            )
            if ev_alert.alert_tier == "ANOMALY_CONFIRMED":
                n_confirmed += 1
            elif ev_alert.alert_tier == "ANOMALY_CANDIDATE":
                n_candidates += 1

            gal_l, gal_b = ra_dec_to_galactic(ch.ra_deg, ch.dec_deg)
            ndet = int(sum(tok.n_points.values()))
            xmatch_summary = prev["xmatch_summary"] if prev is not None else "UNMATCHED"

            event_rows.append((
                ch.oid, ch.name, ch.ra_deg, ch.dec_deg, round(gal_l, 5), round(gal_b, 5), ch.field,
                eff_base, eff_base_src, ch.t_start_mjd + 2400000.5, c_first, c_last,
                ndet, int(tok.n_points.get("F146", 0)), int(tok.n_points.get("F087", 0)), int(tok.n_points.get("F213", 0)),
                ev_alert.label,
                ev_alert.p_flat, ev_alert.p_pspl, ev_alert.p_nonpspl,
                ev_alert.p_periodic, ev_alert.p_lpv, ev_alert.p_eruptive, ev_alert.p_micro,
                ev_alert.delta_p_nonpspl, ev_alert.delta_p_micro,
                ev_alert.persistence_nonpspl, ev_alert.persistence_micro,
                ev_alert.alert_tier, TIER_ORDER[ev_alert.alert_tier],
                json.dumps(ev_alert.tags), ch.sim_truth, xmatch_summary, now,
            ))
            bin_rows.append((ch.oid, inc.to_bytes(), now))
            prob_rows.append((
                ch.oid, round(float(day_hi), 3), round(float(c_last), 6), ndet, ev_alert.label,
                ev_alert.p_flat, ev_alert.p_pspl, ev_alert.p_nonpspl,
                ev_alert.p_periodic, ev_alert.p_lpv, ev_alert.p_eruptive, ev_alert.p_micro,
            ))

        total_ms = (time.perf_counter() - t0_total) * 1000.0
        run_row = (
            now, source_name, float(day_lo), float(day_hi),
            len(updated_items), n_new_points, n_confirmed, n_candidates,
            round(inference_ms, 2), round(total_ms, 2),
            self.clf.backend, self.config.weights_sha256,
        )
        meta_updates = {
            "current_day": round(float(day_hi), 3),
            "last_ingest_utc": now,
            "last_source": source_name,
            "last_inference_ms": round(inference_ms, 2),
            "last_ms_per_event": round(inference_ms / max(len(updated_items), 1), 3),
        }
        self.db.commit_ingest_batch(event_rows, bin_rows, prob_rows, lc_rows, run_row, meta_updates)

        return {
            "day_lo": round(float(day_lo), 3),
            "day_hi": round(float(day_hi), 3),
            "n_events_updated": len(updated_items),
            "n_new_points": n_new_points,
            "n_confirmed": n_confirmed,
            "n_candidates": n_candidates,
            "inference_ms": round(inference_ms, 2),
            "ms_per_event": round(inference_ms / max(len(updated_items), 1), 3),
            "total_ms": round(total_ms, 2),
            "backend": self.clf.backend,
        }

    def step_replay(self, step_days: Optional[float] = None) -> Dict[str, Any]:
        """Advance the configured replay ingestor by ``step_days`` (default: 2.0 days)."""
        if self.ingestor is None:
            raise RuntimeError("No ingestor attached to BrokerEngine")
        dt = float(step_days if step_days is not None else self.config.step_days)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"step_days must be finite and > 0, got {dt!r}")
        with self._ingest_lock:
            cur = float(self.db.get_meta("current_day", 0.0))
            if cur >= 72.0:
                return {"day_lo": cur, "day_hi": cur, "n_events_updated": 0, "season_complete": True}
            nxt = min(72.0, cur + dt)
            chunks = self.ingestor.fetch_window(cur, nxt)
            res = self._ingest_chunks_locked(chunks, day_lo=cur, day_hi=nxt, source_name=self.ingestor.source_name)
            res["season_complete"] = nxt >= 72.0
            return res

    def reset_replay(self, bootstrap_days: float = 0.0) -> Dict[str, Any]:
        """Clear season state and optionally replay ``bootstrap_days`` in 2-day increments."""
        if not math.isfinite(bootstrap_days) or bootstrap_days < 0.0:
            raise ValueError(f"bootstrap_days must be finite and >= 0, got {bootstrap_days!r}")
        dt = float(self.config.step_days)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"config.step_days must be finite and > 0, got {dt!r}")
        with self._ingest_lock:
            self.db.reset_season_data()
            self.db.set_meta("current_day", 0.0)
            steps = 0
            last: Dict[str, Any] = {"day_lo": 0.0, "day_hi": 0.0, "n_events_updated": 0}
            target = min(72.0, float(bootstrap_days))
            if target > 0.0 and self.ingestor is not None:
                while True:
                    cur = float(self.db.get_meta("current_day", 0.0))
                    if cur >= target - 1e-6:
                        break
                    nxt = min(target, cur + dt)
                    chunks = self.ingestor.fetch_window(cur, nxt)
                    last = self._ingest_chunks_locked(chunks, day_lo=cur, day_hi=nxt, source_name=self.ingestor.source_name)
                    steps += 1
            return {
                "reset": True,
                "steps_run": steps,
                "current_day": float(self.db.get_meta("current_day", 0.0)),
                "last": last,
            }
