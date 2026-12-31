"""Reproducible 2-day live-replay ingestor for Roman GBTDS (RMDC26 + 6-class Galactic Bulge).

Supports four modes:
  - ``"synthetic"``: Deterministic, offline 6-class Galactic Bulge GBTDS simulation across
    the 6 real Roman WFI bulge fields with 12.1-min F146, 6-h F087/F213, and RMDC26-style
    ~6.2-h intra-season F146 pauses. Instant startup (< 2 s) for local dev, demos, and CI.
  - ``"rmdc26"``: Real RGES-PIT RMDC26 (GULLS) Season 1 events fetched once from the pinned
    Hugging Face revision (``binml.gulls.REVISION``), using **strictly causal Season 0 median
    F146 magnitude** as ``m_base_ref`` (zero lookahead / zero catalogue ``t0``/``tE`` peeking),
    cached locally as Parquet for instant reproducible replay.
  - ``"hybrid"``: Real RMDC26 microlensing events combined with bulge variable-star & flat
    contaminants so the full 6-class triage workflow is exercised on real RMDC26 curves.
  - ``"commissioning"``: Real stars that Roman observed on 2026-09-29/30, from the public MAST
    catalogs (see ``roman_commissioning``). They have no truth labels.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base import BaseIngestor, TelemetryChunk
from ..simulator import EVENT_PRESETS, simulate_event

# GBTDS Season 1 official start window: Feb 12, 2027 (MJD 61448.0, BJD ~ 2461448.5)
GBTDS_SEASON1_START_MJD = 61448.0

# Six Roman GBTDS Galactic Bulge WFI field centers (ICRS deg, covering ~1.7 deg^2)
ROMAN_BULGE_FIELDS: List[Tuple[str, float, float]] = [
    ("GBTDS-F1", 267.32, -29.65),
    ("GBTDS-F2", 267.92, -29.35),
    ("GBTDS-F3", 268.45, -28.95),
    ("GBTDS-F4", 267.15, -28.92),
    ("GBTDS-F5", 267.78, -28.55),
    ("GBTDS-GC", 266.42, -29.01),  # Galactic Center field
]

# Typical RMDC26 Season 1 ~6.2-hour intra-season F146 observing pauses (days since season start)
_SEASON_PAUSES = (
    (9.40, 9.66),
    (20.15, 20.41),
    (31.80, 32.06),
    (43.25, 43.51),
    (54.90, 55.16),
    (65.30, 65.56),
)


@dataclass
class _StoredEvent:
    oid: str
    name: str
    ra_deg: float
    dec_deg: float
    field: str
    m_base_ref: float
    baseline_source: str
    t_start_mjd: float
    sim_truth: Optional[str]
    # band -> (rel_days, mag, mag_err)
    bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]


def _apply_pauses(t: np.ndarray) -> np.ndarray:
    keep = np.ones(t.size, dtype=bool)
    for lo, hi in _SEASON_PAUSES:
        keep &= ~((t >= lo) & (t <= hi))
    return keep


def _pspl_mag_boost(t: np.ndarray, t0: float, tE: float, u0: float, f_s: float = 0.85) -> np.ndarray:
    u = np.hypot(u0, (t - t0) / max(tE, 0.5))
    amp = (u * u + 2.0) / (u * np.sqrt(u * u + 4.0))
    flux_ratio = f_s * amp + (1.0 - f_s)
    return -2.5 * np.log10(np.maximum(flux_ratio, 1e-6))


def _generate_synthetic_bulge_events(
    n_events: int = 120,
    seed: int = 20261210,
    season_start_mjd: float = GBTDS_SEASON1_START_MJD,
    cadence_f146_min: float = 12.1,
) -> List[_StoredEvent]:
    """Generate a reproducible 6-class Roman GBTDS bulge survey over one 72-day season."""
    rng = np.random.default_rng(seed)

    t146_base = np.arange(0.02, 72.0, cadence_f146_min / (60.0 * 24.0))
    t146_base = t146_base[_apply_pauses(t146_base)]
    t087_base = np.arange(0.10, 72.0, 0.25)
    t213_base = np.arange(0.22, 72.0, 0.25)

    # Rich Galactic Bulge population mix: all 6 BinML classes + transits, flares, FFPs
    class_weights = [
        ("NonPSPL", 0.17),
        ("PSPL", 0.21),
        ("PeriodicVar", 0.12),
        ("LongPeriodVar", 0.11),
        ("Eruptive", 0.09),
        ("Transit", 0.06),
        ("StellarFlare", 0.05),
        ("FFP", 0.04),
        ("Flat", 0.15),
    ]
    labels = [c for c, _ in class_weights]
    probs = [p for _, p in class_weights]
    chosen = rng.choice(labels, size=n_events, p=probs)

    events: List[_StoredEvent] = []
    for idx in range(n_events):
        cls = str(chosen[idx])
        field_name, f_ra, f_dec = ROMAN_BULGE_FIELDS[idx % len(ROMAN_BULGE_FIELDS)]
        ra_deg = float(f_ra + rng.uniform(-0.26, 0.26))
        dec_deg = float(f_dec + rng.uniform(-0.24, 0.24))

        m_base = float(rng.uniform(18.6, 22.8))
        # Reddened Galactic Bulge colours: F087 fainter, F213 brighter than F146
        c_087 = float(rng.uniform(0.7, 1.9))
        c_213 = float(rng.uniform(-0.9, -0.25))
        has_f087 = rng.random() > 0.22  # ~22% extinction dropout in F087
        has_f213 = rng.random() > 0.02

        # Realistic magnitude-dependent noise floor
        sig146 = float(np.clip(0.006 * 10 ** (0.18 * (m_base - 19.0)), 0.005, 0.055))
        sig087 = sig146 * 1.6
        sig213 = sig146 * 1.25

        dm146 = np.zeros_like(t146_base)
        dm087 = np.zeros_like(t087_base)
        dm213 = np.zeros_like(t213_base)

        if cls == "PSPL":
            t0 = float(rng.uniform(9.0, 62.0))
            tE = float(rng.uniform(6.0, 32.0))
            u0 = float(rng.uniform(0.06, 0.42))
            fs = float(rng.uniform(0.65, 1.0))
            dm146 = _pspl_mag_boost(t146_base, t0, tE, u0, fs)
            dm087 = _pspl_mag_boost(t087_base, t0, tE, u0, fs)
            dm213 = _pspl_mag_boost(t213_base, t0, tE, u0, fs)

        elif cls == "NonPSPL":
            # Binary / planetary microlensing: PSPL envelope + sharp caustic crossing(s)
            t0 = float(rng.uniform(10.0, 56.0))
            tE = float(rng.uniform(8.0, 34.0))
            u0 = float(rng.uniform(0.08, 0.40))
            fs = float(rng.uniform(0.75, 1.0))
            # Caustic entry + exit (or planetary sharp spike)
            dt_caustic = float(rng.uniform(-0.4 * tE, 0.45 * tE))
            t_c1 = float(np.clip(t0 + dt_caustic, 5.0, 64.0))
            w_c = float(rng.uniform(0.08, 0.35))
            amp_c1 = float(rng.uniform(0.75, 2.1))
            double_caustic = rng.random() > 0.35
            sep_c = float(rng.uniform(1.2, 5.5)) if double_caustic else 0.0
            t_c2 = min(68.0, t_c1 + sep_c)

            def _anom(t_arr):
                base = _pspl_mag_boost(t_arr, t0, tE, u0, fs)
                c1 = -amp_c1 * np.exp(-0.5 * ((t_arr - t_c1) / w_c) ** 2)
                if double_caustic:
                    c2 = -(amp_c1 * 0.85) * np.exp(-0.5 * ((t_arr - t_c2) / (w_c * 1.1)) ** 2)
                    # U-shaped interior plateau between caustic entry & exit
                    inside = (t_arr > t_c1) & (t_arr < t_c2)
                    plateau = np.where(inside, -0.35 * amp_c1, 0.0)
                    return base + c1 + c2 + plateau
                return base + c1

            dm146 = _anom(t146_base)
            dm087 = _anom(t087_base)
            dm213 = _anom(t213_base)

        elif cls == "PeriodicVar":
            period = float(rng.uniform(0.35, 3.8))
            phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.12, 0.55))
            is_eb = rng.random() > 0.5

            def _per(t_arr, scale=1.0):
                ph = ((t_arr / period) + phase0 / (2.0 * np.pi)) % 1.0
                if is_eb:
                    # Detached eclipsing binary: sharp periodic dimmings
                    d1 = amp * np.exp(-0.5 * ((ph - 0.25) / 0.035) ** 2)
                    d2 = (0.45 * amp) * np.exp(-0.5 * ((ph - 0.75) / 0.035) ** 2)
                    return scale * (d1 + d2)
                # Asymmetric RR Lyrae sawtooth
                return scale * amp * (0.65 * np.sin(2.0 * np.pi * ph) + 0.28 * np.sin(4.0 * np.pi * ph + 0.6))

            dm146 = _per(t146_base, 1.0)
            dm087 = _per(t087_base, 1.25)
            dm213 = _per(t213_base, 0.75)

        elif cls == "LongPeriodVar":
            period = float(rng.uniform(85.0, 260.0))
            phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.25, 1.15))

            def _lpv(t_arr, scale=1.0):
                th = 2.0 * np.pi * t_arr / period + phase0
                return scale * amp * (np.sin(th) + 0.2 * np.cos(2.0 * th))

            dm146 = _lpv(t146_base, 1.0)
            dm087 = _lpv(t087_base, 1.45)  # chromatic: larger amplitude at bluer F087
            dm213 = _lpv(t213_base, 0.70)

        elif cls == "Eruptive":
            t_out = float(rng.uniform(10.0, 56.0))
            amp = float(rng.uniform(0.8, 2.4))
            t_rise = float(rng.uniform(0.2, 0.8))
            t_decay = float(rng.uniform(2.5, 9.0))

            def _erupt(t_arr, scale=1.0):
                dt = t_arr - t_out
                rise = np.where(dt < 0.0, np.exp(dt / t_rise), np.exp(-dt / t_decay))
                return -scale * amp * rise

            dm146 = _erupt(t146_base, 1.0)
            dm087 = _erupt(t087_base, 1.35)
            dm213 = _erupt(t213_base, 0.75)

        elif cls in ("Transit", "StellarFlare", "FFP"):
            sim_kind = {"Transit": "transit", "StellarFlare": "stellar_flare", "FFP": "ffp_microlens"}[cls]
            p_override: Dict[str, float] = {"m_base": m_base}
            if sim_kind == "transit":
                p_override["period"] = float(rng.uniform(1.4, 6.5))
                p_override["depth_mag"] = float(rng.uniform(0.018, 0.055))
                p_override["duration_hr"] = float(rng.uniform(2.0, 5.0))
                p_override["t0"] = float(rng.uniform(0.3, 3.0))
            elif sim_kind == "stellar_flare":
                p_override["t0"] = float(rng.uniform(8.0, 48.0))
                p_override["amplitude"] = float(rng.uniform(0.55, 1.5))
            else:
                p_override["t0"] = float(rng.uniform(8.0, 62.0))
                p_override["tE"] = float(rng.uniform(0.35, 1.15))
                p_override["u0"] = float(rng.uniform(0.08, 0.30))
            sim_ev = simulate_event(sim_kind, params=p_override, seed=int(rng.integers(0, 2**31 - 1)))
            oid = f"ROMAN-S1-{idx + 1:05d}"
            events.append(
                _StoredEvent(
                    oid=oid,
                    name=oid,
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    field=field_name,
                    m_base_ref=sim_ev.m_base_ref,
                    baseline_source="msos_l4_fiducial_sim",
                    t_start_mjd=season_start_mjd,
                    sim_truth=sim_ev.label_hint,
                    bands=sim_ev.bands,
                )
            )
            continue

        # Flat stays dm == 0

        m146 = m_base + dm146 + rng.normal(0.0, sig146, t146_base.size)
        e146 = np.full(t146_base.size, sig146, dtype=np.float64)
        bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            "F146": (t146_base.copy(), m146, e146)
        }
        if has_f087:
            m087 = (m_base + c_087) + dm087 + rng.normal(0.0, sig087, t087_base.size)
            bands["F087"] = (t087_base.copy(), m087, np.full(t087_base.size, sig087, dtype=np.float64))
        if has_f213:
            m213 = (m_base + c_213) + dm213 + rng.normal(0.0, sig213, t213_base.size)
            bands["F213"] = (t213_base.copy(), m213, np.full(t213_base.size, sig213, dtype=np.float64))

        oid = f"ROMAN-S1-{idx + 1:05d}"
        events.append(
            _StoredEvent(
                oid=oid,
                name=oid,
                ra_deg=ra_deg,
                dec_deg=dec_deg,
                field=field_name,
                m_base_ref=round(m_base, 4),
                baseline_source="msos_l4_fiducial_sim",
                t_start_mjd=season_start_mjd,
                sim_truth=cls,
                bands=bands,
            )
        )
    return events


def _load_or_fetch_rmdc26_events(
    cache_path: str,
    n_events: int = 60,
    seed: int = 20261210,
) -> Tuple[List[_StoredEvent], float]:
    """Fetch a stratified Season-1 RMDC26 subset with strictly CAUSAL Season-0 baselines.

    Scientific integrity guarantee:
      - ``m_base_ref`` is computed ONLY from Season 0 F146 observations (prior season),
        never using ``t0lens1``/``tE_ref`` or Season 1+ future data.
      - Cached to ``cache_path`` (Parquet) so replay is fast, offline, and bit-reproducible.
    """
    import duckdb
    import pandas as pd
    from binml.gulls import OBS_URL, flux_to_ab, load_tables, season_of

    seasons, epoch_map, meta = load_tables()
    dense_seasons = [s for s in seasons if s.dense]
    if len(dense_seasons) < 2:
        raise RuntimeError("RMDC26 epoch table did not yield at least 2 dense seasons")
    s0, s1 = dense_seasons[0], dense_seasons[1]
    s1_start_mjd = float(s1.start - 2400000.5)

    base_no_ext, ext = os.path.splitext(cache_path)
    keyed_cache = f"{base_no_ext}_n{int(n_events)}_s{int(seed)}{ext or '.parquet'}"

    if os.path.isfile(keyed_cache):
        df = pd.read_parquet(keyed_cache)
    else:
        # Select stratified events whose peak falls inside dense Season 1 (index 1).
        # Prefer contiguous event_id blocks per class so remote DuckDB range-reads scan
        # minimal row groups of the 172 GB observations Parquet instead of all 17,595.
        rng = np.random.default_rng(seed)
        in_s1 = meta[(meta["t0lens1"] >= s1.start + 4.0) & (meta["t0lens1"] <= s1.end - 4.0)].sort_index()
        picked_ids: List[int] = []
        per_class = max(1, n_events // 3)
        for sim_lbl in ("RMDC26_1S2L_ML", "RMDC26_2S2L_ML", "RMDC26_1S1L_ML"):
            sub = in_s1[in_s1["sim_label"] == sim_lbl]
            k = min(per_class, len(sub))
            if k > 0:
                idx_arr = sub.index.to_numpy()
                start_i = int(rng.integers(0, max(1, len(idx_arr) - k + 1)))
                picked_ids.extend(int(x) for x in idx_arr[start_i:start_i + k])
        if not picked_ids:
            raise RuntimeError("No RMDC26 Season 1 events found in metadata table")

        con = duckdb.connect()
        try:
            con.execute("INSTALL httpfs; LOAD httpfs;")
            df = con.execute(
                f"SELECT event_id, epoch_id, filt, flux_uJy, flux_err_uJy "
                f"FROM read_parquet('{OBS_URL}') "
                f"WHERE event_id BETWEEN ? AND ? "
                f"AND event_id IN (SELECT UNNEST(?)) AND saturation_flag = 0",
                [min(picked_ids), max(picked_ids), picked_ids],
            ).fetchdf()
        finally:
            con.close()
        df["bjd"] = df["epoch_id"].map(epoch_map).astype(float)
        os.makedirs(os.path.dirname(os.path.abspath(keyed_cache)), exist_ok=True)
        tmp_path = keyed_cache + ".tmp"
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, keyed_cache)

    events: List[_StoredEvent] = []
    for eid, grp in df.groupby("event_id", sort=True):
        eid_int = int(eid)
        if eid_int not in meta.index:
            continue
        row = meta.loc[eid_int]
        bjd = grp["bjd"].to_numpy(dtype=np.float64)
        filt = grp["filt"].to_numpy()
        flux = grp["flux_uJy"].to_numpy(dtype=np.float64)
        ferr = grp["flux_err_uJy"].to_numpy(dtype=np.float64) if "flux_err_uJy" in grp else np.full_like(flux, np.nan)
        mag = flux_to_ab(flux)
        with np.errstate(divide="ignore", invalid="ignore"):
            mag_err = np.where((flux > 0) & np.isfinite(ferr), 1.0857362 * np.abs(ferr / flux), 0.02)

        # CAUSAL baseline: Season 0 F146 median (strictly before Season 1 starts!)
        s0_mask = (filt == "F146") & (bjd >= s0.start) & (bjd <= s0.end) & np.isfinite(mag)
        if s0_mask.sum() < 50:
            continue
        m_base_causal = float(np.median(mag[s0_mask]))

        bands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        lo, hi = s1.window
        for b in ("F146", "F087", "F213"):
            m = (filt == b) & (bjd >= lo) & (bjd <= hi) & np.isfinite(mag)
            if m.sum() < 10:
                continue
            rel = bjd[m] - lo
            order = np.argsort(rel)
            bands[b] = (rel[order], mag[m][order], mag_err[m][order])
        if "F146" not in bands:
            continue

        sim_lbl = str(row["sim_label"])
        truth_map = {
            "RMDC26_1S1L_ML": "PSPL (RMDC26 1S1L)",
            "RMDC26_1S2L_ML": "NonPSPL (RMDC26 1S2L)",
            "RMDC26_2S2L_ML": "NonPSPL (RMDC26 2S2L)",
        }
        raw_name = row.get("name")
        ev_oid = f"RMDC26_{eid_int:06d}" if (raw_name is None or pd.isna(raw_name) or not str(raw_name).strip()) else str(raw_name).strip()
        events.append(
            _StoredEvent(
                oid=ev_oid,
                name=ev_oid,
                ra_deg=float(row["ra_deg"]),
                dec_deg=float(row["dec_deg"]),
                field=f"RMDC-F{int(row['Field'])}" if "Field" in row and np.isfinite(row["Field"]) else "RMDC26",
                m_base_ref=round(m_base_causal, 4),
                baseline_source="season0_causal_median",
                t_start_mjd=s1_start_mjd,
                sim_truth=truth_map.get(sim_lbl, sim_lbl),
                bands=bands,
            )
        )
    return events, s1_start_mjd


class BulgeReplayIngestor(BaseIngestor):
    """Causal 2-day live replay ingestor for Roman GBTDS (synthetic / rmdc26 / hybrid / commissioning)."""

    def __init__(
        self,
        source: str = "synthetic",
        n_events: int = 120,
        seed: int = 20261210,
        cache_path: str = "data/rmdc26_replay.parquet",
    ):
        if source not in ("synthetic", "rmdc26", "hybrid", "commissioning"):
            raise ValueError(f"replay source must be 'synthetic', 'rmdc26', 'hybrid', or 'commissioning', got {source!r}")
        self.replay_source = source
        self.source_name = f"replay_{source}"
        self.seed = int(seed)
        self.n_events = int(n_events)
        self.cache_path = cache_path

        if source == "synthetic":
            self.season_start_mjd = GBTDS_SEASON1_START_MJD
            self._events = _generate_synthetic_bulge_events(
                n_events=n_events, seed=seed, season_start_mjd=self.season_start_mjd
            )
        elif source == "rmdc26":
            self._events, self.season_start_mjd = _load_or_fetch_rmdc26_events(
                cache_path=cache_path, n_events=n_events, seed=seed
            )
        elif source == "commissioning":
            from .roman_commissioning import commissioning_events

            real, self.season_start_mjd = commissioning_events(cache_path, n_events, seed)
            self._events = [_StoredEvent(**ev) for ev in real]
        else:  # hybrid
            n_rmdc = max(1, n_events // 2)
            n_syn = max(0, n_events - n_rmdc)
            rmdc_evs, self.season_start_mjd = _load_or_fetch_rmdc26_events(
                cache_path=cache_path, n_events=n_rmdc, seed=seed
            )
            syn_evs = _generate_synthetic_bulge_events(
                n_events=n_syn, seed=seed + 1, season_start_mjd=self.season_start_mjd
            ) if n_syn > 0 else []
            self._events = rmdc_evs + syn_evs

    @property
    def n_monitored(self) -> int:
        return len(self._events)

    def add_simulated_event(
        self,
        oid: str,
        event_type: str,
        ra_deg: float,
        dec_deg: float,
        field: str = "SIM-LAB",
        params: Optional[Dict] = None,
        seed: int = 20261210,
    ) -> _StoredEvent:
        """Register a custom simulated event into the live replay population."""
        sim_ev = simulate_event(event_type, params=params, seed=seed)
        ev = _StoredEvent(
            oid=oid,
            name=oid,
            ra_deg=float(ra_deg) % 360.0,
            dec_deg=float(dec_deg),
            field=field,
            m_base_ref=sim_ev.m_base_ref,
            baseline_source=f"sim_lab_{event_type}",
            t_start_mjd=self.season_start_mjd,
            sim_truth=sim_ev.label_hint,
            bands=sim_ev.bands,
        )
        # Replace if same oid exists, otherwise append
        self._events = [e for e in self._events if e.oid != oid] + [ev]
        return ev

    def fetch_window(self, day_lo: float, day_hi: float) -> List[TelemetryChunk]:
        """Return strictly causal photometry arriving in ``[day_lo, day_hi)``."""
        chunks: List[TelemetryChunk] = []
        for ev in self._events:
            win_bands: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
            for b, (rel, mag, err) in ev.bands.items():
                sel = (rel >= day_lo) & (rel < day_hi)
                if np.any(sel):
                    win_bands[b] = (ev.t_start_mjd + rel[sel], mag[sel], err[sel])
            if not win_bands:
                continue
            chunks.append(
                TelemetryChunk(
                    oid=ev.oid,
                    name=ev.name,
                    ra_deg=ev.ra_deg,
                    dec_deg=ev.dec_deg,
                    field=ev.field,
                    m_base_ref=ev.m_base_ref,
                    baseline_source=ev.baseline_source,
                    t_start_mjd=ev.t_start_mjd,
                    bands=win_bands,
                    sim_truth=ev.sim_truth,
                )
            )
        return chunks
