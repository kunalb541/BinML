# BinML Dataset Format

BinML has **two on-disk representations**: a **raw shard** (full-resolution multi-band light curves,
written by `run_shard.py` via `writer.py`) and a **compact cache shard** (binned tokens the model
consumes, written by `cache.py`). Event index `i` selects the same event in each per-event dataset within a file. Each band has one shared time grid in the raw file.

Read `f.attrs["format_version"]` on raw shards and `f.attrs["cache_version"]` on cache shards. Both formats currently use `5.0.0`. The [training memmap](../pipeline/to_memmap.py) is a derived directory with its own metadata.

---

## 1. Raw shard (HDF5, ~312 MB)

Full-resolution, one group per band (`F146`, `F087`, `F213`):

| dataset | shape | meaning |
|---|---|---|
| `mag/<band>` | (N, epochs) | observed magnitude; `NaN` = epoch failed detectability |
| `mag_err/<band>` | (N, epochs) | reported error (from the *measured* flux — no label leakage) |
| `time/<band>` | (epochs,) | shared epoch grid, stored once |
| `f_s/<band>` | (N,) | per-band source flux fraction (blending) |
| `n_kept/<band>` | (N,) | usable epochs in the band |

`epochs`: F146 = 6912 (15 min), F087/F213 = 288 (6 h), over a 72-day season.

Per-event scalars (top level): `label`, `true_class`, `keep_prob`, `dchi2_event`,
`dchi2_anomaly`, `m_base_ref`, `a_ks`, `n_usable_bands`, and the `params` table (below).

## 2. Cache shard (HDF5, ~46 MB) — what the model reads

`cache.py` bins each band into fixed token slots, keeping the **min and max** of each bin (not
just the mean), so a narrow caustic spike survives binning:

| dataset | shape | meaning |
|---|---|---|
| `feat/<band>` | (N, L, 3) | per-token `[mean, min, max]` baseline-relative deviation (fp16) |
| `frac/<band>` | (N, L) | fraction of the token's bin actually observed (fp16) |
| `n_kept/<band>`, `f_s/<band>` | (N,) | bookkeeping |

The three bands have 864, 96 and 96 bins. At load time, the three features,
observed fraction and a mask derived from finite data form five input channels per
bin. The [convolutional stem](architecture.md) reduces the 1,056 input bins to
108 + 24 + 24 = **156 transformer tokens**.

The cache also contains the per-event scalars and `params`. Shards generated with
`--truth-bins` can include `truth/vis_amp`, `truth/event_chi2`, `truth/anom_amp` and
`truth/anom_chi2`. These are simulation diagnostics for labelling. Keep shards with
and without truth arrays separate when building caches.

## 3. The `params` table (`PARAM_FIELDS`)

A fixed (N, 16) float32 array; unused fields for a given class are `NaN`. Order (from
`writer.py`):

```
t0, tE, u0, q, s, alpha, rho,      # microlensing
P, amp_I, ratio_k,                 # periodic / general variability
t_start, rise, decay, plateau, recur,   # eruptive
t_anom                             # truth-informed noise-free anomaly-onset proxy
```

`t_anom` records an anomaly onset estimated from an injected noise-free binary
curve and its PSPL comparison. A live broker cannot observe this quantity. Under
the partial-season training policy the event may still be Flat at an early cut.
A detectable lens can receive PSPL before the anomaly and NonPSPL after onset.
See [evaluation](evaluation.md) for the limits of this proxy.

## 4. Labels

`label` is the **observable** class (after detectability relabelling); `true_class` is what was
generated. They differ exactly when the generated event is not observable as itself — an
undetectable microlensing event → Flat, an undetectable binary anomaly → PSPL. Train and
evaluate on `label`; keep `true_class` to audit the label boundary.

```
0 Flat   1 PSPL   2 NonPSPL   3 PeriodicVar   4 LongPeriodVar   5 Eruptive
```

## 5. `keep_prob`

The byproduct-subsampling weight. NonPSPL rows have `keep_prob = 1`; demoted PSPL/Flat byproduct
rows carry the subsampling fraction. **Recall is not reweighted; precision/purity are** — see
[`evaluation.md`](evaluation.md) §1.

## 6. Reading a cache shard

```python
import h5py
with h5py.File("shard_00000.h5") as f:
    feat = f["feat/F146"][:]          # (N, 864, 3)
    y    = f["label"][:]              # observable class
    par  = f["params"][:]             # (N, 16)
    fields = [x.decode() if isinstance(x, bytes) else str(x) for x in f.attrs["param_fields"]]
    t_anom = par[:, fields.index("t_anom")]
```

For training you normally go through [`to_memmap.py`](../pipeline/to_memmap.py), which
scatters cache shards into a shuffled fp16 memmap for fast random access.
