# Model Architecture

BinML classifies Roman multi-band light curves into six classes — **Flat, PSPL, NonPSPL
(binary/planetary), PeriodicVar, LongPeriodVar, Eruptive**. The network is a **convolutional
stem feeding a small transformer encoder**, implemented in
[`pipeline/model.py`](../pipeline/model.py). It has **505,479 parameters**.

`NonPSPL` in this released model covers static 2L1S binary lenses with finite-source
magnification. Binary-source events, parallax, and lens orbital motion are absent from training and
evaluation. The input grids follow the legacy one-season schedule documented in the model card.

> The earlier 3-class model (`binml/legacy/model.py`) was a causal CNN-GRU; BinML 1.0 replaced it with a
> multi-band conv-stem + transformer to handle three bands of very different cadence and to
> classify variable-star contaminants alongside microlensing.

---

## 1. Input: three bands, five channels per token

Each event is three separately-sampled light curves:

| band | cadence | epochs | binned tokens |
|---|---|---|---|
| F146 | 15 min | 6912 | 864 → 108 (stride 8) |
| F087 | 6 h | 288 | 96 → 24 (stride 4) |
| F213 | 6 h | 288 | 96 → 24 (stride 4) |

Each band is binned into fixed-length token slots (`cache.py`). Every token carries **five
channels**: `mean, min, max, frac, mask` —

- **mean / min / max** describe the deviation from baseline within each bin. A narrow
  caustic crossing can have a large extremum even when it barely changes the mean.
  The cache stores these summaries in fp16, which rounds the values. It discards
  the ordering of measurements inside a bin.

- **frac** — fraction of the bin that was actually observed.
- **mask** — whether the token has any data (bands drop out under extinction).

## 2. Conv stem with non-learned min/max carry lanes

The stem (`ConvStem`) downsamples each band to its token count. The subtlety: a learned
strided convolution would *average away* the very spikes we binned min/max to preserve. So the
stem runs the learned conv **in parallel with two non-learned carry lanes** that pool min and
max through the same downsampling —

```
mx = F.max_pool1d(mx, 2)          # max lane: pooled maximum
mn = -F.max_pool1d(-mn, 2)        # min lane: pooled minimum
```

— and concatenates them back in, so the caustic extremum survives to the transformer regardless
of what the learned filters do. Downsampling is by powers of two so the pooled lanes and the
strided conv stay length-aligned.

## 3. Transformer encoder over 156 tokens

The three bands' tokens are concatenated into one sequence — **108 + 24 + 24 = 156 tokens** —
each projected to `d_model = 96`, plus a learned positional embedding. (There is no separate
per-band embedding: band identity is carried by token position, since the three bands occupy
fixed, disjoint slots in the sequence.)
The encoder is **4 layers, 4 heads**, using PyTorch fused scaled-dot-product attention (SDPA).

**Band dropout is handled by masking, not by architecture.** Each band carries an explicit
presence flag; when a band is absent (extinction, non-detection) its tokens are masked out of
attention. A NaN-guard ensures an all-absent row can't produce a degenerate all-masked
attention.

## 4. Head

Masked **attention** pooling over present tokens (a learned scalar score per token,
softmax-weighted with padded positions masked to $-\infty$) → a linear **6-way** classifier. A hierarchical head
(microlensing-vs-not, then PSPL-vs-NonPSPL) was implemented and tested but consistently scored
slightly worse than the flat 6-way head, so the flat head ships.

## 5. Why this shape

- **Small (505k params) on purpose.** The training set contains millions of simulated events and
  survey-scale repeated inference rewards a compact model. No matched large-model ablation was run,
  so this is a design motivation rather than evidence that a larger model would memorise.
- **Computational cost.** Attention operates on 156 tokens derived from 7,488
  scheduled samples. The separate minimum and maximum channels retain information
  about narrow peaks, while their exact timing within a bin is lost.

- **Multi-band by construction** — colour can discriminate achromatic microlensing from the
  simulated chromatic contaminants, and presence masking lets the API accept F146-only input. That
  architectural support is not a claim of performance equivalence to three-band input.

See [`docs/pipeline.md`](pipeline.md) for how the model is trained and evaluated, and
[`docs/data_format.md`](data_format.md) for the exact token/channel layout it consumes.
