# Training pipeline

The [six-class training walkthrough](pipeline.md#local-training-and-evaluation) takes a
new directory from raw simulated data through a held-out evaluation. It covers the
Roman-like benchmark in `binml`. The [legacy three-class API](legacy_3class.md)
and [Rubin classifiers](lsst_architecture.md) use different inputs.

## Choose a starting point

| Goal | Starting state and outputs |
| --- | --- |
| Train from scratch | Use a new `--out` path. The trainer writes the best checkpoint there and the latest state at `<out>.last`. |
| Fine-tune a model | Pass a compatible checkpoint to `--init-weights`. Use a new output path and start a fresh optimizer. |
| Resume a run | Repeat the original command with `--resume` and the same `--out`. Verify that `<out>.last` exists first. If present, it restores model and optimizer state even if `--init-weights` was supplied. |

Use the same input cache, split and configuration when resuming. A missing resume
file allows a new run to start. Check the starting epoch in the log.

## Partial seasons and training history

- **`--truncate-aug 0.5`** turns on truncation augmentation with **detectability-conditioned
  relabelling**: a partially revealed season is relabelled under the synthetic policy
  (undetectable → Flat; binary before its `t_anom` → PSPL). `t_anom` is derived from the injected,
  noise-free binary-versus-PSPL deviation and is not observable to a live broker. The flag defines
  the intended partial-season label progression; it does not by itself establish a real-time alert
  system or an absence of premature crossings.

- **Reported training lineage.** The shipped checkpoint is the last of six stages (the paper's appendix gives each
  stage's settings): a base run from scratch → a warm restart without the anomaly-class factor → truncation
  (partial-season) augmentation → enriched pools of 15 targeted regimes → the detectability floor for truncated
  periodic classes → the onset cascade for truncated binaries plus edge pools (wider separations, short
  timescales, faint sources). The walkthrough uses illustrative settings. The retained
  fine-tuning comparisons use one seed per arm and do not provide a matched, repeated-seed test
  against additional base training. Treat them as lineage/provenance, not an established recipe
  advantage.

The released training data use a legacy one-season Roman-like schedule and known outdated
colour-band photometric constants; see [`model_card.md`](model_card.md). A production retrain should
use the audited current constants and preserve a source/config/checkpoint manifest.

### Class balancing

`train.compute_weights` weights the six-class cross-entropy to account for the class mix
during fitting. Evaluation uses a separate rule for the subsampled population. See
[how purity and completeness are computed](evaluation.md).
