# BinML v2 (10-Class) — AWS Credits & Spot Fleet Playbook

> **Execution Status Update (2026-12-10):** This planning memo has been **superseded by the actual executed v2.1 workflow**:
> - **Shard generation:** Executed via [`deploy/aws_launch_v2_spot_fleet.sh`](../deploy/aws_launch_v2_spot_fleet.sh) across 36 Free-Tier-eligible `c7i-flex.large` Spot nodes in 9 AWS regions (`144` shards = `1,440,000` events = **`18.74 GB`**, ~`13 KB/event`, total cost **~\$0.75** in credits). Always install **`VBBinaryLensing`** (never omit it — `run_shard_v2.py` now fails closed without `has_vbb()`!).
> - **Training:** Do **not** run in-memory `pipeline.v2.train_v2` on `1.44M`–`5M` events (`ShardDatasetV2` loads all shards into RAM at once -> OOM). Use the streaming trainers: [`scripts/train_v2_local_ssd.py`](../scripts/train_v2_local_ssd.py) (Apple Silicon MPS, `< 2.5 GB` RAM) or [`deploy/modal_train_v2.py`](../deploy/modal_train_v2.py) (Modal A100 GPU).
> - **Live Broker:** See [`docs/operations_security_scaling.md`](operations_security_scaling.md) and [`deploy/aws_launch_lightsail_broker.sh`](../deploy/aws_launch_lightsail_broker.sh) (`\$12/mo` `small_3_0`, `BINML_BROKER_MODE=live`, `BINML_BROKER_LIVE_SOURCE=rapid_kafka`).

---

## 1. Security First — Do NOT Use Root Access Keys on EC2!

Before launching any Spot fleet, spend 2 minutes creating a scoped IAM user/role in the AWS Console (while logged in as root):

1. Create an S3 bucket in **`us-east-1`** (same region as MAST Roman S3 & your Lightsail broker — zero egress fees!):
   - e.g. `s3://roman-binml-v2-us-east-1`
2. Create an **EC2 Instance Profile / IAM Role** (`BinMLSpotWorkerRole`) with permissions limited **strictly** to:
   - `s3:GetObject`, `s3:PutObject`, `s3:ListBucket` on `arn:aws:s3:::roman-binml-v2-us-east-1/*`
   - `ec2:TerminateInstances` (optional, or rely on `shutdown -h now` + `InstanceInitiatedShutdownBehavior=terminate`)
3. Create a scoped **IAM CLI User** (`binml-operator`) for your laptop (`aws configure`) with EC2 + S3 + Lightsail permissions and **lock away the root account with MFA**.

---

## 2. Budget & Resource Estimate (High-vCPU Quota + Credits in `us-east-1`)

| Stage | AWS Instance Type | Scale | Wall Time | Est. Credit Cost |
|---|---|---|---|---|
| **Stage 1: 5M 10-Class Audited Shards** (`pipeline.v2.run_shard_v2`) | `c7i.16xlarge` / `c6i.16xlarge` Spot (64 vCPU each) | 10–16 Spot nodes (640–1,024 vCPUs) | **~2.5–4 hours** | **~\$25–\$45** |
| **Stage 2: 3-Seed `BinMLv6` GPU Training** (`pipeline.v2.train_v2`) | `g5.xlarge` (A10G 24 GB) or `g6.xlarge` (L4 24 GB) Spot | 3 runs (seeds 1, 2, 3) × 30 epochs | **~4–6 hours each** | **~\$12–\$25** |
| **Stage 3: S3 Storage (5M compressed `.npz` shards)** | S3 Standard (`us-east-1`) | ~20–25 GB | 2 months | **~\$1.15** |
| **Stage 4: Production Broker** (`roman.bramhaand.com`) | AWS Lightsail `us-east-1` (2 vCPU / 2–4 GB RAM) | Always-on (Auto-ONNX ~180 MB RSS) | Monthly | **\$10–\$20 / mo** |

Total training sprint: **~\$40–\$70 in AWS credits** for a full 5-million-event, 10-class, 3-seed calibrated ensemble — leaving ample credits for 10M events or ablation sweeps!

---

## 3. What `BinML v2` Fixes Over `BinML v1`

| Limitation Found in Audit of v1 (`binml-gapaware.pt`) | Fixed in `pipeline/v2/` |
|---|---|
| M-dwarf flares trigger `P(NonPSPL)=0.962` (8/10 false planetary alerts) | Explicit Class 9 **`StellarFlare`** (Davenport/Mendoza blue-peaked templates) + LogitNorm + Mahalanobis OOD |
| Hot Jupiter transits buried in `PeriodicVar`; Warm Neptunes killed by 0.02-mag cut | Explicit Class 4 **`Transit`** with SNR-conditioned floor $\Delta\chi^2_{\text{transit}} \ge 180$ down to ~3 mmag |
| Sub-day Free-Floating Planets split across NonPSPL/Eruptive/PSPL | Explicit Class 2 **`FFP`** (finite-source ESPL $t_E \in [0.05, 1.5]$ d) + 2.4× sharper F146 tokens (`6.75 h/token`) |
| `mag_err` ignored → doubling flat-star noise shifts `P(Flat) 0.997 → 0.349` | **`IN_CH = 9`** adds measured-flux `z_mean, z_min, z_max, intra_chi2` + **4 non-learned extrema carry lanes** (`dm_min/max, z_min/max`) |
| ~71% of wide-binary ($s>2.9$) misses caused by single-start CM-seeded LM | Multi-start peak-seeded LM fixed directly in `pipeline/assemble.py:_pspl_refit_dchi2` |
| Legacy 15-min / 46.8-s cadence, grey SEDs, faint collapse > 24.5 mag | Native **12.1-min / 66-s `ROMAN_BANDS_AUDITED`**, filter-wheel F146 displacement, Planck non-grey SEDs, `bkg_mult ~ LogU(0.5, 10)`, `m_base ∈ [18.5, 26.5]` |
| Season 1 → Season 2 prior-baseline transfer | 6 optional **prior-season summary tokens** (masked in Season 1, populated in Seasons 2–6) |
| Post-hoc calibration & finite-sample uncertainty guarantees | Built-in **Temperature + Prior-Bias** (33× ECE drop), **Mahalanobis OOD**, and **95% Mondrian Split Conformal** quantiles saved inside the `.pt` checkpoint |

---

## 4. Step-by-Step AWS Execution Commands

### Step A — Smoke-test locally first (30 seconds)
```bash
python3 -m pipeline.v2.run_shard_v2 --shard-id 0 --n-events 2000 --workers 4 --out /tmp/v2_shard_0000.npz
python3 -m pipeline.v2.train_v2 --shards "/tmp/v2_shard_*.npz" --out /tmp/binml_v2_smoke.pt --epochs 3 --batch-size 64
```

### Step B — Launch Self-Terminating AWS Spot CPU Fleet (`us-east-1`) for 200 Shards × 25,000 Events = 5,000,000 Events
Each Spot node runs a small user-data script (identical in spirit to your existing `aws/ud_gen.sh`), pulls `feat/roman-broker`, generates its assigned range of shards across all 64 vCPUs, uploads them to S3, and immediately runs `shutdown -h now` so you never pay for idle compute:

```bash
#!/bin/bash
# Example EC2 Spot worker user-data (assign SHARD_START..SHARD_END per worker)
set -euxo pipefail
BUCKET="s3://roman-binml-v2-us-east-1/shards"
SHARD_START=${SHARD_START:-0}
SHARD_END=${SHARD_END:-19}
N_EVENTS=25000
WORKERS=$(nproc)

trap 'sudo shutdown -h now' EXIT

git clone -b feat/roman-broker https://github.com/kunalb541/BinML.git /opt/BinML
cd /opt/BinML
pip3 install --no-cache-dir numpy scipy VBBinaryLensing

for sid in $(seq "$SHARD_START" "$SHARD_END"); do
  OUT="/tmp/binml_v2_shard_$(printf '%04d' "$sid").npz"
  python3 -m pipeline.v2.run_shard_v2 \
    --shard-id "$sid" \
    --n-events "$N_EVENTS" \
    --workers "$WORKERS" \
    --out "$OUT" \
    --s3-dest "$BUCKET/"
  rm -f "$OUT"
done
```

> **Tip:** Check progress from your laptop anytime with:
> `aws s3 ls s3://roman-binml-v2-us-east-1/shards/ | wc -l`

### Step C — Train 3-Seed `BinML v2` Ensemble on a Spot GPU Node (`g5.xlarge` / `g6.xlarge`)
```bash
aws s3 sync s3://roman-binml-v2-us-east-1/shards/ /data/v2_shards/

for SEED in 1 2 3; do
  python3 -m pipeline.v2.train_v2 \
    --shards "/data/v2_shards/*.npz" \
    --out "/data/checkpoints/binml_v2_s${SEED}.pt" \
    --epochs 30 --batch-size 256 --lr 1.5e-3 --seed "$SEED"
  aws s3 cp "/data/checkpoints/binml_v2_s${SEED}.pt" \
    "s3://roman-binml-v2-us-east-1/checkpoints/binml_v2_s${SEED}.pt"
done
```

### Step D — Deploy to `roman.bramhaand.com` (Lightsail `us-east-1`) Before Feb 12, 2027
1. Build and start the **2-stage Auto-ONNX container** (zero PyTorch in runtime, ~180 MB RAM, ~2.7 ms/star CPU; install `confluent-kafka` if consuming RAPID Kafka directly):
   ```bash
   docker build -f deploy/Dockerfile -t roman-binml:v1.5 .
   docker run -d --name roman-binml --restart unless-stopped \
     -p 127.0.0.1:8080:8080 \
     -v /srv/roman-binml/data:/data \
     -e BINML_BROKER_MODE=live \
     -e BINML_BROKER_LIVE_SOURCE=rapid_kafka \
     -e BINML_ADMIN_TOKEN="<strong-random-token>" \
     -e BINML_KAFKA_BOOTSTRAP="<rapid-kafka-bootstrap:9092>" \
     -e BINML_KAFKA_TOPICS="rapid.roman.alerts" \
     roman-binml:v1.5
   ```
2. Add the Nginx vhost from [`deploy/nginx-roman.bramhaand.com.conf`](../deploy/nginx-roman.bramhaand.com.conf) and issue a free TLS cert:
   ```bash
   sudo certbot --nginx -d roman.bramhaand.com
   ```
3. Run your first live GBTDS Season 1 ingestion check as soon as RAPID / MAST S3 L3/L4 products stream (~Feb 15–20, 2027):
   ```bash
   docker exec roman-binml python -m broker.cli step --mode live --db /data/roman_broker.db
   ```
