#!/usr/bin/env bash
# Multi-Region Self-Terminating Free-Tier-Eligible AWS Spot Fleet for 10-Class BinML v2.2 Shards.
#
# Uses 4 x c7i-flex.large (or m7i-flex.large) 2-vCPU Spot nodes across 9 AWS regions
# (36 nodes = 72 Intel Sapphire Rapids vCPUs within each region's 8-vCPU Spot quota!),
# auto-packs and uploads the current repo's verified v2.2 code bundle to S3, verifies
# pipeline.v2.__version__ + VBBinaryLensing on every worker, writes atomic compressed
# 9-channel .npz shards directly to us-east-1 S3 with retry, and auto-terminates
# immediately on completion, error, or 3-hour hard watchdog.
set -euo pipefail
export AWS_PAGER=""

BUCKET="${BINML_V2_BUCKET:?Set BINML_V2_BUCKET to your private S3 bucket name}"
S3_PREFIX="${BINML_V2_PREFIX:-shards_v22}"
PROFILE="${BINML_V2_PROFILE:-roman-binml-v2-worker}"
NODES_PER_REGION="${NODES_PER_REGION:-4}"
SHARDS_PER_NODE="${SHARDS_PER_NODE:-4}"
EVENTS_PER_SHARD="${EVENTS_PER_SHARD:-10000}"
START_SHARD="${START_SHARD:-0}"
EXPECTED_V2_PREFIX="${EXPECTED_V2_PREFIX:-2.2.}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'nogit')"
BUNDLE_KEY="code/binml_v22_bundle_${GIT_SHA}.tgz"

TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

# Pack and upload the EXACT current repository's `pipeline/` code bundle before launching any nodes
echo "=== Packaging verified v2.2 code bundle from $REPO_ROOT (git=$GIT_SHA) ==="
BUNDLE_LOCAL="$TMPD/binml_v22_bundle_${GIT_SHA}.tgz"
tar -czf "$BUNDLE_LOCAL" -C "$REPO_ROOT" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
  pipeline
aws s3 cp "$BUNDLE_LOCAL" "s3://$BUCKET/$BUNDLE_KEY" --region us-east-1
echo "Uploaded code bundle -> s3://$BUCKET/$BUNDLE_KEY"

REGIONS=(
  us-east-1
  us-east-2
  us-west-2
  eu-central-1
  eu-north-1
  ap-south-1
  ap-southeast-1
  ap-northeast-1
  ap-northeast-2
)

TYPES=(c7i-flex.large m7i-flex.large)
SPOT='MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}'
BDM='[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":20,"VolumeType":"gp3","DeleteOnTermination":true}}]'

launched=0
skipped=0
shard_cursor=$START_SHARD
TARGET_NODES=$((${#REGIONS[@]} * NODES_PER_REGION))

for R in "${REGIONS[@]}"; do
  AMI=$(aws ssm get-parameter --region "$R" \
    --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)

  for ((n=0; n<NODES_PER_REGION; n++)); do
    S0=$shard_cursor
    S1=$((S0 + SHARDS_PER_NODE - 1))
    TAG="binml-v22-${R}-n${n}-s${S0}-${S1}"

    UD="$TMPD/ud_${R}_${n}.sh"
    cat > "$UD" <<EOF
#!/bin/bash
exec > /var/log/v2_worker.log 2>&1
set -euxo pipefail
BUCKET="$BUCKET"
TAG="$TAG"
BUNDLE_KEY="$BUNDLE_KEY"
S3_PREFIX="$S3_PREFIX"
EXPECTED_V2_PREFIX="$EXPECTED_V2_PREFIX"

cleanup() {
  rc=\$?
  echo "=== FINISHING \$TAG (rc=\$rc) at \$(date -u) ==="
  aws s3 cp /var/log/v2_worker.log "s3://\$BUCKET/logs/\$TAG.log" --region us-east-1 || true
  shutdown -h now
}
trap cleanup EXIT

# Hard 3-hour wall-clock watchdog so a hung mirror or network stall can never leak Spot billing
( sleep 10800; echo "WATCHDOG TIMEOUT"; shutdown -h now ) &

timeout 300 dnf install -y python3-pip gcc gcc-c++ python3-devel >/dev/null
timeout 300 pip3 install --no-cache-dir --quiet "numpy>=1.26,<2.3" "scipy>=1.11,<1.16" "VBBinaryLensing>=3.6"

mkdir -p /opt/binml /tmp/shards
cd /opt/binml
aws s3 cp "s3://\$BUCKET/\$BUNDLE_KEY" ./bundle.tgz --region us-east-1
tar xzf bundle.tgz

python3 - <<'PY'
import sys
import pipeline.v2 as pv2
from pipeline.generators import has_vbb
print("pipeline.v2.__version__ =", pv2.__version__, "| has_vbb =", has_vbb())
assert pv2.__version__.startswith("${EXPECTED_V2_PREFIX}"), f"Wrong v2 version: {pv2.__version__}"
assert has_vbb(), "VBBinaryLensing missing!"
PY

WORKERS=\$(nproc)
for SID in \$(seq $S0 $S1); do
  OUT="/tmp/shards/binml_v2_shard_\$(printf '%04d' "\$SID").npz"
  timeout 1800 python3 -m pipeline.v2.run_shard_v2 \
    --shard-id "\$SID" \
    --n-events "$EVENTS_PER_SHARD" \
    --workers "\$WORKERS" \
    --out "\$OUT"
  uploaded=0
  for attempt in 1 2 3; do
    if aws s3 cp "\$OUT" "s3://\$BUCKET/\$S3_PREFIX/\$(basename "\$OUT")" --region us-east-1; then
      uploaded=1
      break
    fi
    sleep \$((attempt * 5))
  done
  if [ "\$uploaded" -ne 1 ]; then
    echo "ERROR: Failed to upload \$OUT after 3 attempts!"
    exit 4
  fi
  rm -f "\$OUT"
done
echo "ALL SHARDS COMPLETE: $S0..$S1"
EOF

    ID=""
    LAST_ERR=""
    for ITYPE in "${TYPES[@]}"; do
      OUT_ID=$(aws ec2 run-instances --region "$R" \
        --image-id "$AMI" \
        --instance-type "$ITYPE" \
        --count 1 \
        --iam-instance-profile "Name=$PROFILE" \
        --instance-initiated-shutdown-behavior terminate \
        --block-device-mappings "$BDM" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$TAG},{Key=Project,Value=roman-binml-v22}]" \
        --user-data "file://$UD" \
        --instance-market-options "$SPOT" \
        --query "Instances[0].InstanceId" --output text 2>&1 || true)
      if [[ "$OUT_ID" == i-* ]]; then
        ID="$OUT_ID"
        echo "LAUNCHED  $R  $ITYPE  $ID  shards $S0..$S1 ($((SHARDS_PER_NODE * EVENTS_PER_SHARD)) ev)"
        launched=$((launched + 1))
        # Only advance shard_cursor on verified launch so failed Spot launches never leave shard holes!
        shard_cursor=$((S1 + 1))
        break
      else
        LAST_ERR="$OUT_ID"
      fi
    done
    if [ -z "$ID" ]; then
      echo "SKIPPED   $R n$n (shards $S0..$S1 deferred): $LAST_ERR"
      skipped=$((skipped + 1))
    fi
  done
done

TARGET_END=$((START_SHARD + TARGET_NODES * SHARDS_PER_NODE - 1))
echo "=== FLEET SUMMARY: $launched/$TARGET_NODES nodes launched ($((launched * 2)) vCPUs, shards $START_SHARD..$((shard_cursor - 1)) = $((launched * SHARDS_PER_NODE * EVENTS_PER_SHARD)) target events, prefix=$S3_PREFIX) ==="
if [ "$skipped" -gt 0 ]; then
  echo "WARNING: $skipped nodes skipped due to Spot capacity/quota. Unlaunched shard IDs: $shard_cursor..$TARGET_END (rerun with START_SHARD=$shard_cursor)"
fi
