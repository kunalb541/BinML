#!/usr/bin/env bash
# Multi-Region Self-Terminating Free-Tier-Eligible AWS Spot Fleet for 10-Class BinML v2 Shards.
#
# Uses 4 x c7i-flex.large (or m7i-flex.large) 2-vCPU Spot nodes across 9 AWS regions
# (36 nodes = 72 Intel Sapphire Rapids vCPUs within each region's 8-vCPU Spot quota!),
# writing compressed 9-channel .npz shards directly to us-east-1 S3 and auto-terminating
# immediately on completion or error.
set -euo pipefail
export AWS_PAGER=""

BUCKET="${BINML_V2_BUCKET:?Set BINML_V2_BUCKET to your private S3 bucket name}"
S3_PREFIX="${BINML_V2_PREFIX:-shards_v21}"
PROFILE="${BINML_V2_PROFILE:-roman-binml-v2-worker}"
NODES_PER_REGION="${NODES_PER_REGION:-4}"
SHARDS_PER_NODE="${SHARDS_PER_NODE:-4}"
EVENTS_PER_SHARD="${EVENTS_PER_SHARD:-10000}"
START_SHARD="${START_SHARD:-0}"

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

TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

launched=0
shard_cursor=$START_SHARD

for R in "${REGIONS[@]}"; do
  AMI=$(aws ssm get-parameter --region "$R" \
    --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)

  for ((n=0; n<NODES_PER_REGION; n++)); do
    S0=$shard_cursor
    S1=$((S0 + SHARDS_PER_NODE - 1))
    shard_cursor=$((S1 + 1))
    TAG="binml-v21-${R}-n${n}-s${S0}-${S1}"

    UD="$TMPD/ud_${R}_${n}.sh"
    cat > "$UD" <<EOF
#!/bin/bash
exec > /var/log/v2_worker.log 2>&1
set -uxo pipefail
BUCKET="$BUCKET"
TAG="$TAG"

cleanup() {
  echo "=== FINISHING \$TAG at \$(date -u) ==="
  aws s3 cp /var/log/v2_worker.log "s3://\$BUCKET/logs/\$TAG.log" --region us-east-1 || true
  shutdown -h now
}
trap cleanup EXIT

dnf install -y python3-pip gcc gcc-c++ python3-devel >/dev/null
pip3 install --no-cache-dir --quiet numpy scipy VBBinaryLensing

mkdir -p /opt/binml /tmp/shards
cd /opt/binml
aws s3 cp "s3://\$BUCKET/code/binml_v2_bundle.tgz" . --region us-east-1
tar xzf binml_v2_bundle.tgz

python3 -c "from pipeline.generators import has_vbb; import sys; print('has_vbb=', has_vbb()); sys.exit(0 if has_vbb() else 3)"

WORKERS=\$(nproc)
for SID in \$(seq $S0 $S1); do
  OUT="/tmp/shards/binml_v2_shard_\$(printf '%04d' "\$SID").npz"
  timeout 1800 python3 -m pipeline.v2.run_shard_v2 \
    --shard-id "\$SID" \
    --n-events "$EVENTS_PER_SHARD" \
    --workers "\$WORKERS" \
    --out "\$OUT"
  aws s3 cp "\$OUT" "s3://\$BUCKET/$S3_PREFIX/\$(basename "\$OUT")" --region us-east-1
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
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$TAG},{Key=Project,Value=roman-binml-v2}]" \
        --user-data "file://$UD" \
        --instance-market-options "$SPOT" \
        --query "Instances[0].InstanceId" --output text 2>&1 || true)
      if [[ "$OUT_ID" == i-* ]]; then
        ID="$OUT_ID"
        echo "LAUNCHED  $R  $ITYPE  $ID  shards $S0..$S1 ($((SHARDS_PER_NODE * EVENTS_PER_SHARD)) ev)"
        launched=$((launched + 1))
        break
      else
        LAST_ERR="$OUT_ID"
      fi
    done
    if [ -z "$ID" ]; then
      echo "SKIPPED   $R n$n: $LAST_ERR"
    fi
  done
done

echo "=== FLEET SUMMARY: $launched nodes launched ($((launched * 2)) vCPUs, $((launched * SHARDS_PER_NODE * EVENTS_PER_SHARD)) target events) ==="
