#!/usr/bin/env bash
# Deploy live Roman·BinML v1.5 Observatory Broker to AWS Lightsail (us-east-1, $12/mo small_3_0).
#
# - Same region (us-east-1) as MAST Roman S3 (zero egress fees)
# - Allocates & attaches Static IP (`roman-binml-ip`) + opens ports 80 & 443
# - Downloads code via short-lived 30-min S3 presigned URL (ZERO AWS credentials on Lightsail!)
# - Builds 2-stage Auto-ONNX Docker container (~180 MB RSS, zero PyTorch at runtime)
# - Configures Nginx reverse proxy on port 80 (ready for 1-command `certbot --nginx -d roman.bramhaand.com`)
set -euo pipefail
export AWS_PAGER=""

REGION="us-east-1"
AZ="us-east-1a"
NAME="${LIGHTSAIL_NAME:-roman-binml-broker}"
IP_NAME="${LIGHTSAIL_IP_NAME:-roman-binml-ip}"
BUNDLE="${LIGHTSAIL_BUNDLE:-small_3_0}"
BUCKET="${BINML_V2_BUCKET:-roman-binml-v2-036281891592-us-east-1}"

PRESIGNED_URL=$(aws s3 presign "s3://$BUCKET/code/binml_v2_bundle.tgz" --region us-east-1 --expires-in 1800)

USER_DATA=$(cat <<EOF
#!/bin/bash
exec > /var/log/roman_binml_bootstrap.log 2>&1
set -euxo pipefail

# Add 2 GB swap so Stage-1 PyTorch->ONNX export runs comfortably on 2 GB RAM
fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y docker.io nginx certbot python3-certbot-nginx curl ca-certificates
systemctl enable --now docker nginx

mkdir -p /opt/roman-binml /srv/roman-binml/data
chown -R 10001:10001 /srv/roman-binml/data
cd /opt/roman-binml
curl -fsSL "$PRESIGNED_URL" -o binml_v2_bundle.tgz
tar xzf binml_v2_bundle.tgz
rm -f binml_v2_bundle.tgz

# Build 2-stage Auto-ONNX image (exports & verifies binml-gapaware.onnx; zero PyTorch in runtime!)
docker build -f deploy/Dockerfile -t roman-binml:v1.5 .

docker rm -f roman-binml 2>/dev/null || true
docker run -d --name roman-binml --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -v /srv/roman-binml/data:/data \
  -e BINML_MODE=replay \
  -e BINML_REPLAY_SOURCE=synthetic \
  -e BINML_REPLAY_N_EVENTS=120 \
  -e BINML_BOOTSTRAP_DAYS=32 \
  -e BINML_BROKER_PUBLIC_URL=https://roman.bramhaand.com \
  roman-binml:v1.5

# Nginx reverse proxy on port 80 with rate limits (ready for certbot --nginx -d roman.bramhaand.com)
cat > /etc/nginx/sites-available/roman-binml <<'NGINX'
limit_req_zone \$binary_remote_addr zone=binml_xmatch:10m rate=10r/m;
limit_req_zone \$binary_remote_addr zone=binml_api:10m rate=60r/m;

server {
    listen 80 default_server;
    listen [::]:80 default_server;
    server_name roman.bramhaand.com _;

    client_max_body_size 2m;
    gzip on;
    gzip_types application/json text/csv text/css application/javascript application/atom+xml;

    location ~ ^/api/v1/(alerts/[^/]+/(xmatch|vetting|periodogram)|simulate/|classify/upload) {
        limit_req zone=binml_xmatch burst=6 nodelay;
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 45s;
    }

    location /api/ {
        limit_req zone=binml_api burst=30 nodelay;
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }
}
NGINX

rm -f /etc/nginx/sites-enabled/default
ln -sf /etc/nginx/sites-available/roman-binml /etc/nginx/sites-enabled/roman-binml
nginx -t && systemctl reload nginx
echo "ROMAN-BINML LIGHTSAIL BOOTSTRAP COMPLETE at \$(date -u)"
EOF
)

if aws lightsail get-instance --region "$REGION" --instance-name "$NAME" >/dev/null 2>&1; then
  echo "Lightsail instance $NAME already exists in $REGION"
else
  aws lightsail create-instances \
    --region "$REGION" \
    --instance-names "$NAME" \
    --availability-zone "$AZ" \
    --blueprint-id ubuntu_24_04 \
    --bundle-id "$BUNDLE" \
    --user-data "$USER_DATA" \
    --tags key=Project,value=roman-binml >/dev/null
  echo "Created Lightsail instance $NAME ($BUNDLE in $AZ)"
fi

echo "Waiting for $NAME to reach running state..."
for _ in $(seq 1 30); do
  ST=$(aws lightsail get-instance-state --region "$REGION" --instance-name "$NAME" --query "state.name" --output text)
  [ "$ST" = "running" ] && break
  sleep 4
done

# Allocate & attach Static IP
if ! aws lightsail get-static-ip --region "$REGION" --static-ip-name "$IP_NAME" >/dev/null 2>&1; then
  aws lightsail allocate-static-ip --region "$REGION" --static-ip-name "$IP_NAME" >/dev/null
fi
aws lightsail attach-static-ip --region "$REGION" --static-ip-name "$IP_NAME" --instance-name "$NAME" 2>/dev/null || true

# Open ports 22, 80, 443
aws lightsail put-instance-public-ports --region "$REGION" --instance-name "$NAME" \
  --port-infos '[{"fromPort":22,"toPort":22,"protocol":"tcp"},{"fromPort":80,"toPort":80,"protocol":"tcp"},{"fromPort":443,"toPort":443,"protocol":"tcp"}]' >/dev/null

STATIC_IP=$(aws lightsail get-static-ip --region "$REGION" --static-ip-name "$IP_NAME" --query "staticIp.ipAddress" --output text)
echo "=== LIGHTSAIL READY ==="
echo "Instance  : $NAME ($BUNDLE, $REGION)"
echo "Static IP : $STATIC_IP"
echo "HTTP URL  : http://$STATIC_IP/  (Docker ONNX build completes in ~3-4 min)"
echo "DNS Step  : Add A record roman.bramhaand.com -> $STATIC_IP"
echo "HTTPS Step: SSH into $NAME and run: sudo certbot --nginx -d roman.bramhaand.com"
