#!/usr/bin/env bash
# Set up the Pramana demo on an Oracle Cloud "Always Free" Ampere A1 VM
# (Ubuntu 22.04 or 24.04, arm64, 4 OCPU / 24 GB RAM, boot volume >= 100 GB).
#
#   git clone https://github.com/Rithish-2914/pramana && cd pramana
#   bash deploy/oracle_setup.sh <public-ip>
#
# Builds the root Dockerfile (downloads ~14 GB of models; 30-60 min), runs it on
# localhost:7860, and puts Caddy in front with an automatic HTTPS certificate for
# https://<public-ip>.sslip.io (sslip.io is a free DNS name that points at the IP).
# Run it inside tmux so a dropped SSH connection doesn't stop the build.
set -euo pipefail

IP="${1:?usage: bash deploy/oracle_setup.sh <public-ip>}"
HOST="${IP//./-}.sslip.io"
cd "$(dirname "$0")/.."

echo "== 1/5 Docker"
if ! command -v docker >/dev/null; then
  sudo apt-get update -y
  sudo apt-get install -y docker.io
  sudo systemctl enable --now docker
fi

echo "== 2/5 Open ports 80 and 443 in the VM firewall"
# Oracle's Ubuntu images ship iptables rules that reject everything except SSH.
# (The VCN security list in the Oracle console must allow 80 and 443 too.)
sudo apt-get install -y iptables-persistent netfilter-persistent >/dev/null 2>&1 || true
for port in 80 443; do
  sudo iptables -C INPUT -p tcp --dport "$port" -m state --state NEW -j ACCEPT 2>/dev/null \
    || sudo iptables -I INPUT 1 -p tcp --dport "$port" -m state --state NEW -j ACCEPT
done
sudo netfilter-persistent save || true

echo "== 3/5 Build the app image (slow the first time: model downloads)"
sudo docker build -t pramana .

echo "== 4/5 Start the app"
sudo docker rm -f pramana >/dev/null 2>&1 || true
# Ampere Altra cores have no bfloat16 instructions, so float32 is used here (11.5 GB of the 24 GB).
sudo docker run -d --name pramana --restart unless-stopped -p 127.0.0.1:7860:7860 \
  -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e AYURPARAM_CPU_DTYPE=float32 pramana

echo "== 5/5 HTTPS (Caddy)"
sudo docker rm -f caddy >/dev/null 2>&1 || true
sudo docker run -d --name caddy --restart unless-stopped --network host -v caddy_data:/data \
  caddy:2 caddy reverse-proxy --from "$HOST" --to localhost:7860

echo
echo "Waiting for the app to load the models (a few minutes)..."
for _ in $(seq 1 120); do
  if curl -sf localhost:7860/api/health >/dev/null; then
    echo "App is up:  https://$HOST"
    echo "Logs:       sudo docker logs -f pramana"
    exit 0
  fi
  sleep 10
done
echo "Not up after 20 minutes. Check: sudo docker logs pramana | tail -50"
exit 1
