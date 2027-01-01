#!/usr/bin/env bash
# Set up Video Transcript Studio on a fresh Ubuntu 24.04 server (AWS EC2, Oracle Cloud or any other host),
# with a free HTTPS address such as https://203-0-113-7.sslip.io. Run it on the server:
#
#   curl -fsSL https://raw.githubusercontent.com/VishwaPrerepa/Video-Transcript-Studio/main/transcript_studio/deploy/server.sh | sudo bash
#
# Run it again to update the site to the latest code. To let a front door such as a Vercel address use the
# site, pass that address: ... | sudo bash -s -- https://your-project.vercel.app
# The host's own firewall (AWS security group, Oracle security list) must allow TCP ports 80 and 443.
set -euo pipefail

FRONT="${1:-}"
REPO="https://github.com/VishwaPrerepa/Video-Transcript-Studio.git"
CODE=/opt/video-transcript-studio

echo "== Swap: extra memory on disk for the one-time model conversion (about 7 GB at its peak)"
if [ -z "$(swapon --show --noheadings)" ]; then
    fallocate -l 8G /swapfile
    chmod 600 /swapfile
    mkswap /swapfile
    swapon /swapfile
    grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "== Docker and git"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q docker.io docker-buildx git curl
systemctl enable --now docker

echo "== Ports 80 and 443 in the server's own firewall (Oracle's Ubuntu images block them)"
if grep -q -- "-j REJECT" <<<"$(iptables -S INPUT 2>/dev/null || true)"; then
    for port in 80 443; do
        iptables -C INPUT -p tcp --dport "$port" -j ACCEPT 2>/dev/null || iptables -I INPUT 1 -p tcp --dport "$port" -j ACCEPT
    done
    if command -v netfilter-persistent >/dev/null; then netfilter-persistent save; fi
fi

echo "== Code"
if [ -d "$CODE/.git" ]; then
    git -C "$CODE" pull --ff-only
else
    git clone --depth 1 "$REPO" "$CODE"
fi

echo "== Building the site (10 to 30 minutes: it downloads and checks about 3 GB of models)"
docker build -t video-transcript-studio -f "$CODE/transcript_studio/deploy/Dockerfile" "$CODE"

IP="${PUBLIC_IP:-$(curl -fsS https://checkip.amazonaws.com)}"
HOST="${IP//./-}.sslip.io"

echo "== Starting the site at https://$HOST"
docker rm -f video-transcript-studio >/dev/null 2>&1 || true
docker run -d --name video-transcript-studio --restart unless-stopped -p 127.0.0.1:7860:7860 \
    -e TRANSCRIPT_API_ORIGIN="https://$HOST" ${FRONT:+-e TRANSCRIPT_ALLOW_ORIGINS="$FRONT"} \
    video-transcript-studio
# Caddy answers on ports 80 and 443 and gets a free HTTPS certificate for the sslip.io name.
docker rm -f caddy >/dev/null 2>&1 || true
docker run -d --name caddy --restart unless-stopped --network host -v caddy-data:/data \
    caddy:2 caddy reverse-proxy --from "$HOST" --to 127.0.0.1:7860

echo "== Waiting for the site to answer"
for _ in $(seq 60); do
    if curl -fsS -o /dev/null "https://$HOST/"; then
        echo "The site is up: https://$HOST"
        exit 0
    fi
    sleep 5
done
echo "The site did not answer at https://$HOST within 5 minutes. Check that ports 80 and 443 are open in the host's firewall, then see: docker logs caddy; docker logs video-transcript-studio" >&2
exit 1
