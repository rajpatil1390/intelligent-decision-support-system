#!/bin/bash
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

# Safety net first: power off 4 hours after every boot. Power off means "stopped", so the disk is kept.
cat > /etc/systemd/system/idss-autostop.service <<'EOF'
[Unit]
Description=Stop this server to save money

[Service]
Type=oneshot
ExecStart=/usr/bin/systemctl poweroff
EOF

cat > /etc/systemd/system/idss-autostop.timer <<'EOF'
[Unit]
Description=Stop this server 4 hours after boot

[Timer]
OnBootSec=4h

[Install]
WantedBy=timers.target
EOF

systemctl daemon-reload
systemctl enable --now idss-autostop.timer

apt-get update
apt-get install -y docker.io docker-compose-v2 docker-buildx git
git clone https://github.com/rajpatil1390/intelligent-decision-support-system.git /opt/idss
