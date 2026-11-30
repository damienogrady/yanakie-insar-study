#!/usr/bin/env bash
# One-time VM setup (Debian/Ubuntu). Does not create or print credentials.
set -euo pipefail
sudo apt-get update -y && sudo apt-get install -y git curl rsync tmux util-linux
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
uv sync --extra live
mkdir -p "$HOME/.config/insar" runs
# Install the systemd USER units (the queue is a user service, not a system one) and keep it alive after logout.
mkdir -p "$HOME/.config/systemd/user"
cp deploy/yanakie-queue.service deploy/yanakie-ledger-sync.service deploy/yanakie-ledger-sync.timer "$HOME/.config/systemd/user/"
sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload || echo "systemctl --user failed: log in via a normal ssh session (not su/sudo) and run: systemctl --user daemon-reload"
echo "Now create ~/.config/insar/cdse.env (chmod 600) with CDSE_CLIENT_ID / CDSE_CLIENT_SECRET exports."
