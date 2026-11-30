#!/usr/bin/env bash
# Run from a systemd timer (every few minutes) while the driver is active.
# Copies the ledger (job ids/status only) and results off the VM. Destination is read from env.
set -u
cd "$(dirname "$0")/.."
: "${LEDGER_SYNC_DEST:?set e.g. user@host:/backup/yanakie}"
rsync -a data/ledger/ "$LEDGER_SYNC_DEST/ledger/"
rsync -a runs/ "$LEDGER_SYNC_DEST/runs/"
