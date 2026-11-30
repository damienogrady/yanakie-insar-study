#!/usr/bin/env bash
# Sequential P1 remainder -> P2 -> P3. Stops (non-zero) on any non-complete window.
# Restart-safe: ledgers resume finished pairs and adopt in-flight jobs. Single driver via flock.
set -u
cd "$(dirname "$0")/.."
[ -f "$HOME/.config/insar/cdse.env" ] && { set -a; . "$HOME/.config/insar/cdse.env"; set +a; }
[ "${1:-}" = "--dry-run" ] || : "${CDSE_CLIENT_ID:?CDSE_CLIENT_ID not set: create ~/.config/insar/cdse.env}" "${CDSE_CLIENT_SECRET:?CDSE_CLIENT_SECRET not set}"
mkdir -p runs data/ledger
exec 9>runs/.driver.lock
flock -n 9 || { echo "another driver holds the lock; exiting"; exit 75; }
notify() { bash deploy/notify.sh "$@"; }
[ -e data/ledger/HALT ] && { notify halt "HALT file present"; echo "HALT present"; exit 6; }

sync_ledger() {  # durability hook: set LEDGER_SYNC_DEST (rsync target) to copy after each window
  [ -n "${LEDGER_SYNC_DEST:-}" ] && rsync -a data/ledger/ "$LEDGER_SYNC_DEST/ledger/"
  return 0
}
DRY=""; [ "${1:-}" = "--dry-run" ] && DRY="--dry-run"

for spec in "dual_2019_2021 1500" "dual_2025_present 900" "desc_decade 4000"; do
  set -- $spec
  uv run --extra live python -u scripts/run_window.py "$1" --rest --cap-pu "$2" $DRY >> "runs/$1.log" 2>&1
  rc=$?
  sync_ledger
  if [ $rc -ne 0 ]; then
    notify fail "window $1 stopped with exit code $rc (2=cap,3=deviation,4=job/start failure,5=error,6=HALT)"
    exit $rc
  fi
  notify progress "window $1 finished"
done
uv run python scripts/scan_logs.py || { notify fail "log scan found suspect content"; exit 7; }
notify ok "all windows finished"
