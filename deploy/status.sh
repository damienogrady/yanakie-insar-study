#!/usr/bin/env bash
# Read-only status (no network, no secrets). Needs only python3, not uv.
exec python3 "$(dirname "$0")/../scripts/status.py" "$@"
