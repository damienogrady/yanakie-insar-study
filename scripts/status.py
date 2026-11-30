#!/usr/bin/env python3
"""Read-only status of the queue: service, driver, ledger, PU, log, HALT. No network, no secrets."""

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "data" / "ledger"
RUNS = ROOT / "runs"
WORKING, HARD = 23_200.0, 29_000.0


def run(*cmd):
    """Run a command; return (returncode, stdout) or (None, "") on failure."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return r.returncode, r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None, ""


def age(secs):
    """Format seconds as a short age string."""
    secs = int(secs)
    if secs < 120:
        return f"{secs}s"
    if secs < 7200:
        return f"{secs // 60} min"
    return f"{secs / 3600:.1f} h"


def main():
    """Print the queue/ledger status summary."""
    now = time.time()
    rc, out = run("systemctl", "--user", "is-active", "yanakie-queue")
    svc = out if out else "unknown (systemctl --user unavailable or unit not installed)"
    _, pids = run("pgrep", "-f", "scripts/run_window.py")
    _, qpids = run("pgrep", "-f", "deploy/vm_queue.sh")
    driver = bool(pids)
    halt = (LEDGER / "HALT").exists()

    print("== Yanakie queue status ==")
    print(f"service (systemd --user): {svc}")
    print(
        "driver process running:   "
        + (f"YES (pid {pids.replace(chr(10), ',')})" if driver else "no")
    )
    if qpids and svc != "active":
        print("  note: vm_queue.sh is running outside systemd (manual/tmux start)")
    print(
        "HALT file present:        "
        + (f"YES - {(LEDGER / 'HALT').read_text().strip()}" if halt else "no")
    )

    print("\nLedger per window (finished / running / failed / other, PU):")
    total_pu = 0.0
    tot = {"finished": 0, "running": 0, "failed": 0, "other": 0}
    for lp in sorted(LEDGER.glob("*.json")):
        led = json.loads(lp.read_text())
        c = {"finished": 0, "running": 0, "failed": 0, "other": 0}
        pu = 0.0
        for v in led.values():
            st = v.get("status")
            c[st if st in c else "other"] += 1
            pu += float(v.get("pu") or 0)
        total_pu += pu
        for k in c:
            tot[k] += c[k]
        print(
            f"  {lp.stem:20s} {c['finished']:4d} / {c['running']:3d} / {c['failed']:3d} / {c['other']:3d}   {pu:8.1f} PU"
        )
    print(
        f"  {'TOTAL':20s} {tot['finished']:4d} / {tot['running']:3d} / {tot['failed']:3d} / {tot['other']:3d}   {total_pu:8.1f} PU"
    )
    print(
        f"PU spent {total_pu:.1f} of {WORKING:,.0f} working ({100 * total_pu / WORKING:.1f}%), "
        f"{HARD:,.0f} hard cap ({100 * total_pu / HARD:.1f}%)"
    )

    logs = sorted(RUNS.glob("*.log"), key=lambda p: p.stat().st_mtime) if RUNS.exists() else []
    last_age = None
    if logs:
        lg = logs[-1]
        last_age = now - lg.stat().st_mtime
        lines = [ln for ln in lg.read_text(errors="replace").splitlines() if ln.strip()]
        print(f"\nLast log: runs/{lg.name}, updated {age(last_age)} ago")
        print(f"  > {lines[-1][:200] if lines else '(empty)'}")
    else:
        print("\nLast log: none (runs/*.log not found; the driver has not run on this machine)")

    if halt:
        nxt = "HALT present: read data/ledger/HALT, investigate, then delete it (RUNBOOK Troubleshooting)."
    elif driver and last_age is not None and last_age > 3600:
        nxt = "Driver running but log silent >60 min: check `journalctl --user -u yanakie-queue -n 50`."
    elif driver:
        nxt = (
            "Running. Quiet log periods of 10+ min are normal; worry only after 60+ min of silence."
        )
    elif svc == "active":
        nxt = "Service active but no driver: probably in the 5-min restart wait; check journalctl."
    elif tot["running"]:
        nxt = "Not running; start it (RUNBOOK step 6). Running jobs are adopted, not resubmitted."
    else:
        nxt = "Not running; if windows are unfinished start it (RUNBOOK step 6), otherwise go to step 9."
    print(f"\nNext expected action: {nxt}")


if __name__ == "__main__":
    main()
