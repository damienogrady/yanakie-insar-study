"""Owner-approved live openEO run for one window (DESIGN-A 8.3). Credentials from env only.

Usage: source ~/.config/insar/cdse.env &&
  uv run python scripts/run_window.py dual_2019_2021 --probe
  uv run python scripts/run_window.py dual_2019_2021 --rest --cap-pu 1800

Resumable ledger in data/ledger/<window>.json (job ids, status, PU costs; no URLs/secrets).
Never prints asset hrefs. Stops submitting if the PU cap would be exceeded or the first
results deviate from the expected cost per pair.

Exit codes: 0 all pairs done; 2 cap reached; 3 cost deviation (writes data/ledger/HALT, which
blocks every later run until the owner deletes it); 4 a job errored/cancelled; 5 unexpected
error (only the exception type is printed, never its message); 6 HALT file present.
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import openeo

from yanakie.catalogue.inventory import load_inventory
from yanakie.catalogue.pairs import window_pairs
from yanakie.config import load_windows
from yanakie.pipeline.openeo_graphs import UDP_NAMESPACE, build_interferogram_arguments

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PU = 10.0
MAX_CONCURRENT = 2
WORKING_LIMIT_PU = 23_200.0  # across all windows; hard ceiling is 29,000
HALT = ROOT / "data" / "ledger" / "HALT"


def _args(st, pair, win):  # noqa: ANN001, ANN202
    a = build_interferogram_arguments(st, [pair], win)
    a.update(n_rg_looks=4, n_az_looks=1)
    return a


def main() -> int:
    """Submit pairs for one window within the PU cap; update the ledger; return exit code."""
    ap = argparse.ArgumentParser()
    ap.add_argument("window")
    ap.add_argument("--probe", action="store_true", help="one (shortest-baseline) pair per stack")
    ap.add_argument("--rest", action="store_true", help="all pairs not yet finished")
    ap.add_argument("--cap-pu", type=float, required=True, help="max PU this invocation may use")
    ap.add_argument("--dry-run", action="store_true", help="plan only; no connection, no jobs")
    ns = ap.parse_args()
    if HALT.exists():
        print(f"HALT file present ({HALT.name}); owner must clear it. Not running.")
        sys.exit(6)
    win = next(w for w in load_windows(ROOT / "configs") if w.window_id == ns.window)
    inv, _ = load_inventory(sorted(glob.glob(str(ROOT / "data/inventory/*_slc_granules.csv"))))
    plan = window_pairs(inv, win)
    led_path = ROOT / "data" / "ledger" / f"{ns.window}.json"
    led_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(led_path.read_text()) if led_path.exists() else {}

    # A pair already done (or running) in any window's ledger is reused, never re-run.
    stacks = {s.stack_id: s for w in load_windows(ROOT / "configs") for s in w.stacks}
    done_elsewhere: set[tuple] = set()
    for lp in (ROOT / "data" / "ledger").glob("*.json"):
        if lp == led_path:
            continue
        for kk, vv in json.loads(lp.read_text()).items():
            sid, d1, d2 = kk.split("|")
            if vv.get("status") in ("finished", "running") and sid in stacks:
                s_ = stacks[sid]
                done_elsewhere.add((s_.relative_orbit, s_.burst_id, d1, d2))

    todo = []
    for st in win.stacks:
        pairs = plan[st.stack_id]
        if ns.probe:
            pairs = sorted(pairs, key=lambda p: (p[1] > p[0], p))[:1]
        for p in pairs:
            k = f"{st.stack_id}|{p[0]}|{p[1]}"
            if (st.relative_orbit, st.burst_id, p[0], p[1]) in done_elsewhere:
                continue
            if ledger.get(k, {}).get("status") not in ("finished", "running"):
                todo.append((k, st, p))
    spent = sum(v.get("pu", 0) or 0 for v in ledger.values())
    total_all = sum(
        (v.get("pu") or 0)
        for lp in (ROOT / "data" / "ledger").glob("*.json")
        for v in json.loads(lp.read_text()).values()
    )
    print(f"{len(todo)} pairs to run; ledger PU this window: {spent}; all windows: {total_all}")
    if ns.dry_run:
        print(f"dry run: would submit up to {len(todo)} pairs (cap {ns.cap_pu} PU); exiting")
        return 0

    c = openeo.connect("openeo.dataspace.copernicus.eu")
    c.authenticate_oidc_client_credentials(
        client_id=os.environ["CDSE_CLIENT_ID"], client_secret=os.environ["CDSE_CLIENT_SECRET"]
    )

    def save() -> None:
        tmp = led_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ledger, indent=1, default=str))
        os.replace(tmp, led_path)  # atomic: a crash never leaves a truncated ledger

    used = 0.0
    running: dict[str, tuple] = {}
    queue = list(todo)
    for k, v in ledger.items():  # adopt jobs still running from an earlier invocation
        if v.get("status") in ("running", "submitting"):
            j = c.job(v["job_id"])
            if v["status"] == "submitting" and j.status() == "created":
                j.start()  # crashed between create and start: start it, never re-create
            v["status"] = "running"
            running[k] = (j, time.time())
    save()
    halt = False
    code = 0

    while queue or running:
        while queue and not halt and len(running) < MAX_CONCURRENT:
            projected = used + EXPECTED_PU * (len(running) + 1)
            if projected > ns.cap_pu or total_all + projected > WORKING_LIMIT_PU:
                print("cap reached; not submitting more")
                halt = True
                code = code or 2
                queue = []
                break
            k, st, p = queue.pop(0)
            cube = c.datacube_from_process(
                "sentinel1_sar_interferogram",
                namespace=UDP_NAMESPACE,
                **_args(st, p, win),
            )
            job = cube.create_job(title=f"yanakie {k}", out_format="GTiff")
            # Record the job id BEFORE starting so a crash/VM loss can never cause a resubmit.
            ledger[k] = {"job_id": job.job_id, "status": "submitting", "burst_id": st.burst_id}
            save()
            started = False
            for _ in range(3):  # e.g. 429 concurrency/rate limit: back off 5 min and retry
                try:
                    job.start()
                    started = True
                    break
                except openeo.rest.OpenEoApiPlainError as exc:
                    print(f"start refused ({exc.http_status_code}); retrying in 5 min")
                    time.sleep(300)
            if not started:  # stays "submitting"; adopted and started on the next run
                halt, queue, code = True, [], 4
                break
            ledger[k]["status"] = "running"
            running[k] = (job, time.time())
            save()
        time.sleep(20)
        for k, (job, t0) in list(running.items()):
            stt = job.status()
            if stt not in ("finished", "error", "canceled"):
                continue
            info = job.describe()
            pu = info.get("costs")
            ledger[k].update(
                status=stt, wall_s=round(time.time() - t0), pu=pu, usage=info.get("usage")
            )
            if stt == "finished":
                out = ROOT / "runs" / ns.window / k.replace("|", "_")
                out.mkdir(parents=True, exist_ok=True)
                job.get_results().download_files(str(out))
            used += float(pu or 0)
            if stt != "finished":
                halt, queue, code = True, [], 4
            del running[k]
            save()
            print(f"{k}: {stt} PU={pu} wall={ledger[k]['wall_s']}s (window used {used})")
            if pu and abs(float(pu) - EXPECTED_PU) > 0.5 * EXPECTED_PU:
                print("COST DEVIATES materially from 10 PU/pair; halting new submissions")
                halt, queue, code = True, [], 3
                HALT.write_text(f"cost deviation in {k}: PU={pu}\n")
    print(f"done; PU used this run: {used}; exit code {code}")
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - never print messages (may embed URLs/tokens)
        print(f"unexpected error: {type(exc).__name__}")
        sys.exit(5)
