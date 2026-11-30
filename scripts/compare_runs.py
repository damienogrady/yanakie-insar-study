#!/usr/bin/env python3
"""Compare VM runs/ with local runs/ and list VM files verifiably safe to delete.

Read-only on both sides and never deletes anything. No network except two ssh calls
(find, then sha256sum of candidates). Never reads file contents of ledgers or job-results.json.
"""

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAFE, MISSING, DIFFERS, PROTECTED = "SAFE_TO_DELETE", "MISSING_LOCALLY", "DIFFERS", "PROTECTED"
PAIR_SUFFIXES = (".tif", ".tiff")


def is_pair_output(rel):
    """Only top-level-subdirectory GeoTIFFs count as finished pair outputs."""
    p = Path(rel)
    return len(p.parts) >= 2 and p.suffix.lower() in PAIR_SUFFIXES and not p.name.startswith(".")


def classify(rel, vm, local, vm_sha, local_sha, now, min_age_s):
    """Classify one VM file.

    vm/local are (size, mtime) or None; shas may be None when unknown (=> never SAFE).
    """
    if not is_pair_output(rel):
        return PROTECTED, "not a finished pair output (ledger/log/lock/config/state)"
    size, mtime = vm
    if now - mtime < min_age_s:
        return PROTECTED, "modified recently: may still be written"
    if local is None:
        return MISSING, "not present locally"
    if local[0] != size:
        return DIFFERS, f"size {size} on VM vs {local[0]} local"
    if vm_sha is None or local_sha is None:
        return DIFFERS, "checksum unavailable: cannot verify"
    if vm_sha != local_sha:
        return DIFFERS, "sha256 mismatch"
    return SAFE, "identical size and sha256"


def ssh(host, remote_cmd, stdin=None):
    """Run a read-only command on the VM, failing loudly."""
    r = subprocess.run(["ssh", host, remote_cmd], input=stdin, capture_output=True, check=False)
    if r.returncode:
        sys.exit(f"ssh failed ({r.returncode}): {r.stderr.decode(errors='replace')[:300]}")
    return r.stdout


def vm_listing(host, vm_runs):
    """Map relative path -> (size, mtime) for every VM file."""
    out = ssh(host, f"cd {shlex.quote(vm_runs)} && find . -type f -printf '%P\\t%s\\t%T@\\n'")
    files = {}
    for line in out.decode().splitlines():
        rel, size, mtime = line.rsplit("\t", 2)
        files[rel] = (int(size), float(mtime))
    return files


def vm_hashes(host, vm_runs, rels):
    """sha256 of the given VM files."""
    if not rels:
        return {}
    out = ssh(
        host,
        f"cd {shlex.quote(vm_runs)} && xargs -0 -r sha256sum --",
        stdin="\0".join(rels).encode() + b"\0",
    )
    return {ln[66:]: ln[:64] for ln in out.decode().splitlines() if len(ln) > 66}


def local_sha(path):
    """sha256 of a local file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    """Run the comparison."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default=os.environ.get("INSAR_VM"), help="user@vm (or $INSAR_VM)")
    default_runs = os.environ.get("INSAR_VM_RUNS", "yanakie-insar-study/runs")
    ap.add_argument("--vm-runs", default=default_runs)
    ap.add_argument("--local-runs", default=str(ROOT / "runs"), help="local runs/ directory")
    ap.add_argument("--min-age-min", type=float, default=60, help="newer files are PROTECTED")
    ap.add_argument("--out", default="safe_to_delete.txt")
    ap.add_argument("--emit-delete-script", metavar="FILE", help="write an rm script to inspect")
    a = ap.parse_args(argv)
    if not a.host:
        sys.exit("set --host user@vm or INSAR_VM (see deploy/RUNBOOK.md)")
    local_root = Path(a.local_runs)
    if not local_root.is_dir():
        sys.exit(f"local runs dir not found: {local_root}")

    now = time.time()
    vm = vm_listing(a.host, a.vm_runs)
    # Hash only candidates whose size already matches a local file.
    cand = [
        r
        for r, v in vm.items()
        if is_pair_output(r)
        and (local_root / r).is_file()
        and (local_root / r).stat().st_size == v[0]
        and now - v[1] >= a.min_age_min * 60
    ]
    vsha = vm_hashes(a.host, a.vm_runs, cand)
    res = {}
    for rel, (size, mtime) in vm.items():
        lp = local_root / rel
        loc = (lp.stat().st_size, lp.stat().st_mtime) if lp.is_file() else None
        lsha = local_sha(lp) if rel in vsha else None
        res[rel] = classify(rel, (size, mtime), loc, vsha.get(rel), lsha, now, a.min_age_min * 60)

    for cls in (SAFE, MISSING, DIFFERS, PROTECTED):
        items = [r for r, (c, _) in res.items() if c == cls]
        gb = sum(vm[r][0] for r in items) / 1e9
        print(f"{cls:16s} {len(items):6d} files {gb:9.2f} GB")
    for rel, (c, why) in sorted(res.items()):
        if c in (DIFFERS, MISSING) and is_pair_output(rel):
            print(f"  !! {c}: {rel} ({why}) - DO NOT DELETE")
    safe = sorted(r for r, (c, _) in res.items() if c == SAFE)
    Path(a.out).write_text("".join(f"{r}\n" for r in safe))
    print(f"wrote {len(safe)} paths (relative to VM {a.vm_runs}) to {a.out}. Nothing was deleted.")
    print(
        "CAUTION: SAFE means identical to the local copy NOW. Back up local runs/ first; "
        "a running job's inputs are not checked here."
    )
    if a.emit_delete_script:
        lines = [
            "#!/usr/bin/env bash",
            "# REVIEW FIRST. Run on the VM manually.",
            "set -eu",
            f"cd {shlex.quote(a.vm_runs)}",
        ]
        lines += [f"rm -v -- {shlex.quote(r)}" for r in safe]
        Path(a.emit_delete_script).write_text("\n".join(lines) + "\n")
        print(f"wrote review-only delete script {a.emit_delete_script} (not executed)")


if __name__ == "__main__":
    main()
