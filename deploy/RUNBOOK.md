# VM runbook (openEO queue)

Follow the steps **in order**. Each step says what to type and what you should see.
No credentials live in this repo or its history; you type them on the VM only.

Rules that never change: only **one** machine drives at a time; never delete
`data/ledger/*.json`; PU budget is 23,200 working / 29,000 hard cap.

## 1. Provision the VM (you do this)

Any Debian/Ubuntu VM (2 vCPU / 4 GB is plenty; it only polls and downloads). Log in with a
normal SSH session as a non-root user with `sudo`:

```bash
ssh <user>@<vm-ip>
```

The VM user needs GitHub access to **two private repos** (this one and `insar-geodesy-core`,
which `uv` fetches over SSH). Add a read-only deploy key / your key to the VM and check:

```bash
ssh -T git@github.com
```
Expected: `Hi <name>! You've successfully authenticated...`

## 2. Clone the repo (must be `~/yanakie-insar-study`)

```bash
cd ~ && git clone git@github.com:damienogrady/yanakie-insar-study.git
cd ~/yanakie-insar-study && git log --oneline | head -1
```
Expected: the latest commit. The systemd unit hard-codes `%h/yanakie-insar-study`, so the
folder name and location matter.

## 3. Run setup (installs tools, uv, Python deps, systemd user units, linger)

```bash
cd ~/yanakie-insar-study && bash deploy/setup_vm.sh
```
Expected (last line): `Now create ~/.config/insar/cdse.env ...`. Then confirm:

```bash
export PATH="$HOME/.local/bin:$PATH"; command -v uv; loginctl show-user $USER -p Linger
ls ~/.config/systemd/user/
```
Expected: a path to `uv`; `Linger=yes`; `yanakie-ledger-sync.service  yanakie-ledger-sync.timer  yanakie-queue.service`.

## 4. Add credentials (on the VM only)

```bash
mkdir -p ~/.config/insar && umask 077
nano ~/.config/insar/cdse.env
```
Contents (two lines, your real values):
```
export CDSE_CLIENT_ID=...
export CDSE_CLIENT_SECRET=...
```
```bash
chmod 600 ~/.config/insar/cdse.env && ls -l ~/.config/insar/cdse.env
```
Expected: `-rw------- ... cdse.env`. S3 keys and `~/.cdsapirc` are NOT needed.

Optional alerts / off-VM copy: create `~/.config/insar/alerts.env` (mode 600) with any of
`HEALTHCHECK_URL=...`, `ALERT_EMAIL=...`, `LEDGER_SYNC_DEST=user@host:/path` (plain `KEY=value`
lines, no `export`).

## 5. Pre-flight dry-run (no network, no jobs, no PU)

```bash
cd ~/yanakie-insar-study && git pull && bash deploy/status.sh
bash deploy/vm_queue.sh --dry-run; echo "exit=$?"; tail -n 8 runs/*.log
```
Expected: status shows `finished 31 / running 2` (or later counts) and `HALT file present: no`;
log lines read `N pairs to run ... dry run: would submit up to N pairs ...`; `exit=0`.
The ledger handover is automatic: `data/ledger/*.json` is committed (job ids and status only),
so finished pairs are skipped and in-flight "running" jobs are adopted, never resubmitted.
If it fails, go to **Troubleshooting** before continuing.

## 6. Start the service

```bash
systemctl --user daemon-reload
systemctl --user enable --now yanakie-queue
systemctl --user enable --now yanakie-ledger-sync.timer   # only if LEDGER_SYNC_DEST is set
```
No output is normal. **No systemd?** Use the manual fallback (6b) instead — never both.

### 6b. Manual / foreground fallback (tmux)

```bash
tmux new -s queue
cd ~/yanakie-insar-study && bash deploy/vm_queue.sh
```
Detach with `Ctrl-b d`; re-attach with `tmux attach -t queue`. Output goes to `runs/<window>.log`
(the script prints nothing itself, so a silent terminal is normal). This survives SSH logout but
not a VM reboot, and does not auto-restart. `screen` works the same way.

## 7. Verify it is running (do this every time you start)

```bash
systemctl --user is-active yanakie-queue    # expect: active
bash deploy/status.sh
journalctl --user -u yanakie-queue -n 20 --no-pager
```
Expected: `active`; status shows `driver process running: YES (pid ...)`; and within a minute
`tail -n 5 runs/*.log` shows `N pairs to run` / submit / status lines.
If it is `failed`/`inactive` or the driver is "no" after 1 minute, see **Troubleshooting**.

## 8. Monitor

```bash
bash deploy/status.sh                      # one-screen summary + "next expected action"
journalctl --user -u yanakie-queue -f      # live service output (Ctrl-C to stop watching)
tail -f ~/yanakie-insar-study/runs/*.log   # driver log (the useful one)
```
`status.sh` is read-only: no network, no secrets. It shows service/driver state, finished /
running / failed per window, PU spent vs 23,200 working / 29,000 hard cap, last log line
and its age, HALT, and what to do next. Safeguards, so you know what is automatic:

- 429 (rate/concurrency limit): waits 5 min, 3 tries, then exits 4 and systemd restarts it after 5 min.
- PU deviates >50% from 10/pair: writes `data/ledger/HALT` and exits 3; nothing runs until you delete it.
- Caps per window 1500 / 900 / 4000 PU; overall 23,200 working, 29,000 hard.
- Exit codes: 0 done, 2 cap, 3 deviation, 4 job/start failure, 5 error, 6 HALT, 7 log scan, 75 lock held.
  Systemd does not restart on 2/3/6/7. The queue runs windows in order and stops at the first non-zero exit.
- Ledger job ids are written before `start`, so a crash or VM loss cannot cause a resubmit.

### What normal looks like

- About 15 min per pair (roughly 9–20 min); 2 pairs run concurrently, so ~8 pairs/hour.
- The log can be **silent for 10+ minutes** (it polls every 20 s but prints only on completion).
- A 429 shows as a message then ~5 min of silence; that is back-off, not a hang.
- Healthy sign: `finished` in `status.sh` rises over time and PU stays ~6–11 per pair.
- Worry only if: log age >60 min with no 429, `HALT` present, service `failed`, or PU per pair far from 10.

## 9. Results and ledger sync

Outputs go to git-ignored `runs/<window>/`. The sync timer (if enabled) copies `runs/` and
`data/ledger/` to `LEDGER_SYNC_DEST` every 5 min and again after each window. Manual copy:

```bash
rsync -a ~/yanakie-insar-study/data/ledger/ <you>@<laptop>:<path>/ledger/
rsync -a ~/yanakie-insar-study/runs/ <you>@<laptop>:<path>/runs/
```
When the queue finishes, the service exits 0 after the log scan (`scan clean`). Re-run manually
before copying or committing any logs: `uv run python scripts/scan_logs.py`.

### Which VM files are safe to delete?

From the laptop (read-only on both sides, zero PU, never deletes):

```bash
INSAR_VM=<user>@<vm-ip> python3 scripts/compare_runs.py --local-runs <path>/runs \
  --out safe_to_delete.txt --emit-delete-script delete_on_vm.sh
```
Classes: `SAFE_TO_DELETE` (same size and sha256 locally), `MISSING_LOCALLY` / `DIFFERS` (never
delete), `PROTECTED` (ledger, `job-results.json`, logs, locks, non-GeoTIFFs, files modified in the
last `--min-age-min` 60 min). Review `delete_on_vm.sh`, then run it on the VM yourself. VM path
defaults to `yanakie-insar-study/runs` (`INSAR_VM_RUNS` / `--vm-runs`).

## 10. Finish and rotate credentials

Only after results are safely off the VM:

```bash
rsync -anc <vm>:yanakie-insar-study/runs/ ./runs/      # on your laptop; expect no differences
bash deploy/status.sh                                   # on the VM: counts match, 0 running
```
Then: regenerate the CDSE OAuth client secret; revoke/regenerate CDSE S3 keys and the CDS API
key; on the VM `rm ~/.config/insar/*.env ~/.cdsapirc`; delete the VM disk; delete any local file where you recorded the credentials;
confirm `git log -p | grep -i secret` is clean.

---

## Troubleshooting (systemd **user** service)

First always run: `bash deploy/status.sh` and `journalctl --user -u yanakie-queue -n 50 --no-pager`.

| Symptom | Likely cause | Fix |
|---|---|---|
| `Failed to connect to bus` / `systemctl --user` fails | Not a real login session (used `su`/`sudo -u`) | Log in with plain `ssh user@vm`; or `export XDG_RUNTIME_DIR=/run/user/$(id -u)` |
| Service stops at logout; gone after reboot | Linger off | `sudo loginctl enable-linger $USER`; `loginctl show-user $USER -p Linger` → `yes` |
| `Unit yanakie-queue.service not found` | Unit not copied / not reloaded | `cp deploy/yanakie-queue.service ~/.config/systemd/user/ && systemctl --user daemon-reload` |
| `status=200/CHDIR` | Repo not at `~/yanakie-insar-study` (unit uses `%h/yanakie-insar-study`) | Move/clone it there, or edit `WorkingDirectory=` and daemon-reload |
| `status=203/EXEC` or `uv: command not found` | uv not on the unit's PATH (unit sets `%h/.local/bin`) | `ls ~/.local/bin/uv`; if elsewhere (e.g. `~/.cargo/bin`), add it to `Environment=PATH=` in the unit, daemon-reload, restart |
| `CDSE_CLIENT_ID ... not set` / cdse.env not found | `~/.config/insar/cdse.env` absent, misnamed, or malformed | Redo step 4; `ls -l ~/.config/insar/` (the script sources it itself; systemd need not) |
| `ModuleNotFoundError: openeo` | Deps installed without the `live` extra | `cd ~/yanakie-insar-study && uv sync --extra live` |
| `uv sync` git/ssh error | VM cannot fetch `insar-geodesy-core` (public, pinned tag `v0.1.0`) | Check network/GitHub access, retry |
| Log: `HALT present`, exit 6, service `failed` | `data/ledger/HALT` exists | `cat data/ledger/HALT`, investigate, then `rm data/ledger/HALT && systemctl --user reset-failed yanakie-queue && systemctl --user start yanakie-queue` |
| `another driver holds the lock`, exit 75 | A tmux run, dry-run or stale process holds `runs/.driver.lock` | `pgrep -af "vm_queue\|run_window"`; stop the other one (`tmux attach -t queue`, Ctrl-C), then start |
| Service `active`, nothing happening | Normal quiet period, or 429 back-off (5-min sleeps, 3 tries) | Check log age in `status.sh`; wait 15+ min; act only after 60 min silence |
| `activating (auto-restart)` | Exit 4/5/75 and the 5-min `RestartSec` wait | Read `journalctl` and `runs/*.log` for the reason |
| Exit 2 (cap) / 3 (deviation), no restart | Intentional (`RestartPreventExitStatus`) | Cap: review PU in `status.sh`; deviation: see HALT row |
| Edited the unit, nothing changed | Forgot reload | `systemctl --user daemon-reload && systemctl --user restart yanakie-queue` |

Stop cleanly: `systemctl --user stop yanakie-queue` (running server-side jobs are adopted on the next start).
Disable: `systemctl --user disable --now yanakie-queue`.
