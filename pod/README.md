# Running on a pod without SSH

The GPU is a rented Runpod pod that this project drives without a shell. `runner.sh`
is the pod's start command; it pulls this branch every 30 seconds and runs the scripts
in `jobs/` in name order, each exactly once. To run something on the pod, add a job
file and push. The header of `runner.sh` explains the rules.

Result tables (`results/`) and job logs are served read-only on the pod's port 8000.
Checkpoints stay in `runs/` on the pod's network volume.

## Starting a pod

The pod's start command clones or updates this branch and then runs `runner.sh`. It must
first delete stale git lock files: stopping a pod while the runner is updating the checkout
leaves `.git/index.lock` on the volume, and every later start then fails at `git reset`
and the container restarts in a loop (seen on 2026-12-02). The command also serves
`/workspace/share` before doing anything else and writes its own output to
`share/boot.log`, so a failed start can be read at `<pod>-8000.proxy.runpod.net/boot.log`.

```bash
cd /workspace; mkdir -p share; (cd share && python -m http.server 8000 >/dev/null 2>&1 &)
{ [ -d GRAM-follow-up/.git ] && find GRAM-follow-up/.git -name '*.lock' -print -delete
  { [ -d GRAM-follow-up/.git ] || git clone -b <branch> <repository>; } &&
  cd GRAM-follow-up && git fetch origin <branch> && git reset --hard FETCH_HEAD && echo BOOT-OK
} > /workspace/share/boot.log 2>&1
if grep -q BOOT-OK /workspace/share/boot.log; then cd /workspace/GRAM-follow-up && exec bash pod/runner.sh; fi
sleep infinity
```

## When the volume is full

The network volume has a fixed size (100 GB) that `df` does not show: it reports the
shared file system behind it. When the volume is full, every write fails silently: a run
dies without a traceback at its first checkpoint, `boot.log` and `state/heartbeat` come
back empty, and the runner cannot fetch new commits, so a pushed fix is never picked up
(seen on 2026-12-06). Nothing can be deleted through a job in that state. Start a new pod
whose start command removes what is to be deleted *before* anything else, and have it
print `du -sh runs/* data/*` into `boot.log`. A finished run takes about 1.5 to 1.8 GB.

Most of a run's size is its ten mid-training checkpoints (`step_*.pt`, about 150 MB each).
Deleting those for finished runs and keeping `final.pt` took the volume from about 96 GB to
16 GB on 2026-12-18.
