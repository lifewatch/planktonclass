# PI10 GPU pipeline: runbook

Classifies Plankton Imager 10 (Pi-10) TAR files on a GPU server and writes predictions,
morphology and per-minute bio-metrics next to each TAR on the data share (qarchive).
For what the pipeline does scientifically, see [docs/pipeline_overview.md](docs/pipeline_overview.md).

## Files in this folder

| File | What it is |
|---|---|
| `predict_gpu_remote_V7.py` | The pipeline. Runs on the server, one process per GPU, and keeps watching for new TARs. |
| `predict_gpu_configV7.json` | Its settings: folders, model, quarantine limits, speed. **Change settings here, not in the script.** Private (not in git); make it from `predict_gpu_config.example.json`. |
| `pi10_remote.ps1` | **What you run**, on your Windows PC: status, sync, stop, start. |
| `pi10_remote.local.json` | **Private** (not in git): your server, folders and qarchive login. Make it from `pi10_remote.example.json`. |
| `pi10_remote_ctl.sh` | Helper that `pi10_remote.ps1` copies to the server and calls. Can also be run on the server. |
| `remote_start_gpu_workers.sh` | Starts one `screen` session per GPU. Called by the helper; you don't run it yourself. |
| `predict_gpu_config.example.json` | Template for a new config. |
| `tools/` | Separate analysis scripts (morphology of one folder, Spotlight exploration). |
| `docs/` | Pipeline description and flow chart. |
| `archive/` | Old versions (V2–V6, old launchers and configs). Not used anymore; kept locally only (not in git). |

## What to run, and when

Run everything from this folder in PowerShell:
```powershell
cd <your checkout>\planktonclass\PI10
```

| When | Run |
|---|---|
| Is it running? How far is it? | `.\pi10_remote.ps1` |
| You changed the script or the config | `.\pi10_remote.ps1 -Sync -Stop -Start` |
| Copy changes now, restart later | `.\pi10_remote.ps1 -Sync` (running jobs keep the old version) |
| Stop everything | `.\pi10_remote.ps1 -Stop` |
| Start again (e.g. after a server reboot) | `.\pi10_remote.ps1 -Start` |
| Only one GPU | add `-Gpus 0` or `-Gpus 1` |
| A stop hangs | `.\pi10_remote.ps1 -Stop -Force` |
| See what a stop would do | `.\pi10_remote.ps1 -Stop -DryRun` |

How the switches work:
- They can be combined, and always run in the order **Sync → Stop → Start → Status**.
- **Sync** copies only the V7 script, config and launcher, and only when they changed. It then checks them on the server: syntax, valid JSON, and that the launcher starts V7. If the check fails, nothing is started.
- **Stop** is a clean stop: each job deletes its temporary files and releases its lock. This takes seconds to a few minutes. `-Force` kills at once and removes only the locks of the killed jobs.
- **Start** leaves a GPU that is already running alone, and refuses to start when qarchive is not readable.

New TARs need no action: copy them into the source folder and the running jobs pick them up. The jobs check every minute while there is work, and every hour when the queue is empty.

## Where things are

| What | Where |
|---|---|
| Server, project folder, Python environment | `remote`, `remote_dir`, `remote_env` in `pi10_remote.local.json` |
| Data (qarchive) | `paths.pi10_root` in the config (on the server); `qarchive_root` in `pi10_remote.local.json` is its mount point |
| TARs to process, and their outputs | `paths.source_dir` in the config |
| Model | `not_processed/models/<model.timestamp>` |
| Quarantined TARs | `not_processed/quarantained/quarantine-*` |
| Temporary work folder | `<performance.local_scratch_dir>/pi10_work/job_<host>_<pid>` (local disk of the server, removed when the job stops) |
| Live job output | Server, in `remote_dir`: `run_logs/predict_gpu_gpu0.log`, `run_logs/predict_gpu_gpu1.log` |
| Run logs (one set per job) | `not_processed/GPU_ENVIRONMENT/logs` on qarchive, see below |

Run logs; `<tag>` is start time, host, GPU and process id:
- `processing_times_<tag>.csv`: time per step for each TAR
- `processing_errors_<tag>.log`: every error, with a traceback
- `quarantine_<tag>.csv`: every quarantined TAR, with the reason
- `minute_assignment_<tag>.csv`: how images were assigned to minutes (QC)

To watch live on the server: `tail -f run_logs/predict_gpu_gpu0.log` (Ctrl+C only stops watching).

## What happens to a TAR

Order: newest **day** first; within a day, earliest **time** first.

Outputs, written next to the TAR:
- `_hitsmisses.txt`
- `_gpstag.csv`
- `_Background.tif`
- `_predictions_relative.json`
- `_image_properties.csv`
- `_topspecies.csv`
- `_bio-metrics.csv`

When all of them exist, a `.done` file is written; it records the model. A TAR with a `.done` file is never processed again.

A TAR is **moved** to quarantine, and skipped from then on, when:

| Folder | Reason | Setting |
|---|---|---|
| `quarantine-gray-edge` | image edges too dark | `validation.gray_edge_mean_min` |
| `quarantine-hitsmisses` | `hitsmisses.txt` missing or not exactly 10 minutes | `validation.required_hitsmisses_rows` |
| `quarantine-raisingfactor` | misses more than N × hits | `validation.max_miss_hit_ratio` |
| `quarantine-bubbles` | more than this fraction of bubbles in a 200-image preview | `validation.preview_bubble_threshold` |
| `quarantine-nogps` | no usable GPS position (0,0 counts as none) | none |
| `quarantine-location-50m` | taken within 50 m of the quarantine point | `gps_quarantine` |

A TAR that fails for another reason, such as a read error, is retried up to 3 times. After that it's retried once per hour.

## Common tasks

**Process a quarantined TAR anyway.** Loosen the setting if needed, then `-Sync -Stop -Start`. Move the `.tar` back into the source folder.

**Process a TAR again.** Delete its 7 output files and its `.done` file. It's picked up at the next check.

**Use a new model.**
1. Put the model folder in `not_processed/models/`.
2. In the config, set `model.timestamp` to its name, and set `paths.source_dir` to a **new** folder with the TARs.
3. Run `-Sync -Stop -Start`.

A TAR whose outputs came from another model is skipped, and reported at startup.

**Locks.** `<tar>.lock` in the source folder means a job is working on that TAR. Leave them alone:
- A clean stop removes its own lock.
- A lock that hasn't been refreshed for 2 hours (`run.stale_lock_hours`), from a killed job, is removed automatically.

## One-time setup / after a server reboot

**Private files** (once per PC), in this folder:
- copy `pi10_remote.example.json` to `pi10_remote.local.json` and fill in your server, folders and login;
- copy `predict_gpu_config.example.json` to `predict_gpu_configV7.json` and fill in the paths and model.

Both are git-ignored, so your server names and folders never end up on GitHub.

**SSH login without a password** (once per PC). `pi10_remote.ps1` needs this:
```powershell
ssh-keygen -t ed25519            # press Enter at the questions, unless you already have a key
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh <user>@<gpu-server> "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
```

**qarchive access on the server** (after a reboot, or when start reports *Cannot read ... (qarchive)*). Log in with `ssh <user>@<gpu-server>` and run (`pi10_remote.ps1 -Start` prints them with your values):
```bash
cifscreds add -u <user> -d <domain>
sudo mount <qarchive_root>/
```

## Troubleshooting

| Problem | Do this |
|---|---|
| `Cannot reach ...` / timeout | VPN or network; test with `ssh <user>@<gpu-server>` |
| `Cannot read ... (qarchive)` | the two commands under *qarchive access* above |
| `STILL STOPPING after 900s` | run `-Stop` again, or `-Stop -Force` |
| a GPU shows `stopped` unexpectedly | `run_logs/predict_gpu_gpuN.log` (end) and `processing_errors_<tag>.log`, then `-Start` |
| `.sh has Windows line endings` | VS Code status bar: CRLF → LF, save |
| many TARs land in `quarantine-bubbles` | check `validation.preview_bubble_threshold` (V6 used 1 = off) |

Running `.\remote_start_gpu_workers.sh` on Windows does **nothing**: it opens Git Bash locally. Always go through `pi10_remote.ps1`.
