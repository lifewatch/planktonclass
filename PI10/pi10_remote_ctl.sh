#!/usr/bin/env bash
# PI10 V7 GPU workers: status / stop / start on the GPU server.
# Normally called from Windows by pi10_remote.ps1, but it also works directly on the server:
#   bash pi10_remote_ctl.sh status [GPU ...]
#   bash pi10_remote_ctl.sh check
#   bash pi10_remote_ctl.sh stop [GPU ...]        clean stop (locks released, temp files removed)
#   bash pi10_remote_ctl.sh forcestop [GPU ...]   kill -9, then remove the locks of the killed jobs
#   bash pi10_remote_ctl.sh start [GPU ...]
# Add PI10_DRY_RUN=1 to stop/forcestop to only show what would happen.
set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="predict_gpu_remote_V7.py"
CONFIG="predict_gpu_configV7.json"
LAUNCHER="remote_start_gpu_workers.sh"
# Server-specific values come from pi10_remote.ps1 (pi10_remote.local.json) as environment variables.
export PI10_REMOTE_ENV_DIR="${PI10_REMOTE_ENV_DIR:-$HOME/envs/planktonclass-gpu}"
export PI10_QARCHIVE_ROOT="${PI10_QARCHIVE_ROOT:-/mnt/qarchive}"
export PI10_QARCHIVE_USER="${PI10_QARCHIVE_USER:-$(id -un)}"
export PI10_QARCHIVE_DOMAIN="${PI10_QARCHIVE_DOMAIN:-<domain>}"
ENV_PYTHON="$PI10_REMOTE_ENV_DIR/bin/python"
STOP_TIMEOUT="${PI10_STOP_TIMEOUT:-900}"
DRY_RUN="${PI10_DRY_RUN:-0}"
ME="$(id -un)"
HOST="$(hostname)"

cmd="${1:-status}"
shift || true
GPUS="${*:-0 1}"
cd "$PROJECT_DIR" || exit 1

source_dir() {
  python3 - "$CONFIG" <<'EOF'
import json, os, sys
paths = json.load(open(sys.argv[1]))["paths"]
root = paths["pi10_root"]
src = paths.get("source_dir") or "processed/2026"
print(src if os.path.isabs(src) else os.path.join(root, src))
EOF
}

# All processes of one GPU job (the main process and its morphology workers).
job_pids() {
  pgrep -u "$ME" -f "^python -u $SCRIPT --worker-id gpu$1( |\$)" || true
}

# Only the main process (its parent is not part of the job).
main_pid() {
  local all p pp
  all=" $(job_pids "$1" | tr '\n' ' ') "
  for p in $all; do
    pp="$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')"
    [[ "$all" == *" $pp "* ]] || echo "$p"
  done
}

last_event() {  # last PROCESSING/DONE/... line of a (possibly huge) log
  local log="run_logs/predict_gpu_gpu$1.log"
  [[ -f "$log" ]] || { echo "(no log)"; return; }
  tail -c 30000000 "$log" | grep -a -E 'PROCESSING|DONE|FAILED|QUARANTINED|Stopped|Traceback' \
    | tail -n 1 | tr -d '\r' | cut -c1-120
}

status() {
  local src g m
  echo "== $HOST  $(date '+%F %T')"
  for g in $GPUS; do
    m="$(main_pid "$g")"
    if [[ -n "$m" ]]; then
      echo "GPU $g: RUNNING  pid $m, up $(ps -o etime= -p "$m" | tr -d ' '), $(job_pids "$g" | wc -l) process(es)"
    else
      echo "GPU $g: stopped"
    fi
    echo "        last: $(last_event "$g")"
  done
  src="$(source_dir)"
  if [[ -r "$src" && -x "$src" ]]; then
    echo "source: $src"
    local n_tar n_done
    n_tar="$(ls "$src" | grep -c '\.tar$')"
    n_done="$(ls "$src" | grep -c '\.done$')"
    echo "        $n_tar TAR(s): $n_done done, $((n_tar - n_done)) still to do (quarantined TARs are moved out)"
    local lock
    for lock in "$src"/*.lock; do
      [[ -e "$lock" ]] || continue
      echo "        lock $(basename "$lock"): $(tr '\n' ' ' < "$lock")"
    done
  else
    echo "source: $src NOT READABLE (qarchive not mounted for this session?)"
  fi
  df -h /data | tail -n 1 | awk '{print "disk  : /data " $4 " free"}'
}

check() {
  local ok=0 f
  for f in "$SCRIPT" "$CONFIG" "$LAUNCHER"; do
    [[ -f "$f" ]] || { echo "MISSING: $PROJECT_DIR/$f"; ok=1; }
  done
  [[ $ok -eq 0 ]] || return 1
  "$ENV_PYTHON" -c "import ast,sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" "$SCRIPT" \
    || { echo "SYNTAX ERROR in $SCRIPT"; ok=1; }
  python3 -m json.tool "$CONFIG" >/dev/null || { echo "INVALID JSON in $CONFIG"; ok=1; }
  if ! grep -q "^WORKER_SCRIPT=\"$SCRIPT\"" "$LAUNCHER"; then
    echo "$LAUNCHER does not start $SCRIPT (old launcher?). Run pi10_remote.ps1 -Sync."; ok=1
  fi
  if grep -q $'\r' "$LAUNCHER"; then
    sed -i 's/\r$//' "$LAUNCHER" && echo "fixed Windows line endings in $LAUNCHER"
  fi
  [[ $ok -eq 0 ]] && echo "check: OK ($SCRIPT, $CONFIG, $LAUNCHER)"
  return $ok
}

remove_locks_of() {  # remove the locks written by these (dead) main pids on this host
  local src lock pid
  src="$(source_dir)"
  for lock in "$src"/*.lock; do
    [[ -e "$lock" ]] || continue
    grep -q "^host: $HOST\$" "$lock" || continue
    pid="$(sed -n 's/^pid: //p' "$lock")"
    for p in "$@"; do
      if [[ "$pid" == "$p" ]]; then
        if [[ "$DRY_RUN" == 1 ]]; then echo "would remove $(basename "$lock")"
        else rm -f "$lock" && echo "removed $(basename "$lock") (job $p was killed)"; fi
      fi
    done
  done
}

stop() {  # $1 = force (0/1)
  local force="$1" g m mains=() waited=0
  for g in $GPUS; do
    m="$(main_pid "$g")"
    if [[ -z "$m" ]]; then echo "GPU $g: not running"; continue; fi
    mains+=("$m")
    if [[ "$force" == 1 ]]; then
      echo "GPU $g: kill -9 job $m"
      [[ "$DRY_RUN" == 1 ]] || kill -9 $(job_pids "$g") 2>/dev/null
    else
      echo "GPU $g: asking job $m to stop (it cleans up and releases its lock)"
      [[ "$DRY_RUN" == 1 ]] || kill -TERM $(job_pids "$g") 2>/dev/null
    fi
  done
  [[ ${#mains[@]} -gt 0 ]] || return 0
  if [[ "$DRY_RUN" == 1 ]]; then
    [[ "$force" == 1 ]] && remove_locks_of "${mains[@]}"
    echo "(dry run: nothing was stopped)"
    return 0
  fi

  while :; do
    local alive=()
    for m in "${mains[@]}"; do kill -0 "$m" 2>/dev/null && alive+=("$m"); done
    [[ ${#alive[@]} -eq 0 ]] && break
    if (( waited >= STOP_TIMEOUT )); then
      echo "STILL STOPPING after ${waited}s: ${alive[*]}"
      echo "Run the stop again to keep waiting, or use -Force."
      return 2
    fi
    (( waited % 30 == 0 && waited > 0 )) && echo "  still cleaning up (${waited}s)..."
    sleep 5; waited=$((waited + 5))
  done
  [[ "$force" == 1 ]] && remove_locks_of "${mains[@]}"
  for g in $GPUS; do  # a screen whose job has ended closes by itself; this is only a safety net
    screen -S "predict_gpu_gpu$g" -X quit >/dev/null 2>&1 || true
  done
  echo "stopped (${waited}s)"
}

start() {
  local src
  check || { echo "not starting: fix the problem above first"; return 1; }
  src="$(source_dir)"
  if [[ ! -r "$src" || ! -x "$src" ]]; then
    echo "Cannot read $src (qarchive). Log in to the server once and run:"
    echo "  cifscreds add -u $PI10_QARCHIVE_USER -d $PI10_QARCHIVE_DOMAIN"
    echo "  sudo mount $PI10_QARCHIVE_ROOT/"
    return 3
  fi
  PI10_GPUS="$GPUS" PI10_QARCHIVE_CHECK_DIR="$src" bash "$LAUNCHER"
}

case "$cmd" in
  status)    status ;;
  check)     check ;;
  stop)      stop 0 ;;
  forcestop) stop 1 ;;
  start)     start ;;
  *) echo "unknown command: $cmd (status|check|stop|forcestop|start)"; exit 64 ;;
esac
