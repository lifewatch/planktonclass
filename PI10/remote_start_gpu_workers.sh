#!/usr/bin/env bash
set -euo pipefail

# Starts one detached screen worker per GPU on the remote GPU server (PI10 V7).
# Normally started through pi10_remote.ps1 -Start (see README.md).
# Server-specific values (environment, qarchive mount, login) come in as PI10_* variables.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PI10_REMOTE_PI10_DIR:-$SCRIPT_DIR}"
ENV_DIR="${PI10_REMOTE_ENV_DIR:-$HOME/envs/planktonclass-gpu}"
LOG_DIR="${PI10_REMOTE_LOG_DIR:-$PROJECT_DIR/run_logs}"
GPUS="${PI10_GPUS:-0 1}"
EMAIL_GPU="${PI10_EMAIL_GPU:-0}"
SLEEP_SECONDS="${PI10_SLEEP_SECONDS:-3600}"
STALE_LOCK_HOURS="${PI10_STALE_LOCK_HOURS:-72}"
QARCHIVE_ROOT="${PI10_QARCHIVE_ROOT:-/mnt/qarchive}"
QARCHIVE_CHECK_DIR="${PI10_QARCHIVE_CHECK_DIR:-$QARCHIVE_ROOT}"
QARCHIVE_LOGIN="cifscreds add -u ${PI10_QARCHIVE_USER:-$(id -un)} -d ${PI10_QARCHIVE_DOMAIN:-<domain>}"
STARTUP_CHECK_SECONDS="${PI10_STARTUP_CHECK_SECONDS:-30}"
STARTED_SESSIONS=()

cd "$PROJECT_DIR"
mkdir -p "$LOG_DIR"

if ! command -v screen >/dev/null 2>&1; then
  echo "screen is not installed or not on PATH."
  exit 1
fi

if [[ -d "$QARCHIVE_ROOT" ]]; then
  if mountpoint -q "$QARCHIVE_ROOT"; then
    echo "qarchive is mounted."
  else
    echo "qarchive is not mounted; trying non-interactive mount."
    if sudo -n mount "$QARCHIVE_ROOT" 2>/dev/null; then
      echo "qarchive mounted."
    else
      echo "qarchive still not mounted. If needed, run once on the server:"
      echo "  $QARCHIVE_LOGIN"
      echo "  sudo mount $QARCHIVE_ROOT/"
    fi
  fi
fi

if [[ ! -r "$QARCHIVE_CHECK_DIR" || ! -x "$QARCHIVE_CHECK_DIR" ]]; then
  echo "Cannot read qarchive path: $QARCHIVE_CHECK_DIR"
  echo "Run these on the server, then start the workers again:"
  echo "  $QARCHIVE_LOGIN"
  echo "  sudo mount $QARCHIVE_ROOT/"
  exit 1
fi

WORKER_SCRIPT="predict_gpu_remote_V7.py"
WORKER_CONFIG="predict_gpu_configV7.json"
for required in "$WORKER_SCRIPT" "$WORKER_CONFIG"; do
  if [[ ! -f "$required" ]]; then
    echo "Missing $PROJECT_DIR/$required"
    exit 1
  fi
done

for gpu in $GPUS; do
  session="predict_gpu_gpu${gpu}"
  log_file="$LOG_DIR/${session}.log"
  email_arg=""

  if [[ "$gpu" != "$EMAIL_GPU" ]]; then
    email_arg="--disable-email"
  fi

  if screen -ls | grep -q "[.]${session}[[:space:]]"; then
    echo "Screen $session is already running; leaving it alone."
    continue
  fi

  echo "Starting $session on GPU $gpu; log: $log_file"
  : > "$log_file"
  screen -dmS "$session" bash -lc "
    exec > >(tee -a '$log_file') 2>&1
    set -e
    cd '$PROJECT_DIR'
    source '$ENV_DIR/bin/activate'
    export CUDA_VISIBLE_DEVICES='$gpu'
    export TF_FORCE_GPU_ALLOW_GROWTH=true
    export PI10_PREDICT_CONFIG='$WORKER_CONFIG'
    exec python -u '$WORKER_SCRIPT' \
      --worker-id 'gpu$gpu' \
      --gpu '$gpu' \
      --sleep-seconds '$SLEEP_SECONDS' \
      --stale-lock-hours '$STALE_LOCK_HOURS' \
      $email_arg
  "
  STARTED_SESSIONS+=("$session:$log_file")
done

if ((${#STARTED_SESSIONS[@]} > 0)); then
  sleep "$STARTUP_CHECK_SECONDS"
  failed=0
  for started in "${STARTED_SESSIONS[@]}"; do
    session="${started%%:*}"
    log_file="${started#*:}"
    if ! screen -ls | grep -q "[.]${session}[[:space:]]"; then
      echo "Screen $session exited shortly after startup. Last log lines:"
      tail -n 80 "$log_file" || true
      failed=1
    fi
  done

  if ((failed)); then
    exit 1
  fi
fi

echo
screen -ls || true
