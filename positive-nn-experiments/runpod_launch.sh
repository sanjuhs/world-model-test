#!/usr/bin/env bash
# Hardened one-command RunPod GPU launcher with:
# - Kernel-atomic lock directory (`.runpod_launch.lock`) acquired BEFORE `create pod`
# - Uncertain-create safety: retries delayed visibility with backoff AND retains the pending lock
#   whenever `create pod` was sent without a confirmed ID (never drops lock on transient empty lists!)
# - Strict structured/tab-delimited inventory validation (rejects header+error prose, validates
#   exact full pod names even with spaces, and rejects invalid/malformed IDs everywhere)
# - RunPod SSH key discovery (`-i <key>` + `BatchMode=yes` + keepalives) + bounded sync timeout
# - Interruptible foreground SSH execution so SIGINT/SIGTERM immediately kills hung SSH children
#   and runs teardown once with exact exit codes (`130`/`143`)
# - Atomic immutable snapshot publication + `os.replace()` symlink swap inside verified Python
#   (explicit exit-code checks immune to bash `||` disabling `set -e`!)
#
# Defaults to --dry-run for safety. Pass --execute ONLY after direct user confirmation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_TYPE="NVIDIA L4"
IMAGE_NAME="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
MODE="full"
EXPS="1,2,3"
CLOUD_FLAG="--secureCloud"
RAND_HEX="$(python3 -c 'import secrets; print(secrets.token_hex(3))')"
POD_NAME="positive-nn-exp-$(date +%Y%m%d-%H%M%S)-$$-${RAND_HEX}"
VOLUME_GB=30
DISK_GB=30
EXECUTE=0
MAX_SSH_WAIT=240
SYNC_TIMEOUT_SEC=300
RECONCILE_BACKOFFS=(2 4 6)
LOCK_DIR="$SCRIPT_DIR/.runpod_launch.lock"
LOCK_STATE_FILE="$LOCK_DIR/state.env"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --dry-run) EXECUTE=0; shift ;;
    --gpu) GPU_TYPE="$2"; shift 2 ;;
    --image) IMAGE_NAME="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --exp) EXPS="$2"; shift 2 ;;
    --community) CLOUD_FLAG="--communityCloud"; shift ;;
    --secure) CLOUD_FLAG="--secureCloud"; shift ;;
    --name) POD_NAME="$2"; shift 2 ;;
    --max-ssh-wait) MAX_SSH_WAIT="$2"; shift 2 ;;
    --sync-timeout) SYNC_TIMEOUT_SEC="$2"; shift 2 ;;
    -h|--help)
      sed -n '1,16p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

command -v runpodctl >/dev/null 2>&1 || { echo "ERROR: runpodctl not found." >&2; exit 1; }
command -v ssh >/dev/null 2>&1 || { echo "ERROR: ssh not found." >&2; exit 1; }

validate_pod_id() {
  local pid="$1"
  [[ "$pid" =~ ^[A-Za-z0-9_-]{6,64}$ ]]
}

# Strictly fetch & parse RunPod inventory into canonical JSON list of {"id","name","gpu","status"}.
# Rejects any non-zero exit, missing exact tab header, malformed prose rows (e.g. "request timed out..."),
# invalid pod IDs, or unrecognized status values!
fetch_inventory_json() {
  local raw rc=0
  raw="$(runpodctl get pod 2>&1)" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    return 1
  fi
  printf '%s\n' "$raw" | python3 -c '
import json, re, sys

raw = sys.stdin.read()
stripped = raw.strip()
id_re = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
valid_statuses = {
    "RUNNING", "EXITED", "CREATED", "STOPPED", "PAUSED",
    "TERMINATED", "RESTARTING", "PENDING", "STARTING", "INITIALIZING",
}

# Support JSON array output cleanly if CLI returns structured JSON
if stripped.startswith("["):
    try:
        arr = json.loads(stripped)
        if not isinstance(arr, list):
            sys.exit(1)
        out = []
        for item in arr:
            if not isinstance(item, dict):
                sys.exit(1)
            pid = str(item.get("id", "")).strip()
            name = str(item.get("name", "")).strip()
            st = str(item.get("desiredStatus") or item.get("status") or "").strip().upper()
            if not id_re.match(pid) or not name or (st and st not in valid_statuses):
                sys.exit(1)
            out.append({"id": pid, "name": name, "status": st})
        print(json.dumps(out))
        sys.exit(0)
    except Exception:
        sys.exit(1)

# Otherwise require strict tab-delimited RunPod `get pod` table: ID\tNAME\tGPU\tIMAGE NAME\tSTATUS
lines = [ln.rstrip("\r\n") for ln in raw.splitlines()]
saw_header = False
pods = []
for ln in lines:
    if not ln.strip():
        continue
    if ln.strip().lower().startswith("warning:"):
        continue
    cols = [c.strip() for c in ln.split("\t")]
    if len(cols) >= 5 and [c.upper() for c in cols[:5]] == ["ID", "NAME", "GPU", "IMAGE NAME", "STATUS"]:
        if saw_header:
            sys.exit(1)
        saw_header = True
        continue
    if not saw_header:
        sys.exit(1)
    # Reject any non-table prose line (e.g. "request timed out while fetching pods") immediately!
    if len(cols) < 5:
        sys.exit(1)
    pid, name, gpu, img, status = cols[0], cols[1], cols[2], cols[3], cols[4].upper()
    if not id_re.match(pid) or not name or status not in valid_statuses:
        sys.exit(1)
    pods.append({"id": pid, "name": name, "gpu": gpu, "status": status})

if not saw_header:
    sys.exit(1)
print(json.dumps(pods))
'
}

count_pods_json() {
  python3 -c 'import json,sys; print(len(json.loads(sys.stdin.read())))' <<< "$1"
}

# Exact full-name match (handles names containing spaces cleanly!) against validated inventory JSON.
# Prints unique matching ID and returns:
#   0 -> exactly 1 valid match
#   1 -> confirmed 0 matches in valid inventory
#   2 -> inventory error/invalid
#   3 -> AMBIGUOUS (multiple pods share exact target_name)
find_unique_pod_by_name() {
  local target_name="$1"
  local inv_json
  if ! inv_json="$(fetch_inventory_json)"; then
    return 2
  fi
  python3 - "$target_name" "$inv_json" <<'PY'
import json, sys
target = sys.argv[1]
pods = json.loads(sys.argv[2])
matches = [p["id"] for p in pods if p["name"] == target]
if not matches:
    sys.exit(1)
if len(matches) > 1:
    sys.exit(3)
print(matches[0])
sys.exit(0)
PY
}

# Three-state pod presence check against validated inventory JSON:
#   0 -> PRESENT
#   1 -> ABSENT (valid inventory confirmed)
#   2 -> UNKNOWN (API/network failure or malformed inventory)
check_pod_presence() {
  local target_id="$1"
  local inv_json
  if ! inv_json="$(fetch_inventory_json)"; then
    return 2
  fi
  python3 - "$target_id" "$inv_json" <<'PY'
import json, sys
tid = sys.argv[1]
pods = json.loads(sys.argv[2])
sys.exit(0 if any(p["id"] == tid for p in pods) else 1)
PY
}

resolve_ssh_key() {
  local info_key="${1:-}"
  if [[ -n "${RUNPOD_SSH_KEY:-}" && -f "${RUNPOD_SSH_KEY}" ]]; then
    echo "$RUNPOD_SSH_KEY"; return 0
  fi
  if [[ -n "$info_key" && -f "$info_key" ]]; then
    echo "$info_key"; return 0
  fi
  local cand
  for cand in \
    "$HOME/.runpod/ssh/RunPod-Key-Go" \
    "$HOME/.ssh/id_ed25519" \
    "$HOME/.ssh/id_rsa"; do
    if [[ -f "$cand" ]]; then
      echo "$cand"; return 0
    fi
  done
  echo ""
}

SSH_OPTS_BASE=(
  -o BatchMode=yes
  -o StrictHostKeyChecking=no
  -o ConnectTimeout=10
  -o ServerAliveInterval=15
  -o ServerAliveCountMax=3
)

ACTIVE_CHILD_PID=""

# Generic bounded command wrapper (used for both SSH and `runpodctl ssh info`!)
_run_cmd_managed() {
  local timeout_sec="$1"
  shift
  python3 -c '
import os, signal, subprocess, sys
timeout_val = float(sys.argv[1])
timeout_arg = None if timeout_val <= 0 else timeout_val
proc = subprocess.Popen(sys.argv[2:], start_new_session=True)
def _kill_group(sig):
    try: os.killpg(proc.pid, sig)
    except OSError: pass
def _fwd(signum, _frame):
    _kill_group(signal.SIGTERM)
    try: proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        _kill_group(signal.SIGKILL)
        proc.wait()
    sys.exit(128 + signum)
signal.signal(signal.SIGTERM, _fwd)
signal.signal(signal.SIGINT, _fwd)
try:
    sys.exit(proc.wait(timeout=timeout_arg))
except subprocess.TimeoutExpired:
    _kill_group(signal.SIGTERM)
    try: proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        _kill_group(signal.SIGKILL)
        proc.wait()
    sys.exit(124)
' "$timeout_sec" "$@" <&0 &
  ACTIVE_CHILD_PID=$!
  local rc=0
  wait "$ACTIVE_CHILD_PID" || rc=$?
  ACTIVE_CHILD_PID=""
  return "$rc"
}

_run_ssh_managed() {
  local timeout_sec="$1" host="$2" port="$3" key="$4"
  shift 4
  local cmd=(ssh "${SSH_OPTS_BASE[@]}")
  if [[ -n "$key" ]]; then
    cmd+=(-i "$key")
  fi
  cmd+=(-p "$port" "root@${host}" "$@")
  _run_cmd_managed "$timeout_sec" "${cmd[@]}"
}

run_ssh_interruptible() {
  _run_ssh_managed 0 "$@"
}

run_ssh_bounded() {
  _run_ssh_managed "$@"
}

# Check for existing lock before dry-run too
if [[ -d "$LOCK_DIR" ]]; then
  echo "ERROR: Active or unreconciled RunPod lock exists at $LOCK_DIR:" >&2
  [[ -f "$LOCK_STATE_FILE" ]] && cat "$LOCK_STATE_FILE" >&2
  echo "Reconcile/terminate any pod listed above and remove $LOCK_DIR before launching." >&2
  exit 1
fi

echo "[runpod] Checking existing pods via GraphQL ('runpodctl get pod')..."
if ! EXISTING_JSON="$(fetch_inventory_json)"; then
  echo "ERROR: Could not fetch valid RunPod pod inventory (network/API failure or malformed output). Refusing to launch." >&2
  exit 1
fi

ACTIVE_COUNT="$(count_pods_json "$EXISTING_JSON")"
echo "[runpod] Validated inventory: $ACTIVE_COUNT active pod(s)."
if [[ "$ACTIVE_COUNT" -gt 0 ]]; then
  echo "ERROR: Found $ACTIVE_COUNT existing RunPod pod(s): $EXISTING_JSON" >&2
  echo "Stop/remove idle pods first to avoid duplicate billing." >&2
  exit 1
fi

CREATE_CMD=(
  runpodctl create pod
  --name "$POD_NAME"
  --gpuType "$GPU_TYPE"
  --gpuCount 1
  --imageName "$IMAGE_NAME"
  --containerDiskSize "$DISK_GB"
  --volumeSize "$VOLUME_GB"
  --volumePath "/workspace"
  --ports "22/tcp"
  --startSSH
  "$CLOUD_FLAG"
)

if [[ "$EXECUTE" -eq 0 ]]; then
  echo "[runpod][DRY-RUN] Verified CLI healthy, valid structured inventory, no lock, and 0 active pods."
  echo "[runpod][DRY-RUN] Would acquire atomic lock $LOCK_DIR, then run:"
  printf '  %q' "${CREATE_CMD[@]}"; echo
  echo "[runpod][DRY-RUN] Then sync $SCRIPT_DIR -> /workspace/positive-nn-experiments, run stages [$EXPS] via python3 -u run_all.py --mode $MODE, atomically publish immutable verified snapshots after EVERY stage, and run verified teardown."
  exit 0
fi

# Kernel-atomic lock acquisition BEFORE calling `create pod`
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "ERROR: Concurrent or unreconciled RunPod launch already holds lock $LOCK_DIR." >&2
  [[ -f "$LOCK_STATE_FILE" ]] && cat "$LOCK_STATE_FILE" >&2
  exit 1
fi

POD_ID=""
CREATE_ATTEMPTED=0
SSH_HOST=""
SSH_PORT=""
SSH_KEY=""
SSH_READY=0
LOCK_OWNED=1
CLEANUP_RAN=0
SIGNAL_EXIT_CODE=0
LAST_GOOD_SNAPSHOT=""
LOCAL_RESULTS_DIR="$SCRIPT_DIR/results_runpod_${MODE}_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOCAL_RESULTS_DIR/snapshots" "$LOCAL_RESULTS_DIR/staging"

write_lock_state() {
  local status="$1"
  cat > "$LOCK_STATE_FILE" <<EOF
POD_NAME=$POD_NAME
POD_ID=${POD_ID:-PENDING}
STATUS=$status
PID=$$
TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF
}

write_lock_state "PENDING_CREATE"

# Atomic immutable snapshot publication:
# Every single step (download, gzip CRC/EOF, tarfile extract, JSON/JSONL parse, unique immutable
# snapshot move, and POSIX-atomic `os.replace()` symlink swap of `latest`) is explicitly verified
# inside Python — completely immune to Bash disabling `set -e` in `||` / `if` contexts!
sync_results() {
  local label="$1"
  if [[ "$SSH_READY" -ne 1 || -z "$SSH_HOST" || -z "$SSH_PORT" ]]; then
    return 1
  fi
  local attempt
  for attempt in 1 2 3; do
    local stage_dir="$LOCAL_RESULTS_DIR/staging/${label}_try${attempt}_$$"
    local archive="$stage_dir/results.tar.gz"
    local extract_dir="$stage_dir/extracted"
    rm -rf "$stage_dir" || true
    mkdir -p "$extract_dir" || return 1
    echo "[runpod] Staging remote results ($label, attempt $attempt/3)..."
    local dl_rc=0
    run_ssh_bounded "$SYNC_TIMEOUT_SEC" "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" \
      "test -d /workspace/positive-nn-experiments/results && tar -C /workspace/positive-nn-experiments/results -czf - ." \
      > "$archive" || dl_rc=$?
    if [[ "$dl_rc" -eq 0 && -s "$archive" ]]; then
      local published_path=""
      local pub_rc=0
      published_path="$(python3 - "$archive" "$extract_dir" "$LOCAL_RESULTS_DIR" "$label" <<'VERIFY_PUBLISH_PY'
import gzip, json, os, pathlib, secrets, shutil, sys, tarfile, time

archive_path = pathlib.Path(sys.argv[1])
extract_dir = pathlib.Path(sys.argv[2])
results_root = pathlib.Path(sys.argv[3])
label = sys.argv[4]

# 1. Verify full gzip stream & CRC32/EOF integrity cleanly across both GNU and BSD tar
with gzip.open(archive_path, "rb") as gz:
    while gz.read(65536):
        pass

# 2. Verify tar archive structure & extract into isolated staging dir
with tarfile.open(archive_path, "r:gz") as tf:
    members = tf.getmembers()
    if not any(m.isfile() for m in members):
        raise RuntimeError("Empty tar archive (no files)")
    tf.extractall(path=extract_dir)

# 3. Verify all extracted JSON & JSONL artifacts parse cleanly (skip macOS AppleDouble ._ sidecars)
files = [p for p in extract_dir.rglob("*") if p.is_file() and not p.name.startswith("._")]
if not files:
    raise RuntimeError("No usable files extracted")
for jf in extract_dir.rglob("*.json"):
    if jf.name.startswith("._"):
        continue
    with open(jf, "r", encoding="utf-8") as f:
        json.load(f)
for jlf in extract_dir.rglob("*.jsonl"):
    if jlf.name.startswith("._"):
        continue
    with open(jlf, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                json.loads(line)

# 4. Publish into a UNIQUE IMMUTABLE snapshot directory (never overwrites prior snapshots!)
snap_name = f"{label}_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}_{secrets.token_hex(3)}"
snap_dir = results_root / "snapshots" / snap_name
# Explicit move; raises OSError if destination directory is read-only / unwritable!
os.replace(extract_dir, snap_dir)

# 5. Atomically swap `latest` symlink via temp symlink + os.replace() (leaves old `latest` intact on failure!)
tmp_link = results_root / f".latest.tmp.{os.getpid()}.{secrets.token_hex(3)}"
latest_link = results_root / "latest"
try:
    os.symlink(f"snapshots/{snap_name}", tmp_link)
    os.replace(tmp_link, latest_link)
except Exception:
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    raise

print(str(snap_dir))
VERIFY_PUBLISH_PY
      )" || pub_rc=$?
      if [[ "$pub_rc" -eq 0 && -n "$published_path" && -d "$published_path" ]]; then
        LAST_GOOD_SNAPSHOT="$published_path"
        rm -rf "$stage_dir" || true
        echo "[runpod] Verified & atomically published immutable snapshot: $published_path"
        return 0
      fi
    fi
    rm -rf "$stage_dir" || true
    sleep 3
  done
  echo "[runpod] WARNING: Failed integrity-checked sync/publish ($label) after 3 attempts; previous snapshot untouched ($LAST_GOOD_SNAPSHOT)." >&2
  return 1
}

kill_active_child() {
  if [[ -n "$ACTIVE_CHILD_PID" ]]; then
    kill -TERM "$ACTIVE_CHILD_PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$ACTIVE_CHILD_PID" 2>/dev/null || true
    ACTIVE_CHILD_PID=""
  fi
}

on_sigint()  { SIGNAL_EXIT_CODE=130; trap - EXIT INT TERM; kill_active_child; cleanup; }
on_sigterm() { SIGNAL_EXIT_CODE=143; trap - EXIT INT TERM; kill_active_child; cleanup; }
trap on_sigint INT
trap on_sigterm TERM

cleanup() {
  local rc=$?
  if [[ "$CLEANUP_RAN" -eq 1 ]]; then
    return
  fi
  CLEANUP_RAN=1
  if [[ "$SIGNAL_EXIT_CODE" -ne 0 ]]; then
    rc="$SIGNAL_EXIT_CODE"
  fi
  if [[ "$LOCK_OWNED" -ne 1 ]]; then
    exit "$rc"
  fi

  # Step 1: If POD_ID is unknown AND create was attempted, retry unique name reconciliation with backoff!
  local name_state="known"
  if [[ -z "$POD_ID" ]]; then
    if [[ "$CREATE_ATTEMPTED" -eq 0 ]]; then
      rm -rf "$LOCK_DIR"
      echo "[runpod] Create was never invoked; released lock."
      exit "$rc"
    fi
    local backoff rec_id rec_rc
    for backoff in "${RECONCILE_BACKOFFS[@]}"; do
      rec_rc=0
      rec_id="$(find_unique_pod_by_name "$POD_NAME")" || rec_rc=$?
      if [[ "$rec_rc" -eq 0 ]] && validate_pod_id "$rec_id"; then
        POD_ID="$rec_id"
        write_lock_state "RECONCILED_FOR_TEARDOWN"
        echo "[runpod] Reconciled unique pod ID '$POD_ID' by name '$POD_NAME' for teardown."
        name_state="known"
        break
      elif [[ "$rec_rc" -eq 3 ]]; then
        name_state="ambiguous"
        break
      elif [[ "$rec_rc" -eq 1 ]]; then
        name_state="not_visible_yet"
        echo "[runpod] Pod '$POD_NAME' not yet visible in inventory (possible delayed visibility); retrying after ${backoff}s..." >&2
        sleep "$backoff"
      else
        name_state="unknown"
        echo "[runpod] Inventory unavailable while reconciling '$POD_NAME'; retrying after ${backoff}s..." >&2
        sleep "$backoff"
      fi
    done
  fi

  # CRITICAL P0 SAFETY: If create was sent without a confirmed ID and reconciliation did not locate a
  # unique pod, NEVER drop the lock (even on repeated empty lists — delayed visibility can still bill!).
  if [[ -z "$POD_ID" ]]; then
    if [[ "$name_state" == "ambiguous" ]]; then
      write_lock_state "AMBIGUOUS_NAME_MATCH"
      echo "CRITICAL CLEANUP FAILURE: Multiple pods matched '$POD_NAME'! Retained lock $LOCK_DIR — inspect via 'runpodctl get pod' and terminate manually." >&2
      [[ "$SIGNAL_EXIT_CODE" -eq 0 ]] && rc=97
    else
      write_lock_state "UNCERTAIN_CREATE_PENDING_RECONCILE"
      echo "CRITICAL CLEANUP UNVERIFIED: Create call was sent for '$POD_NAME' without a confirmed ID (state=$name_state). Retained lock $LOCK_DIR (blocking future launches until manually reconciled via 'runpodctl get pod')." >&2
      [[ "$SIGNAL_EXIT_CODE" -eq 0 ]] && rc=98
    fi
    exit "$rc"
  fi

  # Step 2: Best-effort staged pre-teardown backup on script/stage errors (skip on SIGINT/SIGTERM for instant teardown!)
  if [[ "$rc" -ne 0 && "$SIGNAL_EXIT_CODE" -eq 0 && "$SSH_READY" -eq 1 ]]; then
    sync_results "pre-teardown-partial" || true
  fi

  # Step 3: Retried, multi-check verified pod teardown:
  #   - NEVER trusts `stop pod` exit 0 alone or a failure-pattern blacklist!
  #   - Requires `remove pod` exit 0 AND exact positive acknowledgement line `pod "<POD_ID>" removed`
  #     (after stripping blank lines and ONLY known `runpodctl` deprecation warnings) ON THE CURRENT ATTEMPT
  #   - Resets confirmation on EVERY attempt and whenever presence is observed (no stale carry-over!)
  #   - Requires TWO consecutive valid `absent` inventories separated by backoff before releasing lock!
  echo "[runpod] Stopping and removing pod $POD_ID (exit_code=$rc)..."
  local status_str="unknown"
  local attempt stop_out rm_out rm_rc rm_confirmed p1 p2
  for attempt in 1 2 3; do
    rm_confirmed=0
    rm_rc=0
    stop_out="$(runpodctl stop pod "$POD_ID" 2>&1 || true)"
    [[ -n "$stop_out" ]] && echo "[runpod] stop output: $stop_out"
    rm_out="$(runpodctl remove pod "$POD_ID" 2>&1)" || rm_rc=$?
    [[ -n "$rm_out" ]] && echo "[runpod] remove output: $rm_out"

    if [[ "$rm_rc" -eq 0 ]] && python3 - "$POD_ID" "$rm_out" <<'RM_VERIFY_PY'
import sys
pod_id = sys.argv[1]
raw = sys.argv[2]
expected = f'pod "{pod_id}" removed'
kept = []
for ln in raw.splitlines():
    s = ln.strip()
    if not s:
        continue
    # Exclude ONLY known runpodctl CLI deprecation warning banner
    if s.startswith("warning: 'runpodctl remove pod' is deprecated"):
        continue
    kept.append(s)
sys.exit(0 if len(kept) == 1 and kept[0] == expected else 1)
RM_VERIFY_PY
    then
      rm_confirmed=1
    fi

    sleep 2
    p1=0
    check_pod_presence "$POD_ID" || p1=$?
    if [[ "$p1" -eq 1 ]]; then
      sleep 2
      p2=0
      check_pod_presence "$POD_ID" || p2=$?
      if [[ "$p2" -eq 1 ]]; then
        if [[ "$rm_confirmed" -eq 1 ]]; then
          status_str="absent"
          break
        else
          status_str="contradictory"
          echo "[runpod] Contradictory state on attempt $attempt/3: remove pod was NOT positively confirmed yet inventory looked empty; retrying..." >&2
        fi
      elif [[ "$p2" -eq 0 ]]; then
        rm_confirmed=0
        status_str="present"
        echo "[runpod] Pod $POD_ID reappeared on confirmation check (attempt $attempt/3); resetting removal confirmation and retrying..." >&2
      else
        rm_confirmed=0
        status_str="unknown"
        echo "[runpod] Confirmation inventory failed on attempt $attempt/3; retrying..." >&2
      fi
    elif [[ "$p1" -eq 0 ]]; then
      rm_confirmed=0
      status_str="present"
      echo "[runpod] Pod $POD_ID still PRESENT after cleanup attempt $attempt/3; resetting removal confirmation and retrying..." >&2
    else
      rm_confirmed=0
      status_str="unknown"
      echo "[runpod] Pod $POD_ID status UNKNOWN (invalid/unavailable inventory) on attempt $attempt/3; retrying..." >&2
    fi
    sleep 3
  done

  if [[ "$status_str" == "absent" ]]; then
    rm -rf "$LOCK_DIR"
    echo "[runpod] Verified pod $POD_ID positively removed & absent across 2 consecutive valid inventories; released lock."
  elif [[ "$status_str" == "present" ]]; then
    write_lock_state "CLEANUP_FAILED_STILL_PRESENT"
    echo "CRITICAL CLEANUP FAILURE: Pod $POD_ID is STILL PRESENT in RunPod! Retained lock $LOCK_DIR — terminate manually via: runpodctl stop pod $POD_ID && runpodctl remove pod $POD_ID" >&2
    [[ "$SIGNAL_EXIT_CODE" -eq 0 ]] && rc=99
  elif [[ "$status_str" == "contradictory" ]]; then
    write_lock_state "CLEANUP_CONTRADICTORY_REMOVE_UNCONFIRMED"
    echo "CRITICAL CLEANUP UNVERIFIED: Removal of pod $POD_ID was NOT positively confirmed despite empty inventory! Retained lock $LOCK_DIR — verify manually via: runpodctl get pod" >&2
    [[ "$SIGNAL_EXIT_CODE" -eq 0 ]] && rc=98
  else
    write_lock_state "CLEANUP_UNVERIFIED_OUTAGE"
    echo "CRITICAL CLEANUP UNVERIFIED: Could not verify termination of pod $POD_ID due to RunPod API/network error! Retained lock $LOCK_DIR — reconcile via: runpodctl get pod" >&2
    [[ "$SIGNAL_EXIT_CODE" -eq 0 ]] && rc=98
  fi
  exit "$rc"
}
trap cleanup EXIT

echo "[runpod] Creating pod '$POD_NAME' ($GPU_TYPE)..."
CREATE_ATTEMPTED=1
CREATE_RC=0
CREATE_OUT="$("${CREATE_CMD[@]}" 2>&1)" || CREATE_RC=$?
echo "$CREATE_OUT"

CAND_ID=""
if [[ "$CREATE_RC" -eq 0 ]]; then
  CAND_ID="$(printf '%s\n' "$CREATE_OUT" | sed -nE 's/.*pod "([^"]+)".*/\1/p' | head -n1)"
  if [[ -z "$CAND_ID" ]] || ! validate_pod_id "$CAND_ID"; then
    CAND_ID="$(printf '%s\n' "$CREATE_OUT" | python3 -c 'import sys,json
s=sys.stdin.read()
try:
  d=json.loads(s); print(str(d.get("id","")).strip())
except Exception:
  print("")')"
  fi
fi

if [[ -n "$CAND_ID" ]] && validate_pod_id "$CAND_ID"; then
  POD_ID="$CAND_ID"
else
  echo "[runpod] Valid pod ID not parsed from create output (create_rc=$CREATE_RC); reconciling by exact name '$POD_NAME' with backoff..." >&2
  for backoff in "${RECONCILE_BACKOFFS[@]}"; do
    sleep "$backoff"
    REC_RC=0
    REC_ID="$(find_unique_pod_by_name "$POD_NAME")" || REC_RC=$?
    if [[ "$REC_RC" -eq 0 ]] && validate_pod_id "$REC_ID"; then
      POD_ID="$REC_ID"
      break
    elif [[ "$REC_RC" -eq 3 ]]; then
      echo "ERROR: Ambiguous multiple pods matched '$POD_NAME'." >&2
      exit 1
    fi
  done
  if [[ -z "$POD_ID" ]] || ! validate_pod_id "$POD_ID"; then
    echo "ERROR: Could not parse or uniquely reconcile valid pod ID for '$POD_NAME'." >&2
    exit 1
  fi
fi

write_lock_state "RUNNING"
echo "[runpod] Launched Pod ID: $POD_ID (lock: $LOCK_DIR)"

echo "[runpod] Waiting up to ${MAX_SSH_WAIT}s (wall-clock deadline) for SSH endpoint..."
SSH_DEADLINE=$(( $(date +%s) + MAX_SSH_WAIT ))
while true; do
  NOW_TS="$(date +%s)"
  REMAINING=$(( SSH_DEADLINE - NOW_TS ))
  if [[ "$REMAINING" -le 0 ]]; then
    break
  fi
  INFO_TIMEOUT="$REMAINING"
  [[ "$INFO_TIMEOUT" -gt 10 ]] && INFO_TIMEOUT=10
  SSH_INFO="$(_run_cmd_managed "$INFO_TIMEOUT" runpodctl ssh info "$POD_ID" 2>/dev/null || true)"
  # Recompute wall-clock remaining time AFTER bounded `ssh info` lookup!
  NOW_TS="$(date +%s)"
  REMAINING=$(( SSH_DEADLINE - NOW_TS ))
  if [[ "$REMAINING" -le 0 ]]; then
    break
  fi
  read -r SSH_HOST SSH_PORT INFO_KEY < <(python3 -c 'import sys,json,re
s=sys.stdin.read()
try:
  d=json.loads(s)
  host = d.get("ip","") or d.get("host","")
  port = str(d.get("port",""))
  key = d.get("keyPath","") or d.get("key","") or (d.get("ssh_key",{}).get("path","") if isinstance(d.get("ssh_key"), dict) else "")
  print(host, port, key)
except Exception:
  m=re.search(r"ssh\s+(?:-i\s+(\S+)\s+)?[^@]+@([^\s]+)\s+-p\s+(\d+)", s)
  if m: print(m.group(2), m.group(3), m.group(1) or "")
  else: print("", "", "")' <<< "$SSH_INFO")
  SSH_KEY="$(resolve_ssh_key "${INFO_KEY:-}")"
  if [[ -n "$SSH_HOST" && -n "$SSH_PORT" ]]; then
    PROBE_TIMEOUT="$REMAINING"
    [[ "$PROBE_TIMEOUT" -gt 15 ]] && PROBE_TIMEOUT=15
    if run_ssh_bounded "$PROBE_TIMEOUT" "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" "echo ready" >/dev/null 2>&1; then
      SSH_READY=1
      break
    fi
  fi
  NOW_TS="$(date +%s)"
  REMAINING=$(( SSH_DEADLINE - NOW_TS ))
  if [[ "$REMAINING" -le 0 ]]; then
    break
  fi
  SLEEP_STEP=6
  [[ "$REMAINING" -lt "$SLEEP_STEP" ]] && SLEEP_STEP="$REMAINING"
  sleep "$SLEEP_STEP" &
  ACTIVE_CHILD_PID=$!
  wait "$ACTIVE_CHILD_PID" || true
  ACTIVE_CHILD_PID=""
done

if [[ "$SSH_READY" -ne 1 ]]; then
  echo "ERROR: Pod $POD_ID failed SSH readiness check within ${MAX_SSH_WAIT}s (host='${SSH_HOST}', port='${SSH_PORT}', key='${SSH_KEY}')." >&2
  exit 1
fi
echo "[runpod] Verified SSH ready at root@${SSH_HOST}:${SSH_PORT} (key='${SSH_KEY:-default}')"

echo "[runpod] Uploading source package..."
UPLOAD_TMP="$LOCAL_RESULTS_DIR/staging/upload_$$.tar.gz"
COPYFILE_DISABLE=1 tar -C "$SCRIPT_DIR" --exclude='results*' --exclude='__pycache__' --exclude='*.pt' --exclude='.runpod_launch.lock' --exclude='active_runpod_pod.txt' -czf "$UPLOAD_TMP" \
  experiments run_all.py build_colab_notebook.py FINDINGS_AND_RESEARCH.md EXPERIMENT_PLAN.md
run_ssh_bounded "$SYNC_TIMEOUT_SEC" "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" \
  "mkdir -p /workspace/positive-nn-experiments/results && tar -xzf - -C /workspace/positive-nn-experiments" < "$UPLOAD_TMP"
rm -f "$UPLOAD_TMP"

echo "[runpod] Installing pinned dependencies on pod..."
run_ssh_interruptible "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" bash -s <<'SETUP_EOF' > >(tee "$LOCAL_RESULTS_DIR/remote_setup.log") 2>&1
set -euo pipefail
cd /workspace/positive-nn-experiments
nvidia-smi
pip install -q "transformers>=4.46,<5.0" "datasets>=2.20,<4.0" "tokenizers>=0.20,<1.0" "accelerate>=0.34,<2.0" "matplotlib>=3.8,<4.0"
SETUP_EOF

IFS=',' read -ra EXP_LIST <<< "$EXPS"
for EXP_ID in "${EXP_LIST[@]}"; do
  EXP_ID="$(echo "$EXP_ID" | tr -d ' ')"
  [[ -z "$EXP_ID" ]] && continue
  echo "[runpod] === Starting Experiment $EXP_ID (--mode $MODE) ==="
  run_ssh_interruptible "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" bash -s -- "$MODE" "$EXP_ID" <<'STAGE_EOF' > >(tee -a "$LOCAL_RESULTS_DIR/remote_run.log") 2>&1
set -euo pipefail
MODE="$1"
EXP_ID="$2"
cd /workspace/positive-nn-experiments
python3 -u run_all.py --mode "$MODE" --exp "$EXP_ID" --out-dir results
STAGE_EOF
  if ! sync_results "after-exp-${EXP_ID}"; then
    echo "ERROR: Integrity-checked result transfer/publication failed after Experiment $EXP_ID." >&2
    exit 1
  fi
done

echo "[runpod] All stages completed & atomically verified in: $LOCAL_RESULTS_DIR/latest"
