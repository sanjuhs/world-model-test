#!/usr/bin/env bash
# Hardened one-command RunPod GPU launcher with:
# - Kernel-atomic lock directory (`.runpod_launch.lock`) acquired BEFORE pod creation (prevents
#   concurrent launch races AND lost-create-response orphans even under inventory outages!)
# - Strict GraphQL inventory validation (requires exit 0, valid ID/NAME/GPU header, valid pod-ID
#   rows, and zero error lines; rejects ambiguous name matches!)
# - RunPod SSH key discovery (`-i <key>` + `BatchMode=yes`) and explicit `SSH_READY=1` guard
# - Atomic staged result backups (downloads tar -> checks gzip/tar/JSON integrity -> publishes to
#   immutable per-stage snapshot + atomic `latest` symlink; truncated backups NEVER corrupt good data!)
# - Single-run `EXIT` teardown with proper signal exit codes (`130` INT / `143` TERM) and three-state
#   (`present` / `absent` / `unknown`) verification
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
    -h|--help)
      sed -n '1,15p' "$0"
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

# Strictly fetch & validate pod inventory:
#   - Must exit 0
#   - Must contain exact ID / NAME / GPU header row
#   - Must NOT contain error lines anywhere in output
#   - Every non-header/non-warning row must have >=4 columns and a valid pod ID in column 1
fetch_valid_inventory() {
  local raw rc=0
  raw="$(runpodctl get pod 2>&1)" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    return 1
  fi
  if ! printf '%s\n' "$raw" | python3 -c '
import re, sys
lines = [ln.rstrip("\r\n") for ln in sys.stdin]
saw_header = False
id_re = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
for ln in lines:
    s = ln.strip()
    if not s:
        continue
    low = s.lower()
    if low.startswith("warning:"):
        continue
    if "error:" in low or "\"error\"" in low or "failed:" in low or "unauthorized" in low:
        sys.exit(1)
    parts = s.split()
    if len(parts) >= 3 and parts[0] == "ID" and parts[1] == "NAME" and parts[2] == "GPU":
        saw_header = True
        continue
    if not saw_header:
        sys.exit(1)
    if len(parts) < 4 or not id_re.match(parts[0]):
        sys.exit(1)
sys.exit(0 if saw_header else 1)
'; then
    return 1
  fi
  printf '%s\n' "$raw"
  return 0
}

count_active_pods() {
  local raw="$1"
  printf '%s\n' "$raw" | awk 'NF>=4 && $1 != "ID" && $1 !~ /^warning:/' | wc -l | tr -d ' '
}

# Look up unique pod ID matching target_name in valid inventory.
# Prints matching ID on stdout and returns:
#   0 -> exactly 1 match found
#   1 -> confirmed 0 matches in valid inventory
#   2 -> inventory error/unknown
#   3 -> AMBIGUOUS (multiple pods share target_name)
find_unique_pod_by_name() {
  local target_name="$1"
  local inv
  if ! inv="$(fetch_valid_inventory)"; then
    return 2
  fi
  local matches
  matches="$(printf '%s\n' "$inv" | awk -v name="$target_name" 'NF>=4 && $1 != "ID" && $1 !~ /^warning:/ && $2 == name {print $1}')"
  if [[ -z "$matches" ]]; then
    return 1
  fi
  local n_matches
  n_matches="$(printf '%s\n' "$matches" | wc -l | tr -d ' ')"
  if [[ "$n_matches" -gt 1 ]]; then
    return 3
  fi
  printf '%s\n' "$matches"
  return 0
}

# Three-state pod presence check:
#   0 -> confirmed PRESENT in valid inventory
#   1 -> confirmed ABSENT in valid inventory
#   2 -> UNKNOWN (API/network failure or malformed inventory)
check_pod_presence() {
  local target_id="$1"
  local inv
  if ! inv="$(fetch_valid_inventory)"; then
    return 2
  fi
  if printf '%s\n' "$inv" | awk -v pid="$target_id" 'NF>=4 && $1 == pid {found=1} END {exit(found ? 0 : 1)}'; then
    return 0
  fi
  return 1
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

run_ssh() {
  local host="$1" port="$2" key="$3"
  shift 3
  local opts=(-o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10)
  if [[ -n "$key" ]]; then
    opts+=(-i "$key")
  fi
  ssh "${opts[@]}" -p "$port" "root@${host}" "$@"
}

# Check for existing lock before dry-run too
if [[ -d "$LOCK_DIR" ]]; then
  echo "ERROR: Active or unreconciled RunPod lock exists at $LOCK_DIR:" >&2
  [[ -f "$LOCK_STATE_FILE" ]] && cat "$LOCK_STATE_FILE" >&2
  echo "Reconcile/terminate any pod listed above and remove $LOCK_DIR before launching." >&2
  exit 1
fi

echo "[runpod] Checking existing pods via GraphQL ('runpodctl get pod')..."
if ! EXISTING_PODS="$(fetch_valid_inventory)"; then
  echo "ERROR: Could not fetch valid RunPod pod inventory (network/API failure or malformed output). Refusing to launch." >&2
  exit 1
fi
echo "$EXISTING_PODS"

ACTIVE_COUNT="$(count_active_pods "$EXISTING_PODS")"
if [[ "$ACTIVE_COUNT" -gt 0 ]]; then
  echo "ERROR: Found $ACTIVE_COUNT existing RunPod pod(s). Stop/remove idle pods first to avoid duplicate billing." >&2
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
  echo "[runpod][DRY-RUN] Verified CLI healthy, valid inventory, no lock, and 0 active pods."
  echo "[runpod][DRY-RUN] Would acquire atomic lock $LOCK_DIR, then run:"
  printf '  %q' "${CREATE_CMD[@]}"; echo
  echo "[runpod][DRY-RUN] Then sync $SCRIPT_DIR -> /workspace/positive-nn-experiments, execute stages [$EXPS] via python3 -u run_all.py --mode $MODE, stage & validate backups atomically after EVERY stage, and run verified retried teardown."
  exit 0
fi

# Kernel-atomic lock acquisition BEFORE calling `create pod` (blocks concurrent launches & lost-create orphans!)
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "ERROR: Concurrent or unreconciled RunPod launch already holds lock $LOCK_DIR." >&2
  [[ -f "$LOCK_STATE_FILE" ]] && cat "$LOCK_STATE_FILE" >&2
  exit 1
fi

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

POD_ID=""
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

write_lock_state "PENDING_CREATE"

# Atomic staged backup: NEVER overwrites or corrupts a previously verified snapshot!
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
    rm -rf "$stage_dir"
    mkdir -p "$extract_dir"
    echo "[runpod] Staging remote results ($label, attempt $attempt/3)..."
    if run_ssh "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" \
      "test -d /workspace/positive-nn-experiments/results && tar -C /workspace/positive-nn-experiments/results -czf - ." \
      > "$archive" \
      && [[ -s "$archive" ]] \
      && python3 - "$archive" "$extract_dir" <<'VERIFY_PY'
import gzip, json, pathlib, sys, tarfile

archive_path = pathlib.Path(sys.argv[1])
extract_dir = pathlib.Path(sys.argv[2])

# 1. Verify full gzip stream & CRC32/EOF integrity cleanly across both GNU and BSD tar
with gzip.open(archive_path, "rb") as gz:
    while gz.read(65536):
        pass

# 2. Verify tar archive structure & extract cleanly into isolated staging directory
with tarfile.open(archive_path, "r:gz") as tf:
    members = tf.getmembers()
    if not any(m.isfile() for m in members):
        sys.exit(1)
    tf.extractall(path=extract_dir)

# 3. Verify all extracted JSON & JSONL artifacts parse cleanly (ignore macOS AppleDouble ._ sidecars)
files = [p for p in extract_dir.rglob("*") if p.is_file() and not p.name.startswith("._")]
if not files:
    sys.exit(1)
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
VERIFY_PY
    then
      local snap_dir="$LOCAL_RESULTS_DIR/snapshots/${label}"
      rm -rf "$snap_dir"
      mv "$extract_dir" "$snap_dir"
      ln -sfn "snapshots/${label}" "$LOCAL_RESULTS_DIR/latest"
      LAST_GOOD_SNAPSHOT="$snap_dir"
      rm -rf "$stage_dir"
      echo "[runpod] Verified & atomically published snapshot: $snap_dir"
      return 0
    fi
    rm -rf "$stage_dir"
    sleep 3
  done
  echo "[runpod] WARNING: Failed integrity-checked sync ($label) after 3 attempts; previous snapshot untouched ($LAST_GOOD_SNAPSHOT)." >&2
  return 1
}

on_sigint()  { SIGNAL_EXIT_CODE=130; trap - EXIT INT TERM; cleanup; }
on_sigterm() { SIGNAL_EXIT_CODE=143; trap - EXIT INT TERM; cleanup; }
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

  # Step 1: If POD_ID is unknown (lost create response), retry reconciliation by unique POD_NAME!
  local name_state="known"
  if [[ -z "$POD_ID" ]]; then
    local attempt rec_id rec_rc
    for attempt in 1 2 3; do
      rec_rc=0
      rec_id="$(find_unique_pod_by_name "$POD_NAME")" || rec_rc=$?
      if [[ "$rec_rc" -eq 0 ]] && validate_pod_id "$rec_id"; then
        POD_ID="$rec_id"
        write_lock_state "RECONCILED_FOR_TEARDOWN"
        echo "[runpod] Reconciled unique pod ID '$POD_ID' by name '$POD_NAME' for teardown."
        name_state="known"
        break
      elif [[ "$rec_rc" -eq 1 ]]; then
        name_state="confirmed_absent"
        break
      elif [[ "$rec_rc" -eq 3 ]]; then
        name_state="ambiguous"
        break
      else
        name_state="unknown"
        echo "[runpod] Name reconciliation for '$POD_NAME' unavailable (attempt $attempt/3); retrying..." >&2
        sleep 2
      fi
    done
  fi

  # Handle unresolved POD_ID cases safely (NEVER silently drop lock on uncertainty!)
  if [[ -z "$POD_ID" ]]; then
    if [[ "$name_state" == "confirmed_absent" ]]; then
      rm -rf "$LOCK_DIR"
      echo "[runpod] Confirmed 0 pods matching '$POD_NAME' in valid inventory; released lock."
    elif [[ "$name_state" == "ambiguous" ]]; then
      write_lock_state "AMBIGUOUS_NAME_MATCH"
      echo "CRITICAL CLEANUP FAILURE: Multiple pods matched '$POD_NAME'! Retained lock $LOCK_DIR — inspect via 'runpodctl get pod' and terminate manually." >&2
      [[ "$rc" -eq 0 ]] && rc=97
    else
      write_lock_state "UNVERIFIED_PENDING_CREATE"
      echo "CRITICAL CLEANUP UNVERIFIED: Create response lost AND RunPod inventory unavailable for '$POD_NAME'! Retained lock $LOCK_DIR (blocking future launches until reconciled)." >&2
      [[ "$rc" -eq 0 ]] && rc=98
    fi
    exit "$rc"
  fi

  # Step 2: Best-effort staged pre-teardown backup on script/stage errors (skip on SIGINT/SIGTERM so pod terminates immediately!)
  if [[ "$rc" -ne 0 && "$SIGNAL_EXIT_CODE" -eq 0 && "$SSH_READY" -eq 1 ]]; then
    sync_results "pre-teardown-partial" || true
  fi

  # Step 3: Retried, verified pod teardown
  echo "[runpod] Stopping and removing pod $POD_ID (exit_code=$rc)..."
  local status_str="unknown"
  local attempt presence_rc
  for attempt in 1 2 3; do
    runpodctl stop pod "$POD_ID" || true
    runpodctl remove pod "$POD_ID" || true
    sleep 2
    presence_rc=0
    check_pod_presence "$POD_ID" || presence_rc=$?
    if [[ "$presence_rc" -eq 1 ]]; then
      status_str="absent"
      break
    elif [[ "$presence_rc" -eq 0 ]]; then
      status_str="present"
      echo "[runpod] Pod $POD_ID still PRESENT after cleanup attempt $attempt/3; retrying..." >&2
    else
      status_str="unknown"
      echo "[runpod] Pod $POD_ID status UNKNOWN (invalid/unavailable inventory) on attempt $attempt/3; retrying..." >&2
    fi
    sleep 3
  done

  if [[ "$status_str" == "absent" ]]; then
    rm -rf "$LOCK_DIR"
    echo "[runpod] Verified pod $POD_ID is absent from valid active pod inventory; released lock."
  elif [[ "$status_str" == "present" ]]; then
    write_lock_state "CLEANUP_FAILED_STILL_PRESENT"
    echo "CRITICAL CLEANUP FAILURE: Pod $POD_ID is STILL PRESENT in RunPod! Retained lock $LOCK_DIR — terminate manually via: runpodctl stop pod $POD_ID && runpodctl remove pod $POD_ID" >&2
    [[ "$rc" -eq 0 ]] && rc=99
  else
    write_lock_state "CLEANUP_UNVERIFIED_OUTAGE"
    echo "CRITICAL CLEANUP UNVERIFIED: Could not verify termination of pod $POD_ID due to RunPod API/network error! Retained lock $LOCK_DIR — reconcile via: runpodctl get pod" >&2
    [[ "$rc" -eq 0 ]] && rc=98
  fi
  exit "$rc"
}
trap cleanup EXIT

echo "[runpod] Creating pod '$POD_NAME' ($GPU_TYPE)..."
CREATE_RC=0
CREATE_OUT="$("${CREATE_CMD[@]}" 2>&1)" || CREATE_RC=$?
echo "$CREATE_OUT"

if [[ "$CREATE_RC" -eq 0 ]]; then
  POD_ID="$(printf '%s\n' "$CREATE_OUT" | sed -nE 's/.*pod "([^"]+)".*/\1/p' | head -n1)"
  if [[ -z "$POD_ID" ]] || ! validate_pod_id "$POD_ID"; then
    POD_ID="$(printf '%s\n' "$CREATE_OUT" | python3 -c 'import sys,json
s=sys.stdin.read()
try:
  d=json.loads(s); print(d.get("id",""))
except Exception:
  print("")')"
  fi
fi

if [[ -z "$POD_ID" ]] || ! validate_pod_id "$POD_ID"; then
  echo "[runpod] Direct pod ID parse unavailable (create_rc=$CREATE_RC); reconciling by unique name '$POD_NAME'..." >&2
  sleep 2
  REC_RC=0
  REC_ID="$(find_unique_pod_by_name "$POD_NAME")" || REC_RC=$?
  if [[ "$REC_RC" -eq 0 ]] && validate_pod_id "$REC_ID"; then
    POD_ID="$REC_ID"
  else
    echo "ERROR: Could not parse or uniquely reconcile pod ID for '$POD_NAME' (reconcile_rc=$REC_RC)." >&2
    exit 1
  fi
fi

write_lock_state "RUNNING"
echo "[runpod] Launched Pod ID: $POD_ID (lock: $LOCK_DIR)"

echo "[runpod] Waiting up to ${MAX_SSH_WAIT}s for SSH endpoint..."
ELAPSED=0
while [[ "$ELAPSED" -lt "$MAX_SSH_WAIT" ]]; do
  SSH_INFO="$(runpodctl ssh info "$POD_ID" 2>/dev/null || true)"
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
    if run_ssh "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" "echo ready" >/dev/null 2>&1; then
      SSH_READY=1
      break
    fi
  fi
  sleep 6 &
  wait $! || true
  ELAPSED=$((ELAPSED + 6))
done

if [[ "$SSH_READY" -ne 1 ]]; then
  echo "ERROR: Pod $POD_ID failed SSH readiness check within ${MAX_SSH_WAIT}s (host='${SSH_HOST}', port='${SSH_PORT}', key='${SSH_KEY}')." >&2
  exit 1
fi
echo "[runpod] Verified SSH ready at root@${SSH_HOST}:${SSH_PORT} (key='${SSH_KEY:-default}')"

echo "[runpod] Uploading source package..."
COPYFILE_DISABLE=1 tar -C "$SCRIPT_DIR" --exclude='results*' --exclude='__pycache__' --exclude='*.pt' --exclude='.runpod_launch.lock' --exclude='active_runpod_pod.txt' -czf - \
  experiments run_all.py build_colab_notebook.py FINDINGS_AND_RESEARCH.md EXPERIMENT_PLAN.md \
  | run_ssh "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" \
    "mkdir -p /workspace/positive-nn-experiments/results && tar -xzf - -C /workspace/positive-nn-experiments"

echo "[runpod] Installing pinned dependencies on pod..."
run_ssh "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" bash -s <<'SETUP_EOF' 2>&1 | tee "$LOCAL_RESULTS_DIR/remote_setup.log"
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
  run_ssh "$SSH_HOST" "$SSH_PORT" "$SSH_KEY" bash -s -- "$MODE" "$EXP_ID" <<'STAGE_EOF' 2>&1 | tee -a "$LOCAL_RESULTS_DIR/remote_run.log"
set -euo pipefail
MODE="$1"
EXP_ID="$2"
cd /workspace/positive-nn-experiments
python3 -u run_all.py --mode "$MODE" --exp "$EXP_ID" --out-dir results
STAGE_EOF
  sync_results "after-exp-${EXP_ID}" || {
    echo "ERROR: Integrity-checked result transfer failed after Experiment $EXP_ID." >&2
    exit 1
  }
done

echo "[runpod] All stages completed & atomically verified in: $LOCAL_RESULTS_DIR/latest"
