#!/usr/bin/env bash
# Hardened one-command RunPod GPU launcher with:
# - Verified RunPod GraphQL CLI commands (`get pod`, `create pod`, `stop pod`, `remove pod`)
# - Strict inventory validation (requires exit 0 + valid ID/NAME/GPU header; never treats
#   network/API failures as "pod absent"!)
# - Unreconciled-pod startup lock (`active_runpod_pod.txt`) + duplicate-pod guard
# - Pod-ID persistence + name reconciliation (never orphans a paid pod!)
# - Explicit SSH_READY verification flag
# - Stage-by-stage unbuffered execution (`python3 -u`) with incremental result & checkpoint sync
#   after EVERY stage AND best-effort pre-teardown backup
# - Retried, verified pod teardown that distinguishes absent vs. present vs. unknown/outage
#
# Defaults to --dry-run for safety. Pass --execute ONLY after direct user confirmation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_TYPE="NVIDIA L4"
IMAGE_NAME="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
MODE="full"
EXPS="1,2,3"
CLOUD_FLAG="--secureCloud"
POD_NAME="positive-nn-exp-$(date +%Y%m%d-%H%M%S)"
VOLUME_GB=30
DISK_GB=30
EXECUTE=0
MAX_SSH_WAIT=240
ACTIVE_POD_FILE="$SCRIPT_DIR/active_runpod_pod.txt"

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
      sed -n '1,14p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

command -v runpodctl >/dev/null 2>&1 || { echo "ERROR: runpodctl not found." >&2; exit 1; }
command -v ssh >/dev/null 2>&1 || { echo "ERROR: ssh not found." >&2; exit 1; }

# Strictly fetch pod inventory; returns non-zero if CLI fails OR lacks valid ID/NAME/GPU header!
fetch_valid_inventory() {
  local raw rc=0
  raw="$(runpodctl get pod 2>&1)" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    return 1
  fi
  if ! echo "$raw" | awk '$1 == "ID" && $2 == "NAME" && $3 == "GPU" {ok=1} END {exit(ok ? 0 : 1)}'; then
    return 1
  fi
  printf '%s\n' "$raw"
  return 0
}

count_active_pods() {
  local raw="$1"
  echo "$raw" | awk 'NF>0 && $1 != "ID" && $1 !~ /^warning:/' | wc -l | tr -d ' '
}

find_pod_id_by_name() {
  local target_name="$1"
  local inv
  inv="$(fetch_valid_inventory)" || return 1
  echo "$inv" | awk -v name="$target_name" 'NF>=2 && $1 != "ID" && $1 !~ /^warning:/ && $2 == name {print $1; exit}'
}

# Three-state pod status check:
#   returns 0 -> confirmed PRESENT in valid inventory
#   returns 1 -> confirmed ABSENT in valid inventory
#   returns 2 -> UNKNOWN (API/network failure or malformed inventory)
check_pod_presence() {
  local target_id="$1"
  local inv
  if ! inv="$(fetch_valid_inventory)"; then
    return 2
  fi
  if echo "$inv" | awk -v pid="$target_id" 'NF>=1 && $1 == pid {found=1} END {exit(found ? 0 : 1)}'; then
    return 0
  fi
  return 1
}

validate_pod_id() {
  local pid="$1"
  [[ "$pid" =~ ^[A-Za-z0-9_-]{6,64}$ ]]
}

# Startup lock: block any new launch if a previous run left an unreconciled pod ID!
if [[ -f "$ACTIVE_POD_FILE" ]]; then
  STALE_ID="$(tr -d '[:space:]' < "$ACTIVE_POD_FILE")"
  echo "ERROR: Unreconciled pod ID '$STALE_ID' found in $ACTIVE_POD_FILE from a prior run. Verify/terminate it and remove $ACTIVE_POD_FILE before launching again." >&2
  exit 1
fi

echo "[runpod] Checking existing pods via GraphQL ('runpodctl get pod')..."
if ! EXISTING_PODS="$(fetch_valid_inventory)"; then
  echo "ERROR: Could not fetch valid RunPod pod inventory (network/API failure or missing header). Refusing to launch." >&2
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
  echo "[runpod][DRY-RUN] Verified CLI healthy, valid inventory header, and 0 active pods."
  echo "[runpod][DRY-RUN] Would run:"
  printf '  %q' "${CREATE_CMD[@]}"; echo
  echo "[runpod][DRY-RUN] Then sync $SCRIPT_DIR -> /workspace/positive-nn-experiments, execute stages [$EXPS] incrementally via python3 -u run_all.py --mode $MODE, sync results after EVERY stage, and run verified retried teardown on exit/failure."
  exit 0
fi

POD_ID=""
SSH_HOST=""
SSH_PORT=""
SSH_READY=0
LOCAL_RESULTS_DIR="$SCRIPT_DIR/results_runpod_${MODE}_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOCAL_RESULTS_DIR"

sync_results() {
  local label="$1"
  if [[ "$SSH_READY" -ne 1 || -z "$SSH_HOST" || -z "$SSH_PORT" ]]; then
    return 1
  fi
  local attempt
  for attempt in 1 2 3; do
    echo "[runpod] Syncing remote results ($label, attempt $attempt/3) -> $LOCAL_RESULTS_DIR"
    if ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -p "$SSH_PORT" "root@${SSH_HOST}" \
      "test -d /workspace/positive-nn-experiments/results && tar -C /workspace/positive-nn-experiments/results -czf - ." \
      | tar -xzf - -C "$LOCAL_RESULTS_DIR"; then
      echo "[runpod] Synced results ($label) cleanly."
      return 0
    fi
    sleep 3
  done
  echo "[runpod] WARNING: Failed to sync remote results ($label) after 3 attempts." >&2
  return 1
}

cleanup() {
  local rc=$?
  # Reconcile pod ID by name if creation succeeded remotely despite unparseable stdout
  if [[ -z "$POD_ID" ]]; then
    local rec_id
    rec_id="$(find_pod_id_by_name "$POD_NAME" || true)"
    if [[ -n "$rec_id" ]] && validate_pod_id "$rec_id"; then
      POD_ID="$rec_id"
      echo "$POD_ID" > "$ACTIVE_POD_FILE"
      echo "[runpod] Reconciled pod ID '$POD_ID' by unique name '$POD_NAME' for teardown."
    fi
  fi

  if [[ -n "$POD_ID" ]]; then
    if [[ "$SSH_READY" -eq 1 ]]; then
      sync_results "pre-teardown" || true
    fi

    echo "[runpod] Stopping and removing pod $POD_ID (script exit_code=$rc)..."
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
        echo "[runpod] Pod $POD_ID cleanup status UNKNOWN (inventory query failed) on attempt $attempt/3; retrying..." >&2
      fi
      sleep 3
    done

    if [[ "$status_str" == "absent" ]]; then
      rm -f "$ACTIVE_POD_FILE"
      echo "[runpod] Verified pod $POD_ID is absent from valid active pod inventory."
    elif [[ "$status_str" == "present" ]]; then
      echo "$POD_ID" > "$ACTIVE_POD_FILE"
      echo "CRITICAL CLEANUP FAILURE: Pod $POD_ID is STILL PRESENT in RunPod! Retained ID in $ACTIVE_POD_FILE (blocking future launches until reconciled). Terminate manually via: runpodctl stop pod $POD_ID && runpodctl remove pod $POD_ID" >&2
      if [[ "$rc" -eq 0 ]]; then rc=99; fi
    else
      echo "$POD_ID" > "$ACTIVE_POD_FILE"
      echo "CRITICAL CLEANUP UNVERIFIED: Could not verify termination of pod $POD_ID due to RunPod API/network error! Retained ID in $ACTIVE_POD_FILE (blocking future launches until reconciled). Check RunPod console or run: runpodctl get pod" >&2
      if [[ "$rc" -eq 0 ]]; then rc=98; fi
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "[runpod] Creating pod '$POD_NAME' ($GPU_TYPE)..."
CREATE_OUT="$("${CREATE_CMD[@]}" 2>&1)"
echo "$CREATE_OUT"

POD_ID="$(echo "$CREATE_OUT" | sed -nE 's/.*pod "([^"]+)".*/\1/p' | head -n1)"
if [[ -z "$POD_ID" ]] || ! validate_pod_id "$POD_ID"; then
  POD_ID="$(echo "$CREATE_OUT" | python3 -c 'import sys,json
s=sys.stdin.read()
try:
  d=json.loads(s); print(d.get("id",""))
except Exception:
  print("")')"
fi
if [[ -z "$POD_ID" ]] || ! validate_pod_id "$POD_ID"; then
  echo "[runpod] Direct pod ID parse failed; reconciling by pod name '$POD_NAME'..." >&2
  sleep 2
  POD_ID="$(find_pod_id_by_name "$POD_NAME" || true)"
fi
if [[ -z "$POD_ID" ]] || ! validate_pod_id "$POD_ID"; then
  echo "ERROR: Could not parse or reconcile valid pod ID for '$POD_NAME'." >&2
  exit 1
fi
echo "$POD_ID" > "$ACTIVE_POD_FILE"
echo "[runpod] Launched Pod ID: $POD_ID (tracked in $ACTIVE_POD_FILE)"

echo "[runpod] Waiting up to ${MAX_SSH_WAIT}s for SSH endpoint..."
ELAPSED=0
while [[ "$ELAPSED" -lt "$MAX_SSH_WAIT" ]]; do
  SSH_INFO="$(runpodctl ssh info "$POD_ID" 2>/dev/null || true)"
  read -r SSH_HOST SSH_PORT < <(python3 -c 'import sys,json,re
s=sys.stdin.read()
try:
  d=json.loads(s)
  print(d.get("ip","") or d.get("host",""), d.get("port",""))
except Exception:
  m=re.search(r"ssh\s+[^@]+@([^\s]+)\s+-p\s+(\d+)", s)
  if m: print(m.group(1), m.group(2))
  else: print("", "")' <<< "$SSH_INFO")
  if [[ -n "$SSH_HOST" && -n "$SSH_PORT" ]]; then
    if ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 -p "$SSH_PORT" "root@${SSH_HOST}" "echo ready" >/dev/null 2>&1; then
      SSH_READY=1
      break
    fi
  fi
  sleep 6
  ELAPSED=$((ELAPSED + 6))
done

if [[ "$SSH_READY" -ne 1 ]]; then
  echo "ERROR: Pod $POD_ID failed SSH readiness check within ${MAX_SSH_WAIT}s (host='${SSH_HOST}', port='${SSH_PORT}')." >&2
  exit 1
fi
echo "[runpod] Verified SSH ready at root@${SSH_HOST}:${SSH_PORT}"

echo "[runpod] Uploading source package..."
tar -C "$SCRIPT_DIR" --exclude='results*' --exclude='__pycache__' --exclude='*.pt' --exclude='active_runpod_pod.txt' -czf - \
  experiments run_all.py build_colab_notebook.py FINDINGS_AND_RESEARCH.md EXPERIMENT_PLAN.md \
  | ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${SSH_HOST}" \
    "mkdir -p /workspace/positive-nn-experiments/results && tar -xzf - -C /workspace/positive-nn-experiments"

echo "[runpod] Installing pinned dependencies on pod..."
ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${SSH_HOST}" bash -s <<'SETUP_EOF' 2>&1 | tee "$LOCAL_RESULTS_DIR/remote_setup.log"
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
  ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${SSH_HOST}" bash -s -- "$MODE" "$EXP_ID" <<'STAGE_EOF' 2>&1 | tee -a "$LOCAL_RESULTS_DIR/remote_run.log"
set -euo pipefail
MODE="$1"
EXP_ID="$2"
cd /workspace/positive-nn-experiments
python3 -u run_all.py --mode "$MODE" --exp "$EXP_ID" --out-dir results
STAGE_EOF
  sync_results "after-exp-${EXP_ID}" || {
    echo "ERROR: Result transfer failed after Experiment $EXP_ID." >&2
    exit 1
  }
done

echo "[runpod] All stages completed & synced cleanly to: $LOCAL_RESULTS_DIR"
