#!/usr/bin/env bash
# Tested one-command RunPod GPU launcher with automatic pod teardown on exit/failure.
# Uses RunPod GraphQL CLI subcommands (`get pod`, `create pod`, `stop pod`, `remove pod`)
# because runpodctl v2 REST (`pod list`) can fail DNS lookup for rest.runpod.io.
#
# Defaults to --dry-run for safety. Pass --execute ONLY after explicit user confirmation.
#
# Examples:
#   ./runpod_launch.sh --dry-run --gpu "NVIDIA L4" --mode smoke
#   ./runpod_launch.sh --execute --gpu "NVIDIA L4" --mode full
#   ./runpod_launch.sh --execute --gpu "NVIDIA A100-SXM4-80GB" --mode full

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
    -h|--help)
      sed -n '1,14p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

command -v runpodctl >/dev/null 2>&1 || { echo "ERROR: runpodctl not found." >&2; exit 1; }
command -v ssh >/dev/null 2>&1 || { echo "ERROR: ssh not found." >&2; exit 1; }
command -v scp >/dev/null 2>&1 || { echo "ERROR: scp not found." >&2; exit 1; }

echo "[runpod] Checking existing pods via GraphQL ('runpodctl get pod')..."
EXISTING_PODS="$(runpodctl get pod 2>&1 || true)"
echo "$EXISTING_PODS"

# Guard against duplicate active pods unless user clears them first (ignore deprecation banner & header row)
ACTIVE_COUNT="$(echo "$EXISTING_PODS" | awk 'NF>0 && $1 != "ID" && $1 !~ /^warning:/' | wc -l | tr -d ' ')"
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
  echo "[runpod][DRY-RUN] Verified CLI healthy and 0 active pods."
  echo "[runpod][DRY-RUN] Would run:"
  printf '  %q' "${CREATE_CMD[@]}"; echo
  echo "[runpod][DRY-RUN] Then sync $SCRIPT_DIR -> /workspace/positive-nn-experiments, run:"
  echo "  python3 run_all.py --mode $MODE --exp $EXPS --out-dir results"
  echo "[runpod][DRY-RUN] Pull results back locally, and auto-stop + remove pod on exit/error."
  exit 0
fi

POD_ID=""
cleanup() {
  local rc=$?
  if [[ -n "$POD_ID" ]]; then
    echo "[runpod] Cleaning up pod $POD_ID (exit_code=$rc)..."
    runpodctl stop pod "$POD_ID" || true
    runpodctl remove pod "$POD_ID" || true
    echo "[runpod] Pod $POD_ID terminated."
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "[runpod] Creating pod '$POD_NAME' ($GPU_TYPE)..."
CREATE_OUT="$("${CREATE_CMD[@]}")"
echo "$CREATE_OUT"
POD_ID="$(echo "$CREATE_OUT" | sed -nE 's/.*pod "([^"]+)".*/\1/p' | head -n1)"
if [[ -z "$POD_ID" ]]; then
  # Fallback JSON/whitespace parser
  POD_ID="$(echo "$CREATE_OUT" | python3 -c 'import sys,re,json; s=sys.stdin.read(); 
try:
 d=json.loads(s); print(d.get("id",""))
except Exception:
 m=re.search(r"\b([a-z0-9]{10,20})\b", s); print(m.group(1) if m else "")')"
fi
if [[ -z "$POD_ID" ]]; then
  echo "ERROR: Could not parse pod ID from create output." >&2
  exit 1
fi
echo "[runpod] Launched Pod ID: $POD_ID"

echo "[runpod] Waiting up to ${MAX_SSH_WAIT}s for SSH endpoint..."
SSH_HOST=""
SSH_PORT=""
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
      break
    fi
  fi
  sleep 6
  ELAPSED=$((ELAPSED + 6))
done

if [[ -z "$SSH_HOST" || -z "$SSH_PORT" ]]; then
  echo "ERROR: Pod $POD_ID did not expose SSH within ${MAX_SSH_WAIT}s." >&2
  exit 1
fi
echo "[runpod] SSH ready at root@${SSH_HOST}:${SSH_PORT}"

LOCAL_RESULTS_DIR="$SCRIPT_DIR/results_runpod_${MODE}_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOCAL_RESULTS_DIR"

echo "[runpod] Uploading source package..."
tar -C "$SCRIPT_DIR" --exclude='results*' --exclude='__pycache__' --exclude='*.pt' -czf - \
  experiments run_all.py build_colab_notebook.py FINDINGS_AND_RESEARCH.md EXPERIMENT_PLAN.md \
  | ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${SSH_HOST}" \
    "mkdir -p /workspace/positive-nn-experiments && tar -xzf - -C /workspace/positive-nn-experiments"

echo "[runpod] Installing pinned dependencies and executing run_all.py (--mode $MODE --exp $EXPS)..."
ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${SSH_HOST}" bash -s -- "$MODE" "$EXPS" <<'REMOTE_EOF' 2>&1 | tee "$LOCAL_RESULTS_DIR/remote_run.log"
set -euo pipefail
MODE="$1"
EXPS="$2"
cd /workspace/positive-nn-experiments
nvidia-smi
pip install -q "transformers>=4.46,<5.0" "datasets>=2.20,<4.0" "tokenizers>=0.20,<1.0" "accelerate>=0.34,<2.0" "matplotlib>=3.8,<4.0"
python3 run_all.py --mode "$MODE" --exp "$EXPS" --out-dir results
REMOTE_EOF

echo "[runpod] Downloading results, plots, JSONL trajectories, and checkpoints to $LOCAL_RESULTS_DIR..."
ssh -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@${SSH_HOST}" \
  "tar -C /workspace/positive-nn-experiments/results -czf - ." \
  | tar -xzf - -C "$LOCAL_RESULTS_DIR"

echo "[runpod] Done! Artifacts saved locally in: $LOCAL_RESULTS_DIR"
