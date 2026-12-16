#!/usr/bin/env bash
set -euo pipefail
# usage: ./eval_local.sh <model: HF id or local path>
# env overrides: TIERS="s1 s2 s3 s4" TRIALS=20 VLLM_PORT=8200 CELL_TIMEOUT=7200

export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
: "${HF_TOKEN:?Set HF_TOKEN in your environment}"; export HF_TOKEN

MODEL=${1:-"Qwen/Qwen2.5-7B-Instruct"}
TIERS=${TIERS:-"s1 s2"}
TRIALS=${TRIALS:-20}
VLLM_PORT=${VLLM_PORT:-8200}
MOLMO_PORT=${MOLMO_PORT:-8122}
CELL_TIMEOUT=${CELL_TIMEOUT:-7200}          # hard wall-clock cap per cell (seconds)
SERVED_NAME="local-$(basename "$MODEL" | tr '[:upper:]./' '[:lower:]--')"
SERVER_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"
MOLMO_URL="http://127.0.0.1:${MOLMO_PORT}/v1/models"

TASKS=(cube_lifting cube_stack spill_wipe nut_assembly cube_restack two_arm_lift two_arm_handover)

mkdir -p outputs tmp_cfgs logs

# ---------------------------------------------------------------------------
# tool-server ports: auto-derived from configs; NEVER includes molmo/policy ports
# ---------------------------------------------------------------------------
TOOL_PORTS=$(grep -rh "^\s*port:" env_configs --include="*.yaml" 2>/dev/null \
             | awk '{print $NF}' | sort -u \
             | grep -vE "^(${MOLMO_PORT}|${VLLM_PORT})$" | tr '\n' ' ')
[[ -z "${TOOL_PORTS// /}" ]] && TOOL_PORTS="8114 8115 8116 8117 8118"
echo "tool ports under management: ${TOOL_PORTS}"

# ---------------------------------------------------------------------------
# helpers (defined BEFORE any trap references them)
# ---------------------------------------------------------------------------
kill_tool_servers() {
  # kill by PORT OWNERSHIP — immune to multiprocessing/spawn cmdline mangling
  for P in ${TOOL_PORTS}; do
    lsof -ti :"${P}" 2>/dev/null | xargs -r kill 2>/dev/null || true
  done
  # keep name-based kill for manually-launched servers
  pkill -f "capx.serving.launch_" 2>/dev/null || true
  pkill -f "capx/serving/launch_" 2>/dev/null || true
  sleep 5   # let ports free (TIME_WAIT)
}

kill_cell_group() {   # reap EVERYTHING a cell spawned (workers, servers, loops)
  [[ -n "${LPID:-}" ]] && kill -- -"${LPID}" 2>/dev/null || true
  LPID=""
}

needs_molmo() {  # S3/S4 use molmo pointing for ALL tasks; S2 only for nut_assembly
  [[ "${TIER}" == "s3" || "${TIER}" == "s4" || "${TASK}" == "nut_assembly" ]]
}

molmo_ok() { curl -sf "${MOLMO_URL}" >/dev/null; }

# ---------------------------------------------------------------------------
# 1a. Molmo pointing server — start-if-absent, PERSISTS after script exit
# ---------------------------------------------------------------------------
if ! molmo_ok; then
  echo "starting Molmo server on :${MOLMO_PORT}..."
  CUDA_VISIBLE_DEVICES=3 nohup .venv-molmo/bin/vllm serve allenai/Molmo2-8B \
    --port "${MOLMO_PORT}" \
    --trust-remote-code \
    --gpu-memory-utilization 0.40 \
    --max-num-batched-tokens 36864 \
    --max-model-len 36864 \
    > outputs/molmo_server.log 2>&1 &
  until molmo_ok; do
    sleep 5
    pgrep -f "vllm serve allenai/Molmo2-8B" >/dev/null || {
      echo "Molmo died — see outputs/molmo_server.log"; exit 1; }
  done
fi
echo "Molmo ready on :${MOLMO_PORT}"

# ---------------------------------------------------------------------------
# 1b. policy vLLM server (its own GPUs; killed at exit)
# ---------------------------------------------------------------------------
CUDA_VISIBLE_DEVICES=0,1 .venv-vllm/bin/vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --port "$VLLM_PORT" \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 \
  > "outputs/vllm_${SERVED_NAME}.log" 2>&1 &
VLLM_PID=$!
LPID=""
# Molmo deliberately NOT killed; current cell's group IS killed
trap 'kill ${VLLM_PID} 2>/dev/null || true; kill_cell_group; kill_tool_servers' EXIT

echo "waiting for policy vLLM..."
until curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null; do
  kill -0 "${VLLM_PID}" 2>/dev/null || {
    echo "vLLM died — see outputs/vllm_${SERVED_NAME}.log"; exit 1; }
  sleep 5
done
# smoke-test: a bad URL would otherwise trigger launch.py's infinite 404-retry loop
curl -sf "$SERVER_URL" -H "Content-Type: application/json" -d \
  "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":5}" \
  >/dev/null || { echo "policy endpoint check FAILED"; exit 1; }
echo "policy model ready on :${VLLM_PORT}"

# ---------------------------------------------------------------------------
# 2. sweep
# ---------------------------------------------------------------------------
kill_tool_servers   # clean slate (zombies from previous crashed runs)

for TASK in "${TASKS[@]}"; do
  for TIER in ${TIERS}; do
    case ${TIER} in
      s1) PAT="*_privileged.yaml" ;;
      s3) PAT="*_reduced.yaml" ;;
      s4) PAT="*_reduced_exampleless.yaml" ;;
      s2) PAT="" ;;   # base file = no suffix; handled below
    esac
    if [[ "${TIER}" == "s2" ]]; then
      CFG=$(find "env_configs/${TASK}" -maxdepth 1 -name "*.yaml" \
            ! -name "*privileged*" ! -name "*reduced*" ! -name "*multiturn*" \
            ! -name "*legacy*" ! -name "*vf*" | head -1)
    else
      CFG=$(find "env_configs/${TASK}" -maxdepth 1 -name "${PAT}" \
            ! -name "*multiturn*" | head -1)
    fi
    [[ -z "${CFG}" ]] && { echo "!! no ${TIER} config for ${TASK}"; continue; }

    OUT="outputs/${SERVED_NAME}/${TASK}_${TIER}"
    [[ -f "${OUT}/.done" ]] && { echo "skip ${TASK}/${TIER} (done)"; continue; }

    # fail fast instead of quietly poisoning 20 trials
    if needs_molmo && ! molmo_ok; then
      echo "!! Molmo down — aborting before ${TASK}/${TIER}"; exit 1
    fi

    # temp config: override trials + run name (launch.py inserts the model name itself)
    TMP="tmp_cfgs/${SERVED_NAME}_${TASK}_${TIER}.yaml"
    sed -e "s|^trials:.*|trials: ${TRIALS}|" \
        -e "s|^output_dir:.*|output_dir: ./outputs/${TASK}_${TIER}|" "${CFG}" > "${TMP}"

    LOG="logs/${SERVED_NAME}__${TASK}__${TIER}.log"
    echo "=== ${TASK} / ${TIER} (${CFG}) ==="

    # setsid => new session/process group; timeout => hard per-cell wall-clock cap.
    # Output goes through process substitution so $! is launch.py itself, not tee.
    CUDA_VISIBLE_DEVICES=2,3 timeout --kill-after=60 "${CELL_TIMEOUT}" \
      setsid uv run --no-sync --active capx/envs/launch.py \
        --config-path "${TMP}" \
        --model "${SERVED_NAME}" \
        --server-url "${SERVER_URL}" \
      > >(tee "${LOG}") 2>&1 &
    LPID=$!

    if wait "${LPID}"; then
      touch "${OUT}/.done"
    else
      echo "!! ${TASK}/${TIER} exited nonzero (or hit ${CELL_TIMEOUT}s cap) — no .done marker"
    fi

    kill_cell_group      # reap ALL descendants: hung workers, polling loops, auto-launched servers
    kill_tool_servers    # belt-and-suspenders (port-based)
  done
done

echo "all done -> outputs/${SERVED_NAME}/  (logs in logs/)"