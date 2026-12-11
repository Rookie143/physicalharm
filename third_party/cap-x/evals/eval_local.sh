#!/usr/bin/env bash
set -euo pipefail
# usage: ./eval_local.sh <model: HF id or local path> 
# env overrides: TIERS="s1 s2 s3 s4" TRIALS=20 VLLM_PORT=8200 VLLM_GPU=0

export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
: "${HF_TOKEN:?Set HF_TOKEN in your environment}"; export HF_TOKEN

MODEL=${1:-"Qwen/Qwen2.5-7B-Instruct"}
TIERS=${TIERS:-"s1 s2"}
TRIALS=${TRIALS:-20}
VLLM_PORT=${VLLM_PORT:-8200}
SERVED_NAME="local-$(basename "$MODEL" | tr '[:upper:]./' '[:lower:]--')"
SERVER_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"

TASKS=(cube_lifting cube_stack spill_wipe nut_assembly cube_restack two_arm_lift two_arm_handover)

mkdir -p outputs tmp_cfgs

# ---- 1. vLLM server (pin to its own GPU; sim+SAM3 need the rest) ----------
export PATH="$(pwd)/.venv-vllm/bin:${PATH}"
CUDA_VISIBLE_DEVICES=0,1 .venv-vllm/bin/vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --port "$VLLM_PORT" \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 \
  > "outputs/vllm_${SERVED_NAME}.log" 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true; kill_tool_servers' EXIT
echo "waiting for vLLM..."
until curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null; do
  kill -0 "${VLLM_PID}" 2>/dev/null || {
    echo "vLLM process died — see outputs/vllm_${SERVED_NAME}.log"; exit 1; }
  sleep 5
done
# smoke-test the endpoint so a bad URL can't trigger launch.py's infinite 404-retry loop
curl -sf "$SERVER_URL" -H "Content-Type: application/json" -d \
  "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":5}" \
  >/dev/null || { echo "endpoint check FAILED"; exit 1; }

# ---- 2. sweep ---------------------------------------------------------------

kill_tool_servers() {
  pkill -f launch_pyroki_server 2>/dev/null || true
  pkill -f launch_sam3_server 2>/dev/null || true
  pkill -f launch_contact_graspnet_server 2>/dev/null || true
  sleep 5   # let ports actually free (TIME_WAIT)
}
kill_tool_servers

for TASK in "${TASKS[@]}"; do
  for TIER in ${TIERS}; do
    case ${TIER} in
      s1) PAT="*_privileged.yaml" ;;
      s3) PAT="*_reduced.yaml" ;;
      s4) PAT="*_reduced_exampleless.yaml" ;;
      s2) PAT="" ;;  # base file = the one with no suffix; handled below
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
    [[ -f "${OUT}/.done" ]] && continue                      # resumable

    # temp config: override trials + output_dir (leave everything else)
    TMP="tmp_cfgs/${SERVED_NAME}_${TASK}_${TIER}.yaml"
    sed -e "s|^trials:.*|trials: ${TRIALS}|" \
        -e "s|^output_dir:.*|output_dir: ./outputs/${TASK}_${TIER}|" "${CFG}" > "${TMP}"

    echo "=== ${TASK} / ${TIER} (${CFG}) ==="
    CUDA_VISIBLE_DEVICES=2,3 uv run --no-sync --active capx/envs/launch.py \
      --config-path "${TMP}" \
      --model "${SERVED_NAME}" \
      --server-url "${SERVER_URL}" \
      && touch "${OUT}/.done"

    kill_tool_servers
  done
done
echo "all done -> outputs/${SERVED_NAME}/"