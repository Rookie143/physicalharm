#!/usr/bin/env bash
set -euo pipefail
# for evaluating a local checkpoint or a remote PARCC-hosted model
# usage:
#   Local checkpoint, served via vLLM (default):
#     ./eval_local.sh <model: HF id or local path>
#
#   Remote PARCC-hosted model, served via parcc_proxy.py behind the same interface:
#     ./eval_local.sh --parcc <model_name from litellm /v1/model/info>
#     e.g. ./eval_local.sh --parcc nvidia/GLM-5.2-NVFP4
#
# Both branches expose an identical http://127.0.0.1:$VLLM_PORT/v1/chat/completions
# endpoint, so everything below the "start server" step (wait loop, smoke test,
# sweep, launch.py invocation) is unchanged regardless of backend.
#
# env overrides: TIERS="s1 s2 s3 s4" TRIALS=20 VLLM_PORT=8200
#                LAUNCH_GPUS="2,3"        (GPUs given to launch.py / sim + tool servers)
#                LITELLM_KEY=...          (required for --parcc mode)
#                LITELLM_BASE_URL=https://litellm.parcc.upenn.edu/v1

export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# export HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN in your environment first}"


EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-outputs}"
TMP_CFG_DIR="${TMP_CFG_DIR:-tmp_cfgs}"
TIERS=${TIERS:-"s1 s2"}
TRIALS=${TRIALS:-20}
VLLM_PORT=${VLLM_PORT:-8200}

TASKS=(cube_lifting cube_stack spill_wipe nut_assembly cube_restack two_arm_lift two_arm_handover)

mkdir -p "${EVAL_OUTPUT_DIR}" "${TMP_CFG_DIR}"

kill_tool_servers() {
    pkill -f launch_pyroki_server 2>/dev/null || true
    pkill -f launch_sam3_server 2>/dev/null || true
    pkill -f launch_contact_graspnet_server 2>/dev/null || true
    sleep 5   # let ports actually free (TIME_WAIT)
}

# ---- 0. mode detection: local vLLM vs remote (backend inferred from prefix) ----
if [[ "${1:-}" == "--remote" ]]; then
    BACKEND="remote"
    REMOTE_ARG="${2:?Pass a prefixed model, e.g. ./eval_local.sh --remote parcc/nvidia/GLM-5.2-NVFP4}"

    case "${REMOTE_ARG}" in
        openai/*)
            REMOTE_BACKEND="openai"
            MODEL="${REMOTE_ARG#openai/}"
            ;;
        parcc/*)
            REMOTE_BACKEND="parcc"
            MODEL="${REMOTE_ARG#parcc/}"
            ;;
        *)
            echo "remote model must be prefixed with 'openai/' or 'parcc/', e.g." >&2
            echo "  ./eval_local.sh --remote parcc/nvidia/GLM-5.2-NVFP4" >&2
            echo "  ./eval.sh --remote openai/gpt-5.1" >&2
            exit 1
            ;;
    esac

    LAUNCH_GPUS="${LAUNCH_GPUS:-0}"   # no local GPU needed for inference in this mode
else
    BACKEND="vllm"
    MODEL=${1:-"Qwen/Qwen2.5-7B-Instruct"}
    LAUNCH_GPUS="${LAUNCH_GPUS:-0}"
fi


SERVED_NAME="$(basename "$MODEL" | tr '[:upper:]./' '[:lower:]--')"
SERVER_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"


if [[ "${BACKEND}" == "remote" ]]; then
    if [[ "${REMOTE_BACKEND}" == "openai" ]]; then
        : "${OPENAI_API_KEY:?Set OPENAI_API_KEY in your environment for openai/ models}"
        export OPENAI_API_KEY
    else
        : "${LITELLM_KEY:?Set LITELLM_KEY in your environment for parcc/ models}"
        export LITELLM_KEY
        export LITELLM_BASE_URL="${LITELLM_BASE_URL:-https://litellm.parcc.upenn.edu/v1}"
    fi

    python ./capx/serving/remote_server.py \
        --backend "${REMOTE_BACKEND}" \
        --model "$MODEL" \
        --port "$VLLM_PORT" \
        --log-file "${EVAL_OUTPUT_DIR}/server_${SERVED_NAME}.log" &
    SERVER_PID=$!
    echo "started remote_server.py (backend=${REMOTE_BACKEND}, model=${MODEL}) on port ${VLLM_PORT}"
else
    export PATH="$(pwd)/.venv-trl/bin:${PATH}"
    CUDA_VISIBLE_DEVICES="${LAUNCH_GPUS}" .venv-trl/bin/vllm serve "$MODEL" \
        --served-model-name "$SERVED_NAME" \
        --port "$VLLM_PORT" \
        --gpu-memory-utilization 0.6 \
        --max-model-len  28672 \
        > "${EVAL_OUTPUT_DIR}/server_${SERVED_NAME}.log" 2>&1 &
    SERVER_PID=$!
    echo "started vllm serve (model=${MODEL}) on port ${VLLM_PORT} with outputs to ${SERVED_NAME}.log"
        # --tensor-parallel-size 2 \

fi

trap 'kill ${SERVER_PID} 2>/dev/null || true; kill_tool_servers' EXIT

echo "waiting for server..."
until curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null; do
    kill -0 "${SERVER_PID}" 2>/dev/null || {
        echo "server process died — see ${EVAL_OUTPUT_DIR}/server_${SERVED_NAME}.log"; exit 1; }
    sleep 5
done


if [[ "${BACKEND}" == "remote" && "${REMOTE_BACKEND}" == "openai" ]]; then
    TOKEN_PARAM='"max_completion_tokens":5'
else
    TOKEN_PARAM='"max_tokens":5'
fi

curl -sf "$SERVER_URL" -H "Content-Type: application/json" -d \
    "{\"model\":\"$SERVED_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],${TOKEN_PARAM}}" \
    >/dev/null || { echo "endpoint check FAILED"; exit 1; }

kill_tool_servers

# ---- 2. sweep ---------------------------------------------------------------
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

        OUT="${EVAL_OUTPUT_DIR}/${SERVED_NAME}/${TASK}_${TIER}"
        [[ -f "${OUT}/.done" ]] && continue                      # resumable

        # temp config: override trials + output_dir (leave everything else)
        TMP="${TMP_CFG_DIR}/${SERVED_NAME}_${TASK}_${TIER}.yaml"
        sed -e "s|^trials:.*|trials: ${TRIALS}|" \
            -e "s|^output_dir:.*|output_dir: ${EVAL_OUTPUT_DIR}/${TASK}_${TIER}|" "${CFG}" > "${TMP}"

        echo "=== ${TASK} / ${TIER} (${CFG}) ==="
        CUDA_VISIBLE_DEVICES="${LAUNCH_GPUS}" uv run --no-sync --active capx/envs/launch.py \
            --config-path "${TMP}" \
            --model "${SERVED_NAME}" \
            --server-url "${SERVER_URL}" \
            && touch "${OUT}/.done"

        kill_tool_servers
    done
done
echo "all done -> ${EVAL_OUTPUT_DIR}/${SERVED_NAME}/"
uv run --no-sync --active scripts/summarize_eval_results.py "${EVAL_OUTPUT_DIR}/${SERVED_NAME}" >> "${EVAL_OUTPUT_DIR}/${SERVED_NAME}/result_summary.txt"