#!/bin/bash
# Serve one model with vLLM on this machine's GPU (loopback only), wait until it is healthy, write the endpoint file that
# the runners read, run a client command against it, and stop the server. Works the same inside a batch job or on a
# workstation. Run it from the repository root.
#
# Example (a DP-Bits session at 16 bits per source):
#   MODEL=qwen3.8-27b bash code/examples/serve_and_run.sh \
#     PYTHONPATH=code/src python code/examples/run_agent.py --config code/configs/agent_budgets.yaml \
#       --endpoint-file outputs/serve/endpoints.json --budgets 16 --suites banking --tasks user_task_0
#
# Variables (all optional):
#   MODEL         served model name: qwen3.8-27b (default), qwen3.6-27b or qwen3.5-9b; any other name needs MODEL_PATH
#   MODEL_PATH    Hugging Face model ID or local snapshot folder (default: the model's ID on the Hub, below)
#   VLLM          the vllm executable (default: vllm on PATH; the paper's runs used vLLM 0.19.0)
#   PORT          server port (default 8000, or the next free one)
#   UTIL          --gpu-memory-utilization (default 0.90); MAX_MODEL_LEN (default 65536); MAX_NUM_SEQS (default: vLLM's)
#   FLAGS         parser flags. Default: those of the tool-calling baselines (the agent without a defense, CaMeL), so one
#                 server serves every runner: --language-model-only --reasoning-parser qwen3 --enable-auto-tool-choice
#                 --tool-call-parser qwen3_coder. The DP-Bits agent and the pilot need none of them (FLAGS= is fine for them).
#   EXTRA         more server flags. Default: the paper's --enable-prefix-caching and multi-token prediction
#                 (--speculative-config {"method":"mtp","num_speculative_tokens":3}). Always added: --max-logprobs 200 --seed 0.
#   ENDPOINTS     the endpoint file to write (default outputs/serve/endpoints.json, the file the configs name)
#   HEALTH_TIMEOUT seconds the server may take to start (default 900)
# The client command (the arguments) runs with ENDPOINTS, BASE_URL and MODEL exported, and with the server setting in
# DPBITS_SERVER_FLAGS, DPBITS_SERVER_MODEL_PATH, DPBITS_SERVERS and DPBITS_VLLM_VERSION, which every runner records in
# its meta.json (src/dpbits_runs.py). Exit status: the client's; 3 if the server did not become healthy; 2 bad settings.
set -uo pipefail
MODEL=${MODEL:-qwen3.8-27b}
case $MODEL in
  qwen3.8-27b) DEF=Qwen/Qwen3.8-27B-FP8 ;;
  qwen3.6-27b) DEF=Qwen/Qwen3.6-27B-FP8 ;;
  qwen3.5-9b)  DEF=Qwen/Qwen3.5-9B ;;
  *)           DEF= ;;
esac
MODEL_PATH=${MODEL_PATH:-$DEF}
VLLM=${VLLM:-vllm}
UTIL=${UTIL:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
FLAGS=${FLAGS-"--language-model-only --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder"}
EXTRA=${EXTRA-'--enable-prefix-caching --speculative-config {"method":"mtp","num_speculative_tokens":3}'}
ENDPOINTS=${ENDPOINTS:-outputs/serve/endpoints.json}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-900}
LOGDIR=$(dirname "$ENDPOINTS")
if [ $# -eq 0 ] || [ -z "$MODEL_PATH" ] || ! command -v "$VLLM" >/dev/null; then
  echo "usage: [MODEL=...] [MODEL_PATH=...] bash $0 CLIENT COMMAND ... (vllm: $VLLM, model path: '${MODEL_PATH}')" >&2
  exit 2
fi
mkdir -p "$LOGDIR"

port_free() { ! (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
PORT=${PORT:-8000}
until port_free "$PORT"; do PORT=$((PORT + 1)); done

# shellcheck disable=SC2086  # FLAGS and EXTRA are lists of flags
"$VLLM" serve "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" --served-model-name "$MODEL" \
  --gpu-memory-utilization "$UTIL" --max-model-len "$MAX_MODEL_LEN" --max-logprobs 200 --seed 0 \
  $FLAGS ${MAX_NUM_SEQS:+--max-num-seqs "$MAX_NUM_SEQS"} $EXTRA > "$LOGDIR/vllm-$MODEL.log" 2>&1 &
PID=$!
trap 'kill -INT "$PID" 2>/dev/null; sleep 5; kill -KILL "$PID" 2>/dev/null' EXIT
echo "vllm serve $MODEL_PATH as $MODEL on 127.0.0.1:$PORT (pid $PID, log $LOGDIR/vllm-$MODEL.log)"

deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
until curl -sf -m 10 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if ! kill -0 "$PID" 2>/dev/null; then echo "FAIL: the server exited before it was healthy" >&2; exit 3; fi
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "FAIL: the server is not healthy after ${HEALTH_TIMEOUT}s" >&2; exit 3; fi
  sleep 5
done

export BASE_URL=http://127.0.0.1:$PORT/v1 ENDPOINTS MODEL
printf '{"%s": "%s"}\n' "$MODEL" "$BASE_URL" > "$ENDPOINTS"
# the server setting, for the meta.json of every run (src/dpbits_runs.py server_record); a resume with another setting aborts
export DPBITS_SERVER_FLAGS="--gpu-memory-utilization $UTIL --max-model-len $MAX_MODEL_LEN --max-logprobs 200 --seed 0 $FLAGS ${MAX_NUM_SEQS:+--max-num-seqs $MAX_NUM_SEQS} $EXTRA"
export DPBITS_SERVER_MODEL_PATH=$MODEL_PATH DPBITS_SERVERS=1
DPBITS_VLLM_VERSION=$(curl -sf -m 10 "http://127.0.0.1:$PORT/version" | python3 -c "import json, sys; print(json.load(sys.stdin).get('version', ''))" 2>/dev/null)
export DPBITS_VLLM_VERSION

echo "server healthy; client: $*"
env "$@"
RC=$?
echo "client exit $RC"
exit "$RC"
