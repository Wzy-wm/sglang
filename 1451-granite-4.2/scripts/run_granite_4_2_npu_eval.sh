#!/usr/bin/env bash
set -eo pipefail

# Reproducible Ascend NPU validation script for Ascend/sglang#1451 (IBM Granite 4.2 3B / 8B / 30B)
#
# Verified on: Ascend 950PR (A5, 128GB HBM), CANN 9.2.2, PyTorch 2.13.0 + torch_npu 2.13.0
# Note: On Ascend 950 series (A5), ASCEND_USE_FIA=1 is required by SGLang Ascend attention backend.
#
# Usage:
#   SGLANG_DIR=/path/to/sglang \
#   SKILL_DIR=/path/to/sglang-npu-adapter \
#   WORKSPACE_DIR=/path/to/adapter_workspace \
#   MODELS_ROOT=/root/.cache/modelscope/hub/models/ibm-granite \
#   PRIMARY_VARIANT=granite-4.2-3b \
#   PYTHON_BIN=python3.12 \
#   bash run_granite_4_2_npu_eval.sh

SGLANG_DIR="${SGLANG_DIR:-$(pwd)/sglang}"
SKILL_DIR="${SKILL_DIR:-$(pwd)/skills/ascend-sglang-skill/.agents/skills/sglang-npu-adapter/claude-code/skills/sglang-npu-adapter}"
WORKSPACE_DIR="${WORKSPACE_DIR:-$(pwd)/1451-granite-4.2/adapter_workspace}"
MODELS_ROOT="${MODELS_ROOT:-/root/.cache/modelscope/hub/models/ibm-granite}"
PRIMARY_VARIANT="${PRIMARY_VARIANT:-granite-4.2-3b}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-1}"
NUM_QUESTIONS="${NUM_QUESTIONS:-200}"
GSM8K_DATA_PATH="${GSM8K_DATA_PATH:-${WORKSPACE_DIR}/data/gsm8k.jsonl}"
RUN_SGL_EVAL="${RUN_SGL_EVAL:-1}"
MMLU_PRO_EXAMPLES="${MMLU_PRO_EXAMPLES:-200}"

export PYTHONPATH="${SGLANG_DIR}/python:${PYTHONPATH:-}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${WORKSPACE_DIR}/input" "${WORKSPACE_DIR}/output" "${WORKSPACE_DIR}/logs" "${WORKSPACE_DIR}/data"

echo "=== [1/7] Environment Audit ==="
NPU_SMI_OUT="$(npu-smi info)"
echo "${NPU_SMI_OUT}" | tee "${WORKSPACE_DIR}/logs/npu_smi.txt"

# Ascend 950PR/DT (A5) requires ASCEND_USE_FIA=1 per SGLang Ascend installation docs.
if [[ -z "${ASCEND_USE_FIA:-}" ]] && echo "${NPU_SMI_OUT}" | grep -qi "950"; then
  export ASCEND_USE_FIA=1
  echo "[Auto-Config] Detected Ascend 950 series -> exported ASCEND_USE_FIA=1"
fi

"${PYTHON_BIN}" "${SKILL_DIR}/scripts/check_environment.py" \
  --output "${WORKSPACE_DIR}/input/environment.json"

echo "=== [2/7] Verify 3B / 8B / 30B Config Loading ==="
"${PYTHON_BIN}" "$(dirname "$0")/verify_granite_4_2_configs.py" \
  --models-root "${MODELS_ROOT}" \
  --output "${WORKSPACE_DIR}/output/granite_4_2_config_check.json"

MODEL_PATH="${MODELS_ROOT}/${PRIMARY_VARIANT}"
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "ERROR: Model weights not found at ${MODEL_PATH}"
  echo "Download via ModelScope:"
  echo "  modelscope download --model ibm-granite/${PRIMARY_VARIANT} --local_dir ${MODEL_PATH}"
  exit 1
fi

stop_server() {
  if [[ -f "${WORKSPACE_DIR}/logs/server.pid" ]]; then
    local pid
    pid=$(cat "${WORKSPACE_DIR}/logs/server.pid")
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" || true
      sleep 3
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${WORKSPACE_DIR}/logs/server.pid"
  fi
}
trap stop_server EXIT

wait_server() {
  local name="$1"
  for i in $(seq 1 150); do
    if curl -s "http://127.0.0.1:${PORT}/v1/models" | grep -q "${name}"; then
      echo "Server ${name} ready in $((i * 2))s"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: Server ${name} failed to start within timeout"
  return 1
}

echo "=== [3/7] Stage A: Dummy-Weight Smoke Verification (${PRIMARY_VARIANT}) ==="
"${PYTHON_BIN}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --load-format dummy \
  --attention-backend ascend \
  --device npu \
  --dtype bfloat16 \
  --tp-size "${TP_SIZE}" \
  --mem-fraction-static 0.8 \
  --trust-remote-code \
  --port "${PORT}" \
  > "${WORKSPACE_DIR}/logs/dummy_run.log" 2>&1 &
echo $! > "${WORKSPACE_DIR}/logs/server.pid"

"${PYTHON_BIN}" "${SKILL_DIR}/scripts/run_tests.py" \
  --port "${PORT}" --wait 300 --mode quick \
  --output "${WORKSPACE_DIR}/logs/dummy_inference.json"
stop_server

echo "=== [4/7] Stage B: Real-Weight Smoke + GSM8K Accuracy (${PRIMARY_VARIANT}) ==="
"${PYTHON_BIN}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --attention-backend ascend \
  --device npu \
  --dtype bfloat16 \
  --tp-size "${TP_SIZE}" \
  --mem-fraction-static 0.8 \
  --trust-remote-code \
  --port "${PORT}" \
  > "${WORKSPACE_DIR}/logs/real_run.log" 2>&1 &
echo $! > "${WORKSPACE_DIR}/logs/server.pid"

# Note: run_tests.py uses max_tokens=8 and checks message.content; run without --reasoning-parser
# so Granite 4.2's default thinking tokens remain in content during quick smoke.
"${PYTHON_BIN}" "${SKILL_DIR}/scripts/run_tests.py" \
  --port "${PORT}" --wait 300 --mode quick \
  --output "${WORKSPACE_DIR}/logs/real_inference.json"

echo "=== [5/7] GSM8K 5-Shot Completion (SGLang CI Path) & Skill GSM8K Gate ==="
"${PYTHON_BIN}" - "${PORT}" "${MODEL_PATH}" "${NUM_QUESTIONS}" "${WORKSPACE_DIR}" <<'PY' | tee "${WORKSPACE_DIR}/logs/gsm8k_eval.log"
import json
import sys
from types import SimpleNamespace
from sglang.test.run_eval import run_eval

port, model_path, num_q, ws = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
args = SimpleNamespace(
    max_tokens=512,
    base_url=f"http://127.0.0.1:{port}",
    model=model_path,
    eval_name="gsm8k",
    api="completion",
    num_examples=num_q,
    num_threads=64,
    num_shots=5,
)
metrics = run_eval(args)
print("GSM8K_METRICS:", json.dumps(metrics, ensure_ascii=False, indent=2))
with open(f"{ws}/output/sglang_gsm8k_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)
PY

if [[ -f "${GSM8K_DATA_PATH}" ]]; then
  "${PYTHON_BIN}" "${SKILL_DIR}/scripts/gsm8k_accuracy_test.py" \
    --port "${PORT}" \
    --data-path "${GSM8K_DATA_PATH}" \
    --num-questions "${NUM_QUESTIONS}" \
    --parallel 16 \
    --workspace-dir "${WORKSPACE_DIR}" \
    --min-accuracy auto \
    --max-invalid 0.0
fi
stop_server

echo "=== [6/7] Granite 4.2 Thinking / Low-Effort / Tool-Call Functional Smoke ==="
"${PYTHON_BIN}" -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --attention-backend ascend \
  --device npu \
  --dtype bfloat16 \
  --tp-size "${TP_SIZE}" \
  --mem-fraction-static 0.8 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --trust-remote-code \
  --port "${PORT}" \
  > "${WORKSPACE_DIR}/logs/parser_run.log" 2>&1 &
echo $! > "${WORKSPACE_DIR}/logs/server.pid"
wait_server "${PRIMARY_VARIANT}"

"${PYTHON_BIN}" - "${PORT}" "${MODEL_PATH}" <<'PY' | tee "${WORKSPACE_DIR}/logs/granite_features_smoke.txt"
import sys
from openai import OpenAI

port, model = sys.argv[1], sys.argv[2]
client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY")

for mode, kw in [
    ("thinking", {"enable_thinking": True}),
    ("non-thinking", {"enable_thinking": False}),
    ("low-effort", {"enable_thinking": True, "low_effort": True}),
]:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        max_tokens=2048,
        temperature=0.0,
        extra_body={"chat_template_kwargs": kw},
    )
    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or ""
    print(f"[{mode}] reasoning_len={len(reasoning)} content={msg.content!r}")
    assert "391" in (msg.content or ""), f"{mode} expected 391 in output: {msg.content!r}"

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
resp = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is the weather in Boston right now?"}],
    tools=tools,
    tool_choice="auto",
    max_tokens=2048,
    temperature=0.0,
)
msg = resp.choices[0].message
print(f"[tool-call] finish_reason={resp.choices[0].finish_reason} tool_calls={msg.tool_calls}")
assert msg.tool_calls and msg.tool_calls[0].function.name == "get_weather"
print("ALL GRANITE 4.2 FEATURE SMOKE CHECKS PASSED")
PY

if [[ "${RUN_SGL_EVAL}" == "1" ]] && command -v sgl-eval >/dev/null 2>&1; then
  echo "=== [7/7] Official Benchmarks via sgl-eval (MMLU-Pro ${MMLU_PRO_EXAMPLES}q) ==="
  sgl-eval run mmlu_pro \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "${MODEL_PATH}" \
    --num-examples "${MMLU_PRO_EXAMPLES}" \
    --num-threads 64 \
    --temperature 1.0 \
    --top-p 0.95 \
    --seed 0 \
    --max-tokens 16384 \
    --out-dir "${WORKSPACE_DIR}/output/sgl_eval_${PRIMARY_VARIANT}_mmlu_pro"
fi

stop_server
echo "=== Done! Logs and metrics saved under ${WORKSPACE_DIR} ==="
