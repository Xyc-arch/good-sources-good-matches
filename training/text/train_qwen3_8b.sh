#!/bin/bash
set -x
set -e
set -o pipefail

# Train one independent LoRA adapter per task on Qwen3-8B, then evaluate the
# base model and every adapter on all 15 test sets (Appendix D).
# Completed units are skipped on rerun; interrupted training resumes from the
# newest checkpoint. FORCE=1 reruns everything; SAVE_STEPS sets checkpoint
# frequency (default 100).
#
# Run inside the O-LoRA working directory, which must also provide the Qwen
# runner (src/run_uie_lora_qwen.py) and configs/ds_configs/stage2_qwen.config:
#   EXPERIMENT_ROOT=/path/to/O-LoRA GPUS=0,1 bash scripts/train_qwen3_8b.sh \
#     2>&1 | tee train_qwen3_8b.log

BUNDLE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${EXPERIMENT_ROOT:-$BUNDLE/third_party/O-LoRA}"

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

BASE_MODEL=${BASE_MODEL:-initial_model/qwen3-8b-base}
OUT_ROOT=${OUT_ROOT:-logs_and_outputs_ind_qwen3_8b}
RUNNER=${RUNNER:-src/run_uie_lora_qwen.py}

# A Qwen-specific variable prevents an old DEEPSPEED_CONFIG value from
# selecting a legacy LLaMA configuration.
DEEPSPEED_CONFIG=${QWEN_DEEPSPEED_CONFIG:-configs/ds_configs/stage2_qwen.config}

ALL_TASK_CONFIG=${ALL_TASK_CONFIG:-configs/long_configs/WiC}

FORCE=${FORCE:-0}
SAVE_STEPS=${SAVE_STEPS:-100}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-2}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-4}

TASKS=(
  yelp
  amazon
  MNLI
  CB
  COPA
  QQP
  RTE
  IMDB
  SST-2
  dbpedia
  agnews
  yahoo
  MultiRC
  BoolQA
  WiC
)

TASK_CONFIGS=(
  configs/long_configs/yelp
  configs/long_configs/amazon
  configs/long_configs/MNLI
  configs/long_configs/CB
  configs/long_configs/COPA
  configs/long_configs/QQP
  configs/long_configs/RTE
  configs/long_configs/IMDB
  configs/long_configs/SST-2
  configs/long_configs/dbpedia
  configs/long_configs/agnews
  configs/long_configs/yahoo
  configs/long_configs/MultiRC
  configs/long_configs/BoolQA
  configs/long_configs/WiC
)

mkdir -p "${OUT_ROOT}/logs"
mkdir -p "${OUT_ROOT}/adapters"
mkdir -p "${OUT_ROOT}/base_eval"
mkdir -p "${OUT_ROOT}/adapter_eval_all"

# ---------------------------------------------------------------------------
# Preflight validation
# ---------------------------------------------------------------------------

if [ ! -f "${BASE_MODEL}/config.json" ]; then
  echo "Missing Qwen model config:"
  echo "  ${BASE_MODEL}/config.json"
  exit 1
fi

if [ ! -f "${RUNNER}" ]; then
  echo "Missing Qwen runner:"
  echo "  ${RUNNER}"
  exit 1
fi

if ! grep -Eiq 'qwen3|qwen' "${RUNNER}"; then
  echo "Runner does not appear to contain Qwen support:"
  echo "  ${RUNNER}"
  exit 1
fi

if [ ! -f "${DEEPSPEED_CONFIG}" ]; then
  echo "Missing Qwen DeepSpeed config:"
  echo "  ${DEEPSPEED_CONFIG}"
  exit 1
fi

if [ ! -d "${ALL_TASK_CONFIG}" ]; then
  echo "Missing all-task configuration:"
  echo "  ${ALL_TASK_CONFIG}"
  exit 1
fi

if [ "${#TASKS[@]}" -ne "${#TASK_CONFIGS[@]}" ]; then
  echo "TASKS and TASK_CONFIGS have different lengths."
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  echo "Missing python in the active environment."
  exit 1
fi

if ! command -v torchrun >/dev/null 2>&1; then
  echo "Missing torchrun in the active environment."
  exit 1
fi

if ! command -v deepspeed >/dev/null 2>&1; then
  echo "Missing deepspeed in the active environment."
  exit 1
fi

BASE_MODEL_FOR_CHECK="${BASE_MODEL}" \
DEEPSPEED_CONFIG_FOR_CHECK="${DEEPSPEED_CONFIG}" \
python - <<'PY'
import json
import os

model_path = os.path.join(
    os.environ["BASE_MODEL_FOR_CHECK"],
    "config.json",
)

deepspeed_path = os.environ[
    "DEEPSPEED_CONFIG_FOR_CHECK"
]

with open(model_path, encoding="utf-8") as handle:
    model_config = json.load(handle)

model_type = model_config.get("model_type")

if model_type != "qwen3":
    raise SystemExit(
        f"Expected model_type='qwen3', "
        f"found {model_type!r} in {model_path}"
    )

with open(deepspeed_path, encoding="utf-8") as handle:
    deepspeed_config = json.load(handle)

if "bfloat16" in deepspeed_config:
    raise SystemExit(
        f"{deepspeed_path} uses invalid key 'bfloat16'; "
        "use 'bf16'."
    )

if (
    deepspeed_config
    .get("bf16", {})
    .get("enabled")
    is not True
):
    raise SystemExit(
        f"{deepspeed_path} must set bf16.enabled=true."
    )

if (
    deepspeed_config
    .get("fp16", {})
    .get("enabled")
    is not False
):
    raise SystemExit(
        f"{deepspeed_path} must set fp16.enabled=false."
    )

zero_stage = (
    deepspeed_config
    .get("zero_optimization", {})
    .get("stage")
)

if zero_stage != 2:
    raise SystemExit(
        f"{deepspeed_path} must use ZeRO stage 2; "
        f"found {zero_stage!r}."
    )

print(f"Verified Qwen3 model: {model_path}")
print(
    f"Verified Qwen DeepSpeed config: "
    f"{deepspeed_path}"
)
PY

# ---------------------------------------------------------------------------
# GPU selection
# ---------------------------------------------------------------------------

MAX_NUM_GPUS=${MAX_NUM_GPUS:-2}
MIN_NUM_GPUS=${MIN_NUM_GPUS:-1}
GPU_MEM_LIMIT=${GPU_MEM_LIMIT:-25000}

if [ -n "${GPUS:-}" ]; then
  echo "Using manually specified GPUs: ${GPUS}"
else
  GPUS=$(
    nvidia-smi \
      --query-gpu=index,memory.used,ecc.errors.uncorrected.volatile.total \
      --format=csv,noheader,nounits |
      awk -F', ' \
        -v lim="${GPU_MEM_LIMIT}" \
        '$2 < lim && $3 == 0 {print $1}' |
      head -n "${MAX_NUM_GPUS}" |
      paste -sd, -
  )
fi

if [ -z "${GPUS}" ]; then
  echo "No healthy GPU with memory.used < ${GPU_MEM_LIMIT} MiB found."
  nvidia-smi
  exit 1
fi

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
NUM_GPUS=${#GPU_LIST[@]}

if [ "${NUM_GPUS}" -lt "${MIN_NUM_GPUS}" ]; then
  echo "Need at least ${MIN_NUM_GPUS} GPU(s)."
  echo "Found ${NUM_GPUS}: ${GPUS}"
  nvidia-smi
  exit 1
fi

echo "Using GPUs: ${GPUS}"
echo "NUM_GPUS: ${NUM_GPUS}"
echo "Qwen DeepSpeed config: ${DEEPSPEED_CONFIG}"
echo "FORCE: ${FORCE}"
echo "SAVE_STEPS: ${SAVE_STEPS}"
echo "SAVE_TOTAL_LIMIT: ${SAVE_TOTAL_LIMIT}"
echo "EVAL_BATCH_SIZE: ${EVAL_BATCH_SIZE}"

MASTER_PORT=$(shuf -i25000-30000 -n1)

cleanup () {
  echo "Caught interrupt. Stopping child processes..."
  pkill -P $$ || true
  exit 130
}

trap cleanup INT TERM

# ---------------------------------------------------------------------------
# Completion and checkpoint helpers
# ---------------------------------------------------------------------------

prediction_is_complete () {
  local output_dir=$1

  [ -f "${output_dir}/predict_results.json" ] \
    && [ -f "${output_dir}/predict_eval_predictions.jsonl" ]
}

adapter_is_complete () {
  local adapter_dir=$1

  [ -f "${adapter_dir}/adapter_config.json" ] \
    && {
      [ -f "${adapter_dir}/adapter_model.safetensors" ] \
        || [ -f "${adapter_dir}/adapter_model.bin" ]
    }
}

latest_checkpoint () {
  local output_dir=$1

  find "${output_dir}" \
    -maxdepth 1 \
    -type d \
    -name 'checkpoint-*' \
    -print \
    | sort -V \
    | tail -n 1
}

# ---------------------------------------------------------------------------
# Common arguments
# ---------------------------------------------------------------------------

# Prediction-only runs use torchrun.
#
# Do not add --deepspeed here. Transformers 4.51 does not support
# prediction-only ZeRO Stage 2 initialization.
COMMON_EVAL_ARGS=(
  --do_predict
  --predict_with_generate
  --data_dir CL_Benchmark
  --instruction_file configs/instruction_config.json
  --instruction_strategy single
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE}"
  --bf16 True
  --max_source_length 512
  --max_target_length 50
  --generation_max_length 50
  --add_task_name True
  --add_dataset_name True
  --overwrite_output_dir
  --overwrite_cache
  --report_to none
)

# Training does not perform prediction here.
#
# Every completed adapter is evaluated in the final adapter-evaluation
# phase. This avoids approximately 34 hours of redundant generation.
COMMON_TRAIN_ARGS=(
  --do_train
  --model_name_or_path "${BASE_MODEL}"
  --data_dir CL_Benchmark
  --instruction_file configs/instruction_config.json
  --instruction_strategy single
  --per_device_train_batch_size 1
  --gradient_accumulation_steps 8
  --learning_rate 1e-03
  --num_train_epochs 1
  --deepspeed "${DEEPSPEED_CONFIG}"
  --bf16 True
  --max_source_length 512
  --max_target_length 50
  --add_task_name True
  --add_dataset_name True
  --overwrite_cache
  --lr_scheduler_type constant
  --warmup_steps 0
  --logging_strategy steps
  --logging_steps 10
  --eval_strategy no
  --save_strategy steps
  --save_steps "${SAVE_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --lamda_1 0
  --lamda_2 0
  --report_to none
)

# ---------------------------------------------------------------------------
# Base-model evaluation
# ---------------------------------------------------------------------------

eval_base_all () {
  local output_dir="${OUT_ROOT}/base_eval/all_tasks"
  local log="${OUT_ROOT}/logs/base_eval_all_tasks.log"

  mkdir -p "${output_dir}"

  if [ "${FORCE}" != "1" ] \
    && prediction_is_complete "${output_dir}"; then
    echo "Skipping completed base-model evaluation:"
    echo "  ${output_dir}"
    return
  fi

  echo "============================================================"
  echo "BASE QWEN3-8B ALL-TASK EVALUATION"
  echo "base_model=${BASE_MODEL}"
  echo "task_config=${ALL_TASK_CONFIG}"
  echo "output=${output_dir}"
  echo "log=${log}"
  echo "launcher=torchrun"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    "${RUNNER}" \
    "${COMMON_EVAL_ARGS[@]}" \
    --model_name_or_path "${BASE_MODEL}" \
    --task_config_dir "${ALL_TASK_CONFIG}" \
    --output_dir "${output_dir}" \
    --run_name base_qwen3_8b_eval_all_tasks \
    2>&1 | tee -a "${log}"

  if ! prediction_is_complete "${output_dir}"; then
    echo "Base-model evaluation did not produce complete outputs."
    exit 1
  fi

  echo "Finished base-model evaluation."
}

# ---------------------------------------------------------------------------
# Resumable independent-adapter training
# ---------------------------------------------------------------------------

train_task () {
  local task=$1
  local task_config=$2
  local output_dir="${OUT_ROOT}/adapters/${task}"
  local adapter_dir="${output_dir}/adapter"
  local log="${OUT_ROOT}/logs/train_${task}.log"
  local checkpoint
  local -a resume_args

  mkdir -p "${output_dir}"

  if [ "${FORCE}" != "1" ] \
    && adapter_is_complete "${adapter_dir}"; then
    echo "Skipping completed adapter: ${task}"
    return
  fi

  resume_args=()

  if [ "${FORCE}" = "1" ]; then
    echo "FORCE=1: restarting ${task} from the base model."

    resume_args=(
      --overwrite_output_dir
    )
  else
    checkpoint=$(latest_checkpoint "${output_dir}")

    if [ -n "${checkpoint}" ]; then
      echo "Resuming ${task} from:"
      echo "  ${checkpoint}"

      resume_args=(
        --resume_from_checkpoint "${checkpoint}"
      )
    else
      echo "No checkpoint found for ${task}."
      echo "Starting from the base model."

      resume_args=(
        --overwrite_output_dir
      )
    fi
  fi

  echo "============================================================"
  echo "TRAIN INDEPENDENT QWEN3-8B ADAPTER"
  echo "task=${task}"
  echo "task_config=${task_config}"
  echo "base_model=${BASE_MODEL}"
  echo "output=${output_dir}"
  echo "log=${log}"
  echo "launcher=deepspeed"
  echo "deepspeed_config=${DEEPSPEED_CONFIG}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPUS}" deepspeed \
    --master_port "${MASTER_PORT}" \
    "${RUNNER}" \
    "${COMMON_TRAIN_ARGS[@]}" \
    "${resume_args[@]}" \
    --task_config_dir "${task_config}" \
    --output_dir "${output_dir}" \
    --run_name "independent_qwen3_8b_${task}" \
    2>&1 | tee -a "${log}"

  if ! adapter_is_complete "${adapter_dir}"; then
    echo "Training did not produce a complete adapter:"
    echo "  ${adapter_dir}"
    exit 1
  fi

  echo "Finished training ${task}."
}

# ---------------------------------------------------------------------------
# Incremental adapter evaluation
# ---------------------------------------------------------------------------

eval_adapter_all () {
  local task=$1
  local adapter_dir="${OUT_ROOT}/adapters/${task}/adapter"
  local output_dir="${OUT_ROOT}/adapter_eval_all/${task}"
  local log="${OUT_ROOT}/logs/eval_all_${task}.log"

  if ! adapter_is_complete "${adapter_dir}"; then
    echo "Cannot evaluate incomplete adapter:"
    echo "  ${adapter_dir}"
    exit 1
  fi

  mkdir -p "${output_dir}"

  if [ "${FORCE}" != "1" ] \
    && prediction_is_complete "${output_dir}"; then
    echo "Skipping completed adapter evaluation: ${task}"
    return
  fi

  echo "============================================================"
  echo "EVALUATE QWEN3-8B ADAPTER ON ALL-TASK TEST"
  echo "task=${task}"
  echo "adapter=${adapter_dir}"
  echo "task_config=${ALL_TASK_CONFIG}"
  echo "output=${output_dir}"
  echo "log=${log}"
  echo "launcher=torchrun"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${MASTER_PORT}" \
    "${RUNNER}" \
    "${COMMON_EVAL_ARGS[@]}" \
    --model_name_or_path "${adapter_dir}" \
    --task_config_dir "${ALL_TASK_CONFIG}" \
    --output_dir "${output_dir}" \
    --run_name "eval_all_qwen3_8b_${task}" \
    2>&1 | tee -a "${log}"

  if ! prediction_is_complete "${output_dir}"; then
    echo "Adapter evaluation did not produce complete outputs:"
    echo "  ${task}"
    exit 1
  fi

  echo "Finished adapter evaluation: ${task}"
}

# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

# Completed base evaluation is skipped automatically.
eval_base_all
sleep 5

# Completed adapters are skipped. Interrupted training resumes from the
# newest checkpoint.
for index in "${!TASKS[@]}"; do
  train_task \
    "${TASKS[$index]}" \
    "${TASK_CONFIGS[$index]}"

  sleep 5
done

# Completed adapter evaluations are skipped. An interrupted evaluation
# restarts from the beginning because generation is not checkpointed.
for task in "${TASKS[@]}"; do
  eval_adapter_all "${task}"
  sleep 5
done

echo "============================================================"
echo "ALL QWEN3-8B EXPERIMENTS FINISHED"
echo "============================================================"

echo "Base evaluation:"
echo "  ${OUT_ROOT}/base_eval/all_tasks/predict_results.json"

echo "Adapters:"
for task in "${TASKS[@]}"; do
  echo "  ${OUT_ROOT}/adapters/${task}/adapter"
done

echo "Adapter evaluations:"
for task in "${TASKS[@]}"; do
  echo "  ${OUT_ROOT}/adapter_eval_all/${task}/predict_results.json"
done