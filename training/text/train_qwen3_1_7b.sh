#!/bin/bash
set -x
set -e
set -o pipefail

# Train one independent LoRA adapter per task on Qwen3-1.7B, then evaluate the
# base model and every adapter on all 15 test sets (Appendix D).
# Completed units (base eval, adapter, adapter eval) are skipped on rerun;
# no checkpoint-* directories are created.
#
# Run inside the O-LoRA working directory, which must also provide the Qwen
# runner (src/run_uie_lora_qwen.py) and configs/ds_configs/stage2_qwen.config:
#   EXPERIMENT_ROOT=/path/to/O-LoRA GPUS=0,1 bash scripts/train_qwen3_1_7b.sh \
#     2>&1 | tee train_qwen3_1_7b.log

BUNDLE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${EXPERIMENT_ROOT:-$BUNDLE/third_party/O-LoRA}"

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

BASE_MODEL=${BASE_MODEL:-initial_model/qwen3-1.7b-base}
OUT_ROOT=${OUT_ROOT:-logs_and_outputs_ind_qwen3_1_7b}
RUNNER=${RUNNER:-src/run_uie_lora_qwen.py}
DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-configs/ds_configs/stage2_qwen.config}
ALL_TASK_CONFIG=${ALL_TASK_CONFIG:-configs/long_configs/WiC}

# Override when necessary:
#
#   GPUS=1,2 bash ...
#
GPUS=${GPUS:-0,1}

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

if [ ! -f "${BASE_MODEL}/config.json" ]; then
  echo "Missing Qwen3-1.7B configuration:"
  echo "  ${BASE_MODEL}/config.json"
  exit 1
fi

if [ ! -f "${BASE_MODEL}/model.safetensors" ]; then
  echo "Missing Qwen3-1.7B weights:"
  echo "  ${BASE_MODEL}/model.safetensors"
  exit 1
fi

if [ ! -f "${RUNNER}" ]; then
  echo "Missing Qwen runner:"
  echo "  ${RUNNER}"
  exit 1
fi

if [ ! -f "${DEEPSPEED_CONFIG}" ]; then
  echo "Missing DeepSpeed configuration:"
  echo "  ${DEEPSPEED_CONFIG}"
  exit 1
fi

if ! command -v torchrun >/dev/null 2>&1; then
  echo "torchrun is not available in the active environment."
  exit 1
fi

if ! command -v deepspeed >/dev/null 2>&1; then
  echo "deepspeed is not available in the active environment."
  exit 1
fi

BASE_MODEL_FOR_CHECK="${BASE_MODEL}" python - <<'PY'
import json
import os

model_dir = os.environ["BASE_MODEL_FOR_CHECK"]
config_path = os.path.join(model_dir, "config.json")

with open(config_path, encoding="utf-8") as handle:
    config = json.load(handle)

expected = {
    "model_type": "qwen3",
    "num_hidden_layers": 28,
    "hidden_size": 2048,
}

for key, expected_value in expected.items():
    observed = config.get(key)
    if observed != expected_value:
        raise SystemExit(
            f"{config_path}: expected {key}={expected_value!r}, "
            f"found {observed!r}"
        )

print(
    "Verified Qwen3-1.7B: "
    f"type={config['model_type']}, "
    f"layers={config['num_hidden_layers']}, "
    f"hidden={config['hidden_size']}"
)
PY

IFS=',' read -r -a GPU_LIST <<< "${GPUS}"
NUM_GPUS=${#GPU_LIST[@]}

if [ "${NUM_GPUS}" -lt 1 ]; then
  echo "No GPUs selected."
  exit 1
fi

echo "Using physical GPUs: ${GPUS}"
echo "Number of GPUs: ${NUM_GPUS}"

new_master_port () {
  shuf -i 25000-30000 -n 1
}

cleanup () {
  echo "Caught interrupt; stopping direct child processes."
  pkill -P $$ || true
  exit 130
}

trap cleanup INT TERM

adapter_complete () {
  local adapter_dir=$1

  if [ ! -f "${adapter_dir}/adapter_config.json" ]; then
    return 1
  fi

  if [ -f "${adapter_dir}/adapter_model.safetensors" ]; then
    return 0
  fi

  if [ -f "${adapter_dir}/adapter_model.bin" ]; then
    return 0
  fi

  return 1
}

prediction_complete () {
  local output_dir=$1

  [ -s "${output_dir}/predict_results.json" ] \
    && [ -s "${output_dir}/predict_eval_predictions.jsonl" ]
}

COMMON_EVAL_ARGS=(
  --do_predict
  --predict_with_generate
  --data_dir CL_Benchmark
  --instruction_file configs/instruction_config.json
  --instruction_strategy single
  --per_device_eval_batch_size 4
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

# Training is intentionally separate from prediction.
#
# --save_strategy no prevents checkpoint-* directories.
# The runner still saves the final PEFT adapter under output_dir/adapter.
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
  --overwrite_output_dir
  --overwrite_cache
  --lr_scheduler_type constant
  --warmup_steps 0
  --logging_strategy steps
  --logging_steps 10
  --eval_strategy no
  --save_strategy no
  --lamda_1 0
  --lamda_2 0
  --report_to none
)

eval_base_all () {
  local output_dir="${OUT_ROOT}/base_eval/all_tasks"
  local log_file="${OUT_ROOT}/logs/base_eval_all_tasks.log"
  local master_port

  if prediction_complete "${output_dir}"; then
    echo "SKIP: completed Qwen3-1.7B base evaluation:"
    echo "  ${output_dir}"
    return
  fi

  master_port=$(new_master_port)
  mkdir -p "${output_dir}"

  echo "============================================================"
  echo "QWEN3-1.7B BASE-MODEL ALL-TASK EVALUATION"
  echo "model=${BASE_MODEL}"
  echo "output=${output_dir}"
  echo "GPUS=${GPUS}"
  echo "master_port=${master_port}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${master_port}" \
    "${RUNNER}" \
    "${COMMON_EVAL_ARGS[@]}" \
    --model_name_or_path "${BASE_MODEL}" \
    --task_config_dir "${ALL_TASK_CONFIG}" \
    --output_dir "${output_dir}" \
    --run_name qwen3_1_7b_base_eval_all_tasks \
    2>&1 | tee -a "${log_file}"

  if ! prediction_complete "${output_dir}"; then
    echo "Base evaluation command exited without complete artifacts:"
    echo "  ${output_dir}"
    exit 1
  fi
}

train_task () {
  local task=$1
  local task_config=$2
  local output_dir="${OUT_ROOT}/adapters/${task}"
  local adapter_dir="${output_dir}/adapter"
  local log_file="${OUT_ROOT}/logs/train_${task}.log"
  local master_port

  if adapter_complete "${adapter_dir}"; then
    echo "SKIP: completed Qwen3-1.7B adapter:"
    echo "  task=${task}"
    echo "  adapter=${adapter_dir}"
    return
  fi

  master_port=$(new_master_port)
  mkdir -p "${output_dir}"

  echo "============================================================"
  echo "TRAIN QWEN3-1.7B INDEPENDENT ADAPTER"
  echo "task=${task}"
  echo "task_config=${task_config}"
  echo "output=${output_dir}"
  echo "GPUS=${GPUS}"
  echo "master_port=${master_port}"
  echo "No intermediate checkpoints will be saved."
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPUS}" deepspeed \
    --master_port "${master_port}" \
    "${RUNNER}" \
    "${COMMON_TRAIN_ARGS[@]}" \
    --task_config_dir "${task_config}" \
    --output_dir "${output_dir}" \
    --run_name "independent_qwen3_1_7b_${task}" \
    2>&1 | tee -a "${log_file}"

  if ! adapter_complete "${adapter_dir}"; then
    echo "Training command exited without a complete final adapter:"
    echo "  ${adapter_dir}"
    exit 1
  fi
}

eval_adapter_all () {
  local task=$1
  local adapter_dir="${OUT_ROOT}/adapters/${task}/adapter"
  local output_dir="${OUT_ROOT}/adapter_eval_all/${task}"
  local log_file="${OUT_ROOT}/logs/eval_all_${task}.log"
  local master_port

  if ! adapter_complete "${adapter_dir}"; then
    echo "Cannot evaluate incomplete adapter:"
    echo "  ${adapter_dir}"
    exit 1
  fi

  if prediction_complete "${output_dir}"; then
    echo "SKIP: completed Qwen3-1.7B adapter evaluation:"
    echo "  task=${task}"
    echo "  output=${output_dir}"
    return
  fi

  master_port=$(new_master_port)
  mkdir -p "${output_dir}"

  echo "============================================================"
  echo "EVALUATE QWEN3-1.7B ADAPTER ON ALL TASKS"
  echo "task=${task}"
  echo "adapter=${adapter_dir}"
  echo "output=${output_dir}"
  echo "GPUS=${GPUS}"
  echo "master_port=${master_port}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun \
    --nproc_per_node="${NUM_GPUS}" \
    --master_port="${master_port}" \
    "${RUNNER}" \
    "${COMMON_EVAL_ARGS[@]}" \
    --model_name_or_path "${adapter_dir}" \
    --task_config_dir "${ALL_TASK_CONFIG}" \
    --output_dir "${output_dir}" \
    --run_name "qwen3_1_7b_eval_all_${task}" \
    2>&1 | tee -a "${log_file}"

  if ! prediction_complete "${output_dir}"; then
    echo "Adapter evaluation exited without complete artifacts:"
    echo "  ${output_dir}"
    exit 1
  fi
}

echo "============================================================"
echo "QWEN3-1.7B INDEPENDENT-ADAPTER EXPERIMENT"
echo "base_model=${BASE_MODEL}"
echo "output_root=${OUT_ROOT}"
echo "tasks=${#TASKS[@]}"
echo "GPUS=${GPUS}"
echo "No intermediate checkpoints."
echo "Task-level artifact resumption enabled."
echo "============================================================"

# Unit 1: base evaluation.
eval_base_all

# Units 2–16: final adapter training.
for index in "${!TASKS[@]}"; do
  train_task \
    "${TASKS[$index]}" \
    "${TASK_CONFIGS[$index]}"
done

# Units 17–31: adapter all-task evaluation.
for task in "${TASKS[@]}"; do
  eval_adapter_all "${task}"
done

echo "============================================================"
echo "VERIFYING ALL QWEN3-1.7B ARTIFACTS"
echo "============================================================"

missing=0

if ! prediction_complete "${OUT_ROOT}/base_eval/all_tasks"; then
  echo "MISSING: base evaluation"
  missing=$((missing + 1))
fi

for task in "${TASKS[@]}"; do
  if ! adapter_complete "${OUT_ROOT}/adapters/${task}/adapter"; then
    echo "MISSING: adapter ${task}"
    missing=$((missing + 1))
  fi

  if ! prediction_complete "${OUT_ROOT}/adapter_eval_all/${task}"; then
    echo "MISSING: adapter evaluation ${task}"
    missing=$((missing + 1))
  fi
done

if [ "${missing}" -ne 0 ]; then
  echo "Experiment incomplete: ${missing} required units missing."
  exit 1
fi

echo "SUCCESS: verified all 31 required Qwen3-1.7B units."
echo "  1 base evaluation"
echo "  15 final adapters"
echo "  15 adapter evaluations"
echo
echo "Output root:"
echo "  ${OUT_ROOT}"