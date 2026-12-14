#!/bin/bash
set -x
set -e
set -o pipefail

# Train one independent LoRA adapter per task on LLaMA, then evaluate the base
# model and every adapter on all 15 test sets (Appendix D).
#
# Run inside the O-LoRA working directory (src/run_uie_lora.py, configs/,
# CL_Benchmark/, initial_model/llama):
#   bash scripts/train_llama.sh \
#     2>&1 | tee train_llama.log
# Manual GPU override: GPUS=0,1,2,3 bash scripts/train_llama.sh

BUNDLE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${EXPERIMENT_ROOT:-$BUNDLE/third_party/O-LoRA}"

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$HOME/.cache/huggingface}

BASE_MODEL=${BASE_MODEL:-initial_model/llama}
OUT_ROOT=${OUT_ROOT:-logs_and_outputs_ind_llama}

# Common all-task evaluation config.
# For long 15-task setting, final task config should contain all 15 tests.
ALL_TASK_CONFIG=${ALL_TASK_CONFIG:-configs/long_configs/WiC}

mkdir -p ${OUT_ROOT}/logs
mkdir -p ${OUT_ROOT}/adapters
mkdir -p ${OUT_ROOT}/base_eval
mkdir -p ${OUT_ROOT}/adapter_eval_all

# GPU selection (override with GPUS=...).
MAX_NUM_GPUS=${MAX_NUM_GPUS:-8}
MIN_NUM_GPUS=${MIN_NUM_GPUS:-1}
GPU_MEM_LIMIT=${GPU_MEM_LIMIT:-25000}

if [ -n "${GPUS:-}" ]; then
  echo "Using manually specified GPUs: $GPUS"
else
  GPUS=$(nvidia-smi --query-gpu=index,memory.used,ecc.errors.uncorrected.volatile.total \
    --format=csv,noheader,nounits | \
    awk -F', ' -v lim="$GPU_MEM_LIMIT" '$2 < lim && $3 == 0 {print $1}' | \
    head -n ${MAX_NUM_GPUS} | paste -sd, -)
fi

NUM_GPUS=$(echo "$GPUS" | awk -F',' '{print NF}')

if [ -z "$GPUS" ] || [ "$NUM_GPUS" -lt "$MIN_NUM_GPUS" ]; then
  echo "Need at least ${MIN_NUM_GPUS} healthy GPU(s) with memory.used < ${GPU_MEM_LIMIT} MiB. Found: $GPUS"
  nvidia-smi
  exit 1
fi

echo "Using GPUs: $GPUS"
echo "NUM_GPUS: $NUM_GPUS"

port=$(shuf -i25000-30000 -n1)

# Kill child processes if Ctrl+C happens.
cleanup () {
  echo "Caught interrupt. Stopping child processes..."
  pkill -P $$ || true
  exit 130
}
trap cleanup INT TERM

COMMON_EVAL_ARGS="\
  --do_predict \
  --predict_with_generate \
  --data_dir CL_Benchmark \
  --instruction_file configs/instruction_config.json \
  --instruction_strategy single \
  --per_device_eval_batch_size 4 \
  --deepspeed configs/ds_configs/stage2_llama.config \
  --max_source_length 512 \
  --max_target_length 50 \
  --generation_max_length 50 \
  --add_task_name True \
  --add_dataset_name True \
  --overwrite_output_dir \
  --overwrite_cache"

COMMON_TRAIN_ARGS="\
  --do_train \
  --do_predict \
  --predict_with_generate \
  --model_name_or_path ${BASE_MODEL} \
  --data_dir CL_Benchmark \
  --instruction_file configs/instruction_config.json \
  --instruction_strategy single \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-03 \
  --num_train_epochs 1 \
  --deepspeed configs/ds_configs/stage2_llama.config \
  --max_source_length 512 \
  --max_target_length 50 \
  --generation_max_length 50 \
  --add_task_name True \
  --add_dataset_name True \
  --overwrite_output_dir \
  --overwrite_cache \
  --lr_scheduler_type constant \
  --warmup_steps 0 \
  --logging_strategy steps \
  --logging_steps 10 \
  --evaluation_strategy no \
  --save_strategy no \
  --save_steps 1500 \
  --lamda_1 0 \
  --lamda_2 0"

eval_base_all () {
  OUT_DIR=${OUT_ROOT}/base_eval/all_tasks
  LOG=${OUT_ROOT}/logs/base_eval_all_tasks.log

  mkdir -p ${OUT_DIR}

  echo "============================================================"
  echo "BASE LLAMA MODEL EVAL ON ALL-TASK TEST"
  echo "base_model=${BASE_MODEL}"
  echo "all_task_config=${ALL_TASK_CONFIG}"
  echo "output=${OUT_DIR}"
  echo "log=${LOG}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES=$GPUS deepspeed --master_port $port src/run_uie_lora.py \
    $COMMON_EVAL_ARGS \
    --model_name_or_path ${BASE_MODEL} \
    --task_config_dir ${ALL_TASK_CONFIG} \
    --output_dir ${OUT_DIR} \
    --run_name base_llama_eval_all_tasks \
    2>&1 | tee ${LOG}

  echo "Finished base LLaMA all-task eval"
}

train_task () {
  TASK=$1
  TASK_CONFIG=$2

  OUT_DIR=${OUT_ROOT}/adapters/${TASK}
  LOG=${OUT_ROOT}/logs/train_${TASK}.log

  mkdir -p ${OUT_DIR}

  echo "============================================================"
  echo "TRAIN INDEPENDENT LLAMA ADAPTER"
  echo "task=${TASK}"
  echo "task_config=${TASK_CONFIG}"
  echo "base_model=${BASE_MODEL}"
  echo "output=${OUT_DIR}"
  echo "log=${LOG}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES=$GPUS deepspeed --master_port $port src/run_uie_lora.py \
    $COMMON_TRAIN_ARGS \
    --task_config_dir ${TASK_CONFIG} \
    --output_dir ${OUT_DIR} \
    --run_name independent_llama_${TASK} \
    2>&1 | tee ${LOG}

  echo "Finished train ${TASK}"
}

eval_adapter_all () {
  TASK=$1

  ADAPTER_DIR=${OUT_ROOT}/adapters/${TASK}/adapter
  OUT_DIR=${OUT_ROOT}/adapter_eval_all/${TASK}
  LOG=${OUT_ROOT}/logs/eval_all_${TASK}.log

  if [ ! -d "${ADAPTER_DIR}" ]; then
    echo "Missing adapter directory: ${ADAPTER_DIR}"
    exit 1
  fi

  if [ ! -f "${ADAPTER_DIR}/adapter_config.json" ]; then
    echo "Adapter directory does not look valid: ${ADAPTER_DIR}"
    echo "Missing adapter_config.json"
    exit 1
  fi

  mkdir -p ${OUT_DIR}

  echo "============================================================"
  echo "EVAL INDEPENDENT LLAMA ADAPTER ON ALL-TASK TEST"
  echo "task=${TASK}"
  echo "adapter=${ADAPTER_DIR}"
  echo "all_task_config=${ALL_TASK_CONFIG}"
  echo "output=${OUT_DIR}"
  echo "log=${LOG}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES=$GPUS deepspeed --master_port $port src/run_uie_lora.py \
    $COMMON_EVAL_ARGS \
    --model_name_or_path ${ADAPTER_DIR} \
    --task_config_dir ${ALL_TASK_CONFIG} \
    --output_dir ${OUT_DIR} \
    --run_name eval_all_llama_${TASK} \
    2>&1 | tee ${LOG}

  echo "Finished all-task eval for ${TASK}"
}

# 1. Base model on common all-task test.
eval_base_all
sleep 5

# 2. Train independent adapters.
train_task yelp configs/long_configs/yelp
sleep 5

train_task amazon configs/long_configs/amazon
sleep 5

train_task MNLI configs/long_configs/MNLI
sleep 5

train_task CB configs/long_configs/CB
sleep 5

train_task COPA configs/long_configs/COPA
sleep 5

train_task QQP configs/long_configs/QQP
sleep 5

train_task RTE configs/long_configs/RTE
sleep 5

train_task IMDB configs/long_configs/IMDB
sleep 5

train_task SST-2 configs/long_configs/SST-2
sleep 5

train_task dbpedia configs/long_configs/dbpedia
sleep 5

train_task agnews configs/long_configs/agnews
sleep 5

train_task yahoo configs/long_configs/yahoo
sleep 5

train_task MultiRC configs/long_configs/MultiRC
sleep 5

train_task BoolQA configs/long_configs/BoolQA
sleep 5

train_task WiC configs/long_configs/WiC
sleep 5

# 3. Evaluate each independent adapter on the same all-task test.
eval_adapter_all yelp
sleep 5

eval_adapter_all amazon
sleep 5

eval_adapter_all MNLI
sleep 5

eval_adapter_all CB
sleep 5

eval_adapter_all COPA
sleep 5

eval_adapter_all QQP
sleep 5

eval_adapter_all RTE
sleep 5

eval_adapter_all IMDB
sleep 5

eval_adapter_all SST-2
sleep 5

eval_adapter_all dbpedia
sleep 5

eval_adapter_all agnews
sleep 5

eval_adapter_all yahoo
sleep 5

eval_adapter_all MultiRC
sleep 5

eval_adapter_all BoolQA
sleep 5

eval_adapter_all WiC

echo "All base evals, independent LLaMA adapters, and all-task adapter evals finished."

echo "Base all-task eval:"
echo "  ${OUT_ROOT}/base_eval/all_tasks/all_results.json"

echo "Independent LLaMA adapters:"
echo "  ${OUT_ROOT}/adapters/yelp/adapter"
echo "  ${OUT_ROOT}/adapters/amazon/adapter"
echo "  ${OUT_ROOT}/adapters/MNLI/adapter"
echo "  ${OUT_ROOT}/adapters/CB/adapter"
echo "  ${OUT_ROOT}/adapters/COPA/adapter"
echo "  ${OUT_ROOT}/adapters/QQP/adapter"
echo "  ${OUT_ROOT}/adapters/RTE/adapter"
echo "  ${OUT_ROOT}/adapters/IMDB/adapter"
echo "  ${OUT_ROOT}/adapters/SST-2/adapter"
echo "  ${OUT_ROOT}/adapters/dbpedia/adapter"
echo "  ${OUT_ROOT}/adapters/agnews/adapter"
echo "  ${OUT_ROOT}/adapters/yahoo/adapter"
echo "  ${OUT_ROOT}/adapters/MultiRC/adapter"
echo "  ${OUT_ROOT}/adapters/BoolQA/adapter"
echo "  ${OUT_ROOT}/adapters/WiC/adapter"

echo "All-task eval results:"
echo "  ${OUT_ROOT}/adapter_eval_all/yelp/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/amazon/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/MNLI/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/CB/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/COPA/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/QQP/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/RTE/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/IMDB/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/SST-2/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/dbpedia/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/agnews/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/yahoo/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/MultiRC/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/BoolQA/all_results.json"
echo "  ${OUT_ROOT}/adapter_eval_all/WiC/all_results.json"

echo "Logs:"
echo "  ${OUT_ROOT}/logs/base_eval_all_tasks.log"
echo "  ${OUT_ROOT}/logs/train_*.log"
echo "  ${OUT_ROOT}/logs/eval_all_*.log"