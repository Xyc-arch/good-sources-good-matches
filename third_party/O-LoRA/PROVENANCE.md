# third_party/O-LoRA

Subset of the public O-LoRA codebase (Wang et al., 2023) needed to run the
experiments, with our additions:

- Unchanged from O-LoRA: `src/run_uie_lora.py`, `src/uie_dataset_lora.py`,
  `src/uie_collator.py`, `src/uie_trainer_lora.py`, `src/compute_metrics.py`,
  `src/peft/` (O-LoRA's bundled peft), `configs/`.
- Modified: `src/model/llama.py` (loss-masked causal LM used for decoder training).
- Added for Qwen3: `src/run_uie_lora_qwen.py`, `src/uie_dataset_qwen.py`,
  `src/uie_collator_qwen.py`, `src/uie_trainer_qwen.py`, `src/model/qwen.py`,
  `configs/ds_configs/stage2_qwen.config`.

Not included: the benchmark data. Place O-LoRA's `CL_Benchmark/` here and base
checkpoints under `initial_model/`.
