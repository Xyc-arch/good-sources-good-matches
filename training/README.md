# GPU pipeline

These scripts produce the matrices in `data/`. They need GPUs, the base checkpoints, and the public datasets.

## Text (15 tasks of the O-LoRA long benchmark)
1. Place O-LoRA's `CL_Benchmark/` in `third_party/O-LoRA/` and base checkpoints under `third_party/O-LoRA/initial_model/`.
2. Train one LoRA adapter per task (1 epoch, learning rate 1e-3 unless stated):
   `GPUS=0,1 bash training/text/train_qwen3_1_7b.sh` (also `train_qwen3_8b.sh`, `train_llama.sh`; `train_t5.sh` for the
   T5 appendix test). Set `EXPERIMENT_ROOT` to use another O-LoRA working directory. Gemma-2-2B and the learning-rate
   runs use the same launcher with `BASE_MODEL`, the learning rate and the seed changed.
3. Score every adapter on every task by rank classification (likelihood of each label, 200 test items per task):
   `python training/text/rank_score.py --model <base checkpoint> --root <O-LoRA run dir> --out <out dir> --n 200`.
   Accuracy per (source, target) gives `accuracy` in `data/text/runs/`.

## Math (28 training sets, 15 targets)
1. `python training/math/mc_get.py <data dir>` downloads the datasets and writes `<name>.train.jsonl`, `<name>.test.jsonl`
   and `manifest.json`.
2. `python training/math/mc.py train --model <base> --data <data dir> --src <name> --out <dir>` trains one LoRA adapter on
   10^6 answer tokens (learning rate 5e-4, rank 16).
3. `python training/math/mc_vllm_acc.py --model <base> --data <data dir> --adapters <dir> --out acc.json` scores every
   adapter on the 15 targets (100 problems each, greedy decoding; graders in `mc_gen.py` and `mc_accmat.py`).
