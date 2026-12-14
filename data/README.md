# Data

Results only: no training examples are redistributed.

## Text (`text/`)
- `tasks.json`: the 15 tasks (O-LoRA long benchmark), their label sets, instructions, training-set sizes,
  mean example length, and the four task families used in the family-holdout tests.
- `runs/<model>_lr<rate>_s<seed>.json`: one run = one LoRA adapter per task, each scored on all 15 tasks by rank
  classification (the label with the highest likelihood). `accuracy["rows=source, cols=target"]` is the 15 x 15 matrix
  (the diagonal is not used); `base_accuracy` is the base model. 13 runs: Qwen3-1.7B at learning rates 1e-3, 5e-4 and
  2e-4 with three seeds each, Qwen3-8B, LLaMA-2-7B, and Gemma-2-2B with two seeds.
- `baselines/<model>.json`: scores of every baseline for the four main models. `target_free` holds one score per source;
  `per_target` holds source x target matrices (higher = better source). Convex valuation is computed with each target
  held out, so its entries for a target's own row are null.

## Math (`math/`)
- `runs/<model>_s<seed>.json`: accuracy of generated answers on 15 targets (100 problems each) for 28 training sets;
  `accuracy[source][target]`. Runs: Qwen3-1.7B (two seeds), Qwen3-0.6B, Qwen3-8B, Gemma-2-2B.
- `baselines.json`: `{baseline: {source: {target: score}}}`, computed with the Qwen3-1.7B base model; higher = better.

Task order in every text matrix follows `tasks.json["tasks"]`.
