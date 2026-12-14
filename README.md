# Good Sources or Good Matches

Code and data for *Good Sources or Good Matches: Disentangling Source Quality in Language Model Transfer*
(Yichen Xu, Shan Dai, Yuyang Liang, Tsz Nam Chan, Chenhao Ma).

A dataset can help many tasks (**general value**) or only tasks like its own (**matched value**). Train one adapter per
dataset, evaluate it on the other tasks, rank the datasets within each task, and HodgeRank gives each dataset one score:
its general value. The rest is matched value. The **source share** says how much of the asymmetry between tasks general
value explains; when it is low, a **switch** falls back to a target-matched rule such as label overlap.

**Records**, general values measured on past tasks, rank datasets for a new task with no data from it.

## Quick start (no GPU)

```bash
pip install -r requirements.txt
cd reproduce
python decomposition.py      # Table 1: general / mutual / directional split and source share
python text_valuation.py     # Table 2, text: every rule, four models, each task held out
python math_valuation.py     # Table 2, math, and the per-model math results
python share_and_switch.py   # Section 4.4: share vs. rule over 13 runs, cutoff range, learning-rate table
python -m pytest ../tests    # checks the headline numbers of the paper
```

Each script runs in seconds to a few minutes on a laptop from the released transfer matrices in `data/`.

## Using the method on your own library

```python
import numpy as np, gsgm

A = ...                                  # A[i, j]: performance on task j of the model trained on dataset i
Q = gsgm.percentiles(A)                  # within-target percentiles
s = gsgm.general_value(Q)                # general value of each dataset
parts = gsgm.split(Q)                    # general / mutual / directional shares of ranking variation
eta = gsgm.source_share(Q)               # share of transfer asymmetry explained by general value

# value datasets for an incoming task j that was never trained on
scores, share = gsgm.records(A, target=j)                          # uses no data from task j
scores, rule = gsgm.switch(A, j, fallback=label_overlap, cutoff=0.24)
```

## Layout

| Folder | Contents |
|---|---|
| `gsgm/` | The method: percentiles, general and matched value, the split, the source share, records, the switch, metrics |
| `data/text/` | 15 text tasks: accuracy matrices for 13 runs (4 models, extra seeds, 3 learning rates), task labels and instructions, baseline scores for the 4 main models |
| `data/math/` | 28 math training sets x 15 targets on 4 models (5 runs), and baseline scores |
| `reproduce/` | One script per table or result of the paper |
| `tests/` | Checks that the released data and code give the paper's numbers |
| `training/` | Adapter training and scoring: text launchers, rank-classification scoring, math training and scoring |
| `third_party/O-LoRA/` | The subset of O-LoRA (MIT) used for text adapter training, with our Qwen3 additions |

See `data/README.md` for file formats and `training/README.md` for the GPU pipeline.

## Citation

```bibtex
@article{xu2026goodsources,
  title   = {Good Sources or Good Matches: Disentangling Source Quality in Language Model Transfer},
  author  = {Xu, Yichen and Dai, Shan and Liang, Yuyang and Chan, Tsz Nam and Ma, Chenhao},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

MIT for our code and data (see `LICENSE`). `third_party/O-LoRA/` keeps its own MIT license. The text and math
datasets are public datasets under their own licenses; this repository ships only results computed on them.
