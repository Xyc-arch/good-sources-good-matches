"""Shared setup for the reproduction scripts: text label overlap and description similarity, model list, cutoffs."""
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gsgm  # noqa: E402

TEXT_MODELS = ["Qwen3-1.7B", "Qwen3-8B", "LLaMA-2-7B", "Gemma-2-2B"]
BASELINE_NAME = {"LLaMA-2-7B": "LLaMA"}            # file name of the baseline scores
CUTOFF = {"Qwen3-1.7B": 0.24, "Qwen3-8B": 0.24, "LLaMA-2-7B": 0.24, "Gemma-2-2B": 0.23}   # leave-one-model-out (Appendix B)

_t = gsgm.load_text_tasks()
TASKS = _t["tasks"]
LABELS = [set(x.lower() for x in _t["labels"][t]) for t in TASKS]
_docs = [_t["instructions"][t] + " " + " ".join(_t["labels"][t]) for t in TASKS]
_X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(_docs)
DESCRIPTION_SIM = (_X @ _X.T).toarray()                                   # description similarity baseline
LABEL_JACCARD = gsgm.label_overlap(LABELS)                               # label overlap baseline
LABEL_OVERLAP = gsgm.label_overlap(LABELS, DESCRIPTION_SIM)              # switch fallback: ties broken by description
SIZE = np.array([_t["train_size"][t] for t in TASKS])
LENGTH = np.array([_t["mean_example_chars"][t] for t in TASKS])
