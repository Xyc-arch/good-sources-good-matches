"""Good Sources or Good Matches: general value, matched value and the source share of a dataset library."""
from .decomposition import general_value, matched_value, percentiles, source_share, split
from .valuation import label_overlap, pick, records, switch
from .metrics import evaluate, sign_flip_p
from . import data
from .data import load_text_run, load_text_tasks, load_text_baselines, load_math_run

__all__ = ["percentiles", "general_value", "matched_value", "split", "source_share", "records", "switch",
           "label_overlap", "pick", "evaluate", "sign_flip_p", "load_text_run", "load_text_tasks",
           "load_text_baselines", "load_math_run"]
