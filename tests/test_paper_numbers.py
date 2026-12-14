"""The released data and code give the paper's headline numbers."""
import subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import gsgm  # noqa: E402

TABLE1 = {"Qwen3-1.7B": (47.8, 52.5), "Qwen3-8B": (45.8, 44.4), "LLaMA-2-7B": (10.4, 10.4), "Gemma-2-2B": (17.9, 22.9)}


@pytest.mark.parametrize("model", TABLE1)
def test_table1_general_share_and_source_share(model):
    Q = gsgm.percentiles(gsgm.load_text_run(model)["A"])
    assert round(100 * gsgm.split(Q)["general_share"], 1) == TABLE1[model][0]
    assert round(100 * gsgm.source_share(Q), 1) == TABLE1[model][1]


def test_closed_form_matches_hodgerank():
    """On complete data, least-squares HodgeRank scores are a rescaling of the mean percentile (Appendix A)."""
    A = gsgm.load_text_run("Qwen3-1.7B")["A"]; N = A.shape[0]
    Q = gsgm.percentiles(A); s = gsgm.general_value(Q)
    rows, y = [], []
    for j in range(N):
        src = [i for i in range(N) if i != j]
        for a in range(len(src)):
            for b in range(a + 1, len(src)):
                i, k = src[a], src[b]; r = np.zeros(N); r[i], r[k] = 1, -1; rows.append(r); y.append(Q[i, j] - Q[k, j])
    b = np.linalg.lstsq(np.vstack([rows, np.ones(N)]), np.r_[y, 0], rcond=None)[0]
    assert np.allclose(b, (N - 1) ** 2 / (N * (N - 2)) * (s - 0.5), atol=1e-8)


def run(script):
    return subprocess.run([sys.executable, script], cwd=ROOT / "reproduce", capture_output=True, text=True, check=True).stdout


def test_table2_text_headline():
    out = run("text_valuation.py")
    assert "Records (ours)                    +13.1  0.952   0.38" in out
    assert "Switch + label overlap (ours)     +14.9  0.959   0.42" in out


def test_share_predicts_rule_and_cutoff_range():
    out = run("share_and_switch.py")
    assert "Spearman 0.58 (p = 0.037)" in out
    assert "from 0.14 to 0.43" in out
