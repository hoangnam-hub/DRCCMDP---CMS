"""Parameters of Section 4 (Tables 1 and 2) and helpers shared by the experiment scripts."""
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                      # makes the package drccmdp importable without installation
RESULTS = os.path.join(ROOT, "results")

# Table 2 and Section 4.1
BASE = dict(nS=10, J=100, seed=0, iota=[20.0, 20.0], kappa=[0.4, 0.4], cinv=[0.01, 0.01], budget=0.02,
            theta=0.01, delta0=1.5, delta1=0.5, delta2=1.5)
KW = dict(delta0=BASE["delta0"], delta1=BASE["delta1"], delta2=BASE["delta2"])
AMBS = ("W", "KK", "KU", "UU")                     # Wasserstein, K-K, K-U, U-U
DESIGNS = [[0, 0], [1, 0], [0, 1], [1, 1]]         # x = (premium repair, condition monitoring)
# models of the out-of-sample study (Section 4.3): name -> (ambiguity set, Wasserstein radius)
MODELS = {"BM": ("KK", 0.01), "W001": ("W", 0.01), "W1": ("W", 1.0), "KU": ("KU", 0.01), "UU": ("UU", 0.01)}
EPS = 0.1
N_FRESH, SEED_FRESH = 50_000, 2026                 # new matrices used to evaluate the solutions out of sample


def results_dir(*parts):
    d = os.path.join(RESULTS, *parts)
    os.makedirs(d, exist_ok=True)
    return d


def clean(r):
    """JSON-serializable copy of a result dictionary."""
    out = {}
    for k, v in r.items():
        if isinstance(v, np.ndarray):
            v = np.round(v, 6).tolist()
        elif isinstance(v, (np.floating, np.integer)):
            v = v.item()
        out[k] = v
    return out


def cert_stats(oracles):
    """Number of membership tests by status ('cert', 'tie', 'uncert') and smallest certified margin."""
    st, margins = {}, []
    for o in oracles:
        for s_, d, m in o.log:
            st[s_] = st.get(s_, 0) + 1
            if s_ == "cert" and np.isfinite(m):
                margins.append(abs(m))
    return dict(tests=st, uncert=st.get("uncert", 0), ties=st.get("tie", 0),
                min_margin=min(margins) if margins else None)


def claim(path):
    """Lock file, so that several workers can run the same script in parallel. False if taken or done."""
    if os.path.exists(path):
        return False
    try:
        fd = os.open(path + ".lock", os.O_CREAT | os.O_EXCL)
        os.close(fd)
        return True
    except FileExistsError:
        return False


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    lock = path + ".lock"
    if os.path.exists(lock):
        os.remove(lock)
