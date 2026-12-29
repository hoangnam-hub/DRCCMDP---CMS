"""Out-of-sample study of Section 4.3 (Table 7) and Appendix E (Table E1).

  python out_of_sample.py splits FIRST LAST        random 80/20 splits of the 100 scenarios (seeds 1..50)
  python out_of_sample.py independent FIRST LAST   training sets of 80 matrices drawn with seeds 1000 + r

For every training set and model (BM = K-K, W with radius 0.01 and 1, K-U, U-U), the DRCCMDP is solved for each
of the four designs by the spatial branch-and-bound algorithm (two actions; Step 1 with the pure and uniform
policies), the best design is kept, its worst-case probability is recomputed from the primal LP/SDP, and the
solution is evaluated on 50,000 new matrices drawn from the generating process, weighted by the reference
distribution of the chosen design (tilting applied to the new matrices):
  viol      probability that the reward is below the promised level,
  mean      expected reward net of the design cost,
  q_eps     eps-quantile of the reward net of the design cost (level reached with probability 1 - eps),
  promised  guaranteed level net of the design cost.
Results: results/oos_splits/seed_XXX.json and results/oos_independent/rep_XXX.json.
"""
import os
import sys
import time
import warnings
import numpy as np
from common import BASE, KW, MODELS, DESIGNS, EPS, N_FRESH, SEED_FRESH, results_dir, claim, dump
from drccmdp import Instance, levers, q0_of, Oracle, solve_fixed, worst_case_prob, Policies, pi_from_repair_prob

warnings.filterwarnings("ignore")


def split_indices(seed):
    perm = np.random.default_rng(seed).permutation(100)
    return sorted(perm[:80].tolist())


def training_set(mode, k):
    if mode == "splits":
        return Instance(BASE["nS"], 100, BASE["seed"]).subset(np.array(split_indices(k)))
    return Instance(BASE["nS"], 80, 1000 + k)


class Fresh:
    """New matrices drawn from the generating process, used to evaluate a (design, policy, level)."""

    def __init__(self):
        self.inst = Instance(BASE["nS"], N_FRESH, SEED_FRESH)
        self.ps = Policies(self.inst)
        self.qbar, self.qhat = levers(self.inst, BASE["iota"])

    def evaluate(self, x, f, y):
        cost = float(np.dot(BASE["cinv"], x))
        w = q0_of(x, self.qbar, self.qhat, BASE["kappa"])
        V = self.ps.values(pi_from_repair_prob(f))
        o = np.argsort(V); c = np.cumsum(w[o])
        return dict(viol=float(w @ (V < y - 1e-9)), mean=float(w @ V) - cost,
                    q_eps=float(V[o][np.searchsorted(c, EPS + 1e-12)]) - cost, promised=y - cost)


def solve_models(tr, fresh):
    qbar, qhat = levers(tr, BASE["iota"])
    ps = Policies(tr)
    out = {}
    for name, (amb, theta) in MODELS.items():
        rows = []
        for x in DESIGNS:
            q0 = q0_of(x, qbar, qhat, BASE["kappa"])
            orc = Oracle(tr, amb, q0, theta=theta, **KW)
            r = solve_fixed(tr, orc, heuristic=False, time_limit=1200)
            f = np.clip(np.asarray(r["pi"])[:, 0], 0, 1)
            rows.append(dict(x=x, y=r["y"], obj=r["y"] - float(np.dot(BASE["cinv"], x)), f=f.tolist(),
                             proven=bool(r["proven"]), singleton=bool(orc.singleton)))
        best = max(rows, key=lambda d: (round(d["obj"], 9), -sum(d["x"])))
        q0 = q0_of(best["x"], qbar, qhat, BASE["kappa"])
        V = ps.values(pi_from_repair_prob(best["f"]))
        wcp = float(worst_case_prob(tr, amb, q0, (V >= best["y"] - 1e-7).astype(float), theta=theta, **KW))
        out[name] = dict(best=best, wcp=wcp, all=rows, **fresh.evaluate(best["x"], best["f"], best["y"]))
        m = out[name]
        print("%-5s x=%s promised %.4f viol %.4f mean %.4f q_eps %.4f wcp %.4f proven %s" % (
            name, best["x"], m["promised"], m["viol"], m["mean"], m["q_eps"], wcp,
            all(z["proven"] for z in rows)), flush=True)
    return out


if __name__ == "__main__":
    mode, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    assert mode in ("splits", "independent")
    outdir = results_dir("oos_" + mode)
    fresh = Fresh()
    for k in range(first, last + 1):
        fn = os.path.join(outdir, ("seed_%03d.json" if mode == "splits" else "rep_%03d.json") % k)
        if not claim(fn):
            continue
        t = time.time()
        res = dict(models=solve_models(training_set(mode, k), fresh))
        res.update(dict(seed=k, train=split_indices(k)) if mode == "splits" else dict(rep=k))
        dump(res, fn)
        print("%s %d done in %.0fs" % (mode, k, time.time() - t), flush=True)
