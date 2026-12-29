"""Nominal model NOM (Sections 4.1 and 4.3): the random transition matrix is replaced by its reference mean
sum_j q0_j(x) p_j, and the design and the policy maximize the resulting discounted reward net of the design
cost (an ordinary MDP for every design; with two actions and 10 states, all deterministic policies are
enumerated).  Its promised level is this discounted reward.
  (1) In sample: net guaranteed level of the nominal solution under every ambiguity set (Section 4.1).
  (2) Out of sample: the 50 splits and the 50 independent training sets of out_of_sample.py (Tables 7, E1).
Result: results/nominal.json."""
import itertools
import os
import time
import numpy as np
from common import BASE, KW, DESIGNS, EPS, RESULTS, dump
from drccmdp import Instance, levers, q0_of, Oracle, Policies, pi_from_repair_prob
from out_of_sample import Fresh, split_indices

POLS = np.array(list(itertools.product([0.0, 1.0], repeat=BASE["nS"])))    # f[s] = probability of repair


def nominal(tr):
    qbar, qhat = levers(tr, BASE["iota"])
    best = None
    for x in DESIGNS:
        cost = float(np.dot(BASE["cinv"], x))
        if cost > BASE["budget"] + 1e-12:
            continue
        w = q0_of(x, qbar, qhat, BASE["kappa"])
        nom = tr.subset(np.array([0])); nom.q1 = (w @ tr.q1)[None, :]; nom.q2 = (w @ tr.q2)[None, :]
        vals = np.array([nom.value(f, 0) for f in POLS])
        k = int(np.argmax(vals)); obj = vals[k] - cost
        if best is None or obj > best["obj"] + 1e-12:
            best = dict(x=x, f=POLS[k].tolist(), y=float(vals[k]), obj=float(obj))
    return best


def oos(best, fresh):
    r = fresh.evaluate(best["x"], best["f"], best["y"])
    r.update(lever=int(sum(best["x"]) > 0), f=best["f"], x=best["x"])
    return r


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    full = Instance(BASE["nS"], 100, BASE["seed"])
    qbar, qhat = levers(full, BASE["iota"])
    nb = nominal(full); x = nb["x"]; cost = float(np.dot(BASE["cinv"], x))
    V = Policies(full).values(pi_from_repair_prob(nb["f"]))
    ins = dict(nominal=nb, sets={})
    for name, amb, th in [("KK", "KK", 0.01), ("KU", "KU", 0.01), ("UU", "UU", 0.01), ("W001", "W", 0.01), ("W1", "W", 1.0)]:
        orc = Oracle(full, amb, q0_of(x, qbar, qhat, BASE["kappa"]), theta=th, **KW)
        lev = float(orc.level(V)); ins["sets"][name] = dict(level=lev, net=lev - cost)
        print("in sample %-5s NOM x=%s f=%s promised %.4f | guaranteed net %.4f" % (name, x, nb["f"], nb["obj"], lev - cost))
    out["insample"] = ins
    fresh = Fresh()
    out["splits"] = {s: oos(nominal(full.subset(np.array(split_indices(s)))), fresh) for s in range(1, 51)}
    out["indep"] = {r: oos(nominal(Instance(BASE["nS"], 80, 1000 + r)), fresh) for r in range(1, 51)}
    dump(out, os.path.join(RESULTS, "nominal.json"))
    print("done in %.1fs" % (time.time() - t0))
