"""Certification audit (Appendix C): the branch-and-bound computations of the out-of-sample study and of the
two-lever instances are repeated with certified membership tests, and the status of every test is recorded.
The runs of run_bnb.py certify their tests themselves.

Jobs (results/audit/<job>.json):
  full     every design of the instances with 5 and 10 states (Tables 3 and 4)
  states   15 to 30 states, baseline design;  scen  50, 200, 400 scenarios;  levers  L = 2, 4, 6, every design
  prop     scenarios to which the K-U and U-U sets can give a probability larger than eps under every design
           (Section 4.1: 70 for K-U and 91 for U-U)
  split, indep   the 50 splits and the 50 independent training sets of Section 4.3, every model and design

usage:  python audit.py WORKER NWORKERS     (e.g. 'python audit.py 0 2' and 'python audit.py 1 2' in parallel)
"""
import itertools
import os
import sys
import warnings
import numpy as np
from common import BASE, KW, MODELS, DESIGNS, AMBS, results_dir, dump
from drccmdp import Instance, levers, levers_L, q0_of, CertOracle, solve_fixed
from out_of_sample import split_indices

warnings.filterwarnings("ignore")
OUT = results_dir("audit")


def jobs():
    J = []
    for nS in (5, 10):
        for amb in AMBS:
            J.append(("full", dict(nS=nS, amb=amb)))
    for nS in (15, 20, 25, 30):
        for amb in AMBS:
            J.append(("states", dict(nS=nS, amb=amb)))
    for Jc in (50, 200, 400):
        for amb in AMBS:
            J.append(("scen", dict(J=Jc, amb=amb)))
    for L in (2, 4, 6):
        for amb in AMBS:
            J.append(("levers", dict(L=L, amb=amb)))
    J.append(("prop", dict()))
    for s in range(1, 51):
        J.append(("split", dict(seed=s)))
        J.append(("indep", dict(rep=s)))
    return J


def run_bb(inst, amb, theta, q0):
    orc = CertOracle(inst, amb, q0, theta=theta, **KW)
    r = solve_fixed(inst, orc, heuristic=False, time_limit=1800)
    st = {}
    for s_, d, m in orc.log:
        st[s_] = st.get(s_, 0) + 1
    margins = [abs(m) for s_, d, m in orc.log if s_ == "cert" and np.isfinite(m)]
    return dict(y=float(r["y"]), proven=bool(r["proven"]), status=st, min_margin=(min(margins) if margins else None),
                uncert=st.get("uncert", 0), ties=st.get("tie", 0), uniform=bool(np.allclose(q0, q0[0])))


def do(kind, a):
    out = []
    if kind == "full":
        inst = Instance(a["nS"], 100, BASE["seed"]); qb, qh = levers(inst, BASE["iota"])
        for x in DESIGNS:
            r = run_bb(inst, a["amb"], 0.01, q0_of(x, qb, qh, BASE["kappa"])); r["x"] = x; out.append(r)
    elif kind == "states":
        inst = Instance(a["nS"], 100, BASE["seed"])
        out.append(run_bb(inst, a["amb"], 0.01, np.full(100, 0.01)))
    elif kind == "scen":
        inst = Instance(10, a["J"], BASE["seed"])
        out.append(run_bb(inst, a["amb"], 0.01, np.full(a["J"], 1.0 / a["J"])))
    elif kind == "levers":
        inst = Instance(10, 100, BASE["seed"]); L = a["L"]; qbar, qhat = levers_L(inst, L)
        for x in itertools.product((0, 1), repeat=L):
            r = run_bb(inst, a["amb"], 0.01, q0_of(list(x), qbar, qhat, [0.8 / L] * L)); r["x"] = list(x); out.append(r)
    elif kind == "prop":
        inst = Instance(10, 100, BASE["seed"]); qb, qh = levers(inst, BASE["iota"])
        J0 = {}
        for amb in ("KU", "UU"):
            sets = []
            for x in DESIGNS:
                orc = CertOracle(inst, amb, q0_of(x, qb, qh, BASE["kappa"]), theta=0.01, **KW)
                for j in range(inst.J):
                    orc.allowed({j})
                sets.append({j for j, (s_, d, m) in zip(range(inst.J), orc.log) if s_ == "cert" and not d})
            J0[amb] = sorted(set.intersection(*sets))
        out.append(dict(J0_KU=len(J0["KU"]), J0_UU=len(J0["UU"])))
    elif kind in ("split", "indep"):
        tr = (Instance(10, 100, BASE["seed"]).subset(np.array(split_indices(a["seed"]))) if kind == "split"
              else Instance(10, 80, 1000 + a["rep"]))
        qb, qh = levers(tr, BASE["iota"])
        for name, (amb, th) in MODELS.items():
            for x in DESIGNS:
                r = run_bb(tr, amb, th, q0_of(x, qb, qh, BASE["kappa"])); r["x"] = x; r["model"] = name; out.append(r)
    return out


if __name__ == "__main__":
    w, nw = int(sys.argv[1]), int(sys.argv[2])
    for i, (kind, a) in enumerate(jobs()):
        if i % nw != w:
            continue
        fn = os.path.join(OUT, "%s_%s.json" % (kind, "_".join("%s%s" % kv for kv in a.items()) or "all"))
        if os.path.exists(fn):
            continue
        res = do(kind, a)
        dump(dict(kind=kind, args=a, runs=res), fn)
        print(kind, a, "runs", len(res), "uncertified", sum(r.get("uncert", 0) for r in res), flush=True)
