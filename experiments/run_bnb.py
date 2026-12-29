"""Spatial branch-and-bound experiments of Sections 4.1-4.2 and Appendix D; every membership test is certified.

Jobs (results/bnb/<job>.json):
  des_nS{5,10}_amb*        every design of the two-lever instance (Table 3; Table 4, spatial B&B columns)
  exact_nS*_amb*_A{2,3,4}  baseline design x = (0,0) with 10 to 100 states (Table 5) and with three and four actions
                           (Table D1); with 10 and 20 states and two actions, also the runs of the paragraph
                           'Starting policies' (only pure and uniform starting policies; started from an optimal policy)
  scen_J*_amb*            50, 200 and 400 scenarios (Table 6(a))
  levers_L*_amb*           L = 2, 4, 6 levers: single tree over all designs and enumeration (Table 6(b))

usage:  python run_bnb.py [PATTERN ...]    runs the jobs whose name contains one of the patterns (default: all).
Jobs are claimed through lock files, so several workers can run in parallel.  The full set takes about a day
on two cores; for example, 'python run_bnb.py des_nS5' takes a few seconds.
"""
import os
import sys
import time
import itertools
import warnings
import numpy as np
from common import KW, AMBS, results_dir, clean, cert_stats, claim, dump
from drccmdp import InstanceA, levers, levers_L, q0_of, CertOracle, solve_joint, solve_fixed

warnings.filterwarnings("ignore")
OUT = results_dir("bnb")


def jobs():
    J = []
    for nS in (5, 10):
        for amb in AMBS:
            J.append(("des", dict(nS=nS, amb=amb)))
    for nS in (100, 50, 30, 20, 10):
        for amb in AMBS:
            if nS == 100 and amb in ("KU", "UU"):     # Assumption 2 fails with 100 states
                continue
            J.append(("exact", dict(nS=nS, amb=amb, A=2)))
    for A in (3, 4):
        for nS in ((20, 10) if A == 3 else (10,)):
            for amb in AMBS:
                J.append(("exact", dict(nS=nS, amb=amb, A=A)))
    for Jc in (50, 200, 400):
        for amb in AMBS:
            J.append(("scen", dict(J=Jc, amb=amb)))
    for L in (6, 4, 2):
        for amb in AMBS:
            J.append(("levers", dict(L=L, amb=amb)))
    return J


def run(kind, a):
    if kind == "des":
        nS, amb = a["nS"], a["amb"]
        inst = InstanceA(nS, 100, 0, A=2)
        qb, qh = levers(inst, (20.0, 20.0))
        rows, t0 = [], time.time()
        for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
            o = CertOracle(inst, amb, q0_of(x, qb, qh, [0.4, 0.4]), theta=0.01, **KW)
            r = solve_fixed(inst, o, heuristic=True)
            rows.append(dict(x=x, y=r["y"], net=r["y"] - 0.01 * sum(x), nodes=r["nodes"], time=r["time"],
                             proven=r["proven"], pi=np.round(r["pi"], 6).tolist(), cert=cert_stats([o])))
        feas = [r for r in rows if 0.01 * sum(r["x"]) <= 0.02 + 1e-12]
        return dict(rows=rows, total_time=time.time() - t0, total_nodes=sum(r["nodes"] for r in rows),
                    best=max(feas, key=lambda r: r["net"]))
    if kind == "exact":
        nS, A, amb = a["nS"], a["A"], a["amb"]
        inst = InstanceA(nS, 100, 0, A=A)
        q0 = np.full(inst.J, 1.0 / inst.J)                        # baseline design: uniform reference
        tl = 1800 if (nS <= 30 and A == 2) else (1200 if A == 2 else 600)
        res = {}
        o = CertOracle(inst, amb, q0, theta=0.01, **KW)
        res["rand"] = clean(solve_fixed(inst, o, heuristic=True, time_limit=tl)); res["rand"]["cert"] = cert_stats([o])
        if nS <= 20 and A == 2:                                     # paragraph 'Starting policies'
            o = CertOracle(inst, amb, q0, theta=0.01, **KW)
            res["rand_plain"] = clean(solve_fixed(inst, o, heuristic=False, time_limit=tl))
            res["rand_plain"]["cert"] = cert_stats([o])
            if res["rand"]["pi"] is not None:
                o = CertOracle(inst, amb, q0, theta=0.01, **KW)
                res["rand_warm"] = clean(solve_fixed(inst, o, init=np.array(res["rand"]["pi"]), time_limit=tl))
                res["rand_warm"]["cert"] = cert_stats([o])
        return res
    if kind == "scen":
        inst = InstanceA(10, a["J"], 0, A=2)
        q0 = np.full(a["J"], 1.0 / a["J"])
        o = CertOracle(inst, a["amb"], q0, theta=0.01, **KW)
        r = clean(solve_fixed(inst, o, heuristic=True, time_limit=1800)); r["cert"] = cert_stats([o])
        return r
    if kind == "levers":
        L, amb = a["L"], a["amb"]
        inst = InstanceA(10, 100, 0, A=2)
        qb, qh = levers_L(inst, L)
        designs = [list(x) for x in itertools.product((0, 1), repeat=L)]
        kap = [0.8 / L] * L
        costs = [0.01 * sum(x) for x in designs]                   # no budget constraint
        orcs = [CertOracle(inst, amb, q0_of(x, qb, qh, kap), theta=0.01, **KW) for x in designs]
        jt = clean(solve_joint(inst, orcs, costs=costs, heuristic=True, time_limit=3600))
        jt["x"] = designs[jt["design"]]; jt["cert"] = cert_stats(orcs)
        enum, t0 = [], time.time()
        for x, c in zip(designs, costs):
            o = CertOracle(inst, amb, q0_of(x, qb, qh, kap), theta=0.01, **KW)
            r = solve_fixed(inst, o, heuristic=True, time_limit=1800)
            enum.append(dict(x=x, y=r["y"], net=r["y"] - c, nodes=r["nodes"], time=r["time"], proven=r["proven"],
                             uncert=cert_stats([o])["uncert"]))
        best = max(enum, key=lambda e: e["net"])
        return dict(joint=jt, enum=dict(total_time=time.time() - t0, total_nodes=sum(e["nodes"] for e in enum),
                                         best=best, all_proven=all(e["proven"] for e in enum),
                                         uncert=sum(e["uncert"] for e in enum), rows=enum))


def name(kind, a):
    return kind + "_" + "_".join(f"{k}{v}" for k, v in a.items())


if __name__ == "__main__":
    patterns = sys.argv[1:]
    for kind, a in jobs():
        nm = name(kind, a)
        if patterns and not any(p in nm for p in patterns):
            continue
        fn = os.path.join(OUT, nm + ".json")
        if not claim(fn):
            continue
        t = time.time()
        res = run(kind, a)
        dump(dict(kind=kind, args=a, res=res, wall=time.time() - t), fn)
        print(nm, "%.0fs" % (time.time() - t), flush=True)
