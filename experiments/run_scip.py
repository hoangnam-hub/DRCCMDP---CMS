"""SCIP benchmark of Section 4.2 (Table 4 and the paragraph 'Comparison with the mixed-integer formulation').

Runs, each with a time limit of 600 seconds per SCIP call and two runs in parallel:
  every design, 5 states, all four ambiguity sets;  every design, 10 states, W and K-K;
  design (0,0): 15 states for W and K-K, 10 states for K-U and U-U.
For every run, the starting solution is the best threshold policy, and the exact guaranteed level of the
returned policy is recomputed (feasible lower bound).  Results: results/scip/<set>_<states>_x<design>.json.
usage:  python run_scip.py [PATTERN ...]   (e.g. 'python run_scip.py KK_5')
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import BASE, DESIGNS, results_dir, dump

OUT = results_dir("scip")
TL = 600
HERE = os.path.dirname(os.path.abspath(__file__))


def stage(args, st):
    p = subprocess.run([sys.executable, os.path.join(HERE, "scip_stage.py"), json.dumps(args), st],
                       capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT"):
            return json.loads(line[6:])
    return {"error": p.stdout[-1500:] + p.stderr[-1500:]}


def jobs():
    J = []
    for amb in ("W", "KK", "KU", "UU"):
        J += [(amb, 5, x) for x in DESIGNS]
    for amb in ("W", "KK"):
        J += [(amb, 10, x) for x in DESIGNS] + [(amb, 15, [0, 0])]
    J += [(amb, 10, [0, 0]) for amb in ("KU", "UU")]
    J.sort(key=lambda j: {5: 60, 10: 400, 15: 600}[j[1]], reverse=True)
    return J


def go(job):
    amb, nS, x = job
    fn = os.path.join(OUT, "%s_%d_x%d%d.json" % (amb, nS, *x))
    if os.path.exists(fn):
        return
    a = dict(BASE, nS=nS, amb=amb, x=x, time_limit=TL)
    h = stage(a, "heur")
    t = time.time()
    r = stage(dict(a, init_f=h["f_heur"], init_y=h["y_heur"]), "solve")
    r["wall"] = time.time() - t
    if "f" in r:
        lv = stage(dict(a, f_sol=r["f"]), "level")
        r["level"] = lv.get("level")
        r["lb_obj"] = None if r["level"] is None else r["level"] - float(np.dot(BASE["cinv"], x))
    r.pop("beta", None)
    dump(dict(job=dict(amb=amb, nS=nS, x=x), **r), fn)
    print(amb, nS, x, r.get("status"), "obj", r.get("obj"), "time %.1f" % r.get("time", -1), flush=True)


if __name__ == "__main__":
    pats = sys.argv[1:]
    todo = [j for j in jobs() if not pats or any(p in "%s_%d_x%d%d" % (j[0], j[1], *j[2]) for p in pats)]
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(go, todo))
