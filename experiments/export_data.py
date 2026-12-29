"""Writes the scenario matrices of all instances of Section 4 and the appendices to the folder data/.
usage:  python export_data.py"""
import os
import numpy as np
from common import ROOT, BASE
from drccmdp import InstanceA, rewards_table
from out_of_sample import split_indices

DATA = os.path.join(ROOT, "data")
# (states, scenarios) of the instances generated with seed 0
INSTANCES = [(5, 100), (10, 100), (15, 100), (20, 100), (25, 100), (30, 100), (50, 100), (100, 100),
             (10, 50), (10, 200), (10, 400)]
HEAD = "scenario,state,repair_success,ageing,maintenance_stay,overhaul_success"
# Numbers are written with repr(), the shortest decimal form that reads back as exactly the same float.


def rows(inst, first_col=None):
    out = []
    for j in range(inst.J):
        for s in range(inst.nS):
            vals = (j + 1, s + 1, inst.q1[j, s], inst.q2[j, s], inst.q3[j, s], inst.q4[j, s])
            line = ",".join(repr(float(v)) if k > 1 else str(v) for k, v in enumerate(vals))
            out.append(line if first_col is None else "%d,%s" % (first_col, line))
    return out


def write(name, header, lines):
    with open(os.path.join(DATA, name), "w") as f:
        f.write(header + "\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    for nS, J in INSTANCES:
        write("scenarios_N%d_J%d.csv" % (nS, J), HEAD, rows(InstanceA(nS, J, BASE["seed"], A=4)))
        write("rewards_N%d.csv" % nS, "state,R_repair,R_no_repair,R_maintenance,R_overhaul",
              ["%d,%s" % (s + 1, ",".join(repr(round(float(v), 10)) for v in r)) for s, r in enumerate(rewards_table(nS))])
    write("training_splits.csv", "split,scenario",
          ["%d,%d" % (k, j + 1) for k in range(1, 51) for j in split_indices(k)])
    lines = []
    for r in range(1, 51):
        lines += rows(InstanceA(BASE["nS"], 80, 1000 + r, A=4), first_col=r)
    write("training_independent.csv", "set," + HEAD, lines)
    print("written to", DATA)
