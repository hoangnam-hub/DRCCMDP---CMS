"""Rank of the moment equations of D_2(x) (Lemma 4; Sections 4.1-4.2 and Appendix C).

For every K-K instance of the experiments, prints whether the equations have rank J, i.e. D_2(x) = {nu(x)}, and the
smallest singular value of their coefficient matrix relative to the largest one (margin of the numerical rank test).
Result: results/rank_check.json."""
import os
import numpy as np
from common import BASE, DESIGNS, RESULTS, dump
from drccmdp import Instance, InstanceA, levers, levers_L, q0_of, all_designs
from drccmdp.moments import MomentData
from out_of_sample import split_indices


def info(inst, q0):
    A = MomentData(inst).kk_matrix(q0)
    sv = np.linalg.svd(A, compute_uv=False)
    rank = int(np.linalg.matrix_rank(A))
    return dict(J=inst.J, rows=A.shape[0], rank=rank, singleton=rank == inst.J,
                rel_smallest_sv=float(sv[inst.J - 1] / sv[0]) if A.shape[0] >= inst.J else 0.0)


if __name__ == "__main__":
    out = {}
    for nS in (5, 10, 15):                                     # two-lever instances, every design
        inst = Instance(nS, 100, BASE["seed"]); qb, qh = levers(inst, BASE["iota"])
        out["designs_nS%d" % nS] = [info(inst, q0_of(x, qb, qh, BASE["kappa"])) for x in DESIGNS]
    for nS in (20, 25, 30, 50, 100):                           # baseline design
        out["baseline_nS%d" % nS] = [info(InstanceA(nS, 100, 0, A=2), np.full(100, 0.01))]
    for Jc in (50, 200, 400):
        out["baseline_J%d" % Jc] = [info(Instance(10, Jc, BASE["seed"]), np.full(Jc, 1.0 / Jc))]
    inst = Instance(10, 100, BASE["seed"])
    for L in (4, 6):
        qb, qh = levers_L(inst, L)
        out["levers_L%d" % L] = [info(inst, q0_of(x, qb, qh, [0.8 / L] * L)) for x in all_designs(L)]
    full = Instance(10, 100, BASE["seed"])
    for kind in ("split", "indep"):
        rows = []
        for k in range(1, 51):
            tr = full.subset(np.array(split_indices(k))) if kind == "split" else Instance(10, 80, 1000 + k)
            qb, qh = levers(tr, BASE["iota"])
            rows += [info(tr, q0_of(x, qb, qh, BASE["kappa"])) for x in DESIGNS]
        out["training_" + kind] = rows
    for k, rows in out.items():
        sing = [r for r in rows if r["singleton"]]
        print("%-20s singleton for %3d of %3d designs%s" % (k, len(sing), len(rows),
              "" if not sing else "; smallest relative singular value %.2e" % min(r["rel_smallest_sv"] for r in sing)))
    allsing = [r["rel_smallest_sv"] for rows in out.values() for r in rows if r["singleton"]]
    print("smallest relative singular value over all singleton instances: %.2e" % min(allsing))
    dump(out, os.path.join(RESULTS, "rank_check.json"))
