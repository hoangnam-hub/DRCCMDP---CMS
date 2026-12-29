"""Mixed-integer benchmark of Appendix B, solved with SCIP for a fixed design (Section 4.2).

Occupation measures are written rho_j(s, repair) = f(s) M_j(s), rho_j(s, no repair) = (1 - f(s)) M_j(s), with
bounds on the state frequencies M_j(s); binary variables beta_j indicate the scenarios under which the policy
reaches the level y (constraint (Phi-2)); the chance constraint is written with the dual problems of Lemma 4 (and
of the transport problem for the Wasserstein set).  For K-U and U-U, the semidefinite constraints are replaced by
eigenvector cuts, added iteratively (Appendix B).

In the experiments of Section 4.2, SCIP receives
  * the exact bounds of all_bounds(): for every scenario, the smallest and largest discounted reward and state
    frequencies over all stationary policies (each an MDP solved by value iteration), which give the big-M
    constants yhi - Vlo_j of (Phi-2) and the bounds on M_j(s);
  * a starting solution: the best threshold policy (repair if and only if the state is at least k) and its level.
Two-action instances only.
"""
import time
import numpy as np
from pyscipopt import Model, quicksum

from .instance import q0_of
from .moments import MomentData
from .verify import worst_case_prob


def frob(Z, A):
    """Frobenius product of a symmetric variable matrix (dict (a,b)->var, a<=b) and numeric A."""
    n = A.shape[0]
    return quicksum((1.0 if a == b else 2.0) * A[a, b] * Z[a, b] for a in range(n) for b in range(a, n))


def sym_vars(m, name, n, lb=None):
    Z = {}
    for a in range(n):
        for b in range(a, n):
            Z[a, b] = m.addVar(f"{name}_{a}_{b}", lb=(lb if (lb is not None and a == b) else None))
    return Z


def sym_value(m, Z, n):
    A = np.zeros((n, n))
    for (a, b), v in Z.items():
        A[a, b] = A[b, a] = m.getVal(v)
    return A


def build_and_solve(inst, amb, design, kappa, cinv, x, theta=0.01, d=1, delta0=1.5, delta1=0.5, delta2=1.5,
                    time_limit=600, verbose=False, max_cp_iter=200, psd_tol=1e-7, bounds=None, init_f=None,
                    init_y=None):
    """Solve the benchmark formulation of Appendix B for the fixed design x with SCIP.

    design = (qbar, qhat) and kappa, cinv define the reference distribution and the cost of x.
    bounds: None for the frequency bounds of Appendix B (Instance.M_bounds) and min R <= V_j <= max R, or the
    exact bounds (Vlo, Vhi, Mlo, Mhi) of all_bounds(), which the experiments of Section 4.2 use.
    The environment variable SCIP_SEED, if set, shifts SCIP's random seed (used to repeat runs that failed).
    init_f, init_y: starting solution (policy f[s] = probability of repair, and its level)."""
    t0 = time.time()
    qbar, qhat = design
    J, nS, alpha, eps = inst.J, inst.nS, inst.alpha, inst.eps
    R = inst.R
    if bounds is None:                       # bounds of Appendix B
        Vlo = np.full(J, R.min()); Vhi = np.full(J, R.max())
        MB = [inst.M_bounds(j) for j in range(J)]
    else:                                    # exact bounds (all_bounds)
        Vlo, Vhi, Mlo_, Mhi_ = bounds
        MB = [(Mlo_[j], Mhi_[j]) for j in range(J)]
    ylo, yhi = float(Vlo.min()), float(Vhi.max())
    m = Model()
    if not verbose:
        m.hideOutput()
    m.setParam("limits/time", time_limit)
    m.setParam("numerics/feastol", 1e-7)
    import os as _os
    if int(_os.environ.get("SCIP_SEED", "0")):
        m.setParam("randomization/randomseedshift", int(_os.environ["SCIP_SEED"]))

    # ---- policy and occupation measures: rho_j(s, a) = f(s, a) M_j(s) ------------------------
    f = [m.addVar(f"f_{s}", lb=0, ub=1) for s in range(nS)]
    y = m.addVar("y", lb=ylo, ub=yhi)
    beta = [m.addVar(f"b_{j}", vtype="B") for j in range(J)]
    Vj = []
    Mvars, rvars = [], []
    for j in range(J):
        Ml, Mu = MB[j]
        M = [m.addVar(f"M_{j}_{s}", lb=Ml[s], ub=Mu[s]) for s in range(nS)]
        r = [m.addVar(f"r_{j}_{s}", lb=0, ub=Mu[s]) for s in range(nS)]
        Mvars.append(M); rvars.append(r)
        for s in range(nS):
            m.addCons(r[s] == f[s] * M[s])                         # rho_j(s,repair) = f(s) M_j(s)
        T = inst.transitions(j)
        inflow = {s: [] for s in range(nS)}
        for (s, a), lst in T.items():
            rho = r[s] if a == 0 else (M[s] - r[s])
            for sp, pr in lst:
                inflow[sp].append(pr * rho)
        for sp in range(nS):
            m.addCons(M[sp] - alpha * quicksum(inflow[sp]) == (1 - alpha) * inst.gamma[sp])
        V = quicksum(R[s, 0] * r[s] + R[s, 1] * (M[s] - r[s]) for s in range(nS))
        Vj.append(V)
        m.addCons(y - V <= (yhi - Vlo[j]) * (1 - beta[j]))   # (Phi-2): beta_j = 1  =>  V_j >= y

    cost = float(np.dot(cinv, x))
    m.setObjective(y - cost, "maximize")
    q0 = q0_of(x, qbar, qhat, kappa)

    psd_mats = []   # (dict, n) for cutting planes
    if amb == "W":
        Pd = inst.dense_vector()
        C = np.linalg.norm(Pd[:, None, :] - Pd[None, :, :], axis=2) ** d
        v = [m.addVar(f"v_{i}", lb=-1, ub=0) for i in range(J)]          # multipliers of the transport problem
        h = m.addVar("h", lb=0)
        for i in range(J):
            for j in range(J):
                m.addCons(beta[j] + v[i] + C[i, j] * h >= 0)
        m.addCons(-quicksum(q0[i] * v[i] for i in range(J)) - theta ** d * h >= 1 - eps)
    else:
        md = MomentData(inst)
        G = md.groups
        v = m.addVar("v", lb=None)
        Z = [sym_vars(m, f"z{k}", len(g), lb=(0 if amb != "KK" else None)) for k, g in enumerate(G)]
        if amb in ("KU", "UU"):
            psd_mats += [(Zk, len(g)) for Zk, g in zip(Z, G)]
        if amb == "UU":
            Q = [sym_vars(m, f"Q{k}", len(g) + 1, lb=0) for k, g in enumerate(G)]
            psd_mats += [(Qk, len(g) + 1) for Qk, g in zip(Q, G)]
        if amb != "UU":
            w = [m.addVar(f"w_{c}", lb=None) for c in range(len(md.cols))]
        scale = {"KK": 1.0, "KU": delta0, "UU": delta2}[amb]

        mu, Sig = md.moments(q0)
        lhs = -v - scale * quicksum(frob(Z[k], Sig[k]) for k in range(len(G)))
        if amb != "UU":
            lhs = lhs - quicksum(w[c] * mu[c] for c in range(len(mu)))
        m.addCons(lhs >= 1 - eps)
        for j in range(J):
            Oj = md.outer(j, mu)
            e = beta[j] + v + quicksum(frob(Z[k], Oj[k]) for k in range(len(G)))
            if amb != "UU":
                e = e + quicksum(w[c] * md.P[j, c] for c in range(len(mu)))
            else:
                for k, g in enumerate(G):
                    Nj = np.zeros((len(g) + 1, len(g) + 1))
                    Nj[:-1, :-1] = Sig[k]; Nj[:-1, -1] = Nj[-1, :-1] = md.P[j, g] - mu[g]; Nj[-1, -1] = delta1
                    e = e - frob(Q[k], Nj)
            m.addCons(e >= 0)

    for fs in f:
        m.chgVarBranchPriority(fs, 10)
    if init_f is not None:                    # starting solution: policy, frequencies, indicators, y
        init_f = np.asarray(init_f, float)
        Vh = inst.values(init_f)
        ps = m.createPartialSol()
        for fs, val in zip(f, init_f):
            m.setSolVal(ps, fs, float(val))
        for j in range(J):
            Mj = inst.freq(init_f, j)
            for s in range(nS):
                m.setSolVal(ps, Mvars[j][s], float(Mj[s]))
                m.setSolVal(ps, rvars[j][s], float(init_f[s] * Mj[s]))
        if init_y is not None:
            m.setSolVal(ps, y, float(init_y))
            for j in range(J):
                m.setSolVal(ps, beta[j], float(Vh[j] >= init_y - 1e-9))
        m.addSol(ps)

    # ---- solve; semidefinite constraints (K-U, U-U) by eigenvector cuts (Appendix B) -------------
    it, hist, nodes_total = 0, [], 0
    while True:
        m.optimize()
        nodes_total += m.getNTotalNodes()
        status = m.getStatus()
        if m.getNSols() == 0:
            return dict(status=status, time=time.time() - t0, iters=it)
        it += 1
        hist.append(m.getObjVal())
        viol = []
        for (Zk, n) in psd_mats:
            A = sym_value(m, Zk, n)
            lam, U = np.linalg.eigh(A)
            if lam[0] < -psd_tol * max(1.0, np.abs(A).max()):
                viol.append((Zk, n, U[:, 0]))
        if not viol or it >= max_cp_iter or time.time() - t0 > time_limit:
            break
        m.freeTransform()
        for (Zk, n, e) in viol:
            m.addCons(quicksum((1.0 if a == b else 2.0) * e[a] * e[b] * Zk[a, b] for a in range(n) for b in range(a, n)) >= 0)
        m.setParam("limits/time", max(1.0, time_limit - (time.time() - t0)))

    fval = np.array([m.getVal(fs) for fs in f])
    xval = np.asarray(x)
    out = dict(status=status, obj=m.getObjVal(), y=m.getVal(y), f=fval, x=xval,
               beta=np.array([round(m.getVal(b)) for b in beta]), time=time.time() - t0,
               gap=m.getGap(), iters=it, cp_feasible=(len(viol) == 0), hist=hist,
               nvars=m.getNVars(), ncons=m.getNConss(), nodes=nodes_total)
    return out


# ------------------------------------------------------------------ exact bounds
def mdp_value(inst, j, r, maximize=True, tol=1e-12):
    """(1-alpha) gamma^T v* for rewards r[s,a] (normalized optimal value)."""
    nS, a_ = inst.nS, inst.alpha
    T = inst.transitions(j)
    succ = [[T[(s, a)] for a in (0, 1)] for s in range(nS)]
    # sparse Bellman operator
    v = np.zeros(nS)
    for _ in range(5000):
        Qv = np.empty((nS, 2))
        for s in range(nS):
            for a in (0, 1):
                Qv[s, a] = r[s, a] + a_ * sum(pr * v[sp] for sp, pr in succ[s][a])
        vn = Qv.max(1) if maximize else Qv.min(1)
        if np.abs(vn - v).max() < tol:
            v = vn; break
        v = vn
    return (1 - a_) * inst.gamma @ v


def all_bounds(inst):
    J, nS = inst.J, inst.nS
    Vlo, Vhi = np.zeros(J), np.zeros(J)
    Mlo, Mhi = np.zeros((J, nS)), np.zeros((J, nS))
    for j in range(J):
        Vlo[j] = mdp_value(inst, j, inst.R, maximize=False)
        Vhi[j] = mdp_value(inst, j, inst.R, maximize=True)
        for s in range(nS):
            e = np.zeros((nS, 2)); e[s, :] = 1.0
            Mlo[j, s] = mdp_value(inst, j, e, maximize=False)
            Mhi[j, s] = mdp_value(inst, j, e, maximize=True)
    return Vlo, Vhi, Mlo, Mhi


# ------------------------------------------------------- starting solution: best threshold policy
def y_star(inst, amb, q0, f, **kw):
    V = inst.values(f)
    vals = np.sort(np.unique(V))
    lo, hi = 0, len(vals) - 1          # largest threshold with worst-case prob >= 1-eps
    best = vals[0]
    while lo <= hi:
        mid = (lo + hi) // 2
        ind = (V >= vals[mid] - 1e-9).astype(float)
        if worst_case_prob(inst, amb, q0, ind, **kw) >= 1 - inst.eps - 1e-9:
            best = vals[mid]; lo = mid + 1
        else:
            hi = mid - 1
    return best


def best_threshold(inst, amb, q0, **kw):
    best = (-np.inf, None)
    for k in range(inst.nS + 1):
        f = (np.arange(inst.nS) >= k).astype(float)
        f[0] = 0.0 if k > 0 else 1.0
        yv = y_star(inst, amb, q0, f, **kw)
        if yv > best[0]:
            best = (yv, f)
    return best
