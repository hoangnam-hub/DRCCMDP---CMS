"""Independent check of a solution: the worst-case probability inf_{F in D(x)} P(V_alpha(f, p) >= y) is
recomputed from its primal definition (an LP or an SDP in q), without the dual problems of Lemma 4."""
import numpy as np
import cvxpy as cp
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from .moments import MomentData, kk_is_singleton


def worst_case_prob(inst, amb, q0, ind, theta=0.01, d=1, delta0=1.5, delta1=0.5, delta2=1.5):
    """min_{q in Q(x)} sum_j q_j ind_j, where ind_j = 1 if the policy reaches the level under p_j."""
    J = inst.J
    if amb == "W":                                   # transport plans omega with cost at most theta^d
        Pd = inst.dense_vector()
        C = np.linalg.norm(Pd[:, None, :] - Pd[None, :, :], axis=2) ** d
        c = np.tile(ind, J)
        Aeq = lil_matrix((J, J * J))
        for i in range(J):
            Aeq[i, i * J:(i + 1) * J] = 1.0
        res = linprog(c, A_ub=C.reshape(1, -1), b_ub=[theta ** d], A_eq=Aeq.tocsr(), b_eq=q0,
                      bounds=(0, None), method="highs")
        return res.fun
    md = MomentData(inst)
    mu, Sig = md.moments(q0)
    if amb == "KK" and kk_is_singleton(inst, md, q0):
        return float(q0 @ ind)
    q = cp.Variable(J, nonneg=True)
    cons = [cp.sum(q) == 1]
    Pm = md.P
    if amb in ("KK", "KU"):
        cons.append(Pm.T @ q == mu)
    for k, g in enumerate(md.groups):
        D = Pm[:, g] - mu[g]
        Om = sum(q[j] * np.outer(D[j], D[j]) for j in range(J))
        if amb == "KK":
            cons.append(Om == Sig[k])
        elif amb == "KU":
            cons.append(delta0 * Sig[k] - Om >> 0)
        else:
            cons.append(delta2 * Sig[k] - Om >> 0)
            m_ = Pm[:, g].T @ q - mu[g]
            N = cp.bmat([[Sig[k], cp.reshape(m_, (len(g), 1), order="C")],
                         [cp.reshape(m_, (1, len(g)), order="C"), np.array([[delta1]])]])
            cons.append(N >> 0)
    prob = cp.Problem(cp.Minimize(ind @ q), cons)
    prob.solve(solver=cp.CLARABEL)
    return prob.value
