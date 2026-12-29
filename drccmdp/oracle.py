"""Membership tests and guaranteed level (Section 2.4).

For a design x with reference mass function q0 = q0(x), a set T of scenarios belongs to A(x) when
pi_x(T) = max_{q in Q(x)} q(T) <= eps.  The guaranteed level of a reward vector v is l_x(v): sort v and
exclude the lowest scenarios as long as the excluded set belongs to A(x) (Lemma 5).
"""
import numpy as np
import cvxpy as cp
from scipy.spatial.distance import cdist

from .moments import MomentData, kk_is_singleton


class Oracle:
    """Membership tests for one ambiguity set and one design.

    amb: 'W' (Wasserstein ball D_1), 'KK' (D_2), 'KU' (D_3) or 'UU' (D_4).
    Answers are cached, since they depend only on T (and not on the policy)."""

    def __init__(self, inst, amb, q0, theta=0.01, d=1, delta0=1.5, delta1=0.5, delta2=1.5):
        self.inst, self.amb, self.q0, self.eps = inst, amb, np.asarray(q0, float), inst.eps
        self.cache = {}
        self.nsdp = 0
        if amb == "W":
            Pd = inst.dense_vector()
            self.C = cdist(Pd, Pd) ** d                  # ||p_i - p_j||_2^d
            self.budget = theta ** d
        self.singleton = False
        if amb == "KK":
            self.singleton = kk_is_singleton(inst, MomentData(inst), self.q0)
        if amb in ("KU", "UU") or (amb == "KK" and not self.singleton):
            md = MomentData(inst)
            mu, Sig = md.moments(self.q0)
            J = inst.J
            q = cp.Variable(J, nonneg=True)
            cons = [cp.sum(q) == 1]
            if amb in ("KU", "KK"):
                cons.append(md.P.T @ q == mu)
            for k, g in enumerate(md.groups):
                D = md.P[:, g] - mu[g]
                Om = sum(q[j] * np.outer(D[j], D[j]) for j in range(J))
                if amb == "KK":
                    cons.append(Om == Sig[k])
                    continue
                cons.append((delta0 if amb == "KU" else delta2) * Sig[k] - Om >> 0)
                if amb == "UU":
                    m_ = md.P[:, g].T @ q - mu[g]
                    cons.append(cp.bmat([[Sig[k], cp.reshape(m_, (len(g), 1), order="C")],
                                         [cp.reshape(m_, (1, len(g)), order="C"), np.array([[delta1]])]]) >> 0)
            self.par = cp.Parameter(J)
            self.prob = cp.Problem(cp.Maximize(self.par @ q), cons)

    def allowed(self, T):
        """True if T belongs to A(x), i.e. if the scenarios in T may miss the level."""
        T = frozenset(T)
        if len(T) == 0:
            return True
        if T in self.cache:
            return self.cache[T]
        q0, eps = self.q0, self.eps
        idx = np.array(sorted(T))
        if self.amb == "KK" and self.singleton:           # D_2(x) = {nu(x)}: pi_x(T) = q0(T)
            ok = q0[idx].sum() <= eps + 1e-12
        elif self.amb == "W":                              # continuous knapsack, Lemma 3 (greedy rule)
            if len(T) == self.inst.J:
                ok = False
            else:
                S = np.setdiff1d(np.arange(self.inst.J), idx)
                dist = self.C[np.ix_(S, idx)].min(axis=1)
                order = np.argsort(dist)
                mass, bud = q0[idx].sum(), self.budget
                for i in order:
                    if dist[i] <= 0:
                        mass += q0[S[i]]; continue
                    mv = min(q0[S[i]], bud / dist[i])
                    mass += mv; bud -= mv * dist[i]
                    if bud <= 0:
                        break
                ok = mass <= eps + 1e-12
        else:                                              # LP (K-K) or SDP (K-U, U-U), Lemma 4
            e = np.zeros(self.inst.J); e[idx] = 1.0
            self.par.value = e
            self.prob.solve(solver=cp.CLARABEL, max_iter=500, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
            self.nsdp += 1
            ok = self.prob.value <= eps + 1e-7
        self.cache[T] = ok
        return ok

    def level(self, vals):
        """Guaranteed level l_x(vals) of a vector of discounted rewards (Lemma 5)."""
        order = np.argsort(vals, kind="stable")
        k = 0
        while k < len(order) and self.allowed(order[:k + 1]):
            k += 1
        return float(vals[order[k]]) if k < len(order) else float("inf")
