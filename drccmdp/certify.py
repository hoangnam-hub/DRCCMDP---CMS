"""Certified membership tests (Section 3.3 and Appendix C).

The decision of a membership test is the one of oracle.Oracle (solver value <= eps + 1e-7).  It is then
certified independently of the accuracy of the solver:

  * T in A(x):      a dual feasible solution of Lemma 4 whose objective value is at least 1 - eps, i.e. an
                    upper bound of at most eps on pi_x(T) (weak duality).  It is built from the solver's dual
                    matrices, projected onto the PSD cone (for K-K they are free), an LP choice of the mean
                    multiplier w, and the normalization multiplier v recomputed so that every dual constraint
                    holds.  For U-U, the mean constraint is bounded by the Cauchy-Schwarz inequality with
                    vectors r(s') (Appendix C).
  * T not in A(x):  a feasible mass function q with q(T) > eps, obtained by projecting the solver's primal
                    solution onto the affine constraints and mixing it with the Slater point q0(x) (Lemma 1).

Wasserstein tests (Lemma 3) and K-K tests with D_2(x) = {nu(x)} are exact up to round-off; their margin
|value - eps| is recorded.  Every test gets a status: 'cert', 'tie' (|value - eps| <= 1e-12, an exact tie,
answered as T in A(x)) or 'uncert'.  The log entries are (status, decision, margin)."""
import numpy as np
import cvxpy as cp
from scipy.optimize import linprog
from .oracle import Oracle
from .moments import MomentData

TIE = 1e-12


def psd_part(Z):
    Z = 0.5 * (Z + Z.T)
    lam, U = np.linalg.eigh(Z)
    return (U * np.maximum(lam, 0.0)) @ U.T


def lam_min(A):
    return float(np.linalg.eigvalsh(0.5 * (A + A.T))[0])


class CertOracle(Oracle):
    def __init__(self, inst, amb, q0, **kw):
        super().__init__(inst, amb, q0, **kw)
        self.log = []          # (status, decision, margin)
        self.kw = kw
        if hasattr(self, "prob"):
            self.md = MomentData(inst)
            self.mu, self.Sig = self.md.moments(q0)
            self.D = [self.md.P[:, g] - self.mu[g] for g in self.md.groups]
            self.q = self.prob.variables()[0]

    # ---------------- certificates ----------------
    def _cvals(self, Z):
        """c_j = sum_k D_jk^T Z_k D_jk."""
        return sum(np.einsum("ja,ab,jb->j", Dk, Zk, Dk) for Dk, Zk in zip(self.D, Z))

    def _dual_bound(self, e):
        amb, cons = self.amb, self.prob.constraints
        J = self.inst.J
        if amb in ("KU", "KK"):
            Zraw = [c.dual_value for c in cons[2:]]
            if any(z is None for z in Zraw):
                return np.inf
            fac = self.kw.get("delta0", 1.5) if amb == "KU" else 1.0
            Dall = self.md.P - self.mu
            n = Dall.shape[1]
            best = np.inf
            for sgn in (1.0, -1.0):     # the sign convention of the solver's duals does not matter: both are tried
                Zs = [sgn * np.atleast_2d(z) for z in Zraw]
                Z = [psd_part(z) for z in Zs] if amb == "KU" else [0.5 * (z + z.T) for z in Zs]
                c = self._cvals(Z)
                const = fac * sum(float(np.sum(Zk * Sk)) for Zk, Sk in zip(Z, self.Sig))
                # min_w max_j (e_j - c_j - w^T (p_j - mu)): LP in (t, w), then exact recomputation of the max
                res = linprog(np.r_[1.0, np.zeros(n)], A_ub=np.c_[-np.ones(J), -Dall], b_ub=-(e - c),
                              bounds=[(None, None)] * (n + 1), method="highs")
                cands = [np.zeros(n)] + ([res.x[1:]] if res.status == 0 else [])
                best = min(best, min(float(np.max(e - c - Dall @ w)) + const for w in cands))
            return best
        # UU: cons = [sum q = 1, (Zcon_k, Ncon_k) for each group]
        Zraw = [cons[1 + 2 * k].dual_value for k in range(len(self.D))]
        Qraw = [cons[2 + 2 * k].dual_value for k in range(len(self.D))]
        if any(z is None for z in Zraw):
            return np.inf
        d1, d2 = self.kw.get("delta1", 0.5), self.kw.get("delta2", 1.5)
        best = np.inf
        for sgn in (1.0, -1.0):
            Z = [psd_part(sgn * np.atleast_2d(z)) for z in Zraw]
            c = self._cvals(Z)
            const = d2 * sum(float(np.sum(Zk * Sk)) for Zk, Sk in zip(Z, self.Sig))
            best = min(best, self._uu_r(e, c, const, Qraw, d1))
        return best

    def _uu_r(self, e, c, const, Qraw, d1):
        best = np.inf
        rs = [[np.zeros(len(g)) for g in self.md.groups]]
        if all(Qk is not None for Qk in Qraw):
            u = [np.atleast_2d(Qk)[:-1, -1] for Qk in Qraw]
            rs += [[-2 * uk for uk in u], [2 * uk for uk in u]]
        for r in rs:
            lin = sum(Dk @ rk for Dk, rk in zip(self.D, r))
            soc = sum(np.sqrt(max(d1 * float(rk @ Sk @ rk), 0.0)) for rk, Sk in zip(r, self.Sig))
            best = min(best, float(np.max(e - c - lin)) + const + soc)
        return best

    def _primal_cert(self, e):
        """Feasible q with q(T) > eps (projection on the affine constraints + mixing with q0)."""
        amb, J = self.amb, self.inst.J
        qs = self.q.value
        if qs is None:
            return False
        rows, b = [np.ones(J)], [1.0]
        if amb in ("KU", "KK"):
            rows += list(self.md.P.T); b += list(self.mu)
        if amb == "KK":
            for Dk, Sk in zip(self.D, self.Sig):
                for a_ in range(Dk.shape[1]):
                    for b_ in range(a_, Dk.shape[1]):
                        rows.append(Dk[:, a_] * Dk[:, b_]); b.append(Sk[a_, b_])
        A, b = np.array(rows), np.array(b)
        delta = np.linalg.lstsq(A, b - A @ qs, rcond=None)[0]
        qc = qs + delta
        d0, d1, d2 = self.kw.get("delta0", 1.5), self.kw.get("delta1", 0.5), self.kw.get("delta2", 1.5)
        for lam in (0.0, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.4):
            ql = (1 - lam) * qc + lam * self.q0
            if ql.min() < 0 or float(e @ ql) <= self.eps + TIE:
                continue
            if np.abs(A @ ql - b).max() > 1e-10:
                continue
            ok = True
            if amb in ("KU", "UU"):
                fac = d0 if amb == "KU" else d2
                for Dk, Sk in zip(self.D, self.Sig):
                    Om = (Dk * ql[:, None]).T @ Dk
                    if lam_min(fac * Sk - Om) < 1e-12 * max(1.0, np.abs(Sk).max()):
                        ok = False; break
                if ok and amb == "UU":
                    for k, g in enumerate(self.md.groups):
                        m = self.md.P[:, g].T @ ql - self.mu[g]
                        N = np.block([[self.Sig[k], m[:, None]], [m[None, :], np.array([[d1]])]])
                        if lam_min(N) < 1e-12 * max(1.0, np.abs(N).max()):
                            ok = False; break
            if ok:
                return True
        return False

    # ---------------- membership test ----------------
    def allowed(self, T):
        T = frozenset(T)
        if len(T) == 0:
            return True
        if T in self.cache:
            return self.cache[T]
        ok = super().allowed(T)            # decision of the uncertified oracle
        idx = np.array(sorted(T))
        if self.amb == "W" or (self.amb == "KK" and self.singleton):
            if self.amb == "W":
                if len(T) == self.inst.J:
                    val = 1.0
                else:
                    S = np.setdiff1d(np.arange(self.inst.J), idx)
                    dist = self.C[np.ix_(S, idx)].min(axis=1); order = np.argsort(dist)
                    val, bud = self.q0[idx].sum(), self.budget
                    for i in order:
                        if dist[i] <= 0:
                            val += self.q0[S[i]]; continue
                        mv = min(self.q0[S[i]], bud / dist[i]); val += mv; bud -= mv * dist[i]
                        if bud <= 0: break
            else:
                val = self.q0[idx].sum()
            margin = abs(val - self.eps)
            status = "tie" if margin <= TIE else "cert"
        else:
            e = np.zeros(self.inst.J); e[idx] = 1.0
            val = self.prob.value
            if ok:
                ub = self._dual_bound(e)
                status = "cert" if ub <= self.eps + TIE else "uncert"
                margin = self.eps - ub
            else:
                status = "cert" if self._primal_cert(e) else "uncert"
                margin = (val - self.eps) if val is not None else np.nan
        self.log.append((status, bool(ok), float(margin)))
        return ok
