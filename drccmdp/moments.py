"""Moments of the reference distribution, restricted to the random entries of p (Section 2.3)."""
import numpy as np


class MomentData:
    """Random entries of p, grouped by destination state s' (the vectors p(s')), and moment helpers.

    Entries that are constant over the scenarios are removed.  All entries are divided by a common factor,
    which maps every moment-based ambiguity set onto an equivalent set and improves the numerics."""

    def __init__(self, inst):
        P = inst.dense_vector()
        nS = inst.nS
        self.cols = np.nonzero(P.std(0) > 1e-12)[0]
        self.scale = float(P[:, self.cols].std())
        self.P = P[:, self.cols] / self.scale                       # (J, n_mu)
        sp = self.cols % nS                                          # destination state of every entry
        self.groups = [g for g in (np.nonzero(sp == s)[0] for s in range(nS)) if len(g) > 0]

    def moments(self, q):
        """Mean mu and covariance matrices Sigma(s') of the distribution with mass function q, eq. (ddu-moments)."""
        mu = q @ self.P
        Sig = []
        for g in self.groups:
            D = self.P[:, g] - mu[g]
            Sig.append((D * q[:, None]).T @ D)
        return mu, Sig

    def outer(self, j, mu):
        """Matrices Delta_j(s') = (p_j(s') - mu(s'))(p_j(s') - mu(s'))^T."""
        return [np.outer(self.P[j, g] - mu[g], self.P[j, g] - mu[g]) for g in self.groups]

    def kk_matrix(self, q0):
        """Coefficient matrix of the linear equations that define Q(x) for D_2(x) (last part of Lemma 4)."""
        mu, _ = self.moments(q0)
        rows = [np.ones(self.P.shape[0])] + [self.P[:, c] for c in range(self.P.shape[1])]
        for g in self.groups:
            D = self.P[:, g] - mu[g]
            for a in range(len(g)):
                for b in range(a, len(g)):
                    rows.append(D[:, a] * D[:, b])
        return np.array(rows)


def kk_is_singleton(inst, md, q0):
    """True if the moment equations of D_2(x) have rank J, so that D_2(x) = {nu(x)} (Lemma 4)."""
    return np.linalg.matrix_rank(md.kk_matrix(q0)) == inst.J
