"""Machine replacement instances of Section 4 and the design-dependent reference distributions.

States s = 0, ..., nS-1 (state s+1 in the paper; state 0 is a new machine).  Actions: 0 = repair,
1 = do not repair, and, for the instances of Appendix D, 2 = preventive maintenance and 3 = overhaul.
A scenario p_j is stored through the random success and ageing probabilities of every state.
"""
import itertools
import numpy as np


def rewards(nS):
    """Expected profit R(s, a) = L(s, a) - K - mu_Z(s, a) of Table 1 (same linear pattern for every nS)."""
    K = 10.0
    t = np.arange(nS) / (nS - 1)
    muZ_rep = 10.0 + 0.9 * t
    muZ_no = np.zeros(nS); muZ_no[-1] = 5.0
    L_rep = np.full(nS, 30.0)
    L_no = 30.0 - 0.9 * t
    return np.stack([L_rep - K - muZ_rep, L_no - K - muZ_no], axis=1)      # shape (nS, 2)


class Instance:
    """Two-action machine replacement problem with J scenarios (Section 4.1).

    q1[j, s]: probability that a repair in state s returns the machine to state 0 (uniform on [0.7, 1]);
    q2[j, s]: probability that the machine ages by one state when it is not repaired (uniform on [0.7, 1])."""

    def __init__(self, nS=10, J=100, seed=0, alpha=0.85, eps=0.1):
        rng = np.random.default_rng(seed)
        self.nS, self.J, self.alpha, self.eps = nS, J, alpha, eps
        self.R = rewards(nS)
        self.gamma = np.full(nS, 1.0 / nS)
        self.q1 = rng.uniform(0.7, 1.0, size=(J, nS)); self.q1[:, 0] = 1.0
        self.q2 = rng.uniform(0.7, 1.0, size=(J, nS)); self.q2[:, -1] = 0.0

    def subset(self, idx):
        """Instance restricted to the scenarios idx (training sets of Section 4.3)."""
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        new.q1, new.q2 = self.q1[idx], self.q2[idx]
        new.J = len(idx)
        return new

    def transitions(self, j):
        """Dictionary (s, a) -> list of (s', p_j(s, a, s'))."""
        nS, q1, q2 = self.nS, self.q1[j], self.q2[j]
        out = {}
        for s in range(nS):
            out[(s, 0)] = [(0, 1.0)] if s == 0 else [(0, q1[s]), (s, 1.0 - q1[s])]
            out[(s, 1)] = [(s, 1.0)] if s == nS - 1 else [(s + 1, q2[s]), (s, 1.0 - q2[s])]
        return out

    def n_actions(self):
        return 2

    def dense_vector(self):
        """Matrix (J, nS * A * nS) of all transition probabilities p_j(s, a, s')."""
        nS, A = self.nS, self.n_actions()
        P = np.zeros((self.J, nS, A, nS))
        for j in range(self.J):
            for (s, a), lst in self.transitions(j).items():
                for sp, pr in lst:
                    P[j, s, a, sp] += pr
        return P.reshape(self.J, -1)

    # ---- two-action helpers (f[s] = probability of repairing in state s) ----------------------------------
    def _chain(self, f, j):
        nS = self.nS
        Pf = np.zeros((nS, nS))
        for (s, a), lst in self.transitions(j).items():
            w = f[s] if a == 0 else 1.0 - f[s]
            for sp, pr in lst:
                Pf[s, sp] += w * pr
        return Pf

    def freq(self, f, j):
        """State frequencies M_j(s) of the two-action policy f under p_j."""
        Pf = self._chain(f, j)
        return (1 - self.alpha) * np.linalg.solve((np.eye(self.nS) - self.alpha * Pf).T, self.gamma)

    def value(self, f, j):
        """Normalized expected discounted reward V_alpha(f, p_j), equation (1)."""
        rf = f * self.R[:, 0] + (1 - f) * self.R[:, 1]
        return float(self.freq(f, j) @ rf)

    def values(self, f):
        return np.array([self.value(f, j) for j in range(self.J)])

    def M_bounds(self, j):
        """Bounds M^l_j(s) <= M_j(s) <= 1 - sum_{s'' != s} M^l_j(s'') of Appendix B."""
        nS = self.nS
        Pmin = np.zeros((nS, nS))
        T = self.transitions(j)
        for s in range(nS):
            row = {0: np.zeros(nS), 1: np.zeros(nS)}
            for a in (0, 1):
                for sp, pr in T[(s, a)]:
                    row[a][sp] += pr
            Pmin[s] = np.minimum(row[0], row[1])
        Ml = (1 - self.alpha) * np.linalg.solve((np.eye(nS) - self.alpha * Pmin).T, self.gamma)
        return Ml, 1.0 - (Ml.sum() - Ml)


class InstanceA(Instance):
    """Machine replacement with A in {2, 3, 4} actions (Appendix D): 0 repair, 1 do not repair,
    2 preventive maintenance (the machine stays in its state with probability q3, otherwise it ages by one
    state), 3 overhaul (the machine moves back two states with probability q4, otherwise it stays).
    Maintenance and overhaul earn the reward of 'do not repair' minus 0.5 and 2.  For A = 2 the instance
    coincides with Instance (same random draws)."""

    C_MAINT, C_OVER = 0.5, 2.0

    def __init__(self, nS=10, J=100, seed=0, A=2, alpha=0.85, eps=0.1):
        super().__init__(nS, J, seed, alpha, eps)
        self.A = A
        rng = np.random.default_rng(10_000 + seed)
        self.q3 = rng.uniform(0.7, 1.0, size=(J, nS)); self.q3[:, -1] = 1.0
        self.q4 = rng.uniform(0.7, 1.0, size=(J, nS)); self.q4[:, 0] = 1.0
        R2 = rewards(nS)
        cols = [R2[:, 0], R2[:, 1]]
        if A >= 3:
            cols.append(R2[:, 1] - self.C_MAINT)
        if A >= 4:
            cols.append(R2[:, 1] - self.C_OVER)
        self.RA = np.stack(cols, axis=1)

    def n_actions(self):
        return self.A

    def subset(self, idx):
        new = super().subset(idx)
        new.q3, new.q4 = self.q3[idx], self.q4[idx]
        return new

    def transitions(self, j):
        out = super().transitions(j)
        nS = self.nS
        for s in range(nS):
            if self.A >= 3:
                q = self.q3[j, s]
                out[(s, 2)] = [(s, 1.0)] if s == nS - 1 else [(s, q), (s + 1, 1.0 - q)]
            if self.A >= 4:
                q = self.q4[j, s]
                t = max(s - 2, 0)
                out[(s, 3)] = [(t, 1.0)] if s == 0 else [(t, q), (s, 1.0 - q)]
        return out


# ---------------------------------------------------------------------------------------------- design levers
def _tilt(qbar, psi, iota):
    w = qbar * np.exp(iota * (psi - psi.max()))
    return w / w.sum()


def levers(inst, iota=(20.0, 20.0)):
    """Baseline distribution (uniform) and lever-specific distributions of the two levers of Section 4.1,
    obtained by exponential tilting, equation (ddu-tilting): lever 1 (premium repair) favours scenarios with
    a high average repair success probability, lever 2 (condition monitoring) scenarios with a low average
    ageing probability."""
    qbar = np.full(inst.J, 1.0 / inst.J)
    psi1 = inst.q1[:, 1:].mean(axis=1)
    psi2 = -inst.q2[:, :-1].mean(axis=1)
    return qbar, np.array([_tilt(qbar, psi, io) for io, psi in zip(iota, (psi1, psi2))])


def levers_L(inst, L, iota=20.0):
    """L <= 6 levers of the scalability study (Table 6(b)): the two levers above, then levers that favour more
    successful repairs or slower ageing in the second or in the first half of the states."""
    q1, q2, h = inst.q1, inst.q2, inst.nS // 2
    psis = [q1[:, 1:].mean(1), -q2[:, :-1].mean(1), q1[:, h:].mean(1), -q2[:, :h].mean(1),
            q1[:, 1:h].mean(1), -q2[:, h:-1].mean(1)][:L]
    qbar = np.full(inst.J, 1.0 / inst.J)
    return qbar, np.array([_tilt(qbar, psi, iota) for psi in psis])


def q0_of(x, qbar, qhat, kappa):
    """Reference probability mass function q0(x) of design x, equation (ddu-ref)."""
    x = np.asarray(x, float)
    return qbar + sum(kappa[l] * x[l] * (qhat[l] - qbar) for l in range(len(x)))


def rewards_table(nS):
    """Rewards of the four actions (repair, do not repair, maintenance, overhaul), shape (nS, 4)."""
    R2 = rewards(nS)
    return np.stack([R2[:, 0], R2[:, 1], R2[:, 1] - InstanceA.C_MAINT, R2[:, 1] - InstanceA.C_OVER], axis=1)


def all_designs(L):
    return [list(x) for x in itertools.product((0, 1), repeat=L)]


# ------------------------------------------------------------------------------------------ data files
def load_instance(path, A=2, alpha=0.85, eps=0.1):
    """Instance read from a scenario file of the folder data/ (written by experiments/export_data.py).

    The file has one row per scenario and state (both numbered from 1, as in the paper) and the columns
    scenario, state, repair_success, ageing, maintenance_stay, overhaul_success.  The rewards are those of
    rewards(nS) (Table 1).  The result is identical to the generated instance InstanceA(nS, J, seed, A)."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    J, nS = int(data["scenario"].max()), int(data["state"].max())
    get = lambda c: data[c].reshape(J, nS)
    inst = InstanceA.__new__(InstanceA)
    inst.nS, inst.J, inst.alpha, inst.eps, inst.A = nS, J, alpha, eps, A
    inst.R = rewards(nS)
    inst.gamma = np.full(nS, 1.0 / nS)
    inst.q1, inst.q2 = get("repair_success"), get("ageing")
    inst.q3, inst.q4 = get("maintenance_stay"), get("overhaul_success")
    R2 = rewards(nS)
    cols = [R2[:, 0], R2[:, 1]] + ([R2[:, 1] - InstanceA.C_MAINT] if A >= 3 else []) + \
           ([R2[:, 1] - InstanceA.C_OVER] if A >= 4 else [])
    inst.RA = np.stack(cols, axis=1)
    return inst
