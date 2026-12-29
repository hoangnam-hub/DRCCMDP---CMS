"""Spatial branch-and-bound algorithm of Section 3.

A policy is an array pi of shape (nS, A), pi[s, a] = probability of action a in state s.  A node is a product
over the states of the polytopes P_s = {pi(s) in the simplex : lo[s] <= pi(s) <= hi[s]}.  Its bound is the
guaranteed level of the vector of the optimal values of the auxiliary MDPs whose actions in state s are the
vertices of P_s (Lemma 6), net of the cost of the design.
"""
import heapq
import itertools
import time
import numpy as np


# ------------------------------------------------------------------------------------------ policy space
def tighten(lo, hi):
    """Exact coordinate ranges of {pi in simplex : lo <= pi <= hi} (rows = states)."""
    slo, shi = lo.sum(1, keepdims=True), hi.sum(1, keepdims=True)
    lo2 = np.maximum(lo, 1.0 - (shi - hi))
    hi2 = np.minimum(hi, 1.0 - (slo - lo))
    return lo2, hi2


def vertices(lo, hi):
    """Vertices of {pi in simplex : lo <= pi <= hi}: all coordinates but one at a bound."""
    A = len(lo)
    V = []
    for a in range(A):
        others = [b for b in range(A) if b != a]
        for bits in itertools.product((0, 1), repeat=A - 1):
            v = np.empty(A)
            for b, t in zip(others, bits):
                v[b] = hi[b] if t else lo[b]
            v[a] = 1.0 - v[others].sum()
            if lo[a] - 1e-12 <= v[a] <= hi[a] + 1e-12:
                V.append(v)
    V = np.unique(np.round(np.array(V), 14), axis=0)
    return V


class Policies:
    def __init__(self, inst):
        self.inst = inst
        J, nS = inst.J, inst.nS
        self.A = inst.n_actions()
        self.P = inst.dense_vector().reshape(J, nS, self.A, nS)
        import scipy.sparse as sp
        jj, ss, aa, tt = np.nonzero(self.P)            # block-diagonal sparse operator v -> (P_j v_j)(s, a)
        self.Psp = sp.csr_matrix((self.P[jj, ss, aa, tt], ((jj * nS + ss) * self.A + aa, jj * nS + tt)),
                                 shape=(J * nS * self.A, J * nS))
        self.R = inst.RA if hasattr(inst, "RA") else inst.R

    def values(self, pi):
        a = self.inst.alpha
        Pf = np.einsum("sa,jsat->jst", pi, self.P)
        rf = (pi * self.R).sum(1)
        M = np.eye(self.inst.nS)[None] - a * Pf
        v = np.linalg.solve(M, np.broadcast_to(rf, (self.inst.J, self.inst.nS))[..., None])[..., 0]
        return (1 - a) * v @ self.inst.gamma

    def bound(self, Vt, tol=1e-11, want_actions=False):
        """Upper bounds Vbar_j(B) of Lemma 6 for the node whose polytopes P_s have the vertices Vt[s] (array of
        shape (K_s, A)): optimal values of the auxiliary MDPs, one per scenario, computed by value iteration.
        The value-iteration error alpha*d (d = last change in the maximum norm) is added (Section 3.1)."""
        a = self.inst.alpha
        K = max(len(v) for v in Vt)
        W = np.stack([np.concatenate([v, np.repeat(v[:1], K - len(v), 0)]) for v in Vt])   # (nS, K, A)
        v = np.zeros((self.inst.J, self.inst.nS))
        d = np.inf
        J, nS, A = self.inst.J, self.inst.nS, self.A
        Wk = [W[None, :, k, :] for k in range(K)]                    # vertex k of every state
        for _ in range(5000):
            Q = self.R[None] + a * (self.Psp @ v.ravel()).reshape(J, nS, A)
            vn = (Q * Wk[0]).sum(-1)
            for Wv in Wk[1:]:
                np.maximum(vn, (Q * Wv).sum(-1), out=vn)
            d = np.abs(vn - v).max()
            v = vn
            if d < tol:
                break
        ub = (1 - a) * v @ self.inst.gamma + a * d
        if want_actions:
            vals = np.stack([(Q * Wv).sum(-1) for Wv in Wk], -1)
            return ub, vals.argmax(2), W
        return ub


def heuristic_starts(ps, q0):
    """Starting policies of Step 1 that do not use the structure of the application: the optimal deterministic
    policy of every scenario p_j (computed together by value iteration) and the optimal deterministic policy of
    the MDP whose transition probabilities are the reference mixture sum_j q0_j p_j."""
    nS, A = ps.inst.nS, ps.A
    E = np.eye(A)
    _, act, _ = ps.bound([E] * nS, want_actions=True)            # (J, nS): optimal action under each scenario
    pols = {tuple(r) for r in act.tolist()}
    a_ = ps.inst.alpha
    Pbar = np.einsum("j,jsat->sat", q0, ps.P)
    v = np.zeros(nS)
    for _ in range(5000):
        Q = ps.R + a_ * Pbar @ v
        vn = Q.max(1)
        if np.abs(vn - v).max() < 1e-11:
            v = vn
            break
        v = vn
    pols.add(tuple((ps.R + a_ * Pbar @ v).argmax(1).tolist()))
    return [E[list(p)] for p in sorted(pols)]


def node_vertices(lo, hi):
    return [vertices(lo[s], hi[s]) for s in range(len(lo))]


def candidates_in_node(Vt):
    """Policies evaluated in Step 3: the center of the node (average of the vertices of every P_s) and, for every
    action a, the vertex policy that takes in every state a vertex with the largest probability of a."""
    pts = [np.stack([V.mean(0) for V in Vt])]
    A = Vt[0].shape[1]
    for a in reversed(range(A)):
        pts.append(np.stack([V[np.argmax(V[:, a])] for V in Vt]))
    return pts


def pure(nS, A, a):
    pi = np.zeros((nS, A)); pi[:, a] = 1.0
    return pi


# ------------------------------------------------------------------------------- randomized (spatial) B&B
def solve_joint(inst, oracles, costs=None, time_limit=3600, tol=1e-5, init=None, heuristic=False):
    """Spatial branch-and-bound of Section 3.2 over designs and randomized stationary policies (single tree).

    oracles[i]: membership tests of design i (oracle.Oracle or certify.CertOracle); costs[i]: its cost c(x).
    heuristic=False: Step 1 uses only the pure policies and the uniform policy; heuristic=True: it also uses
    the optimal deterministic policies of the scenarios and of the reference mixture.  init: an additional
    starting policy (array of shape (nS, A)).  Nodes are explored best first by net bound; the search stops
    when no node can improve the incumbent by more than tol, or at the time limit.
    Returns the best design (index), policy pi (nS x A), level y, net value, final upper bound and statistics."""
    t0 = time.time()
    ps = Policies(inst)
    nS, A, nD = inst.nS, ps.A, len(oracles)
    costs = np.zeros(nD) if costs is None else np.asarray(costs, float)
    best = dict(net=-np.inf, i=None, pi=None, y=None)
    stats = dict(nodes=0, evals=0, bounds=0)

    def try_point(i, pi):
        stats["evals"] += 1
        y = oracles[i].level(ps.values(pi))
        if y - costs[i] > best["net"]:
            best.update(net=y - costs[i], i=i, pi=pi.copy(), y=y)

    def node_bound(i, lo, hi):
        stats["bounds"] += 1
        return oracles[i].level(ps.bound(node_vertices(lo, hi))) - costs[i]

    starts = ([init] if init is not None else []) + [pure(nS, A, 1), pure(nS, A, 0)] + \
             [pure(nS, A, a) for a in range(2, A)] + [np.full((nS, A), 1.0 / A)]
    heap, cnt = [], 0
    lo0, hi0 = np.zeros((nS, A)), np.ones((nS, A))
    t_h = time.time()
    for i in range(nD):
        for pi in starts:
            try_point(i, np.asarray(pi, float))
        if heuristic:
            for pi in heuristic_starts(ps, oracles[i].q0):
                try_point(i, pi)
    stats["t_start"] = time.time() - t_h
    stats["start_net"] = best["net"]
    root_ub = []
    for i in range(nD):
        ub = node_bound(i, lo0, hi0); root_ub.append(ub)
        if ub > best["net"] + tol:
            heapq.heappush(heap, (-ub, cnt, i, lo0, hi0)); cnt += 1
    branched = set()
    timed_out = False
    while heap:
        if time.time() - t0 > time_limit:
            timed_out = True
            break
        nub, _, i, lo, hi = heapq.heappop(heap)
        if -nub <= best["net"] + tol:
            heapq.heappush(heap, (nub, -1, i, lo, hi))
            break
        stats["nodes"] += 1; branched.add(i)
        lo, hi = tighten(lo, hi)
        w = hi - lo
        s, a = np.unravel_index(int(np.argmax(w)), w.shape)
        mid = 0.5 * (lo[s, a] + hi[s, a])
        for side in (0, 1):
            l2, h2 = lo.copy(), hi.copy()
            if side == 0:
                h2[s, a] = mid
            else:
                l2[s, a] = mid
            l2, h2 = tighten(l2, h2)
            Vt = node_vertices(l2, h2)
            for pi in candidates_in_node(Vt):
                try_point(i, pi)
            ub = oracles[i].level(ps.bound(Vt)) - costs[i]; stats["bounds"] += 1
            if ub > best["net"] + tol:
                heapq.heappush(heap, (-ub, cnt, i, l2, h2)); cnt += 1
    ub_final = max([best["net"]] + [-h[0] for h in heap])
    return dict(design=best["i"], pi=best["pi"], y=best["y"], net=best["net"], ub=ub_final,
                proven=bool(ub_final - best["net"] <= tol + 1e-12), timed_out=timed_out,
                time=time.time() - t0, designs_branched=len(branched), root_ub=root_ub, **stats)


def solve_fixed(inst, oracle, **kw):
    return solve_joint(inst, [oracle], **kw)


def pi_from_repair_prob(f):
    """Two-action policy pi from the probabilities f[s] of repairing (action 0)."""
    f = np.clip(np.asarray(f, float), 0.0, 1.0)
    return np.stack([f, 1.0 - f], axis=1)
