"""Quick checks (a few seconds):  python -m pytest tests   or   python tests/test_quick.py"""
import os
import sys
import warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from drccmdp import InstanceA, Instance, levers, q0_of, Oracle, CertOracle, solve_fixed, worst_case_prob, Policies
from drccmdp import load_instance, rewards_table

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

KW = dict(delta0=1.5, delta1=0.5, delta2=1.5)
# Table 4, spatial B&B, 5 states: best net guaranteed level over the four designs
TABLE4_5_STATES = {"W": 17.3522, "KK": 17.2211, "KU": 17.1697, "UU": 17.1697}


def test_table4_five_states():
    inst = InstanceA(5, 100, 0, A=2)
    qb, qh = levers(inst, (20.0, 20.0))
    for amb, ref in TABLE4_5_STATES.items():
        best = -np.inf
        for x in ([0, 0], [1, 0], [0, 1], [1, 1]):
            o = CertOracle(inst, amb, q0_of(x, qb, qh, [0.4, 0.4]), theta=0.01, **KW)
            r = solve_fixed(inst, o, heuristic=True)
            assert r["proven"]
            assert all(s != "uncert" for s, _, _ in o.log)
            best = max(best, r["y"] - 0.01 * sum(x))
        assert abs(best - ref) < 5e-5, (amb, best, ref)


def test_wasserstein_test_matches_primal_lp():
    """Lemma 3: the greedy knapsack gives the same worst-case probability as the transport LP."""
    inst = Instance(5, 30, 3)
    rng = np.random.default_rng(0)
    q0 = rng.dirichlet(np.ones(inst.J))
    for theta in (0.01, 0.1):
        orc = Oracle(inst, "W", q0, theta=theta)
        for _ in range(20):
            T = rng.choice(inst.J, size=rng.integers(1, 6), replace=False)
            ind = np.ones(inst.J); ind[T] = 0.0
            pi_T = 1.0 - worst_case_prob(inst, "W", q0, ind, theta=theta)      # max_q q(T) from the LP
            assert orc.allowed(set(T.tolist())) == (pi_T <= inst.eps + 1e-9) or abs(pi_T - inst.eps) < 1e-7


def test_level_is_feasible():
    """The guaranteed level of a policy satisfies the chance constraint, checked on the primal problem."""
    inst = Instance(5, 40, 1)
    qb, qh = levers(inst)
    q0 = q0_of([1, 0], qb, qh, [0.4, 0.4])
    pi = np.tile([0.3, 0.7], (inst.nS, 1))
    V = Policies(inst).values(pi)
    for amb in ("W", "KK", "KU", "UU"):
        y = Oracle(inst, amb, q0, theta=0.01, **KW).level(V)
        wcp = worst_case_prob(inst, amb, q0, (V >= y - 1e-9).astype(float), theta=0.01, **KW)
        assert wcp >= 1 - inst.eps - 1e-6, (amb, wcp)


def test_generator_reproduces_data_files():
    """The random generator still produces exactly the scenario matrices stored in data/.  If this test fails
    (e.g. with a future version of NumPy), read the instances with load_instance instead of generating them."""
    import glob
    files = glob.glob(os.path.join(DATA, "scenarios_N*_J*.csv"))
    assert len(files) == 11
    for f in files:
        nS, J = [int(t[1:]) for t in os.path.basename(f)[10:-4].split("_")]
        a, b = InstanceA(nS, J, 0, A=4), load_instance(f, A=4)
        for k in ("q1", "q2", "q3", "q4"):
            assert np.array_equal(getattr(a, k), getattr(b, k)), (f, k)
        assert np.array_equal(a.RA, b.RA) and np.array_equal(a.dense_vector(), b.dense_vector())
        R = np.genfromtxt(os.path.join(DATA, "rewards_N%d.csv" % nS), delimiter=",", names=True)
        assert np.allclose(np.stack([R[c] for c in R.dtype.names[1:]], 1), rewards_table(nS), atol=1e-12)
    T = np.genfromtxt(os.path.join(DATA, "training_independent.csv"), delimiter=",", names=True)
    for r in (1, 50):
        rows = T[T["set"] == r]
        gen = Instance(10, 80, 1000 + r)
        assert np.array_equal(rows["repair_success"].reshape(80, 10), gen.q1)
        assert np.array_equal(rows["ageing"].reshape(80, 10), gen.q2)
    S = np.genfromtxt(os.path.join(DATA, "training_splits.csv"), delimiter=",", names=True)
    perm = np.random.default_rng(7).permutation(100)
    assert np.array_equal(S["scenario"][S["split"] == 7].astype(int) - 1, np.sort(perm[:80]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(name, "passed")
