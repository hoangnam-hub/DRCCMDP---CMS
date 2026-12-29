# Joint design and control of MDPs under design-dependent transition probabilities

This repository contains the code and the results of the paper

> H. N. Nguyen, A. Lisser and V. V. Singh. *Joint Design and Control of Markov Decision Processes under
> Design-Dependent Transition Probabilities: A Spatial Branch-and-Bound Approach.* Submitted to
> Computational Management Science.

## What the code does

The paper considers a discounted Markov decision process (MDP) with known rewards and **random transition
probabilities**. The transition matrix takes one of finitely many values, called **scenarios**. Before the process
starts, the decision maker chooses a **design**, for instance a premium repair service. The design does not fix
the transitions. Instead, it changes how likely each scenario is, through a design-dependent **reference
distribution**. The decision maker then chooses a randomized stationary **policy**.

The quality of a design and a policy is measured by a **distributionally robust chance constraint**: the reward
level must be reached with probability at least 1 − ε under every distribution in an **ambiguity set** centred at
the reference distribution. Four ambiguity sets are considered:

| Name in the paper | Name in the code | Ambiguity set |
|---|---|---|
| W | `"W"` | Wasserstein ball |
| K-K | `"KK"` | known mean, known covariance matrices |
| K-U | `"KU"` | known mean, covariance matrices bounded from above |
| U-U | `"UU"` | mean in an ellipsoid, covariance matrices bounded from above |

The code implements the three ingredients of the method:

1. **Membership tests** (`drccmdp/oracle.py`). A membership test asks whether the ambiguity set can give a
   probability larger than ε to a given set T of scenarios. For the Wasserstein set it is a continuous knapsack
   problem solved by a greedy rule. For K-K it is a linear program, and for K-U and U-U a semidefinite program.
   With these tests, the reward level that a policy guarantees is computed by sorting its discounted rewards across
   the scenarios (Lemma 5).
2. **Certified membership tests** (`drccmdp/certify.py`). Every answer of an LP or SDP solver is confirmed by an
   independent certificate. A dual feasible solution proves that T may fail; a feasible distribution proves that it
   may not (Section 3.3, Appendix C).
3. **Spatial branch-and-bound** (`drccmdp/bnb.py`). The algorithm searches over designs and randomized policies in
   a single tree. A node is a set of policies, given by bounds on the action probabilities in every state. Its bound
   comes from auxiliary MDPs whose actions are the vertices of these sets (Lemma 6). It stops with a solution that is
   optimal within a tolerance (Theorem 2).

The repository also contains the mixed-integer benchmark solved with SCIP (`drccmdp/mip.py`, Appendix B) and the
scripts of all the experiments of Section 4 and Appendices C–E.

## Installation

Python 3.10 or later is required. The experiments were run with Python 3.13, NumPy 2.5, SciPy 1.18, CVXPY 1.9,
Clarabel 0.11 and PySCIPOpt 6.3 (SCIP 10.0).

```bash
pip install -r requirements.txt
python tests/test_quick.py          # four quick checks, a few seconds
```

PySCIPOpt is needed only for the SCIP benchmark (`experiments/run_scip.py`). Its wheels include SCIP.

## Quick example

The example below solves the machine replacement problem of Section 4.1 with 10 states, 100 scenarios, the
Wasserstein set and the two design levers. All four designs are searched in a single tree.

```python
from drccmdp import InstanceA, levers, q0_of, CertOracle, solve_joint

inst = InstanceA(nS=10, J=100, seed=0, A=2)          # machine replacement problem of Section 4.1
qbar, qhat = levers(inst)                            # baseline and lever-specific distributions
designs = [[0, 0], [1, 0], [0, 1], [1, 1]]           # (premium repair, condition monitoring)
oracles = [CertOracle(inst, "W", q0_of(x, qbar, qhat, kappa=[0.4, 0.4]), theta=0.01) for x in designs]
res = solve_joint(inst, oracles, costs=[0.01 * sum(x) for x in designs], heuristic=True)

print("design", designs[res["design"]], "net level %.4f" % res["net"], "proven", res["proven"])
print("probability of repair by state:", res["pi"][:, 0].round(3))
```

It prints the design (0, 1), i.e. condition monitoring, with the net guaranteed level 18.4223 of Table 3. The
optimal policy repairs only in the oldest state.

**Conventions.** States are numbered from 0 in the code and from 1 in the paper. A policy is an array `pi` of shape
(number of states, number of actions), where `pi[s, a]` is the probability of action `a` in state `s`. Action 0 is
"repair" and action 1 is "do not repair". In the two-action scripts, `f[s] = pi[s, 0]` is the probability of
repairing.

## Repository structure

```
drccmdp/                 the method
  instance.py            machine replacement instances (2 to 4 actions), design levers, reference distributions
  moments.py             moments of the reference distribution; rank test that decides whether K-K is a singleton
  oracle.py              membership tests and guaranteed level (Lemmas 3 to 5)
  certify.py             certified membership tests (Section 3.3, Appendix C)
  bnb.py                 spatial branch-and-bound algorithm (Section 3)
  verify.py              worst-case probability recomputed from its primal LP or SDP (independent check)
  mip.py                 mixed-integer benchmark solved with SCIP (Appendix B)
experiments/             one script per part of Section 4 and the appendices (see below)
data/                    the scenario matrices of all instances and the training sets (CSV, see data/README.md)
results/                 results of the runs reported in the paper (JSON)
tests/test_quick.py      quick checks
```

## Data

The transition matrices are drawn at random with fixed seeds by `drccmdp/instance.py`. The folder `data/` also
stores them as CSV files: the scenarios of every instance, the rewards and the training sets of Section 4.3.
`data/README.md` describes the columns. The test `tests/test_quick.py` checks that the code still generates exactly
these matrices. If it ever fails, for instance with a future version of NumPy, read the instances from the files with
`drccmdp.load_instance`.

## Reproducing the paper

All scripts are run from the folder `experiments/` and write their results to `results/`. The folder `results/`
already contains the results of the runs reported in the paper, so the tables can be printed without running
anything:

```bash
cd experiments
python tables.py
```

To recompute a result, delete the corresponding JSON file (or the whole subfolder) and run the script again. A
script skips the jobs whose result file already exists. The scripts `run_bnb.py`, `out_of_sample.py` and `audit.py`
can be run by several workers in parallel: each job is claimed through a lock file.

| Paper | Script | Results |
|---|---|---|
| Table 3 (guaranteed level under each design, value of design) | `run_bnb.py des` | `results/bnb/des_*` |
| Section 4.1, nominal model NOM (in sample) | `nominal.py` | `results/nominal.json` |
| Table 4, SCIP columns, and the paragraph on the mixed-integer formulation | `run_scip.py` | `results/scip/` |
| Table 4, spatial branch-and-bound columns | `run_bnb.py des` | `results/bnb/des_*` |
| Table 5 (number of states) and the paragraph "Starting policies" | `run_bnb.py exact` | `results/bnb/exact_*_A2*` |
| Table 6(a) (number of scenarios; the row J = 100 comes from Table 5) | `run_bnb.py scen` | `results/bnb/scen_*` |
| Table 6(b) (number of levers, single tree versus enumeration) | `run_bnb.py levers` | `results/bnb/levers_*` |
| Table 7 (out of sample, 50 random splits) | `out_of_sample.py splits 1 50`, `nominal.py` | `results/oos_splits/`, `results/nominal.json` |
| Appendix C (certification, ties, rank margins, the 70 and 91 scenarios) | `audit.py`, `rank_check.py` | `results/audit/`, `results/rank_check.json` |
| Table D1 (three and four actions) | `run_bnb.py _A3 _A4` | `results/bnb/exact_*_A3*`, `exact_*_A4*` |
| Table E1 (out of sample, 50 independent training sets) | `out_of_sample.py independent 1 50`, `nominal.py` | `results/oos_independent/`, `results/nominal.json` |

`run_bnb.py` and `run_scip.py` accept patterns, and run only the jobs whose name contains one of them. For example,
`python run_bnb.py des_nS5` takes a few seconds. `audit.py` takes the index of the worker and the number of workers,
for example `python audit.py 0 2` and `python audit.py 1 2` in two terminals.

**Running times.** The experiments of the paper were run on an Intel Xeon processor (2.1 GHz, 2 cores) with 7 GB of
RAM. On this machine:
- `run_bnb.py` needs about four hours of computing time in total, which two workers share. Most of it goes to the
  instances with 50 and 100 states and with more actions, which have time limits of 10 to 30 minutes.
- `run_scip.py` takes one to two hours. It runs two SCIP runs in parallel, and several runs reach their time limit
  of 600 seconds.
- `out_of_sample.py` takes about 45 seconds per training set.
- `nominal.py` takes about 20 seconds.
- `audit.py` takes several hours.

CPU times on another machine will differ. The levels, policies and numbers of nodes should not.

## Notes on the experiments

- **Certification.** `run_bnb.py` and `audit.py` use certified membership tests. Every result file records the
  number of tests by status: `cert` (certified), `tie` (the probability equals ε exactly; in the stored results,
  this happens only when the K-K set is a singleton) and `uncert`. In the stored results, no test is uncertified.
  `tables.py` prints the totals.
- **Starting policies.** `run_bnb.py` uses all the starting policies of Step 1 (`heuristic=True`). The out-of-sample
  study and the audit use only the pure policies and the uniform policy (`heuristic=False`). The guarantee of
  Theorem 2 holds in both cases.
- **SCIP benchmark.** Each stage of a SCIP run is executed in a separate process (`scip_stage.py`). SCIP receives
  exact bounds on the discounted rewards and state frequencies of every scenario, computed by solving MDPs, and a
  starting solution, the best threshold policy. For one design of the Wasserstein instance with 10 states, SCIP
  stopped with a memory error in three attempts with different random seeds (environment variable `SCIP_SEED`), as
  reported in Table 4.
- **Randomness.** All instances are generated with fixed seeds: seed 0 for the instances of Sections 4.1 and 4.2,
  seeds 1 to 50 for the random splits, seeds 1001 to 1050 for the independent training sets, and seed 2026 for the
  50,000 new matrices of the out-of-sample evaluation. Except for the last, these matrices are also stored in
  `data/`.

## Citation

```bibtex
@unpublished{nguyen2026joint,
  title  = {Joint Design and Control of {M}arkov Decision Processes under Design-Dependent Transition
            Probabilities: A Spatial Branch-and-Bound Approach},
  author = {Nguyen, Hoang Nam and Lisser, Abdel and Singh, Vikas Vikram},
  note   = {Submitted to Computational Management Science},
  year   = {2026}
}
```

## Contact

Hoang Nam Nguyen, Ho Chi Minh City University of Science, hoangnam@hcmus.edu.vn
