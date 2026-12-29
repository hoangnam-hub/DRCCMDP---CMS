"""One stage of one SCIP benchmark run, in a separate process (SCIP and HiGHS are kept in separate processes).
Called by run_scip.py:  python scip_stage.py JSON_ARGS STAGE  with STAGE in
  heur   best threshold policy and its level (starting solution),
  solve  SCIP on the formulation of Appendix B for the fixed design args['x'],
  level  exact guaranteed level of the returned policy (membership tests), i.e. a certified lower bound."""
import json
import os
import sys
import warnings
import numpy as np
import common  # noqa: F401  (path setup)
from drccmdp import Instance, levers, q0_of

warnings.filterwarnings("ignore")
a = json.loads(sys.argv[1]); stage = sys.argv[2]
inst = Instance(nS=a["nS"], J=a["J"], seed=a.get("seed", 0))
design = levers(inst, iota=a["iota"])
kw = dict(theta=a["theta"], d=1, delta0=a["delta0"], delta1=a["delta1"], delta2=a["delta2"])
q0 = q0_of(a["x"], *design, a["kappa"])
out = {}
if stage == "heur":
    from drccmdp.mip import best_threshold
    yh, f = best_threshold(inst, a["amb"], q0, **kw)
    out = dict(y_heur=float(yh), f_heur=f.tolist())
elif stage == "solve":
    from drccmdp.mip import build_and_solve, all_bounds
    sol = build_and_solve(inst, a["amb"], design, a["kappa"], a["cinv"], a["x"], time_limit=a["time_limit"],
                          bounds=all_bounds(inst), init_f=a.get("init_f"), init_y=a.get("init_y"), **kw)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sol.items()}
elif stage == "level":
    from drccmdp import Oracle, Policies, pi_from_repair_prob
    orc = Oracle(inst, a["amb"], q0, **kw)
    out = dict(level=float(orc.level(Policies(inst).values(pi_from_repair_prob(a["f_sol"])))))
print("RESULT" + json.dumps(out), flush=True)
os._exit(0)
