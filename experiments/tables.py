"""Prints the tables and the numbers quoted in Section 4 and Appendices C-E from the JSON files in results/.
usage:  python tables.py"""
import glob
import json
import os
import numpy as np
from common import RESULTS, EPS

NM = {"W": "W", "KK": "K-K", "KU": "K-U", "UU": "U-U"}
AM = ["W", "KK", "KU", "UU"]


def load(*parts):
    p = os.path.join(RESULTS, *parts)
    return json.load(open(p)) if os.path.exists(p) else None


def bnb(name):
    d = load("bnb", name + ".json")
    return None if d is None else d["res"]


def tcell(r):
    return "TL (%.1e)" % (r["ub"] - r["y"]) if r.get("timed_out") else "%.1f" % r["time"]


def header(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


# ------------------------------------------------------------------------------------------------- Table 3
header("Table 3: guaranteed level y under each design, 10 states, J = 100")
opt = {}
print("%-6s %9s %9s %9s %9s   %-6s %9s %9s" % ("Set", "(0,0)", "(1,0)", "(0,1)", "(1,1)", "x*", "Optimal", "Value of design"))
for amb in AM:
    d = bnb("des_nS10_amb" + amb)
    if d is None:
        continue
    y = {tuple(r["x"]): r["y"] for r in d["rows"]}
    b = d["best"]; opt[amb] = b["net"]
    print("%-6s %9.4f %9.4f %9.4f %9.4f   %-6s %9.4f %9.4f" % (NM[amb], y[(0, 0)], y[(1, 0)], y[(0, 1)], y[(1, 1)],
          tuple(b["x"]), b["net"], b["net"] - y[(0, 0)]))
    pi = np.array(b["pi"])
    print("        optimal policy, probability of repair by state:", np.round(pi[:, 0], 3).tolist())

nom = load("nominal.json")
if nom:
    header("Section 4.1: nominal model NOM, in sample")
    n = nom["insample"]["nominal"]
    print("NOM design %s, repairs in states %s, promised net level %.4f" % (
        n["x"], [s + 1 for s, v in enumerate(n["f"]) if v > 0.5], n["obj"]))
    for k, v in nom["insample"]["sets"].items():
        ref = opt.get({"KK": "KK", "KU": "KU", "UU": "UU", "W001": "W"}.get(k, ""), None)
        print("  guaranteed net level under %-5s %.4f%s" % (k, v["net"], "" if ref is None else "   (optimal %.4f, difference %.4f)" % (ref, ref - v["net"])))

# ------------------------------------------------------------------------------------------------- Table 4
header("Table 4: SCIP (sum over the designs) versus spatial B&B (four designs, J = 100)")
print("%-6s %-5s %10s %10s | %8s %6s %10s" % ("States", "Set", "SCIP time", "SCIP value", "B&B time", "Nodes", "B&B value"))
ratios = []
for nS in (5, 10):
    for amb in AM:
        runs = [load("scip", "%s_%d_x%s.json" % (amb, nS, x)) for x in ("00", "10", "01", "11")]
        d = bnb("des_nS%d_amb%s" % (nS, amb))
        if any(r is None for r in runs):
            st, sv = "not run", "---"
        elif any(r.get("status") != "optimal" for r in runs):
            ok = [r for r in runs if r.get("status") == "optimal"]
            st, sv = "failed (%d of 4 solved, %.1f s)" % (len(ok), sum(r["time"] for r in ok)), "---"
        else:
            T = sum(r["time"] for r in runs)
            st, sv = "%.1f" % T, "%.4f" % max(r["obj"] for r in runs)
            ratios.append(T / max(d["total_time"], 1e-9))
        print("%-6s %-5s %10s %10s | %8.1f %6d %10.4f" % (nS, NM[amb], st, sv, d["total_time"], d["total_nodes"], d["best"]["net"]))
if ratios:
    print("speed-up where both finish: %.0f to %.0f" % (min(ratios), max(ratios)))
print("\nSCIP with the single design (0,0):")
for f in sorted(glob.glob(os.path.join(RESULTS, "scip", "*_x00.json"))):
    r = json.load(open(f))
    print("  %-16s status %-10s time %7.1f  gap %s" % (os.path.basename(f), r.get("status"), r.get("time", -1),
          None if r.get("gap") is None else "%.2f%%" % (100 * r["gap"])))

# ------------------------------------------------------------------------------------------------- Table 5
header("Table 5: number of states, J = 100, x = (0,0): CPU time (nodes)")
print("%-7s" % "States" + "".join("%22s" % NM[a] for a in AM))
for nS in (10, 20, 30, 50, 100):
    cells = []
    for amb in AM:
        r = bnb("exact_nS%d_amb%s_A2" % (nS, amb))
        cells.append("---" if r is None else "%s (%d)" % (tcell(r["rand"]), r["rand"]["nodes"]))
    print("%-7s" % nS + "".join("%22s" % c for c in cells))
rand = [bnb("exact_nS%d_amb%s_A2" % (n, a)) for n in (10, 20, 30, 50, 100) for a in AM]
solved = [r["rand"] for r in rand if r is not None and not r["rand"]["timed_out"]]
randomized = sum(1 for r in solved if np.max(np.min(np.array(r["pi"]), axis=1)) > 1e-6)
print("optimal policy randomized in %d of the %d solved instances" % (randomized, len(solved)))

header("Paragraph 'Starting policies': nodes with all starting policies / only pure and uniform / from an optimal policy")
for nS in (10, 20):
    for amb in AM:
        r = bnb("exact_nS%d_amb%s_A2" % (nS, amb))
        if r is None or "rand_plain" not in r:
            continue
        w = r.get("rand_warm")
        red = "" if w is None or r["rand"]["nodes"] == 0 else "  (%.0f%% fewer)" % (100 * (1 - w["nodes"] / r["rand"]["nodes"]))
        print("  %2d states %-4s %5d / %5d / %5s%s" % (nS, NM[amb], r["rand"]["nodes"], r["rand_plain"]["nodes"],
              "-" if w is None else w["nodes"], red))

# ------------------------------------------------------------------------------------------------- Table 6
header("Table 6(a): number of scenarios J, 10 states, x = (0,0): CPU time (nodes)")
for Jc in (50, 100, 200, 400):
    cells = []
    for amb in AM:
        r = bnb("exact_nS10_amb%s_A2" % amb)["rand"] if Jc == 100 else bnb("scen_J%d_amb%s" % (Jc, amb))
        cells.append("---" if r is None else "%.1f (%d)" % (r["time"], r["nodes"]))
    print("%-5s" % Jc + "".join("%16s" % c for c in cells))
header("Table 6(b): number L of levers: enumeration (time, nodes) | single tree (time, nodes, designs branched)")
for L in (2, 4, 6):
    for amb in AM:
        d = bnb("levers_L%d_amb%s" % (L, amb))
        if d is None:
            continue
        j, en = d["joint"], d["enum"]
        assert abs(j["net"] - en["best"]["net"]) <= 1e-5 + 1e-9
        print("L=%d %-4s %7.1f %6d | %7.1f %6d %3d of %d   (net value %.4f)" % (
            L, NM[amb], en["total_time"], en["total_nodes"], j["time"], j["nodes"], j["designs_branched"], 2 ** L, j["net"]))

# ------------------------------------------------------------------------------------------------- Table D1
header("Table D1: three and four actions, J = 100, x = (0,0): CPU time (nodes)")
for A, nSs in ((3, (10, 20)), (4, (10,))):
    for nS in nSs:
        for amb in AM:
            r = bnb("exact_nS%d_amb%s_A%d" % (nS, amb, A))
            if r is not None:
                print("A=%d %2d states %-4s %-16s %7d" % (A, nS, NM[amb], tcell(r["rand"]), r["rand"]["nodes"]))


# ------------------------------------------------------------------------------------------- Tables 7 and E1
def oos_table(kind, nom_key):
    files = sorted(glob.glob(os.path.join(RESULTS, kind, "*.json")))
    if not files:
        return
    R = [json.load(open(f))["models"] for f in files]
    print("%-10s %6s %10s %10s %6s %10s %10s" % ("Model", "Lever", "Promised", "Violation", ">eps", "Expected", "Reached"))
    rows = []
    if nom and nom_key in nom:
        d = nom[nom_key]; v = list(d.values())
        rows.append(("NOM", sum(r["lever"] for r in v), [r["promised"] for r in v], [r["viol"] for r in v],
                     [r["mean"] for r in v], [r["q_eps"] for r in v]))
    for n, lab in (("BM", "BM (=K-K)"), ("W001", "W 0.01"), ("W1", "W 1"), ("KU", "K-U"), ("UU", "U-U")):
        rows.append((lab, sum(int(sum(r[n]["best"]["x"]) > 0) for r in R), [r[n]["promised"] for r in R],
                     [r[n]["viol"] for r in R], [r[n]["mean"] for r in R], [r[n]["q_eps"] for r in R]))
    for lab, lev, pr, vi, me, qe in rows:
        print("%-10s %6d %10.4f %9.1f%% %6d %10.4f %10.4f" % (lab, lev, np.mean(pr), 100 * np.mean(vi),
              int(np.sum(np.array(vi) > EPS)), np.mean(me), np.mean(qe)))
    print("(%d training sets)" % len(R))


header("Table 7: out of sample, 50 random splits")
oos_table("oos_splits", "splits")
header("Table E1: out of sample, 50 independent training sets")
oos_table("oos_independent", "indep")

# ----------------------------------------------------------------------------------------- Appendix C
header("Appendix C: certification of the membership tests")
runs = tests = ties = unc = 0; margins = []; tie_kinds = set()
for f in glob.glob(os.path.join(RESULTS, "audit", "*.json")):
    job = json.load(open(f))
    if job["kind"] == "prop":
        print("scenarios that K-U / U-U can make likelier than eps under every design:", job["runs"][0])
        continue
    for r in job["runs"]:
        runs += 1; tests += sum(r["status"].values()); ties += r["ties"]; unc += r["uncert"]
        if r["min_margin"] is not None:
            margins.append(r["min_margin"])
        if r["ties"]:
            tie_kinds.add((job["kind"], r.get("model"), r["uniform"]))
nb_runs = nb_unc = 0
for f in glob.glob(os.path.join(RESULTS, "bnb", "*.json")):
    d = json.load(open(f)); res = d["res"]
    stats = []
    if d["kind"] == "exact":
        stats = [v["cert"] for v in res.values()]
    elif d["kind"] == "des":
        stats = [r["cert"] for r in res["rows"]]
    elif d["kind"] == "scen":
        stats = [res["cert"]]
    elif d["kind"] == "levers":
        stats = [res["joint"]["cert"]]
        nb_runs += len(res["enum"]["rows"]); nb_unc += res["enum"]["uncert"]
    for c in stats:
        nb_runs += 1; nb_unc += c["uncert"]; tests += sum(c["tests"].values()); ties += c["ties"]
        if c["min_margin"] is not None:
            margins.append(c["min_margin"])
print("branch-and-bound runs: %d (audit %d, run_bnb %d); membership tests logged: %d; uncertified: %d; ties: %d"
      % (runs + nb_runs, runs, nb_runs, tests, unc + nb_unc, ties))
print("smallest certified margin |bound - eps| (ties excluded): %.1e" % min(margins))
print("audit runs with ties (kind, model, uniform reference):", sorted(tie_kinds, key=str))
