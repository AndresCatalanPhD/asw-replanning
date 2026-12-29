"""asw_exp2.py -- experiment drivers of phase 2b (divisible-effort study).

Every unit (one instance x one method) is checkpointed as a JSON file, so a
new `Run all` resumes without repeating work.  Divisible-effort units can run
in parallel processes; units that use Gurobi run sequentially.
"""
import itertools
import os
import time

import numpy as np

import asw_core as A
import asw_de as D
from asw_exp import Runner, run_safely, case_key, pilot_method  # noqa: F401

TOL_CERT, TOL_POL = 1e-4, 2e-4
POLICY_METHODS = ("RS", "LA", "CE", "NOMRS")


def make_de_case(case):
    fam = case["fam"]
    if fam == "F2s":
        return D.make_f2_sweep(case["r"], case["T"], case["acc"], case["variant"],
                               case["rho"], case["lam"], epochs=case.get("epochs"))
    if fam == "F1":
        sigcfg = dict(kind="epochs", epochs=case["epochs"], acc=case["acc"],
                      label=case["label"])
        return A.f1_instance(case["r"], case["kappa"], sigcfg, case["seed"],
                             T=case["T"], J=case["J"])
    if fam == "F2":
        return A.make_f2(case["r"], case["T"], acc=case.get("acc", 0.8),
                         variant=case.get("variant", 0), epochs=case.get("epochs"))
    raise ValueError(fam)


def schedule_subsets(inst):
    """Proper non-empty subsets of the signal epochs (for V(S))."""
    sp = inst.sig_periods
    out = []
    for k in range(1, len(sp)):
        out += [list(c) for c in itertools.combinations(sp, k)]
    return out


def methods_for(case, full=True):
    inst = make_de_case(case)
    vs = ["VS" + "-".join(map(str, S)) for S in schedule_subsets(inst)]
    if not full:
        return ["OL", "VA"]
    return ["OL", "VA"] + vs + ["RS", "LA", "CE", "NOM", "NOMRS", "VPI", "U0"]


def de_key(case, method):
    return f"de_{method}_{case_key(case)}"


def de_unit(R, case, method, tmax):
    key = de_key(case, method)
    if R.done(key):
        return R.load(key)
    inst = make_de_case(case)
    errs = inst.validate()
    if errs:
        raise ValueError(f"{inst.name}: {errs}")
    tol = TOL_POL if method in POLICY_METHODS else TOL_CERT
    pl = D.PlannerDE(inst, tol=tol, tmax=tmax)
    sched = [0] + inst.sig_periods
    t = time.time()
    extra = {}
    if method == "OL":
        r = D.value_schedule_de(pl, [0])
        v, extra = r["value"], dict(bound=r["bound"])
    elif method == "VA":
        r = D.value_adaptive_de(pl)
        v, extra = r["value"], dict(bound=r["bound"], leaves=r["leaves"])
    elif method.startswith("VS"):
        S = [int(s) for s in method[2:].split("-")]
        r = D.value_schedule_de(pl, [0] + S)
        v, extra = r["value"], dict(bound=r["bound"], schedule=S)
    elif method == "RS":
        v = D.evaluate_policy_de(inst, sched, pl.open_loop)
    elif method == "LA":
        v = D.evaluate_policy_de(inst, sched, pl.lookahead)
    elif method == "CE":
        v = D.evaluate_policy_de(inst, sched, pl.ce)
    elif method == "NOM":
        v = D.evaluate_policy_de(inst, [0], pl.nom)
    elif method == "NOMRS":
        v = D.evaluate_policy_de(inst, sched, pl.nom)
    elif method == "VPI":
        r = D.value_pi_de(pl)
        v, extra = r["value"], dict(bound=r["bound"])
    elif method == "U0":
        r = D.bound_U0_de(pl)
        v, extra = r["value"], dict(groups=r["groups"])
    else:
        raise ValueError(method)
    gaps = [s["gap"] for s in pl.stats] or [0.0]
    rec = dict(section="de", case=case, name=inst.name, method=method,
               value=float(v), time=time.time() - t, solves=len(pl.stats),
               max_gap=float(max(gaps)),
               max_iters=int(max([s["iters"] for s in pl.stats] or [0])), **extra)
    R.save(key, rec)
    R.log(f"  {method:6s} {inst.name}: {v:.6f}  solves {len(pl.stats)}  max gap "
          f"{100 * max(gaps):.4f}%  {rec['time']:.0f}s")
    return rec


def validate_de(R):
    """Divisible-effort engine: integral plans agree with the glimpse model and
    the values on the 3x3 instance respect the theoretical orderings."""
    t = A.paper_3x3()
    plan = ((4,), (1,), (0,), (3,))
    X = np.zeros((1, 4, 9))
    for k, a in enumerate(plan):
        X[0, k, a[0]] = 1.0
    checks = {"integral plan == glimpse model":
              bool(np.allclose(D.detect_de(t, X), A.plan_P(t, plan)))}
    pl = D.PlannerDE(t, tol=2e-5)
    sched = [0] + t.sig_periods
    vol, va = D.value_schedule_de(pl, [0]), D.value_adaptive_de(pl)
    u0, vpi = D.bound_U0_de(pl), D.value_pi_de(pl)
    pol = {m: D.evaluate_policy_de(t, sched, f) for m, f in
           (("RS", pl.open_loop), ("LA", pl.lookahead), ("CE", pl.ce), ("NOMRS", pl.nom))}
    checks["DE V_OL >= integral V_OL"] = vol["bound"] >= 0.185398148 - 1e-9
    checks["V_OL <= V_A"] = vol["value"] <= va["bound"] + 1e-9
    checks["policies <= V_A"] = all(v <= va["bound"] + 1e-9 for v in pol.values())
    checks["V_A <= U0 <= V_PI"] = (va["value"] <= u0["value"] + 1e-9 and
                                   u0["value"] <= vpi["bound"] + 1e-9)
    for k, v in checks.items():
        R.log(f"  DE {k:34s} {'OK' if v else 'FAIL'}")
    return all(checks.values())


# ----------------------------------------------------------------------------
# exact integer validation on small instances
# ----------------------------------------------------------------------------
def int_small_unit(R, case, tl):
    key = f"int_{case_key(case)}"
    if R.done(key):
        return R.load(key)
    inst = make_de_case(case)
    errs = inst.validate()
    if errs:
        raise ValueError(f"{inst.name}: {errs}")
    t = time.time()
    pl = A.Planner(inst, time_limit=tl, gap=1e-6)
    vol = A.value_schedule(pl, [0])
    va = A.value_adaptive(pl)
    sched = [0] + inst.sig_periods
    rs = A.evaluate_policy(inst, sched, pl.open_loop)[0]
    la = A.evaluate_policy(inst, sched, pl.lookahead)[0]
    pld = D.PlannerDE(inst, tol=1e-5)
    dol = D.value_schedule_de(pld, [0])
    dva = D.value_adaptive_de(pld)
    rec = dict(section="int", case=case, name=inst.name,
               int_OL=vol["value"], int_OL_bound=vol["bound"], int_OL_gap=vol["gap"],
               int_VA=va["value"], int_VA_bound=va["bound"], int_VA_gap=va["gap"],
               int_RS=float(rs), int_LA=float(la),
               de_OL=dol["value"], de_OL_bound=dol["bound"],
               de_VA=dva["value"], de_VA_bound=dva["bound"],
               max_int_gap=float(max(s["gap"] for s in pl.stats)),
               time=time.time() - t)
    R.save(key, rec)
    R.log(f"  INT {inst.name}: int OL {vol['value']:.5f} VA {va['value']:.5f} | "
          f"DE OL {dol['value']:.5f} VA {dva['value']:.5f}  {rec['time']:.0f}s")
    return rec


# ----------------------------------------------------------------------------
# parallel runner for divisible-effort units
# ----------------------------------------------------------------------------
def _de_worker(args):
    base, case, method, tmax, deadline = args
    if time.time() > deadline:
        return None
    R = Runner(base)
    return run_safely(R, de_unit, case, method, tmax)


def run_de_units(R, units, tmax, budget_h, workers=None):
    """units: list of (case, method).  Stops submitting at the budget."""
    deadline = time.time() + budget_h * 3600
    todo = [(c, m) for c, m in units if not R.done(de_key(c, m))]
    R.log(f"  {len(units) - len(todo)} units already done, {len(todo)} pending")
    if not todo:
        return
    workers = workers or max(1, os.cpu_count() or 1)
    args = [(R.base, c, m, tmax, deadline) for c, m in todo]
    if workers == 1:
        for a in args:
            _de_worker(a)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            for _ in pool.imap_unordered(_de_worker, args, chunksize=1):
                pass
    left = sum(not R.done(de_key(c, m)) for c, m in units)
    if left:
        R.log(f"  {left} units left (time budget exhausted or errors): "
              "run again to resume them")


# ----------------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------------
def _table_de(recs, title):
    by = {}
    for r in recs:
        by.setdefault(r["name"], {})[r["method"]] = r
    cols = ["OL", "VA", "RS", "LA", "CE", "NOM", "NOMRS", "VPI", "U0"]
    lines = [f"== {title} ==",
             f"{'instance':44s} " + " ".join(f"{c:>8s}" for c in cols) +
             "   P_inf%   P_sup%  capLA  capRS  VS (value)"]
    for name in sorted(by):
        d = by[name]
        val = lambda m: d[m]["value"] if m in d else float("nan")  # noqa: E731
        row = f"{name:44s} " + " ".join(f"{val(c):8.5f}" for c in cols)
        if "OL" in d and "VA" in d:
            ol, olb = d["OL"]["value"], d["OL"]["bound"]
            va, vab = d["VA"]["value"], d["VA"]["bound"]
            plo, phi = 100 * (va / olb - 1), 100 * (vab / ol - 1)
            den = va - ol
            cap = lambda m: (val(m) - ol) / den if den > 1e-9 else float("nan")  # noqa: E731
            row += f"  {plo:7.3f}  {phi:7.3f}  {cap('LA'):5.2f}  {cap('RS'):5.2f}"
        vs = sorted((m, d[m]["value"]) for m in d if m.startswith("VS"))
        row += "  " + " ".join(f"{m}={v:.5f}" for m, v in vs)
        lines.append(row)
    return lines


def summarize2(R):
    lines = []
    de = R.all_records("de_")
    for fam, title in (("F2s", "Section 2: F2s sweep (divisible effort)"),
                       ("F1", "Sections 3 and 5: F1 (divisible effort)")):
        recs = [r for r in de if r["case"]["fam"] == fam and not r["case"].get("scale")]
        if recs:
            lines += _table_de(recs, title) + [""]
    sc = [r for r in de if r["case"].get("scale")]
    if sc:
        lines.append("== Section 7: scale of the divisible-effort model ==")
        for r in sorted(sc, key=lambda r: (r["name"], r["method"])):
            lines.append(f"{r['name']:44s} {r['method']:3s} value {r['value']:.6f} "
                         f"bound {r.get('bound', float('nan')):.6f} gap "
                         f"{100 * r['max_gap']:.4f}%  iter {r['max_iters']}  {r['time']:.0f}s")
        lines.append("")
    it = R.all_records("int_")
    if it:
        lines.append("== Section 4: exact integer validation ==")
        lines.append(f"{'instance':30s} {'iOL':>8s} {'iVA':>8s} {'iRS':>8s} {'iLA':>8s} "
                     f"{'dOL':>8s} {'dVA':>8s}  Pint%  Pdiv%  int_gap")
        for r in sorted(it, key=lambda r: r["name"]):
            lines.append(f"{r['name']:30s} {r['int_OL']:8.5f} {r['int_VA']:8.5f} "
                         f"{r['int_RS']:8.5f} {r['int_LA']:8.5f} {r['de_OL']:8.5f} "
                         f"{r['de_VA']:8.5f} {100 * (r['int_VA'] / r['int_OL'] - 1):6.2f} "
                         f"{100 * (r['de_VA'] / r['de_OL'] - 1):6.2f}  {r['max_int_gap']:.2e}")
        lines.append("")
    pi = R.all_records("pilot_")
    if pi:
        lines.append("== Section 6: pending units of the integer pilot ==")
        for r in sorted(pi, key=lambda r: (r["name"], r["method"])):
            lines.append(f"{r['name']:34s} {r['method']:4s} {r['value']:.5f}  max gap "
                         f"{r['max_gap']:.4f}  {r['time']:.0f}s")
    txt = "\n".join(lines)
    with open(os.path.join(R.base, "all_summaries.txt"), "w") as fh:
        fh.write(txt + "\n")
    return txt
