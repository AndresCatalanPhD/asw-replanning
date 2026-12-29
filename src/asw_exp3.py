"""asw_exp3.py -- experiment drivers of phase 2c, priority 1 (sections S1 to S4
of the experimental plan, fixed before any value of these instances was seen).

Every unit (one instance x one method) is a JSON checkpoint, so a new
`Run all` resumes without repeating work.  Units run in parallel processes,
one per core.  All tree programs use the Frank-Wolfe of phase 2b (asw_de.py);
the inner problems of the linear penalty use pairwise Frank-Wolfe (asw_lin.py).
"""
import json
import math
import os
import time

import numpy as np

import asw_core as A
import asw_de as D
import asw_lin as L
from asw_exp import Runner, run_safely, case_key  # noqa: F401
from asw_exp2 import make_de_case as make_2b_case, validate_de  # noqa: F401

TOL_CERT, TOL_POL = 1e-4, 2e-4          # relative Frank-Wolfe tolerances (as in phase 2b)
PEN = dict(tol_abs=1e-5, tmax=300.0)    # inner problems of the linear penalty
PEN_SCALE = dict(tol_abs=2e-5, tmax=300.0)
INT_TL = 300.0                          # seconds per integer problem (S7)
FLUID = dict(tol=2e-6, max_iter=4000)
POLICY_METHODS = ("RS", "LA", "LAP", "STW", "STWS", "PLA")


# ----------------------------------------------------------------------------
# instances and units
# ----------------------------------------------------------------------------
def make_case(case):
    fam = case["fam"]
    if fam in ("F2s", "F1", "F2"):
        return make_2b_case(case)
    if fam == "F2r":
        return L.make_f2_rates(case["r"], case["T"], case["acc"], case["variant"],
                               case["rho"], epochs=case.get("epochs"))
    if fam == "F1slow":
        return L.f1_slow(case["r"], case["kappa"], case["label"], case["seed"],
                         T=case["T"], J=case["J"])
    if fam == "F2big":
        return L.make_f2_big(case["r"], case["T"], case["acc"], case["epochs"],
                             double_at=case.get("double_at"))
    if fam == "F1c":
        return L.f1_scaled(case["r"], case["kappa"], case["epochs"], case["acc"], case["label"],
                           case["seed"], case["c"], T=case["T"], J=case["J"])
    if fam == "F1p":
        return L.f1_platform(case["r"], case["kappa"], case["seed"], T=case["T"], J=case["J"],
                             decon=case["decon"], sig_t=case["sig_t"])
    raise ValueError(fam)


def key3(case, method):
    return f"c3_{method}_{case_key(case)}"


def _ol(pl, inst):
    tree = L.ol_tree(inst)
    r = pl._run(tree, "OL")
    return r, tree.leaf_plan(r["x"], 0)


def lin_quantities(inst, pl):
    """Optimal fixed plan x° and the linear quantities fixed in the experimental plan."""
    r, X0 = _ol(pl, inst)
    pi = inst.prior
    W_ol, W_a = L.lin_values(inst)
    out = dict(bound=r["bound"], W_OL=W_ol, W_A=W_a, Gamma_A=W_a - W_ol,
               gam_rel=(W_a - W_ol) / W_ol if W_ol > 0 else float("nan"))
    out["jensen_price"] = ((math.exp(-W_ol) - math.exp(-W_a)) / (1.0 - math.exp(-W_ol))
                           if W_ol > 0 else float("nan"))
    out["Delta_A"] = L.lam_at(inst, X0)
    m1, m2, lap = L.exposure_moments_by_regime(inst, X0)
    out["disp"] = float(pi @ (m2 - m1 ** 2))            # sum_e pi_e Var_nu Z_e(x°)
    out["jgap_x0"] = float(pi @ (lap - np.exp(-m1)))     # within-regime Jensen gap at x°
    out["sat"] = r["value"] / W_ol if W_ol > 0 else float("nan")
    tree = L.ol_tree(inst)
    sW, W2 = L.max_exposure_plan(tree, inst)
    XW = tree.leaf_plan(sW, 0)
    m1w, _, lapw = L.exposure_moments_by_regime(inst, XW)
    me = L.regime_max_exposure(inst)
    out.update(J_w=float(pi @ (lapw - np.exp(-m1w))),   # bound of the platform-effect corollary
               Fbar_xW=float(pi @ (1.0 - lapw)), W_OL_check=W2,
               m_e=me.tolist(), m_e_dev=float(np.max(np.abs(me - m1w) / np.maximum(me, 1e-12))))
    fo = L.fluid_solve(inst, L.ol_tree(inst), **FLUID)
    fa = L.fluid_solve(inst, L.adaptive_tree(inst), **FLUID)
    out.update(VF_OL=fo["value"], VF_OL_gap=fo["gap"], VF_A=fa["value"], VF_A_gap=fa["gap"],
               fluid_lo=fa["value"] / (fo["value"] + fo["gap"]) - 1.0,
               fluid_hi=(fa["value"] + fa["gap"]) / fo["value"] - 1.0,
               fluid_iters=[fo["iters"], fa["iters"]])
    return r["value"], out


def int_values(inst, time_limit=None, gap=1e-6):
    """Integer V_OL and V_A by outer approximation (Gurobi with lazy cuts, HiGHS
    as fallback), with or without deconfliction as the instance says."""
    prev = A.ENGINE["name"]
    A.ENGINE["name"] = "oa"
    try:
        ipl = A.Planner(inst, time_limit=time_limit or INT_TL, gap=gap)
        vol = A.value_schedule(ipl, [0])
        va = A.value_adaptive(ipl)
    finally:
        A.ENGINE["name"] = prev
    return va["value"], dict(bound=va["bound"], int_VA_gap=va["gap"], t_VA=va["time"],
                             int_OL=vol["value"], int_OL_bound=vol["bound"],
                             int_OL_gap=vol["gap"], t_OL=vol["time"], decon=inst.decon,
                             solver=ipl.stats[-1]["solver"])


def unit3(R, case, method, tmax):
    key = key3(case, method)
    if R.done(key):
        return R.load(key)
    inst = make_case(case)
    errs = inst.validate()
    if errs:
        raise ValueError(f"{inst.name}: {errs}")
    tol = TOL_POL if method in POLICY_METHODS else TOL_CERT
    pl = D.PlannerDE(inst, tol=tol, tmax=tmax)
    sched = [0] + inst.sig_periods
    pen = PEN_SCALE if case["fam"] == "F2big" else PEN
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
    elif method == "LAP":
        v = D.evaluate_policy_de(inst, sched, L.make_la_max(pl))
    elif method == "STW":
        v = D.evaluate_policy_de(inst, list(range(inst.T)), L.make_stewart(pl))
    elif method == "STWS":
        v = D.evaluate_policy_de(inst, list(range(inst.T)), L.make_stewart_seq(pl))
    elif method == "VPI":
        r = D.value_pi_de(pl)
        v, extra = r["value"], dict(bound=r["bound"])
    elif method == "U0":
        r = D.bound_U0_de(pl)
        v, extra = r["value"], dict(groups=r["groups"])
    elif method == "LIN":
        v, extra = lin_quantities(inst, pl)
    elif method == "INT":                      # integer model (S7): exact V_OL and V_A
        v, extra = int_values(inst)
    elif method == "PFX":                      # linear penalty at the optimal fixed plan
        r, X0 = _ol(pl, inst)
        plans = {leaf: X0 for leaf in L.adaptive_tree(inst).leaves}
        p = L.full_penalty_bound(inst, plans, **pen)
        v = p["bound"]
        extra = dict(OL=r["value"], OL_bound=r["bound"], U_value=p["value"], policy=p["policy"],
                     gap=p["gap"], max_inner_gap=p["max_inner_gap"], inner_iters=p["inner_iters"],
                     leaves=p["leaves"], pen_time=p["time"], pen_tol=pen["tol_abs"])
    elif method == "PLA":                      # linear penalty at the plan of the look-ahead
        t1 = time.time()
        plans = L.policy_leaf_plans(inst, pl.lookahead)
        t_pol = time.time() - t1
        p = L.full_penalty_bound(inst, plans, **pen)
        v = p["bound"]
        extra = dict(LA=p["policy"], U_value=p["value"], gap=p["gap"],
                     max_inner_gap=p["max_inner_gap"], inner_iters=p["inner_iters"],
                     leaves=p["leaves"], policy_time=t_pol, pen_time=p["time"],
                     pen_tol=pen["tol_abs"])
    else:
        raise ValueError(method)
    gaps = [s["gap"] for s in pl.stats] or [0.0]
    rec = dict(case=case, name=inst.name, method=method, value=float(v),
               time=time.time() - t, solves=len(pl.stats), max_gap=float(max(gaps)),
               max_iters=int(max([s["iters"] for s in pl.stats] or [0])), **extra)
    R.save(key, rec)
    R.log(f"  {method:4s} {inst.name}: {v:.6f}  solves {len(pl.stats)}  max gap "
          f"{100 * max(gaps):.4f}%  {rec['time']:.0f}s")
    return rec


# ----------------------------------------------------------------------------
# parallel runner
# ----------------------------------------------------------------------------
def _worker(args):
    base, case, method, tmax, deadline = args
    if time.time() > deadline:
        return None
    R = Runner(base)
    return run_safely(R, unit3, case, method, tmax)


def run_units(R, units, tmax, budget_h, workers=None):
    """units: list of (case, method), in priority order.  Stops submitting
    new units when the budget (hours) is spent; a new run resumes."""
    deadline = time.time() + budget_h * 3600
    todo = [(c, m) for c, m in units if not R.done(key3(c, m))]
    R.log(f"  {len(units) - len(todo)} units already done, {len(todo)} pending")
    if not todo:
        return
    workers = workers or max(1, os.cpu_count() or 1)
    args = [(R.base, c, m, tmax, deadline) for c, m in todo]
    if workers == 1:
        for a in args:
            _worker(a)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            for _ in pool.imap_unordered(_worker, args, chunksize=1):
                pass
    left = sum(not R.done(key3(c, m)) for c, m in units)
    if left:
        R.log(f"  {left} units left (time budget exhausted or errors): "
              "run again to resume them")


def units_s1(cases):
    return [(c, "LIN") for c in cases]


def units_s2(cases):
    order = ("VA", "LA", "U0", "RS", "VPI", "LIN", "OL")    # long units first
    return [(c, m) for c in cases for m in order]


def s3_methods(case):
    inst = make_case(case)
    return (["VA", "LAP", "LA", "RS"] + [f"VS{s}" for s in inst.sig_periods] +
            ["STW", "STWS", "LIN", "OL"])


def units_s3(cases):
    return [(c, m) for c in cases for m in s3_methods(c)]


def units_s4(cases):
    return [(c, m) for c in cases for m in ("PLA", "PFX", "VA", "U0")]


def units_scale(cases):
    return [(c, m) for c in cases for m in ("PFX", "PLA", "U0")] + [(c, "VA") for c in cases]


def units_s5(cases):
    return [(c, m) for c in cases for m in ("VA", "LA", "RS", "LIN")]


def units_s6(cases):
    return [(cases[0], "OL")] + [(c, "VA") for c in cases]


def units_s7(cases):
    return [(c, "INT") for c in cases] + [(c, "LIN") for c in cases if not c["decon"]]


def t4_checks(price, tol):
    """Accuracy-and-timing proposition on a grid price[(q, tau)] = V_A - V_OL (single
    binary signal of accuracy q after period tau): convex in q (the point
    q = 1/2 has price 0), price(q) <= (2q - 1) price(1), and not increasing
    in tau.  Returns a list of violations (empty if none)."""
    out = []
    qs = sorted({q for q, _ in price})
    taus = sorted({t for _, t in price})
    for t in taus:
        pts = [(0.5, 0.0)] + [(q, price[(q, t)]) for q in qs if (q, t) in price]
        for (q1, p1), (q2, p2), (q3, p3) in zip(pts, pts[1:], pts[2:]):
            lam = (q3 - q2) / (q3 - q1)
            if p2 > lam * p1 + (1 - lam) * p3 + 2 * tol:
                out.append(f"convexidad tau={t} q={q2}: {p2:.6f} > {lam * p1 + (1 - lam) * p3:.6f}")
        if (1.0, t) in price:
            for q in qs:
                if (q, t) in price and price[(q, t)] > (2 * q - 1) * price[(1.0, t)] + 2 * tol:
                    out.append(f"bound (2q-1) tau={t} q={q}: {price[(q, t)]:.6f} > "
                               f"{(2 * q - 1) * price[(1.0, t)]:.6f}")
    for q in qs:
        ts = [t for t in taus if (q, t) in price]
        for t1, t2 in zip(ts, ts[1:]):
            if price[(q, t2)] > price[(q, t1)] + 2 * tol:
                out.append(f"timing q={q}: price(tau={t2}) {price[(q, t2)]:.6f} > "
                           f"price(tau={t1}) {price[(q, t1)]:.6f}")
    return out


def validate_p2(R):
    """Checks of the priority-2 code on tiny instances."""
    checks = {}
    # (a) S5: rate scaling; Gamma_A / W_OL does not depend on c, and c = 1 is F1
    base = A.f1_instance(4, 4, dict(kind="epochs", epochs=[2, 3], acc=0.8, label="A2"), 0, T=5, J=2)
    gs = []
    for c in (0.25, 1, 4):
        inst = L.f1_scaled(4, 4, [2, 3], 0.8, "A2", 0, c, T=5, J=2)
        w_ol, w_a = L.lin_values(inst)
        gs.append((w_a - w_ol) / w_ol)
        if c == 1:
            checks["S5: c = 1 is the F1 instance"] = bool(np.abs(inst.g - base.g).max() == 0.0)
    checks["S5: Gamma_A/W_OL invariant in c"] = max(gs) - min(gs) <= 1e-9 * max(abs(gs[1]), 1e-12)
    # (b) S6 / T4 on a small grid of accuracies and times
    price = {}
    vol = None
    for tau in (1, 3):
        for q in (0.6, 0.8, 1.0):
            inst = A.f1_instance(3, 4, dict(kind="epochs", epochs=[tau], acc=q, label="x"), 0, T=5, J=2)
            pl = D.PlannerDE(inst, tol=TOL_CERT, tmax=60)
            if vol is None:
                vol = D.value_schedule_de(pl, [0])["value"]
            price[(q, tau)] = D.value_adaptive_de(pl)["value"] - vol
    checks["S6: T4 holds on a small grid"] = not t4_checks(price, TOL_CERT * (vol + max(price.values())))
    checks["S6: perfect signal has a positive price"] = price[(1.0, 1)] > 1e-6
    # (c) S7: integer engine with and without deconfliction against enumeration
    for decon in (True, False):
        inst = L.f1_platform(2, 2, 0, T=3, J=2, decon=decon, sig_t=1)
        va, ex = int_values(inst, time_limit=60)
        bol, bva = A.bf_value_schedule(inst, [0]), A.bf_value_schedule(inst, [0, 1])
        tag = "with" if decon else "without"
        checks[f"S7: integer V_OL {tag} deconfliction = enumeration"] = abs(ex["int_OL"] - bol) <= 1e-6
        checks[f"S7: integer V_A {tag} deconfliction = enumeration"] = abs(va - bva) <= 1e-6
        if decon:
            dc = (ex["int_OL"], va)
        else:
            nd = (ex["int_OL"], va)
            de = D.value_schedule_de(D.PlannerDE(inst, tol=TOL_CERT, tmax=60), [0])
    checks["S7: V_OL dc <= nd <= divisible"] = dc[0] <= nd[0] + 1e-9 and nd[0] <= de["bound"] + 1e-9
    for k, v in checks.items():
        R.log(f"  p2 {k:48s} {'OK' if v else 'FAIL'}")
    return all(bool(v) for v in checks.values())


# ----------------------------------------------------------------------------
# validation of the phase-2c code (tiny instances; must pass before the study)
# ----------------------------------------------------------------------------
def validate3(R):
    """Checks of the phase-2c code on tiny instances (about a minute)."""
    checks = {}
    # (a) platform effect on the rates: Gamma_A = 0, V_PI - V_OL <= J_w, m_e = E Z_e(x^W)
    inst = L.make_f2_rates(3, 5, 0.8, 0, 0.5, epochs=[2, 3])
    pl = D.PlannerDE(inst, tol=TOL_CERT, tmax=60)
    vol = D.value_schedule_de(pl, [0])
    vpi = D.value_pi_de(pl)
    lq = lin_quantities(inst, pl)[1]
    checks["F2r: Gamma_A <= 1e-9 W_OL"] = lq["Gamma_A"] <= 1e-9 * lq["W_OL"]
    checks["F2r: V_PI - V_OL <= J_w"] = vpi["value"] - vol["bound"] <= lq["J_w"] + 1e-9
    checks["F2r: m_e = E Z_e(x^W)"] = lq["m_e_dev"] <= 1e-9
    checks["F2r: V_OL <= fluid bound"] = vol["value"] <= lq["VF_OL"] + lq["VF_OL_gap"] + 1e-9
    # (b) slow searchers, three epochs: policies against V(S) and V_A
    inst = L.f1_slow(3, 4, "A6", 0, T=6, J=2)
    pl = D.PlannerDE(inst, tol=TOL_CERT, tmax=60)
    sched = [0] + inst.sig_periods
    va = D.value_adaptive_de(pl)
    vs = {s: D.value_schedule_de(pl, [0, s])["value"] for s in inst.sig_periods}
    la = D.evaluate_policy_de(inst, sched, pl.lookahead)
    lap = D.evaluate_policy_de(inst, sched, L.make_la_max(pl))
    stw = D.evaluate_policy_de(inst, list(range(inst.T)), L.make_stewart(pl))
    sts = D.evaluate_policy_de(inst, list(range(inst.T)), L.make_stewart_seq(pl))
    tl = 2 * TOL_POL * va["value"]
    checks["F1slow: V_LA >= V({0,s1})"] = la >= vs[inst.sig_periods[0]] - tl
    checks["F1slow: V_LA+ >= max V({0,s})"] = lap >= max(vs.values()) - tl
    checks["F1slow: policies <= V_A"] = max(la, lap, stw, sts) <= va["bound"] + 1e-9
    # (c) linear penalty: validity and U(a) <= Phi(a) + gap(a), at LA and at the fixed plan
    la2 = L.full_penalty_bound(inst, L.policy_leaf_plans(inst, pl.lookahead), tol_abs=1e-6)
    checks["F1slow: two evaluations of LA agree"] = abs(la2["policy"] - la) <= 1e-9
    checks["penalty at LA: U >= V_A"] = la2["bound"] >= va["value"] - 1e-9
    checks["penalty at LA: U <= Phi + gap"] = la2["value"] <= la2["policy"] + la2["gap"] + 1e-7
    r, X0 = _ol(pl, inst)
    fx = L.full_penalty_bound(inst, {lf: X0 for lf in L.adaptive_tree(inst).leaves}, tol_abs=1e-6)
    checks["penalty at x°: U >= V_A"] = fx["bound"] >= va["value"] - 1e-9
    checks["penalty at x°: U <= Phi + gap"] = fx["value"] <= fx["policy"] + fx["gap"] + 1e-7
    # (d) tightness at a nearly optimal adapted plan (pairwise Frank-Wolfe, tight tolerance)
    inst = L.f1_slow(3, 4, "A5", 0, T=5, J=1)
    tr = L.adaptive_tree(inst)
    rr = L.pfw(tr, None, tol_rel=1e-8, tmax=60)
    vopt = float(tr.total.sum() - rr["obj"])
    opt = L.full_penalty_bound(inst, {lf: tr.leaf_plan(rr["x"], li)
                                      for li, lf in enumerate(tr.leaves)}, tol_abs=1e-8, tmax=60)
    checks["penalty at optimal plan: U - V_A <= 1e-6"] = opt["bound"] - vopt <= 1e-6
    # (e) the two Frank-Wolfe engines agree on an open-loop problem
    tr = L.ol_tree(inst)
    a = tr.solve(tol=1e-6, max_iter=400000, tmax=60)
    b = L.pfw(tr, None, tol_rel=1e-6, tmax=60)
    checks["FW and pairwise FW agree"] = abs(a["value"] - (tr.total.sum() - b["obj"])) <= 3e-6
    for k, v in checks.items():
        R.log(f"  2c {k:44s} {'OK' if v else 'FAIL'}")
    return all(bool(v) for v in checks.values())


# ----------------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------------
def _rank(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), int(ok.sum())
    rx, ry = _rank(x[ok]), _rank(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return float("nan"), int(ok.sum())
    return float(np.corrcoef(rx, ry)[0, 1]), int(ok.sum())


def _get(R, case, method):
    k = key3(case, method)
    return R.load(k) if R.done(k) else None


def _f(x, w=9, p=5):
    return f"{x:{w}.{p}f}" if isinstance(x, (int, float)) and math.isfinite(x) else " " * (w - 3) + "nan"


def _ref(path):
    try:
        with open(path) as fh:
            return json.load(fh)["ref"]
    except Exception:  # noqa: BLE001
        return {}


def summarize3(R, S1, S2, S3, S4, SCALE, ref_path="phase2b_reference.json", S5=(), S6=(), S7=()):
    ref = _ref(ref_path)
    lines, fails = [], []
    nan = float("nan")

    # ---------------- S1 ----------------
    rows = []
    for c in S1:
        r = _get(R, c, "LIN")
        if r is None:
            continue
        rf = ref.get(r["name"], {})
        P = rf["VA"] / rf["OL"] - 1 if rf else nan
        rows.append((c, r, rf, P))
    if rows:
        lines.append("== S1: anatomy of phase 2b (linear quantities; P of phase 2b) ==")
        lines.append(f"{'instance':40s} {'V_OL':>9s} {'V_OL(2b)':>9s} {'P%(2b)':>8s} {'W_OL':>8s} "
                     f"{'W_A':>8s} {'Gam/W%':>8s} {'Jens%':>8s} {'fluid% [lo,hi]':>17s} "
                     f"{'Delta_A':>9s} {'V/W':>6s} {'disp':>8s} {'J_w':>8s}")
        dev = []
        for c, r, rf, P in rows:
            if rf:
                dev.append(abs(r["value"] / rf["OL"] - 1))
            lines.append(f"{r['name']:40s} {_f(r['value'])} {_f(rf.get('OL', nan))} {_f(100 * P, 8, 3)} "
                         f"{_f(r['W_OL'], 8, 4)} {_f(r['W_A'], 8, 4)} {_f(100 * r['gam_rel'], 8, 3)} "
                         f"{_f(100 * r['jensen_price'], 8, 3)} [{_f(100 * r['fluid_lo'], 7, 2)},"
                         f"{_f(100 * r['fluid_hi'], 7, 2)}] {_f(r['Delta_A'], 9, 6)} {_f(r['sat'], 6, 3)} "
                         f"{_f(r['disp'], 8, 3)} {_f(r['J_w'], 8, 4)}")
        if dev:
            lines.append(f"Consistency: max |V_OL / V_OL(2b) - 1| = {max(dev):.2e} over {len(dev)} instances")
        groups = (("F1 (all)", lambda c, r: c["fam"] == "F1"),
                  ("F2s acc 0.8 with lam > 0", lambda c, r: c["fam"] == "F2s" and c["acc"] == 0.8 and c["lam"] > 0),
                  ("F2s (all)", lambda c, r: c["fam"] == "F2s"))
        lines.append("C1: Spearman correlation with P (phase 2b)")
        c1 = []
        for g, sel in groups:
            sub = [(r, P) for c, r, rf, P in rows if sel(c, r)]
            if not sub:
                continue
            Pv = [P for _, P in sub]
            s_g, n_g = spearman([r["gam_rel"] for r, _ in sub], Pv)
            s_j, _ = spearman([r["jensen_price"] for r, _ in sub], Pv)
            s_f, _ = spearman([0.5 * (r["fluid_lo"] + r["fluid_hi"]) for r, _ in sub], Pv)
            lines.append(f"  {g:26s} n = {n_g:3d}   Gamma_A/W_OL {s_g:6.3f}   Jensen {s_j:6.3f}   fluid {s_f:6.3f}")
            if g != "F2s (all)":
                c1.append((g, s_g, n_g))
        if c1:
            ok = all(math.isfinite(s) and s >= 0.7 for _, s, _ in c1)
            full = len(c1) == 2 and all(math.isfinite(s) for _, s, _ in c1)
            verdict = ('MET' if ok else 'NOT MET') if full else 'INSUFFICIENT DATA'
            lines.append(f"  C1 (rho >= 0.7 in F1 and in F2s acc 0.8 lam > 0): {verdict} "
                         f"(n = {', '.join(str(n) for _, _, n in c1)}; 52 and 12 expected)")
        lines.append("")

    # ---------------- S2 ----------------
    rows = []
    for c in S2:
        d = {m: _get(R, c, m) for m in ("OL", "VA", "U0", "VPI", "RS", "LA", "LIN")}
        if d["OL"] is None and d["VA"] is None:
            continue
        rows.append((c, d))
    if rows:
        lines.append("== S2: exact platform effect (factor on the rates) ==")
        lines.append(f"{'instance':36s} {'OL':>9s} {'VA':>9s} {'U0':>9s} {'VPI':>9s} {'RS':>9s} {'LA':>9s} "
                     f"{'P_inf%':>8s} {'P_sup%':>8s} {'Gamma_A':>9s} {'VPI-VOL':>9s} {'J_w':>9s}  T1")
        c2 = {0.8: [], 1.0: []}
        for c, d in rows:
            v = {m: (d[m]["value"] if d[m] else nan) for m in d}
            ol = d["OL"]
            va = d["VA"]
            plo = phi = nan
            if ol and va:
                plo, phi = va["value"] / ol["bound"] - 1, va["bound"] / ol["value"] - 1
                c2[c["acc"]].append(phi)
            lin = d["LIN"]
            t1 = "-"
            if lin and ol and d["VPI"]:
                ok1 = lin["Gamma_A"] <= 1e-9 * lin["W_OL"]
                ok2 = d["VPI"]["value"] - ol["bound"] <= lin["J_w"] + 1e-9
                t1 = "OK" if (ok1 and ok2) else "FAIL"
                if t1 == "FAIL":
                    fails.append(f"T1 {d['OL']['name']}: Gamma_A {lin['Gamma_A']:.3e}, "
                                 f"VPI-VOL {d['VPI']['value'] - ol['bound']:.3e}, J_w {lin['J_w']:.3e}")
            name = (ol or va)["name"]
            lines.append(f"{name:36s} {_f(v['OL'])} {_f(v['VA'])} {_f(v['U0'])} {_f(v['VPI'])} {_f(v['RS'])} "
                         f"{_f(v['LA'])} {_f(100 * plo, 8, 3)} {_f(100 * phi, 8, 3)} "
                         f"{(lin['Gamma_A'] if lin else nan):9.1e} "
                         f"{_f(v['VPI'] - v['OL'], 9, 6)} {_f(lin['J_w'] if lin else nan, 9, 5)}  {t1}")
        for acc, lim, n_exp in ((0.8, 0.3, 6), (1.0, 0.5, 6)):
            vals = c2[acc]
            if vals:
                ok = len(vals) == n_exp and all(100 * x < lim for x in vals)
                lines.append(f"C2 acc {acc}: certified upper bound on P <= {100 * max(vals):.3f}% "
                             f"(limit {lim}%), {len(vals)}/{n_exp} instances: "
                             f"{'MET' if ok else ('NOT MET' if len(vals) == n_exp else 'incomplete')}")
        lines.append("")

    # ---------------- S3 ----------------
    rows = []
    for c in S3:
        ms = s3_methods(c)
        d = {m: _get(R, c, m) for m in ms}
        if d.get("OL") is None or d.get("VA") is None:
            if any(d.values()):
                rows.append((c, d))
            continue
        rows.append((c, d))
    if rows:
        lines.append("== S3: stress test of the look-ahead (slow searchers) ==")
        lines.append(f"{'instance':34s} {'OL':>9s} {'VA':>9s} {'RS':>9s} {'LA':>9s} {'LA+':>9s} {'STW':>9s} "
                     f"{'STWs':>9s} {'P%':>7s} {'capLA':>6s} {'capLA+':>6s} {'capRS':>6s} {'capSTW':>6s} {'capSTWs':>7s}  T2   V({{0,s}})")
        caps_la, n_plus = [], 0
        for c, d in rows:
            v = {m: (d[m]["value"] if d[m] else nan) for m in d}
            ol, va = v.get("OL", nan), v.get("VA", nan)
            P = va / ol - 1 if (ol == ol and va == va) else nan
            den = va - ol
            cap = lambda m: (v[m] - ol) / den if (den == den and den > 1e-9 and v[m] == v[m]) else nan  # noqa: E731
            vs = {m: v[m] for m in v if m.startswith("VS")}
            t2 = "-"
            if vs and v["LA"] == v["LA"] and v["LAP"] == v["LAP"] and all(x == x for x in vs.values()):
                s1 = "VS" + str(min(int(m[2:]) for m in vs))
                tl = 2 * TOL_POL * max(vs.values())
                ok = v["LAP"] >= max(vs.values()) - tl and v["LA"] >= vs[s1] - tl
                t2 = "OK" if ok else "FAIL"
                if not ok:
                    fails.append(f"T2 {c}: LA {v['LA']:.6f} LA+ {v['LAP']:.6f} V(S) {vs}")
            if P == P and P >= 0.01:
                caps_la.append(cap("LA"))
                if v["LAP"] - v["LA"] > 0.01 * den:
                    n_plus += 1
            name = next(r["name"] for r in d.values() if r)
            lines.append(f"{name:34s} {_f(ol)} {_f(va)} {_f(v['RS'])} {_f(v['LA'])} {_f(v['LAP'])} "
                         f"{_f(v['STW'])} {_f(v['STWS'])} {_f(100 * P, 7, 3)} {_f(cap('LA'), 6, 3)} {_f(cap('LAP'), 6, 3)} "
                         f"{_f(cap('RS'), 6, 3)} {_f(cap('STW'), 6, 3)} {_f(cap('STWS'), 7, 3)}  {t2:5s} "
                         + " ".join(f"{m}={x:.5f}" for m, x in sorted(vs.items())))
        if caps_la:
            med = float(np.median(caps_la))
            lines.append(f"C3: {len(caps_la)} instances with P >= 1%; median fraction captured by LA = "
                         f"{med:.3f}: {'MET' if med >= 0.9 else 'NOT MET'} (threshold 0.9). "
                         f"LA+ exceeds LA by more than 1% of the price in {n_plus} of them.")
        else:
            lines.append("C3: no instance with P >= 1% (or missing data)")
        lines.append("")

    # ---------------- S4 and scale ----------------
    for title, cases in (("S4: certificates with the linear penalty", S4),
                         ("S4, scale test", SCALE)):
        rows = []
        for c in cases:
            d = {m: _get(R, c, m) for m in ("PFX", "PLA", "VA", "U0")}
            if any(d.values()):
                rows.append((c, d))
        if not rows:
            continue
        lines.append(f"== {title} (excess = (U - V_A) / (V_A - V_OL); [optimistic, conservative]) ==")
        lines.append(f"{'instance':44s} {'OL':>9s} {'VA':>9s} {'LA':>9s} {'U0':>9s} {'U_fixed':>9s} {'U_LA':>9s} "
                     f"{'exc U0':>15s} {'exc U_fixed':>15s} {'exc U_LA':>15s} {'exc FW(LA)':>15s}  T3   "
                     f"times s: VA U0 PFX PLA")
        n_la = [0, 0, 0]            # count, optimistic < 0.1, conservative < 0.1
        n_fx = [0, 0]
        for c, d in rows:
            fx, la, va, u0 = d["PFX"], d["PLA"], d["VA"], d["U0"]
            name = next(r["name"] for r in d.values() if r)
            ol_v = fx["OL"] if fx else nan
            ol_b = fx["OL_bound"] if fx else nan
            va_v = va["value"] if va else nan
            va_b = va["bound"] if va else nan

            def exc(U):
                lo = (U - va_b) / (va_b - ol_v) if va_b - ol_v > 0 else nan
                hi = (U - va_v) / (va_v - ol_b) if va_v - ol_b > 0 else nan
                return lo, hi

            def fe(p):
                return f"[{_f(p[0], 6, 3)},{_f(p[1], 6, 3)}]"
            e0 = exc(u0["value"]) if u0 else (nan, nan)
            ef = exc(fx["value"]) if fx else (nan, nan)
            el = exc(la["value"]) if la else (nan, nan)
            ew = exc(la["LA"] + la["gap"]) if la else (nan, nan)
            t3 = "-"
            if va:
                oks = []
                for p in (fx, la):
                    if p:
                        pol = p["policy"] if "policy" in p else p["LA"]
                        oks.append(p["value"] >= va_v - 1e-9 and p["U_value"] <= pol + p["gap"] + 1e-7)
                if oks:
                    t3 = "OK" if all(oks) else "FAIL"
                    if t3 == "FAIL":
                        fails.append(f"T3 {name}")
            if la and va and fx and el[1] == el[1]:
                n_la[0] += 1
                n_la[1] += el[0] < 0.1
                n_la[2] += el[1] < 0.1
            if fx and u0:
                n_fx[0] += 1
                n_fx[1] += fx["value"] < u0["value"]
            tm = " ".join(f"{(r['time'] if r else nan):.0f}" for r in (va, u0, fx, la))
            lines.append(f"{name:44s} {_f(ol_v)} {_f(va_v)} {_f(la['LA'] if la else nan)} "
                         f"{_f(u0['value'] if u0 else nan)} {_f(fx['value'] if fx else nan)} "
                         f"{_f(la['value'] if la else nan)} {fe(e0)} {fe(ef)} {fe(el)} {fe(ew)}  {t3:5s} {tm}")
        if cases is S4 and n_la[0]:
            k = n_la[0]
            if n_la[2] >= 0.8 * k:
                verdict = "MET"
            elif n_la[1] < 0.8 * k:
                verdict = "NOT MET"
            else:
                verdict = "UNDETERMINED (depends on the precision of V_A)"
            lines.append(f"C4 (a): U_LA with excess < 10% of the price in {n_la[2]}/{k} (conservative) and "
                         f"{n_la[1]}/{k} (optimistic); threshold 80%: {verdict}")
        if cases is S4 and n_fx[0]:
            ok = n_fx[1] >= 2 * n_fx[0] / 3
            lines.append(f"C4 (b): U_fixed < U0 in {n_fx[1]}/{n_fx[0]}; threshold 2/3: "
                         f"{'MET' if ok else 'NOT MET'}")
        if cases is SCALE:
            for c, d in rows:
                fx, la = d["PFX"], d["PLA"]
                if fx or la:
                    name = next(r["name"] for r in d.values() if r)
                    lines.append(f"  {name}: leaves {(fx or la)['leaves']}; PFX penalty {fx['pen_time'] if fx else nan:.0f}s; "
                                 f"PLA policy {la['policy_time'] if la else nan:.0f}s + penalty "
                                 f"{la['pen_time'] if la else nan:.0f}s")
        lines.append("")

    extra, f2 = _blocks_p2(R, list(S5), list(S6), list(S7))
    lines += extra
    fails += f2
    lines.append("== Theorem checks (T1 to T4) and consistency checks ==")
    lines += ([f"  {x}" for x in fails] if fails else ["  no failures in the finished units"])
    txt = "\n".join(lines)
    with open(os.path.join(R.base, "all_summaries.txt"), "w") as fh:
        fh.write(txt + "\n")
    return txt


def _blocks_p2(R, S5, S6, S7):
    """Summary blocks of priority 2 (S5, S6, S7)."""
    lines, fails = [], []
    nan = float("nan")
    # ---------------- S5 ----------------
    combos = {}
    for c in S5:
        combos.setdefault((c["kappa"], c["label"], c["seed"]), []).append(c)
    rows = []
    for key, cs in combos.items():
        for c in sorted(cs, key=lambda d: d["c"]):
            lin, va, la, rs = (_get(R, c, m) for m in ("LIN", "VA", "LA", "RS"))
            if lin and va:
                ol = lin["value"]
                den = va["value"] - ol
                cap = lambda r: (r["value"] - ol) / den if (r and den > 1e-9) else nan  # noqa: E731
                rows.append((key, c["c"], dict(P=va["value"] / ol - 1, G=lin["gam_rel"], sat=lin["sat"],
                                               D=lin["Delta_A"] / ol, la=cap(la), rs=cap(rs), ol=ol)))
    if rows:
        lines.append("== S5: amount of effort (rates times c) ==")
        lines.append(f"{'(kappa, design, seed)':26s} {'c':>5s} {'V_OL':>8s} {'P%':>8s} {'Gam/W%':>8s} "
                     f"{'Delta/V%':>8s} {'V/W':>6s} {'capLA':>6s} {'capRS':>6s}")
        for key, cc, d in rows:
            lines.append(f"{str(key):26s} {cc:5.2f} {_f(d['ol'], 8, 5)} {_f(100 * d['P'], 8, 3)} "
                         f"{_f(100 * d['G'], 8, 3)} {_f(100 * d['D'], 8, 3)} {_f(d['sat'], 6, 3)} "
                         f"{_f(d['la'], 6, 3)} {_f(d['rs'], 6, 3)}")
        ok, done, gdev = 0, 0, 0.0
        by = {}
        for key, cc, d in rows:
            by.setdefault(key, {})[cc] = d
        for key, dd in by.items():
            gs = [d["G"] for d in dd.values()]
            if max(abs(x) for x in gs) > 0:
                gdev = max(gdev, (max(gs) - min(gs)) / max(abs(x) for x in gs))
            if all(cc in dd for cc in (0.25, 1, 4)):
                done += 1
                G = dd[0.25]["G"]
                c1 = dd[4]["P"] < dd[1]["P"]
                c2 = G > 0 and abs(dd[0.25]["P"] / G - 1) < abs(dd[1]["P"] / G - 1)
                ok += bool(c1 and c2)
        if done:
            lines.append(f"C5: P(c=4) < P(c=1) and P(c=0.25) closer to Gamma_A/W_OL than P(c=1) in {ok}/{done} "
                         f"combinations (8 expected); threshold 2/3: "
                         f"{'MET' if ok >= 2 * done / 3 else 'NOT MET'}"
                         + ("" if done == len(by) == 8 else " (incomplete)"))
        lines.append(f"Control: largest relative variation of Gamma_A/W_OL across values of c = {gdev:.1e} (should be ~0)")
        lines.append("")
    # ---------------- S6 ----------------
    if S6:
        olr = _get(R, S6[0], "OL")
        price, vmax = {}, 0.0
        for c in S6:
            va = _get(R, c, "VA")
            if olr and va:
                price[(c["acc"], c["epochs"][0])] = va["value"] - olr["value"]
                vmax = max(vmax, va["value"])
        if price:
            qs = sorted({q for q, _ in price})
            taus = sorted({t for _, t in price})
            lines.append("== S6: accuracy q and timing tau of a single signal (price V_A - V_OL; P in %) ==")
            lines.append(f"V_OL = {olr['value']:.6f}")
            lines.append(f"{'q, tau':10s} " + " ".join(f"{('tau=' + str(t)):>18s}" for t in taus))
            for q in qs:
                cells = []
                for t in taus:
                    p = price.get((q, t))
                    cells.append(f"{p:9.6f} ({100 * p / olr['value']:6.3f}%)" if p is not None else " " * 18)
                lines.append(f"{q:<10.2f} " + " ".join(cells))
            v4 = t4_checks(price, TOL_CERT * vmax)
            full = len(price) == len(S6)
            lines.append(f"T4 (convexity in q, bound (2q-1), monotonicity in tau): "
                         f"{'no failures' if not v4 else str(len(v4)) + ' failures'}"
                         + ("" if full else " (incomplete)"))
            fails += [f"T4 {x}" for x in v4]
            lines.append("")
    # ---------------- S7 ----------------
    pairs = {}
    for c in S7:
        pairs.setdefault((c["kappa"], c["J"], c["seed"]), {})["dc" if c["decon"] else "nd"] = c
    rows = []
    for key, d in sorted(pairs.items()):
        rd = _get(R, d["dc"], "INT") if "dc" in d else None
        rn = _get(R, d["nd"], "INT") if "nd" in d else None
        ln = _get(R, d["nd"], "LIN") if "nd" in d else None
        rows.append((key, rd, rn, ln))
    if any(rd or rn for _, rd, rn, _ in rows):
        lines.append("== S7: deconfliction (integer model, pure platform effect) ==")
        lines.append(f"{'(kappa, J, seed)':22s} {'OL dc':>9s} {'VA dc':>9s} {'P dc%':>8s} {'OL nd':>9s} "
                     f"{'VA nd':>9s} {'P nd%':>8s} {'diff pts':>8s} {'diff cons':>8s} {'Gam/W nd':>9s} "
                     f"{'V_OL div':>9s} {'max gap':>10s} {'t s':>6s}")
        n6, k6 = 0, 0
        for key, rd, rn, ln in rows:
            def pp(r):
                if not r:
                    return nan, nan, nan
                return (r["value"] / r["int_OL"] - 1, r["value"] / r["int_OL_bound"] - 1,
                        r["bound"] / r["int_OL"] - 1)
            pd, pdlo, pdhi = pp(rd)
            pn, pnlo, pnhi = pp(rn)
            dif, difc = 100 * (pd - pn), 100 * (pdlo - pnhi)
            gapm = max([r[k] for r in (rd, rn) if r for k in ("int_OL_gap", "int_VA_gap")] or [nan])
            tt = sum(r["time"] for r in (rd, rn) if r)
            if rd and rn:
                k6 += 1
                n6 += dif >= 0.1
                if rd["int_OL"] > rn["int_OL_bound"] + 1e-9 or rd["value"] > rn["bound"] + 1e-9:
                    fails.append(f"S7 consistency {key}: the value with deconfliction exceeds the bound without it")
                if ln and rn["int_OL"] > ln["bound"] + 1e-9:
                    fails.append(f"S7 consistency {key}: the integer V_OL exceeds the divisible-effort bound")
            lines.append(f"{str(key):22s} {_f(rd['int_OL'] if rd else nan)} {_f(rd['value'] if rd else nan)} "
                         f"{_f(100 * pd, 8, 3)} {_f(rn['int_OL'] if rn else nan)} {_f(rn['value'] if rn else nan)} "
                         f"{_f(100 * pn, 8, 3)} {_f(dif, 8, 3)} {_f(difc, 8, 3)} "
                         f"{(ln['gam_rel'] if ln else nan):9.1e} {_f(ln['value'] if ln else nan)} "
                         f"{(gapm if gapm == gapm else nan):10.1e} {tt:6.0f}")
        if k6:
            lines.append(f"C6: the price with deconfliction exceeds the price without it by >= 0.1 points in {n6}/{k6} "
                         f"(12 expected); threshold 8: {'MET' if n6 >= 8 else 'NOT MET'}"
                         + ("" if k6 == 12 else " (incomplete)"))
        lines.append("")
    return lines, fails
