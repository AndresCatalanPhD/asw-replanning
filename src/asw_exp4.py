"""asw_exp4.py -- experiment drivers of phase 3: integer implementation of
divisible-effort solutions, and deconfliction in the integer model when it binds.

Sections (fixed before any value of these instances was seen):

R1  Integer implementation at full size.  For instances of F1, F2s, F1slow and F1
    (8x8, three searchers), solve the divisible-effort fixed-plan and adaptive problems,
    and turn each solution into integer routes: vertices of the feasible set (integer
    routes, or integer adapted policies on the tree of signal histories) obtained from
    the linear minimization oracle at the divisible optimum, from a best-response
    iteration started there, and from random perturbations of its gradient; the best of
    them is improved by a search over single moves.  Every candidate is evaluated exactly
    in the integer model (without deconfliction when the
    instance has none, and only deconfliction-feasible candidates otherwise).  Because
    every value is at least as large with divisible effort, the divisible bounds give
    certified intervals for the integer optimum and for the integer price.
R2  The same rounding on the 3x3 instances of phase 2b, where the integer optimum is
    known exactly (phase2b_int_reference.json), to measure the loss of the rounding.
R3  Deconfliction that binds: family F1d, a stationary target concentrated in two cells,
    three searchers, a pure platform effect, and a perfect signal; integer V_OL and V_A
    with and without deconfliction, on a 3x3 grid with T = 3.  The horizon was shortened
    from T = 4 for solvability, after a test on one instance (seed 0, kappa 4) in which the
    adaptive problem with deconfliction kept a gap of about 0.5% after 300 s.
R4  Integer implementation of the look-ahead policy: the divisible look-ahead policy is
    rounded on the tree in the same way, for F1slow and the F1 instances of R1.

Every unit is a JSON checkpoint, so `Run all` resumes without repeating work.
"""
import json
import os
import time
import zlib

import numpy as np

import asw_core as A
import asw_de as D
import asw_lin as L
import asw_exp3 as X3
from asw_exp import Runner, run_safely, case_key  # noqa: F401

TOL_CERT = 1e-4                  # relative Frank-Wolfe tolerance (as in phases 2b and 2c)
TOL_POL = 2e-4
N_BR, N_PERT = 12, 96            # best-response steps and perturbed oracles per tree
PERT_SIGMA = (0.02, 0.1, 0.3)
INT_TL = 300.0                   # seconds per integer problem (R3)
LOCAL_SEARCH = True              # single-move search from the best candidate


# ----------------------------------------------------------------------------
# instances
# ----------------------------------------------------------------------------
def f1_deconflict(r, kappa, seed, T=3, J=3, decon=True, sig_t=1, attr=(0.40, 0.30)):
    """R3: a stationary target that is in one of two attractive cells with probability
    attr[0] and attr[1] and in each other cell with equal probability; J searchers that
    move to any neighboring cell (Chebyshev radius 1); spatially uniform rates
    alpha(j) = -ln(1 - 0.6 (1, 0.8, 0.9)_j); two equally likely regimes, regime 0 divides
    the rate of searcher 1 by kappa and regime 1 that of searcher 0 (a pure platform
    effect); a perfect signal after period sig_t.  With more searchers than attractive
    cells, deconfliction binds."""
    rng = np.random.default_rng(1000 + seed)
    n = r * r
    cells = rng.choice(n, size=2, replace=False)
    p0 = np.full(n, (1.0 - sum(attr)) / (n - 2))
    p0[cells[0]], p0[cells[1]] = attr
    starts = tuple(int(c) for c in rng.choice([c for c in range(n) if c not in cells], size=J,
                                              replace=False))
    adj = [A.grid_adj(r, r, 1, "chebyshev") for _ in range(J)]
    a = -np.log(1.0 - 0.6 * np.array((1.0, 0.8, 0.9)[:J]))
    fav = np.ones((2, J))
    fav[0, 1] = 1.0 / kappa
    fav[1, 0] = 1.0 / kappa
    al = fav[:, :, None, None] * a[None, :, None, None] * np.ones((1, 1, T, n))
    name = f"F1d_r{r}_T{T}_J{J}_k{kappa}_s{seed}_{'dc' if decon else 'nd'}"
    meta = dict(family="F1d", r=r, T=T, J=J, kappa=kappa, seed=seed, decon=decon, platform=True,
                attractive=[int(c) for c in cells])
    return A.Instance(name, n, adj, T, starts, p0, np.eye(n), [0.5, 0.5], 1.0 - np.exp(-al),
                      {sig_t: A.confusion(2, 1.0)}, meta=meta)


def make_case(case):
    if case["fam"] == "F1d":
        return f1_deconflict(case["r"], case["kappa"], case["seed"], T=case["T"], J=case["J"],
                             decon=case["decon"], sig_t=case["sig_t"])
    return X3.make_case(case)


def key4(case, method):
    return f"c4_{method}_{case_key(case)}"


# ----------------------------------------------------------------------------
# rounding of divisible-effort solutions to integer routes
# ----------------------------------------------------------------------------
def tree_value(tr, x):
    """Exact value of a plan on the tree; for a 0/1 vertex it is the value of the
    corresponding integer route or adapted integer policy without deconfliction."""
    return float(tr.total.sum()) - tr.fval(x)[0]


def decon_ok(tr, x):
    """True if no two searchers occupy the same cell in any node of the tree."""
    occ = x.argmax(-1)                                    # (N, J)
    if not np.allclose(x.max(-1), 1.0):
        return False
    srt = np.sort(occ, axis=1)
    return bool((np.diff(srt, axis=1) != 0).all())


def lmo_decon(tr, G):
    """Linear minimization oracle with deconfliction imposed searcher by searcher: the
    route of searcher j avoids, in every node of the tree, the cells of searchers 0..j-1."""
    s = tr.lmo(G)
    big = float(np.abs(G).max()) * 1e3 + 1.0
    for j in range(1, tr.inst.J):
        G2 = G.copy()
        for i in range(j):
            occ = s[:, i, :].argmax(-1)
            G2[np.arange(tr.N), j, occ] = big
        s[:, j, :] = tr.lmo(G2)[:, j, :]
    return s


def local_search(tr, s, decon, max_sweeps=30, tmax=120.0):
    """First-improvement search over single moves: the cell of one searcher in one node of
    the tree is changed to another cell that keeps the route feasible (adjacent to the cell
    of the parent node, or to the start cell, and with every child cell adjacent to it).
    Every move is evaluated exactly; returns the improved vertex and its value."""
    inst = tr.inst
    x = s.copy()
    best = tree_value(tr, x)
    children = [[] for _ in range(tr.N)]
    for i in range(tr.N):
        if tr.parent[i] >= 0:
            children[tr.parent[i]].append(i)
    adj = [[set(a) for a in inst.adj[j]] for j in range(inst.J)]
    t_end = time.time() + tmax
    for _ in range(max_sweeps):
        improved = False
        for i in range(tr.N):
            for j in range(inst.J):
                cur = int(x[i, j].argmax())
                pc = int(x[tr.parent[i], j].argmax()) if tr.parent[i] >= 0 else int(inst.starts[j])
                kids = [int(x[k, j].argmax()) for k in children[i]]
                others = {int(x[i, jj].argmax()) for jj in range(inst.J) if jj != j}
                for c in adj[j][pc]:
                    if c == cur or any(kc not in adj[j][c] for kc in kids):
                        continue
                    if decon and inst.J > 1 and c in others:
                        continue
                    x[i, j, cur], x[i, j, c] = 0.0, 1.0
                    v = tree_value(tr, x)
                    if v > best + 1e-12:
                        best, cur, improved = v, c, True
                    else:
                        x[i, j, c], x[i, j, cur] = 0.0, 1.0
            if time.time() > t_end:
                return x, best
        if not improved:
            break
    return x, best


def round_tree(tr, x_star, decon, rng, extra=(), best_response=True):
    """Best integer vertex among the candidates; returns (value, plan, info)."""
    seen, best = {}, (-np.inf, None, None)
    n_cand = n_feas = 0
    use_decon = decon and tr.inst.J > 1
    oracle = (lambda G: lmo_decon(tr, G)) if use_decon else tr.lmo

    def add(s, tag):
        nonlocal best, n_cand, n_feas
        key = s.argmax(-1).astype(np.int16).tobytes()
        if key in seen:
            return
        n_cand += 1
        ok = (not decon) or tr.inst.J == 1 or decon_ok(tr, s)
        if not ok:
            seen[key] = None
            return
        n_feas += 1
        v = tree_value(tr, s)
        seen[key] = v
        if v > best[0]:
            best = (v, s.copy(), tag)

    for tag, s in extra:
        add(s, tag)
    _, G = tr.fgrad(x_star)
    s = oracle(G)
    add(s, "lmo")
    v = s
    for _ in range(N_BR if best_response else 0):
        _, Gv = tr.fgrad(v)
        v = oracle(Gv)
        add(v, "best-response")
    for k in range(N_PERT):
        sig = PERT_SIGMA[k % len(PERT_SIGMA)]
        Gp = G * (1.0 + sig * rng.standard_normal(G.shape))
        add(oracle(Gp), f"perturbed{sig}")
    info = dict(candidates=n_cand, feasible=n_feas, best_from=best[2], before_search=best[0])
    if best[1] is not None and LOCAL_SEARCH:
        xs, vs = local_search(tr, best[1], use_decon)
        if vs > best[0] + 1e-12:
            best = (vs, xs, best[2] + "+search")
    info.update(best_from=best[2])
    return best[0], best[1], info


def _solve(tr, tol, tmax):
    r = tr.solve(tol=tol, tmax=tmax)
    return r


def rounding_unit(inst, tmax, rng, la=False):
    """Divisible OL and VA, and the best integer implementations of both."""
    out = {}
    t0 = time.time()
    tro = L.ol_tree(inst)
    ro = _solve(tro, TOL_CERT, tmax)
    v_ol, s_ol, info_ol = round_tree(tro, ro["x"], inst.decon, rng)
    out.update(de_OL=ro["value"], de_OL_bound=ro["bound"], de_OL_iters=ro["iters"],
               int_OL_round=v_ol, round_OL=info_ol)
    tra = L.adaptive_tree(inst)
    ra = _solve(tra, TOL_CERT, tmax)
    extra = []
    if s_ol is not None:
        extra.append(("fixed plan", L.embed(tra, tro.leaf_plan(s_ol, 0))))
    v_a, s_a, info_a = round_tree(tra, ra["x"], inst.decon, rng, extra=extra)
    out.update(de_VA=ra["value"], de_VA_bound=ra["bound"], de_VA_iters=ra["iters"],
               int_VA_round=v_a, round_VA=info_a, leaves=len(tra.leaves))
    if s_ol is not None:
        Xo = tro.leaf_plan(s_ol, 0)
        out["int_OL_route"] = [[int(c) for c in Xo[j].argmax(-1)] for j in range(inst.J)]
    out["solve_time"] = time.time() - t0
    return out


def rounding_la_unit(inst, tmax, rng):
    """The divisible look-ahead policy, and its best integer implementation on the tree."""
    t0 = time.time()
    pl = D.PlannerDE(inst, tol=TOL_POL, tmax=tmax)
    sched = [0] + inst.sig_periods
    plans = L.policy_leaf_plans(inst, pl.lookahead)
    tra = L.adaptive_tree(inst)
    x_la = L.plans_to_tree(tra, plans)
    v_la = tree_value(tra, x_la)
    v_int, _, info = round_tree(tra, x_la, inst.decon, rng, best_response=False)
    return dict(de_LA=v_la, int_LA_round=v_int, round_LA=info, solves=len(pl.stats),
                solve_time=time.time() - t0, schedule=sched)


# ----------------------------------------------------------------------------
# units
# ----------------------------------------------------------------------------
REF = {}


def load_reference(path):
    """Exact integer values of the 3x3 instances of phase 2b (for R2)."""
    global REF
    if path and os.path.exists(path):
        with open(path) as fh:
            REF = json.load(fh)["ref"]
    return len(REF)


def unit4(R, case, method, tmax):
    key = key4(case, method)
    if R.done(key):
        return R.load(key)
    inst = make_case(case)
    errs = inst.validate()
    if errs:
        raise ValueError(f"{inst.name}: {errs}")
    rng = np.random.default_rng(zlib.crc32(inst.name.encode()))
    t = time.time()
    if method == "RND":
        extra = rounding_unit(inst, tmax, rng)
        v = extra["int_VA_round"]
        if inst.name in REF:
            extra["int_exact"] = REF[inst.name]
    elif method == "RLA":
        extra = rounding_la_unit(inst, tmax, rng)
        v = extra["int_LA_round"]
    elif method == "INT":
        v, extra = X3.int_values(inst, time_limit=INT_TL)
    elif method == "DE":                       # divisible-effort OL and VA, for reference in R3
        pl = D.PlannerDE(inst, tol=TOL_CERT, tmax=tmax)
        ol = D.value_schedule_de(pl, [0])
        va = D.value_adaptive_de(pl)
        v = va["value"]
        extra = dict(bound=va["bound"], OL=ol["value"], OL_bound=ol["bound"])
    elif method == "LIN":
        pl = D.PlannerDE(inst, tol=TOL_CERT, tmax=tmax)
        v, extra = X3.lin_quantities(inst, pl)
    else:
        raise ValueError(method)
    rec = dict(case=case, name=inst.name, method=method, value=float(v), time=time.time() - t,
               decon=inst.decon)
    rec.update({k: w for k, w in extra.items() if k not in rec})
    R.save(key, rec)
    R.log(f"  {method:4s} {inst.name}: {v:.6f}  {rec['time']:.0f}s")
    return rec


def _worker(args):
    base, case, method, tmax, deadline, ref = args
    if time.time() > deadline:
        return None
    load_reference(ref)
    R = Runner(base)
    return run_safely(R, unit4, case, method, tmax)


def run_units(R, units, tmax, budget_h, workers=None, ref=None):
    deadline = time.time() + budget_h * 3600
    todo = [(c, m) for c, m in units if not R.done(key4(c, m))]
    R.log(f"  {len(units) - len(todo)} units already done, {len(todo)} pending")
    if not todo:
        return
    workers = workers or max(1, os.cpu_count() or 1)
    args = [(R.base, c, m, tmax, deadline, ref) for c, m in todo]
    if workers == 1:
        for a in args:
            _worker(a)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            for _ in pool.imap_unordered(_worker, args, chunksize=1):
                pass
    left = sum(not R.done(key4(c, m)) for c, m in units)
    if left:
        R.log(f"  {left} units left (time budget exhausted or errors): run again to resume them")


def units_r1(cases):
    return [(c, "RND") for c in cases]


def units_r3(cases):
    return [(c, "INT") for c in cases] + [(c, "LIN") for c in cases if not c["decon"]]


def units_r4(cases):
    return [(c, "RLA") for c in cases]


# ----------------------------------------------------------------------------
# validation (tiny instances, exact enumeration)
# ----------------------------------------------------------------------------
def validate4(R):
    """The exact value of a rounded integer vertex must equal the value of the same routes
    computed by enumeration in the integer model; the divisible values must bound the
    integer values; deconfliction must be respected when the instance has it."""
    ok = True
    rng = np.random.default_rng(4)
    for k in range(6):
        inst = A.f1_instance(3, 4.0, dict(kind="epochs", epochs=[1, 2], acc=0.8, label="A2"), k,
                             T=4, J=1 + k % 2)
        inst.meta["decon"] = bool(k % 2)
        inst.decon = bool(k % 2)
        out = rounding_unit(inst, 30.0, rng)
        tro = L.ol_tree(inst)
        X = np.zeros((inst.J, inst.T, inst.n))
        for j, route in enumerate(out["int_OL_route"]):
            X[j, np.arange(inst.T), route] = 1.0
        v_enum = float((inst.prior * A.plan_P(inst, tuple(tuple(int(route[t]) for route in out["int_OL_route"])
                                                            for t in range(inst.T)))).sum())
        c1 = abs(v_enum - out["int_OL_round"]) <= 1e-9
        c2 = out["int_OL_round"] <= out["de_OL_bound"] + 1e-9 and out["int_VA_round"] <= out["de_VA_bound"] + 1e-9
        c3 = out["int_VA_round"] >= out["int_OL_round"] - 1e-12
        c4 = True
        if inst.decon and inst.J > 1:
            routes = out["int_OL_route"]
            c4 = all(routes[0][t] != routes[1][t] for t in range(inst.T))
        ex = A.bf_value_schedule(inst, [0]) if inst.J == 1 else None
        c5 = ex is None or out["int_OL_round"] <= ex + 1e-9
        good = c1 and c2 and c3 and c4 and c5
        ok &= good
        R.log(f"    {inst.name} decon={inst.decon}: rounded OL {out['int_OL_round']:.6f} (enumeration "
              f"{v_enum:.6f}), rounded VA {out['int_VA_round']:.6f}, DE bounds {out['de_OL_bound']:.6f} / "
              f"{out['de_VA_bound']:.6f}{'' if ex is None else f', integer optimum OL {ex:.6f}'}  "
              f"{'OK' if good else 'FAIL'}")
    inst = f1_deconflict(3, 4.0, 0, decon=True)
    c = inst.validate() == [] and inst.decon and abs(inst.p0.sum() - 1) < 1e-12
    ok &= c
    R.log(f"    {inst.name}: instance {'OK' if c else 'FAIL'}")
    return bool(ok)


# ----------------------------------------------------------------------------
# summaries and criteria
# ----------------------------------------------------------------------------
def _q(v):
    v = np.asarray(v, float)
    return f"median {np.median(v):.4f}  range [{v.min():.4f}, {v.max():.4f}]" if len(v) else "none"


def summarize4(R, R1, R2, R3, R4):
    lines = ["== Phase 3: integer implementation of divisible-effort solutions ==", ""]
    get = lambda c, m: R.load(key4(c, m)) if R.done(key4(c, m)) else None  # noqa: E731

    # R1
    lines.append("-- R1: full-size instances (values: probabilities of detection) --")
    lines.append("P_div: divisible price (lower end); loss_bd: certified bound on the loss of the best implemented")
    lines.append("integer adaptive policy against the integer optimum; P_int_lo, P_int_hi: certified interval of the")
    lines.append("integer price; P_impl: implemented adaptive policy against implemented fixed plan (both exact).")
    lines.append(f"{'instance':42s} {'dec':>3s} {'P_div%':>7s} {'loss_bd%':>8s} {'P_int_lo%':>9s} "
                 f"{'P_int_hi%':>9s} {'P_impl%':>8s} {'best VA from':>14s}")
    fam_rows = {}
    for c in R1:
        r = get(c, "RND")
        if not r:
            continue
        rl = get(c, "RLA")
        v_a = max(r["int_VA_round"], rl["int_LA_round"] if rl else -1.0)   # best implemented policy
        src = r["round_VA"]["best_from"] if v_a == r["int_VA_round"] else "LA rounding"
        p_div = 100 * (r["de_VA"] / r["de_OL_bound"] - 1)
        loss = 100 * (r["de_VA_bound"] - v_a) / r["de_VA_bound"]
        lo = 100 * (v_a / r["de_OL_bound"] - 1)
        hi = 100 * (r["de_VA_bound"] / r["int_OL_round"] - 1)
        impl = 100 * (v_a / r["int_OL_round"] - 1)
        fam = r["name"].split("_")[0] + ("_8x8" if "_r8_" in r["name"] else "")
        fam_rows.setdefault(fam, []).append((p_div, loss, lo, hi, impl,
                                             100 * (r["de_OL_bound"] - r["int_OL_round"]) / r["de_OL_bound"]))
        lines.append(f"{r['name']:42s} {int(r['decon']):3d} {p_div:7.2f} {loss:8.2f} {lo:9.2f} {hi:9.2f} "
                     f"{impl:8.2f} {src:>14s}")
    lines.append("")
    for fam, rows in fam_rows.items():
        a = np.array(rows)
        lines.append(f"{fam:10s} n={len(a):2d} | loss bound of the fixed plan %: {_q(a[:, 5])}")
        lines.append(f"{'':10s}      | loss bound of the adaptive policy %: {_q(a[:, 1])}")
        lines.append(f"{'':10s}      | divisible price %: {_q(a[:, 0])}; implemented integer price %: {_q(a[:, 4])}")
    allr = np.array([x for rows in fam_rows.values() for x in rows]) if fam_rows else np.zeros((0, 6))
    lines.append("")

    # R2
    lines.append("-- R2: 3x3 instances with the exact integer optimum --")
    r2 = []
    for c in R2:
        r = get(c, "RND")
        if not r or "int_exact" not in r:
            continue
        ex = r["int_exact"]
        closed = ex["int_VA_gap"] <= 1e-4 and ex["int_OL_gap"] <= 1e-4
        dol = (ex["int_OL"] - r["int_OL_round"]) / ex["int_OL"]
        dva = (ex["int_VA"] - r["int_VA_round"]) / ex["int_VA"]
        p_ex = ex["int_VA"] / ex["int_OL"] - 1
        p_rd = r["int_VA_round"] / r["int_OL_round"] - 1
        r2.append((closed, dol, dva, p_ex, p_rd))
        lines.append(f"{r['name']:32s} closed {int(closed)} | loss of rounding OL {100 * dol:6.3f}%  "
                     f"VA {100 * dva:6.3f}% | integer price {100 * p_ex:6.2f}%, of the rounded policies "
                     f"{100 * p_rd:6.2f}%")
    lines.append("")

    # R3
    lines.append("-- R3: deconfliction that binds (integer model) --")
    r3 = []
    bases = sorted({c["seed"] * 100 + c["kappa"] for c in R3})
    for b in bases:
        dc = next((c for c in R3 if c["seed"] * 100 + c["kappa"] == b and c["decon"]), None)
        nd = next((c for c in R3 if c["seed"] * 100 + c["kappa"] == b and not c["decon"]), None)
        rd, rn = (get(dc, "INT") if dc else None), (get(nd, "INT") if nd else None)
        ln = get(nd, "LIN") if nd else None
        if not (rd and rn):
            continue
        pd = rd["value"] / rd["int_OL"] - 1
        pn = rn["value"] / rn["int_OL"] - 1
        active = abs(rd["int_OL"] - rn["int_OL"]) > 1e-6
        cert = rd["value"] / rd["int_OL_bound"] - 1 > rn["bound"] / rn["int_OL"] - 1
        r3.append((pd, pn, active, max(rd["int_VA_gap"], rd["int_OL_gap"], rn["int_VA_gap"], rn["int_OL_gap"]), cert))
        lines.append(f"{rd['name'][:-3]:30s} price with deconfliction {100 * pd:6.2f}%  without "
                     f"{100 * pn:6.2f}%  | constraint active {int(active)} | increase certified {int(cert)} | "
                     f"Gamma_A/W_OL without {(ln['gam_rel'] if ln else float('nan')):.1e} | max gap {r3[-1][3]:.1e}")
    lines.append("")

    # R4
    lines.append("-- R4: integer implementation of the look-ahead policy --")
    r4 = []
    for c in R4:
        r, rr = get(c, "RLA"), get(c, "RND")
        if not (r and rr):
            continue
        cap_div = (r["de_LA"] - rr["de_OL"]) / max(rr["de_VA"] - rr["de_OL"], 1e-12)
        best = max(rr["int_VA_round"], r["int_LA_round"])
        impl = best / rr["int_OL_round"] - 1
        cap_int = (r["int_LA_round"] - rr["int_OL_round"]) / (best - rr["int_OL_round"]) if impl >= 0.005 else None
        r4.append((cap_div, cap_int, (rr["de_VA"] / rr["de_OL_bound"] - 1)))
        lines.append(f"{r['name']:42s} capture of LA: divisible {cap_div:6.3f}, integer implementation "
                     + (f"{cap_int:6.3f}" if cap_int is not None else "   n/a")
                     + f" | rounded LA against rounded VA {100 * (r['int_LA_round'] / rr['int_VA_round'] - 1):+6.2f}%")
    lines.append("(integer capture: relative to the better of the rounded adaptive and look-ahead policies; n/a where")
    lines.append(" the implemented integer price is below 0.5%)")
    lines.append("")

    # criteria
    lines.append("== Criteria fixed before the runs ==")
    if len(allr):
        frac = float(np.mean(allr[:, 1] <= 10.0))
        lines.append(f"C7: the best implemented integer adaptive policy is within 10% of the divisible "
                     f"bound in {100 * frac:.0f}% of the {len(allr)} R1 instances; threshold 75%: "
                     f"{'MET' if frac >= 0.75 else 'NOT MET'}")
        big = allr[allr[:, 0] >= 2.0]
        if len(big):
            frac2 = float(np.mean(big[:, 4] >= 0.5 * big[:, 0]))
            lines.append(f"C8: where the divisible price is at least 2% ({len(big)} instances), the implemented "
                         f"integer price is at least half of it in {100 * frac2:.0f}%; threshold 75%: "
                         f"{'MET' if frac2 >= 0.75 else 'NOT MET'}")
    if r2:
        cl = [x for x in r2 if x[0]]
        frac3 = float(np.mean([x[1] <= 0.02 and x[2] <= 0.02 for x in cl])) if cl else float("nan")
        lines.append(f"C9: on the {len(cl)} closed 3x3 instances the rounded fixed plan and adaptive policy are "
                     f"within 2% of the integer optimum in {100 * frac3:.0f}%; threshold 75%: "
                     f"{'MET' if frac3 >= 0.75 else 'NOT MET'}")
    if r3:
        n_up = sum(pd >= pn + 0.001 for pd, pn, _, _, _ in r3)
        n_act = sum(a for _, _, a, _, _ in r3)
        n_cert = sum(c for *_, c in r3)
        lines.append(f"C10: deconfliction raises the price by at least 0.1 points in {n_up} of {len(r3)} "
                     f"instances (threshold 8 of 12: {'MET' if n_up >= 8 and len(r3) >= 12 else 'NOT MET'}"
                     f"{' (incomplete)' if len(r3) < 12 else ''}); the constraint changes the fixed-plan value "
                     f"in {n_act}; the increase is certified in {n_cert}")
    txt = "\n".join(lines)
    with open(os.path.join(R.base, "all_summaries.txt"), "w") as fh:
        fh.write(txt + "\n")
    return txt
