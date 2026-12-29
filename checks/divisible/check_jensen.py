"""Jensen refinement of the first-order theorem, the plan of maximal expected exposure
and the fluid problem (Proposition "Platform effects at finite rates" of the paper).

For a schedule S, an S-adapted plan z and the exposure Z = Z_e(z(y), omega),
a random variable under the joint law of (signals, regime, target path):

  (J1)  Phi(z) = 1 - E exp(-Z)  <=  1 - exp(-E Z)
  (J2)  W(S) - C/2 <= W(S) - M2/2 <= 1 - exp(-W(S)) - Var(Z)/2 <= Phi(z^S) <= V(S)
        and V(S) <= 1 - exp(-W(S)) <= W(S),
        with z^S a plan of maximal expected exposure W(S), Var and M2 the
        variance and the second moment of its exposure
  (J3)  exp(-W_OL)(1 - exp(-Gamma_A)) - Var_A/2 <= V_A - V_OL
            <= exp(-W_OL)(1 - exp(-Gamma_A)) + Var_OL/2,     Gamma_A = W_A - W_OL
  (J4)  platform effect ("which"): Gamma_A = 0, x^W maximizes the expected
        exposure under every regime, and with m_e = E_nu Z_e(x^W),
        V_A - V_OL <= V_PI - V_OL <= sum_e pi_e [E_nu exp(-Z_e) - exp(-m_e)]
                   <= (1/2) sum_e pi_e Var_nu(Z_e) <= C/2          (within regimes)
        which is at most the Jensen gap over (regime, path),
        E exp(-Z) - exp(-E Z) <= Var(Z)/2;  and V_PI = V_OL at any rates when
        the exposure of x^W does not depend on the target path
  (J5)  the plan of maximal expected exposure loses at most Var(Z)/2:
        V(S) - Phi(z^S) <= Var(Z(z^S))/2
  (J6)  the parameter-space bound EVPI <= EV - RP of stochastic programming
        (Avriel and Williams 1970) needs concavity in the random parameter
        and fails here: two cells, the rate a is in the first cell under one
        regime and in the second under the other.

  (J7)  fluid problem V^F(S) = max_z sum_{y,e} p(y) pi_e(y) [1 - exp(-<l_e, z(y)>)]:
        V^F(S) - (1/2) sum p pi Var_nu(Z_e(z^F(y))) <= Phi(z^F) <= V(S) <= V^F(S) <= 1 - exp(-W(S)),
        and under a platform effect V^F(S) = sum_e pi_e (1 - exp(-m_e)) for every S

For one regime and a fixed plan, V_OL <= 1 - exp(-W_OL) is inequality (9) of
Stewart (1979).  The enumeration of target paths used for the moments is
independent of the forward recursion of the engine, and the two values of
E exp(-Z) are compared.

Usage: python3 check_jensen.py [instances per kind]
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import de_tools as dt  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
rng = np.random.default_rng(11)
fails = []


def need(cond, msg):
    if not cond:
        fails.append(msg)
        print("  FAIL:", msg)


def target_paths(inst):
    """All target paths with positive probability: (P, T) cells and (P,) probabilities."""
    paths, probs = [], []
    for path in itertools.product(range(inst.n), repeat=inst.T):
        p = inst.p0[path[0]]
        for t in range(1, inst.T):
            p *= inst.M[path[t - 1], path[t]]
        if p > 0:
            paths.append(path)
            probs.append(p)
    return np.array(paths, dtype=np.int64), np.array(probs)


def exposure_moments(inst, tr, x, paths, probs):
    """E Z, E Z^2 and E exp(-Z) of the tree plan x, by enumeration of
    (signal leaf, regime, target path); compared with the forward recursion
    dt.exposure_moments, which is what the larger exploratory instances use."""
    al = dt.alpha_of(inst.g)                                  # (m, J, T, n)
    tt = np.arange(inst.T)
    m1 = m2 = lap = tot = 0.0
    for li in range(len(tr.leaves)):
        X = tr.leaf_plan(x, li)                               # (J, T, n)
        for e in range(inst.m):
            w = tr.W[li, e]                                   # P(leaf, regime)
            if w <= 0:
                continue
            A = np.einsum("jtc,jtc->tc", al[e], X)            # exposure rate collected at (t, c)
            z = A[tt[None, :], paths].sum(1)                  # (P,)
            tot += w * probs.sum()
            m1 += w * float(probs @ z)
            m2 += w * float(probs @ (z * z))
            lap += w * float(probs @ np.exp(-z))
    assert abs(tot - 1.0) < 1e-9, tot
    rec = dt.exposure_moments(inst, tr, x)
    need(max(abs(m1 - rec[0]), abs(m2 - rec[1]), abs(lap - rec[2])) <= 1e-10 * max(1.0, m2),
         f"{inst.name}: moment recursion != enumeration")
    return m1, m2, lap


max_exposure_plan = dt.max_exposure_plan


def analyse(inst, tol=1e-9, tmax=30):
    """All quantities of (J1)-(J5) for the schedules OL and A of one instance."""
    paths, probs = target_paths(inst)
    C, _ = dt.curvature(inst)
    out = {}
    for tag, S in (("OL", [0]), ("A", [0] + inst.sig_periods)):
        tr = dt.tree_of(inst, S)
        zW, W = max_exposure_plan(tr, inst)
        m1, m2, lap = exposure_moments(inst, tr, zW, paths, probs)
        var = m2 - m1 * m1
        phiW = 1.0 - tr.fval(zW)[0]
        need(abs(m1 - W) <= 1e-10, f"{inst.name} {tag}: E Z != W(S)")
        need(abs((1.0 - lap) - phiW) <= 1e-10, f"{inst.name} {tag}: enumeration != engine")
        r = dt.solve_tree(inst, S, tol=tol, tmax=tmax)
        # (J1) at the optimal plan found by the solver
        e1, _, lapx = exposure_moments(inst, tr, r["x"], paths, probs)
        need(abs((1.0 - lapx) - r["value"]) <= 1e-9, f"{inst.name} {tag}: value mismatch")
        need(r["value"] <= 1.0 - math.exp(-e1) + 1e-12, f"{inst.name} {tag}: (J1) fails")
        # (J2)
        ub = 1.0 - math.exp(-W)
        need(r["value"] <= ub + 1e-10, f"{inst.name} {tag}: V(S) > 1 - exp(-W)")
        need(ub <= W + 1e-15, f"{inst.name} {tag}: 1 - exp(-W) > W")
        lb = ub - var / 2
        need(phiW >= lb - 1e-12, f"{inst.name} {tag}: Phi(z^S) < 1 - exp(-W) - Var/2")
        need(r["bound"] >= phiW - 1e-10, f"{inst.name} {tag}: V(S) < Phi(z^S)")
        need(lb >= W - m2 / 2 - 1e-12 and W - m2 / 2 >= W - C / 2 - 1e-12,
             f"{inst.name} {tag}: chain of lower bounds")
        # (J5)
        need(r["bound"] - phiW <= var / 2 + 1e-7, f"{inst.name} {tag}: loss of z^S > Var/2")
        # (J7) fluid problem
        fl = dt.fluid_solve(inst, tr)
        vf, gf, zf, hvf = fl["value"], fl["gap"], fl["x"], fl["half_var"]
        phif = 1.0 - tr.fval(zf)[0]
        need(r["value"] <= vf + gf + 1e-9, f"{inst.name} {tag}: V(S) > V^F(S)")
        need(vf <= ub + 1e-12, f"{inst.name} {tag}: V^F(S) > 1 - exp(-W)")
        need(phif >= vf - hvf - 1e-12, f"{inst.name} {tag}: Phi(z^F) < V^F - within-regime Var/2")
        need(r["bound"] >= phif - 1e-10, f"{inst.name} {tag}: V(S) < Phi(z^F)")
        FLUID.append((inst.meta.get("kind", "?"), tag, r["value"], vf, gf, ub, hvf, phif,
                      "_eps" not in inst.name))
        out[tag] = dict(W=W, var=var, m2=m2, lap=lap, phiW=phiW, value=r["value"],
                        bound=r["bound"], loss=r["value"] - phiW)
        if tag == "OL":
            out["XW"] = tr.leaf_plan(zW, 0)
    out["C"] = C
    return out


def within_regime(inst, XW, tol=1e-9, tmax=30):
    """Quantities of (J4): per-regime maximal expected exposure, the within-regime
    Jensen gap and variance of the plan XW, and V_PI (value, certified bound)."""
    m1, m2, lap = dt.exposure_moments_by_regime(inst, XW)
    w_e, vpi, vpi_ub = np.zeros(inst.m), 0.0, 0.0
    for e in range(inst.m):
        one = np.eye(inst.m)[e]
        w_e[e] = dt.max_exposure_plan(dt.ol_tree(inst, one), inst)[1]
        r = dt.solve_ol(inst, tol=tol, tmax=tmax, w=one)
        vpi += inst.prior[e] * r["value"]
        vpi_ub += inst.prior[e] * r["bound"]
        need(r["value"] <= 1.0 - math.exp(-w_e[e]) + 1e-10,
             f"{inst.name}: V*_e > 1 - exp(-W_e), regime {e}")
    jg = float(inst.prior @ (lap - np.exp(-m1)))
    hv = float(inst.prior @ (m2 - m1 * m1)) / 2
    return dict(m1=m1, w_e=w_e, jg=jg, hv=hv, vpi=vpi, vpi_ub=vpi_ub)


print("=== (J1)-(J5) on random tiny instances")
rows = {}
FLUID = []
WITHIN = []
for kind in ("which", "where", "when", "random"):
    rows[kind] = []
    for i in range(N):
        inst = dt.rand_instance(rng, kind)
        if inst.n ** inst.T > 20000:
            continue
        for eps in (1.0, 0.3, 0.1):
            ins = inst if eps == 1.0 else dt.scaled(inst, eps)
            a = analyse(ins)
            ol, ad = a["OL"], a["A"]
            gam = ad["W"] - ol["W"]
            core = math.exp(-ol["W"]) * (1.0 - math.exp(-gam))
            lo, hi = ad["value"] - ol["bound"], ad["bound"] - ol["value"]
            slack = 1e-8
            need(hi >= core - ad["var"] / 2 - slack, f"{ins.name}: (J3) lower")
            need(lo <= core + ol["var"] / 2 + slack, f"{ins.name}: (J3) upper")
            need(lo <= gam + a["C"] / 2 + slack and hi >= gam - a["C"] / 2 - slack,
                 f"{ins.name}: old first-order interval")
            price = ad["value"] - ol["value"]
            if kind == "which":
                need(abs(gam) <= 1e-12, f"{ins.name}: which but Gamma_A = {gam}")
                jg = ol["lap"] - math.exp(-ol["W"])            # Jensen gap of the exposure of x^W
                old = ol["W"] - ol["phiW"]                     # W_OL - Fbar(x^W)
                need(lo <= jg + slack, f"{ins.name}: (J4) price > Jensen gap")
                need(jg <= ol["var"] / 2 + 1e-12 and ol["var"] <= ol["m2"] + 1e-12
                     and ol["m2"] <= a["C"] + 1e-12 and jg <= old + 1e-12,
                     f"{ins.name}: (J4) chain")
                wr = within_regime(ins, a["XW"])
                need(np.abs(wr["m1"] - wr["w_e"]).max() <= 1e-10,
                     f"{ins.name}: x^W does not maximize the exposure of every regime")
                need(wr["vpi"] - ol["bound"] <= wr["jg"] + slack,
                     f"{ins.name}: (J4) V_PI - V_OL > within-regime Jensen gap")
                need(lo <= wr["vpi_ub"] - ol["value"] + slack, f"{ins.name}: V_A - V_OL > V_PI - V_OL")
                need(-1e-12 <= wr["jg"] <= wr["hv"] + 1e-12 and wr["hv"] <= a["C"] / 2 + 1e-12
                     and wr["jg"] <= jg + 1e-12 and wr["hv"] <= ol["var"] / 2 + 1e-12,
                     f"{ins.name}: (J4) within-regime chain")
                vfl = float(ins.prior @ (1.0 - np.exp(-wr["m1"])))
                for kk, tg, _, vf, gf, _, _, _, _ in FLUID[-2:]:
                    need(vf <= vfl + 1e-12 and vf + gf >= vfl - 1e-9,
                         f"{ins.name} {tg}: fluid value != sum pi (1 - exp(-m_e)) under a platform effect")
                if eps == 1.0:
                    WITHIN.append(dict(price=price, evpi=wr["vpi"] - ol["value"], jgw=wr["jg"],
                                       hvw=wr["hv"], jg=jg, hv=ol["var"] / 2))
            if eps == 1.0:
                rows[kind].append(dict(price=price, core=core, gam=gam, vol=ol["value"],
                                       wol=ol["W"], var_ol=ol["var"], var_a=ad["var"],
                                       m2=ol["m2"], C=a["C"], loss_ol=ol["loss"],
                                       loss_a=ad["loss"],
                                       jg=ol["lap"] - math.exp(-ol["W"]),
                                       old=ol["W"] - ol["phiW"]))
    print(f"--- {kind}: {len(rows[kind])} instances (rates as generated, eps = 1)")
    for r in rows[kind][:4]:
        print(f"    price {r['price']:.5f} | exp(-W_OL)(1-exp(-Gamma_A)) {r['core']:.5f} "
              f"(Gamma_A {r['gam']:.5f}) | Var_OL/2 {r['var_ol'] / 2:.4f}, Var_A/2 {r['var_a'] / 2:.4f}, "
              f"M2/2 {r['m2'] / 2:.4f}, C/2 {r['C'] / 2:.4f} | V_OL {r['vol']:.4f}, "
              f"1-exp(-W_OL) {1 - math.exp(-r['wol']):.4f}, W_OL {r['wol']:.4f} | "
              f"loss of the max-exposure plan: OL {r['loss_ol']:.5f}, A {r['loss_a']:.5f}")

print("--- summary at eps = 1")
for kind, rs in rows.items():
    if not rs:
        continue
    v = np.array([[r["vol"], 1 - math.exp(-r["wol"]), r["wol"]] for r in rs])
    over_j = np.median(v[:, 1] / v[:, 0] - 1)
    over_w = np.median(v[:, 2] / v[:, 0] - 1)
    half = np.median([r["var_ol"] / 2 for r in rs])
    loss = np.median([r["loss_ol"] for r in rs]), max(r["loss_ol"] for r in rs)
    print(f"    {kind:6s}: median excess over V_OL of 1-exp(-W_OL): {100 * over_j:5.1f}% ; of W_OL: "
          f"{100 * over_w:5.1f}% ; median Var_OL/2 {half:.4f} ; loss of x^W (median, max) "
          f"{loss[0]:.5f}, {loss[1]:.5f}")
ws = rows["which"]
if ws:
    print("--- platform effect, bounds on the price at eps = 1 (price <= Jensen gap <= Var/2 <= M2/2; "
          "previous bound W_OL - Fbar(x^W))")
    for r in ws[:6]:
        print(f"    {r['price']:.2e} <= {r['jg']:.3e} <= {r['var_ol'] / 2:.3e} <= {r['m2'] / 2:.3e} ; "
              f"previous {r['old']:.3e}")
    ratio = [r["old"] / r["jg"] for r in ws if r["jg"] > 0]
    print(f"    previous bound / Jensen gap: median {np.median(ratio):.2f}, "
          f"min {min(ratio):.2f}, max {max(ratio):.2f}")

print("--- fluid problem at eps = 1, schedules OL and A: V(S) <= V^F(S) <= 1 - exp(-W(S)); "
      "excess over V(S), median by kind")
for kind in ("which", "where", "when", "random"):
    sel = [f for f in FLUID if f[0] == kind and f[8]]
    if sel:
        ex_f = np.median([f[3] / f[2] - 1 for f in sel])
        ex_j = np.median([f[5] / f[2] - 1 for f in sel])
        hvm = np.median([f[6] for f in sel])
        loss = np.median([f[2] - f[7] for f in sel]), max(f[2] - f[7] for f in sel)
        strict = sum(1 for f in sel if f[5] - f[3] > 1e-9)
        gmax = max(f[4] for f in FLUID if f[0] == kind)
        print(f"    {kind:6s}: V^F {100 * ex_f:5.1f}% ; 1-exp(-W) {100 * ex_j:5.1f}% ; V^F < 1-exp(-W) strictly in "
              f"{strict} of {len(sel)} ; median within-regime Var/2 at z^F {hvm:.4f} ; loss of z^F "
              f"(median, max) {loss[0]:.5f}, {loss[1]:.5f} ; largest Frank-Wolfe gap (all scales) {gmax:.1e}")
if WITHIN:
    print("--- platform effect, within-regime bounds at eps = 1: price <= V_PI - V_OL <= sum pi_e J_e "
          "<= sum pi_e Var_nu(Z_e)/2 ; bounds over (regime, path): Jensen gap, Var/2")
    for r in WITHIN[:6]:
        print(f"    {r['price']:.2e} <= {r['evpi']:.3e} <= {r['jgw']:.3e} <= {r['hvw']:.3e} ; "
              f"{r['jg']:.3e}, {r['hv']:.3e}")
    rat = [r["jg"] / r["jgw"] for r in WITHIN if r["jgw"] > 0]
    print(f"    Jensen gap over (regime, path) / within-regime Jensen gap: median {np.median(rat):.2f}, "
          f"min {min(rat):.2f}, max {max(rat):.2f}")

# ---------------------------------------------------------------------------
# (J4) exact zero: the plan of maximal expected exposure exposes every target
# path equally.  Three cells, free movement, target uniform with a doubly
# stochastic transition matrix, rates that do not depend on the cell, two
# platforms and three regimes with arbitrary multipliers, informative signals.
# The uniform spread has a deterministic exposure, hence V_PI = V_A = V_OL.
# ---------------------------------------------------------------------------
print("=== (J4) exact zero when the exposure of x^W does not depend on the target path")
r2 = np.random.default_rng(5)
for trial in range(3):
    n, T, J, m = 3, 3, 2, 3
    B = r2.uniform(0.05, 1.0, size=(n, n))
    M = (B + B.T) / 2
    for _ in range(2000):                                    # Sinkhorn: doubly stochastic
        M = M / M.sum(1, keepdims=True)
        M = M / M.sum(0, keepdims=True)
    M = M / M.sum(1, keepdims=True)
    beta = np.broadcast_to(r2.uniform(0.3, 2.0, size=(J, T, 1)), (J, T, n))
    a = r2.uniform(0.2, 3.0, size=(m, J))
    al = a[:, :, None, None] * beta[None]
    prior = r2.dirichlet(2 * np.ones(m))
    inst = dt.Instance(f"flat_{trial}", n, [dt.path_adj(n, True)] * J, T, (0, 1), np.ones(n) / n, M,
                       prior, 1 - np.exp(-al), {1: dt.confusion(m, 0.9), 2: dt.confusion(m, 1.0)})
    assert not inst.validate(), inst.validate()
    assert np.abs(np.ones(n) / n @ M - 1 / n).max() < 1e-9
    XU = np.full((J, T, n), 1.0 / n)                          # uniform spread
    m1, m2, lap = dt.exposure_moments_by_regime(inst, XU)
    need(np.abs(m2 - m1 * m1).max() <= 1e-12, "flat: exposure of the uniform spread is not deterministic")
    wr = within_regime(inst, XU, tol=1e-11)
    need(np.abs(wr["m1"] - wr["w_e"]).max() <= 1e-10, "flat: uniform spread is not of maximal exposure")
    closed = float(prior @ (1 - np.exp(-m1)))
    ol = dt.solve_ol(inst, tol=1e-11)
    va = dt.solve_tree(inst, [0] + inst.sig_periods, tol=1e-11)
    need(abs(ol["value"] - closed) <= 1e-8 and abs(wr["vpi"] - closed) <= 1e-8
         and abs(va["value"] - closed) <= 1e-8, "flat: V_OL, V_A, V_PI differ from the closed form")
    print(f"    trial {trial}: multipliers range {a.min():.2f}-{a.max():.2f}; closed form {closed:.8f}, "
          f"V_OL {ol['value']:.8f}, V_A {va['value']:.8f}, V_PI {wr['vpi']:.8f}")

# ---------------------------------------------------------------------------
# (J6) parameter-space bounds do not apply
# ---------------------------------------------------------------------------
print("=== (J6) two cells, rate a in cell 1 under regime 1 and in cell 2 under regime 2, T = 1")
for a in (0.5, 1.0, 2.0):
    al = np.zeros((2, 1, 1, 2))
    al[0, 0, 0, 0] = al[1, 0, 0, 1] = a
    inst = dt.Instance("aw", 2, [dt.path_adj(2, True)], 1, (0,), [0.5, 0.5], np.eye(2),
                       [0.5, 0.5], 1 - np.exp(-al), {})
    rp = dt.solve_ol(inst, tol=1e-12)
    ws_val = sum(inst.prior[e] * dt.solve_ol(inst, tol=1e-12, w=np.eye(2)[e])["value"] / 1.0
                 for e in range(2))
    mean = dt.Instance("aw_mean", 2, [dt.path_adj(2, True)], 1, (0,), [0.5, 0.5], np.eye(2),
                       [1.0], 1 - np.exp(-al.mean(0, keepdims=True)), {})
    ev = dt.solve_ol(mean, tol=1e-12)["value"]
    gam = dt.gam_at(inst, rp["X"])
    cf = (0.5 * (1 - math.exp(-a)), 1 - math.exp(-a / 4), 0.5 * (1 - math.exp(-a / 2)),
          a / 4 * math.exp(-a / 2))
    need(abs(ws_val - cf[0]) <= 1e-9 and abs(ev - cf[1]) <= 1e-9 and abs(rp["value"] - cf[2]) <= 1e-9
         and abs(gam - cf[3]) <= 1e-7, f"a={a}: closed forms")
    need(ws_val - rp["value"] <= gam + 1e-9, f"a={a}: EVPI > Delta_PI")
    fl = dt.fluid_solve(inst, dt.ol_tree(inst))               # interior optimum: even split
    need(fl["gap"] <= 1e-7 and abs(fl["value"] - (1 - math.exp(-a / 4))) <= 1e-7
         and abs(fl["x"][0, 0, 0] - 0.5) <= 1e-4, f"a={a}: fluid solver, interior optimum")
    print(f"    a = {a}: WS {ws_val:.5f}, EV (mean rates) {ev:.5f}, RP = V_OL {rp['value']:.5f}; "
          f"EVPI {ws_val - rp['value']:.5f}, 'EV - RP' {ev - rp['value']:.5f}, "
          f"Delta_PI(x_fixed) {gam:.5f}; fluid V^F_OL {fl['value']:.5f} after {fl['iters']} iterations")
    if a <= 2.0:
        need(ws_val > ev + 1e-6, f"a={a}: expected WS > EV")

print("failures:", len(fails))
if fails:
    sys.exit(1)
print("check_jensen: OK")
