"""Theorem "First-order value of adaptivity", Corollary "Platform effects" and the
"where versus which" dichotomy of the paper.  In the notation of the paper,
a_e(j) is theta_e(j) and m_e(c) is psi_e(c).

With every detection rate multiplied by eps (DE model, no deconfliction),

  eps W - eps^2 Qbar / 2 <= V^eps <= eps W      for V = V_OL, V_A,

where W_OL, W_A are the fixed-plan and adaptive values of the linear routing
problem with rewards alpha_e(j,t,c) p_t(c), and Qbar = sum_e pi_e Zbar_e^2.
Hence |V_A^eps - V_OL^eps - eps Gamma_A| <= eps^2 Qbar / 2, Gamma_A = W_A - W_OL.

  "which"  alpha = a_e(j) beta(j,t,c)   =>  Gamma_A = 0 (any signals, any prior)
  "where"  alpha = beta(j,t,c) m_e(c)   =>  Gamma_A > 0 generically
  "when"   alpha = a_e(j,t) beta(j,t,c) =>  Gamma_A > 0 generically (counterexample
           to a "platform-only" statement with time-varying multipliers)

Also: for "which", V_A - V_OL <= W_OL - Fbar(x_W) <= (1/2) sum_e pi_e E[Z_e(x_W)^2]
with x_W a plan of maximal expected exposure; and, in the integer model, a
deconfliction rule makes "which" information worth a first-order amount.

Usage: python3 check_first_order.py [instances per kind]
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import de_tools as dt  # noqa: E402
from asw_core import bf_value_schedule  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
EPS = (1.0, 0.3, 0.1, 0.03, 0.01)
rng = np.random.default_rng(7)
fails = []


def need(cond, msg):
    if not cond:
        fails.append(msg)
        print("  FAIL:", msg)


def second_moment(inst, X):
    """sum_e pi_e E[Z_e(X, omega)^2] by enumeration of target paths."""
    a = dt.alpha_of(inst.g)
    tot = 0.0
    for path in itertools.product(range(inst.n), repeat=inst.T):
        p = inst.p0[path[0]]
        for t in range(1, inst.T):
            p *= inst.M[path[t - 1], path[t]]
        if p <= 0:
            continue
        for e in range(inst.m):
            z = sum(a[e, j, t, path[t]] * X[j, t, path[t]]
                    for j in range(inst.J) for t in range(inst.T))
            tot += inst.prior[e] * p * z * z
    return tot


def depletion_check(inst, X):
    """Proposition 'depletion': Gam(x) <= sum_j sum_e pi_e a_e(j) sum_t osc_c[...] <= 2 D sum_j abar_j B_j
    (up to the Frank-Wolfe gap of the fixed plan, which vanishes at an optimal plan)."""
    a, beta = inst.meta["a"], inst.meta["beta"]             # (m, J), (J, T, n)
    al = dt.alpha_of(inst.g)
    Gf = dt.regime_gradients(inst, X)                         # (m, T, J, n) = -alpha * rho
    rho = -Gf[:, :, 0, :] / np.transpose(al[:, 0], (0, 1, 2))  # (m, T, n), searcher 0
    marg = np.zeros((inst.T, inst.n))
    u = inst.p0.copy()
    for t in range(inst.T):
        marg[t] = u
        u = u @ inst.M
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(marg[None] > 0, rho / marg[None], 0.0)   # conditional survival
    Sref = 0.5 * (S.max(0) + S.min(0))
    D = float(np.abs(S - Sref[None]).max())
    b1 = 0.0
    for j in range(inst.J):
        for e in range(inst.m):
            d = beta[j] * (rho[e] - marg * Sref)              # (T, n)
            b1 += inst.prior[e] * a[e, j] * float((d.max(1) - d.min(1)).sum())
    abar = inst.prior @ a                                     # (J,)
    b2 = 2 * D * float(sum(abar[j] * (beta[j] * marg).max(1).sum() for j in range(inst.J)))
    gam = dt.gam_at(inst, X)
    olgap = dt.lam_at(inst, X, S=[0])[0]
    need(gam <= b1 + olgap + 1e-10, f"{inst.name}: Gam > depletion bound")
    need(b1 <= b2 + 1e-12, f"{inst.name}: depletion bounds not ordered")
    DEPL.append((gam, b1, b2, D))


DEPL = []
summary = {}
for kind in ("which", "where", "when", "random"):
    gammas, ratios = [], []
    for i in range(N):
        inst = dt.rand_instance(rng, kind)
        wol, wa = dt.lin_values(inst)
        gamA = wa - wol
        Q, _ = dt.curvature(inst)
        need(gamA >= -1e-12, f"{inst.name}: Gamma_A < 0")
        if kind == "which":
            need(abs(gamA) <= 1e-12, f"{inst.name}: which but Gamma_A = {gamA}")
        line = []
        for eps in EPS:
            ins = dt.scaled(inst, eps)
            ol = dt.solve_ol(ins, tol=1e-8, tmax=20)
            va = dt.solve_tree(ins, [0] + ins.sig_periods, tol=1e-8, tmax=30)
            slack = 1e-9 * eps
            need(ol["value"] <= eps * wol + slack, f"{ins.name}: V_OL > eps W_OL")
            need(va["value"] <= eps * wa + slack, f"{ins.name}: V_A > eps W_A")
            need(ol["bound"] >= eps * wol - eps * eps * Q / 2 - slack, f"{ins.name}: V_OL lower")
            need(va["bound"] >= eps * wa - eps * eps * Q / 2 - slack, f"{ins.name}: V_A lower")
            lo, hi = va["value"] - ol["bound"], va["bound"] - ol["value"]
            need(lo <= eps * gamA + eps * eps * Q / 2 + slack and
                 hi >= eps * gamA - eps * eps * Q / 2 - slack,
                 f"{ins.name}: first-order interval")
            price = va["value"] - ol["value"]
            line.append((eps, price / eps, (price - eps * gamA) / eps ** 2,
                         price / max(ol["value"], 1e-300)))
            if kind == "which" and eps == 1.0:
                tr = dt.ol_tree(inst)
                _, G0 = tr.fgrad(np.zeros((tr.N, inst.J, inst.n)))
                XW = tr.leaf_plan(tr.lmo(G0), 0)
                sat = wol - dt.Fbar(inst, XW)
                need(va["value"] - ol["bound"] <= sat + 1e-9,
                     f"{inst.name}: price > saturation loss of x_W")
                if inst.n ** inst.T <= 5000:
                    need(sat <= second_moment(inst, XW) / 2 + 1e-12,
                         f"{inst.name}: saturation loss > M2/2")
                depletion_check(inst, ol["X"])
        gammas.append(gamA / wol)
        ratios.append(line)
    summary[kind] = (gammas, ratios)
    print(f"--- {kind}: Gamma_A / W_OL per instance:",
          " ".join(f"{100 * g:.2f}%" for g in gammas))
    for line in ratios[:3]:
        print("    eps: (V_A-V_OL)/eps -> Gamma_A ; relative price:",
              " | ".join(f"{e:g}: {p:.5f}, {100 * rp:.3f}%" for e, p, _, rp in line))

print("--- 'which' at eps = 1: Gam(x), depletion bound, 2 D sum abar B, D:",
      " | ".join(f"{g:.4f} <= {b1:.4f} <= {b2:.4f} (D={D:.3f})" for g, b1, b2, D in DEPL[:4]))

# ---------------------------------------------------------------------------
# Spatial effect with two regimes, contrast lam and one binary signal:
# Gamma_A is convex, nondecreasing and piecewise linear in lam * (2q - 1),
# nonincreasing in tau, and can vanish below a threshold.
# ---------------------------------------------------------------------------
print("--- spatial family: Gamma_A / W_OL (%) against the effective contrast lam (2q-1)")
pos = 0
for i in range(N):
    seed = int(rng.integers(1 << 30))
    line = []
    for lam, q in ((0.2, 0.6), (0.4, 0.75), (0.8, 0.75), (0.8, 1.0)):
        inst = dt.where_instance(np.random.default_rng(seed), lam, q, 1)
        wol, wa = dt.lin_values(inst)
        line.append((lam * (2 * q - 1), wa / wol - 1))
    late = dt.where_instance(np.random.default_rng(seed), 0.8, 1.0, 3)
    wl = dt.lin_values(late)
    need(wl[1] / wl[0] - 1 <= line[-1][1] + 1e-12, "Gamma_A increases with a later signal")
    xs, ys = [c for c, _ in line], [v for _, v in line]
    need(all(ys[k] <= ys[k + 1] + 1e-12 for k in range(3)), "Gamma_A not monotone in the contrast")
    slopes = [ys[0] / xs[0]] + [(ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]) for k in range(3)]
    need(all(slopes[k] <= slopes[k + 1] + 1e-9 for k in range(3)), "Gamma_A not convex in the contrast")
    pos += ys[-1] > 1e-9
    if i < 4:
        print("    " + "  ".join(f"{c:.2f}: {100 * v:5.2f}" for c, v in line)
              + f"   | perfect signal after period 3 instead of 1: {100 * (wl[1] / wl[0] - 1):5.2f}")
    # the first-order limit of the exact price
    inst = dt.where_instance(np.random.default_rng(seed), 0.8, 1.0, 1)
    wol, wa = dt.lin_values(inst)
    ins = dt.scaled(inst, 0.001)
    ol = dt.solve_ol(ins, tol=1e-10, tmax=20)
    va = dt.solve_tree(ins, [0, 1], tol=1e-10, tmax=20)
    need(abs((va["value"] - ol["value"]) / ol["value"] - (wa / wol - 1)) <= 0.03 * (wa / wol - 1) + 0.002,
         "relative price does not approach Gamma_A / W_OL")
print(f"    Gamma_A > 0 at lam = 0.8 with a perfect signal in {pos} of {N} instances")

# ---------------------------------------------------------------------------
# Time-varying platform multipliers: path L-M-R, start M, T=3, the reward is
# in L at period 2 and in R at period 3; regime 0 sees well at period 2 only,
# regime 1 at period 3 only; perfect signal after period 1.  Gamma_A = 0.2.
# ---------------------------------------------------------------------------
beta = np.zeros((1, 3, 3))
beta[0, 1, 0] = beta[0, 2, 2] = 1.0
a_t = np.array([[1.0, 1.0, 0.2], [1.0, 0.2, 1.0]])            # a_e(t)
al = a_t[:, None, :, None] * beta[None]
inst = dt.Instance("when_example", 3, [dt.path_adj(3)], 3, (1,), [0.5, 0.0, 0.5], np.eye(3),
                   [0.5, 0.5], 1 - np.exp(-al), {1: dt.confusion(2, 1.0)})
wol, wa = dt.lin_values(inst)
need(abs(wol - 0.3) <= 1e-12 and abs(wa - 0.5) <= 1e-12, "'when' example: W_OL = 0.3, W_A = 0.5")
print(f"--- time-varying multipliers a_e(t): W_OL = {wol:.3f}, W_A = {wa:.3f}, Gamma_A = {wa - wol:.3f}")

# ---------------------------------------------------------------------------
# Integer model: deconfliction makes "which" information worth eps * (a-b)(pH-pL)/2
# ---------------------------------------------------------------------------
print("--- integer model, two cells, two searchers, 'which' regimes, perfect signal after period 1")
a_hi, a_lo, pH = 1.0, 0.2, 0.7
pred = (a_hi - a_lo) * (pH - (1 - pH)) / 2
for eps in (0.2, 0.05, 0.01, 0.002):
    out = []
    for decon in (True, False):
        al = np.zeros((2, 2, 2, 2))
        al[0, 0], al[0, 1] = a_hi, a_lo          # regime 0: searcher 0 strong
        al[1, 0], al[1, 1] = a_lo, a_hi
        g = 1 - np.exp(-eps * al)
        inst = dt.Instance("which_decon", 2, [dt.path_adj(2, True)] * 2, 2, (0, 1),
                           [pH, 1 - pH], np.eye(2), [0.5, 0.5], g,
                           {1: dt.confusion(2, 1.0)}, meta=dict(decon=decon))
        vol, va = bf_value_schedule(inst, [0]), bf_value_schedule(inst, [0, 1])
        out.append((va - vol) / eps)
    print(f"    eps={eps}: (V_A-V_OL)/eps = {out[0]:.5f} with deconfliction "
          f"(predicted limit {pred:.5f}), {out[1]:.5f} without")
    if eps <= 0.002:
        need(abs(out[0] - pred) <= 0.02 * pred, "deconfliction first-order value")
        need(abs(out[1]) <= 0.02 * pred, "no first-order value without deconfliction")

print("failures:", len(fails))
if fails:
    sys.exit(1)
print("check_first_order: OK")
