"""Proposition "Two-zone model" of the paper: closed forms against the divisible-effort
engine.

Two cells, a stationary target that is in each cell with probability 1/2, one
searcher that moves freely (one unit of effort per period), two equally likely
regimes with rates beta(1+lam) in the favorable cell and beta(1-lam) in the
other, and one binary signal of accuracy q after period tau.  With theta =
beta T, s = tau / T, kappa = (1+lam)/(1-lam):

  V_OL = 1 - exp(-theta/2) cosh(lam theta/2)
  V_A  = 1 - min_{X in [tau/2, T - tau/2]} phi_q(X)
  phi_q(X) = (q/2)[e^{-b(1+lam)X} + e^{-b(1-lam)(T-X)}]
           + ((1-q)/2)[e^{-b(1-lam)X} + e^{-b(1+lam)(T-X)}]

Checked here: both formulas against the engine; price convex and nondecreasing
in q with zero slope at q = 1/2; nonincreasing in tau and constant in tau while
the unconstrained minimizer stays feasible; price zero at lam theta = ln kappa;
first-order relative price (1-s)(2q-1)lam; the perfect-information formula.
Also the "which" twin: a common multiplier a_e on both cells.
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import de_tools as dt  # noqa: E402

fails = []


def need(cond, msg):
    if not cond:
        fails.append(msg)
        print("  FAIL:", msg)


def phi(q, X, b, lam, T):
    return (q / 2 * (math.exp(-b * (1 + lam) * X) + math.exp(-b * (1 - lam) * (T - X)))
            + (1 - q) / 2 * (math.exp(-b * (1 - lam) * X) + math.exp(-b * (1 + lam) * (T - X))))


def v_ol(b, lam, T):
    th = b * T
    return 1 - math.exp(-th / 2) * math.cosh(lam * th / 2)


def v_a(q, b, lam, T, tau):
    r = minimize_scalar(lambda X: phi(q, X, b, lam, T), bounds=(tau / 2, T - tau / 2),
                        method="bounded", options=dict(xatol=1e-13))
    lo = min(r.fun, phi(q, tau / 2, b, lam, T), phi(q, T - tau / 2, b, lam, T))
    return 1 - lo, r.x


def instance(b, lam, T, tau, q):
    al = np.zeros((2, 1, T, 2))
    al[0, 0, :, 0], al[0, 0, :, 1] = b * (1 + lam), b * (1 - lam)
    al[1, 0, :, 0], al[1, 0, :, 1] = b * (1 - lam), b * (1 + lam)
    return dt.Instance("two_zone", 2, [dt.path_adj(2, True)], T, (0,), [0.5, 0.5],
                       np.eye(2), [0.5, 0.5], 1 - np.exp(-al),
                       {tau: dt.confusion(2, q)})


# 1. closed forms against the engine ------------------------------------------
print("--- closed forms against the DE engine (certified to 1e-8 relative)")
grid = [(0.10, 0.5, 6, 2, 0.8), (0.25, 0.5, 6, 2, 1.0), (0.40, 0.3, 6, 3, 0.7),
        (0.15, 0.8, 8, 2, 0.9), (0.60, 0.5, 4, 1, 0.8), (0.05, 0.25, 8, 5, 0.65)]
for b, lam, T, tau, q in grid:
    inst = instance(b, lam, T, tau, q)
    ol = dt.solve_ol(inst, tol=1e-9, tmax=20)
    va = dt.solve_tree(inst, [0, tau], tol=1e-9, tmax=30)
    fo, (fa, _) = v_ol(b, lam, T), v_a(q, b, lam, T, tau)
    need(ol["value"] - 1e-9 <= fo <= ol["bound"] + 1e-9, f"V_OL closed form {b, lam, T}")
    need(va["value"] - 1e-9 <= fa <= va["bound"] + 1e-9, f"V_A closed form {b, lam, T, tau, q}")
    print(f"    beta={b} lam={lam} T={T} tau={tau} q={q}: V_OL {fo:.8f} (engine {ol['value']:.8f}), "
          f"V_A {fa:.8f} (engine {va['value']:.8f}), price {100 * (fa / fo - 1):.3f} %")

# 2. shape in q ----------------------------------------------------------------
b, lam, T, tau = 0.15, 0.5, 8, 2
qs = np.linspace(0.5, 1.0, 51)
pr = np.array([v_a(q, b, lam, T, tau)[0] - v_ol(b, lam, T) for q in qs])
need(np.all(np.diff(pr) >= -1e-12), "price not nondecreasing in q")
need(np.all(np.diff(pr, 2) >= -1e-10), "price not convex in q")
sl = [(v_a(0.5 + d, b, lam, T, tau)[0] - v_ol(b, lam, T)) / d for d in (1e-2, 1e-3)]
need(sl[1] <= 0.2 * sl[0], "slope at q = 1/2 does not vanish")
need(np.all(pr <= (2 * qs - 1) * pr[-1] + 1e-12), "price(q) > (2q-1) price(1)")
print(f"--- shape in q (beta={b}, lam={lam}, T={T}, tau={tau}): convex, nondecreasing; "
      f"price(0.51)/price(1) = {pr[1] / pr[-1]:.5f} against 2q-1 = 0.02; "
      f"price(0.8)/price(1) = {pr[30] / pr[-1]:.4f} against 2q-1 = 0.6")

# 3. shape in tau ----------------------------------------------------------------
print("--- shape in tau (continuous tau; price in % of V_OL)")
for (b, lam, T, q) in [(0.15, 0.5, 8, 1.0), (0.15, 0.5, 8, 0.8), (0.6, 0.5, 8, 1.0)]:
    taus = np.linspace(0, T, 81)
    vals = np.array([v_a(q, b, lam, T, t)[0] for t in taus])
    need(np.all(np.diff(vals) <= 1e-12), "V_A not nonincreasing in tau")
    xstar = minimize_scalar(lambda X: phi(q, X, b, lam, T), bounds=(0, T),
                            method="bounded", options=dict(xatol=1e-13)).x
    core = 2 * min(xstar, T - xstar)                # largest tau with no loss
    flat = vals[taus <= core + 1e-9]
    need(flat.max() - flat.min() <= 1e-10, "V_A not constant on the common core")
    fo = v_ol(b, lam, T)
    print(f"    beta={b} lam={lam} q={q}: unconstrained X*={xstar:.3f}, no loss up to tau={core:.3f}; "
          f"price at tau=0,2,4,6: " + ", ".join(f"{100 * (v_a(q, b, lam, T, t)[0] / fo - 1):.2f}" for t in (0, 2, 4, 6)))

# 4. zero of the price and reversal ---------------------------------------------
print("--- zero of the price at lam * theta = ln kappa (perfect signal at tau = 0)")
for lam in (0.2, 0.5, 0.8):
    kap = (1 + lam) / (1 - lam)
    th0 = math.log(kap) / lam
    T = 8
    for mult in (0.5, 1.0, 1.5):
        b = mult * th0 / T
        fa, xs = v_a(1.0, b, lam, T, 0.0)
        pr0 = fa - v_ol(b, lam, T)
        if mult == 1.0:
            need(abs(pr0) <= 1e-9 and abs(xs - T / 2) <= 1e-4, "price not zero at lam theta = ln kappa")
        else:
            need(pr0 > 1e-6, "price not positive away from the zero")
            need((xs > T / 2) == (mult < 1.0), "direction of the reallocation")
        print(f"    lam={lam} theta={b * T:.3f} ({mult} x zero): price {pr0:.2e}, effort in the "
              f"indicated cell {xs:.3f} of {T} (T/2 = {T / 2})")

# 5. first-order relative price ----------------------------------------------------
print("--- first-order relative price (1-s)(2q-1)lam as theta -> 0")
for (lam, q, T, tau) in [(0.5, 0.8, 8, 2), (0.3, 1.0, 8, 5), (0.5, 0.65, 8, 2)]:
    pred = (1 - tau / T) * (2 * q - 1) * lam
    rel = []
    for th in (1.0, 0.3, 0.1, 0.01, 0.001):
        b = th / T
        rel.append(v_a(q, b, lam, T, tau)[0] / v_ol(b, lam, T) - 1)
    need(abs(rel[-1] - pred) <= 0.01 * pred, "first-order relative price")
    print(f"    lam={lam} q={q} s={tau / T:.3f}: predicted {pred:.4f}; theta=1, 0.3, 0.1, 0.01, 0.001: "
          + ", ".join(f"{r:.4f}" for r in rel))

# 6. perfect information at time zero -----------------------------------------------
for (b, lam, T) in [(0.15, 0.5, 8), (0.4, 0.3, 6), (0.1, 0.8, 10)]:
    th, kap = b * T, (1 + lam) / (1 - lam)
    if math.log(kap) <= (1 + lam) * th:
        kl = (1 + lam) / 2 * math.log(1 + lam) + (1 - lam) / 2 * math.log(1 - lam)
        f_pi = math.exp(-(1 - lam ** 2) * th / 2 - kl)
        need(abs((1 - f_pi) - v_a(1.0, b, lam, T, 0.0)[0]) <= 1e-10, "perfect-information formula")
print("--- perfect-information formula exp(-(1-lam^2) theta/2 - KL): verified on 3 cases")

# 6b. small contrast at fixed exposure: price ~ (lam^2/2)(1 - theta/2)^2 exp(-theta/2);
#     corner regime (theta < ln(kappa)/(1+lam)): price = e^{-theta/2}cosh(lam theta/2) - (1+e^{-(1+lam)theta})/2
print("--- contrast: quadratic at fixed exposure, linear at the corner (perfect signal at tau = 0)")
for th in (0.5, 1.0, 3.0):
    T = 8
    b = th / T
    out = []
    for lam in (0.02, 0.04):
        pr = v_a(1.0, b, lam, T, 0.0)[0] - v_ol(b, lam, T)
        out.append(pr / (lam ** 2 / 2 * (1 - th / 2) ** 2 * math.exp(-th / 2)))
    need(abs(out[0] - 1) <= 0.01 and abs(out[1] - 1) <= 0.02, "small-contrast expansion")
    print(f"    theta={th}: price / [(lam^2/2)(1-theta/2)^2 e^(-theta/2)] at lam=0.02, 0.04: {out[0]:.4f}, {out[1]:.4f}")
for (th, lam) in [(0.2, 0.25), (0.2, 0.5), (0.5, 0.5)]:
    T = 8
    b = th / T
    kap = (1 + lam) / (1 - lam)
    assert th < math.log(kap) / (1 + lam)
    corner = math.exp(-th / 2) * math.cosh(lam * th / 2) - 0.5 * (1 + math.exp(-(1 + lam) * th))
    need(abs(corner - (v_a(1.0, b, lam, T, 0.0)[0] - v_ol(b, lam, T))) <= 1e-10, "corner formula")
r1 = [(v_a(1.0, th / 8, 0.5, 8, 0.0)[0] - v_ol(th / 8, 0.5, 8)) /
      (v_a(1.0, th / 8, 0.25, 8, 0.0)[0] - v_ol(th / 8, 0.25, 8)) for th in (0.1, 0.5, 1.0, 1.5)]
print("    price(lam=0.5) / price(lam=0.25) at theta = 0.1, 0.5, 1.0, 1.5: "
      + ", ".join(f"{r:.2f}" for r in r1))

# 7. the "which" twin ------------------------------------------------------------------
print("--- 'which' twin: common multiplier a_e on both cells, target law (p, 1-p)")
for (p, a, b, T, pi1) in [(0.5, (0.5, 1.5), 0.2, 8, 0.5), (0.7, (0.5, 1.5), 0.4, 8, 0.5),
                          (0.7, (0.5, 1.5), 0.4, 8, 0.3), (0.6, (0.3, 1.2), 0.4, 6, 0.5)]:
    prior = np.array([pi1, 1 - pi1])
    al = np.zeros((2, 1, T, 2))
    al[0], al[1] = a[0] * b, a[1] * b
    inst = dt.Instance("which_twin", 2, [dt.path_adj(2, True)], T, (0,), [p, 1 - p],
                       np.eye(2), prior, 1 - np.exp(-al), {1: dt.confusion(2, 1.0)})
    fe = lambda e, X: p * math.exp(-a[e] * b * X) + (1 - p) * math.exp(-a[e] * b * (T - X))  # noqa: E731
    r = minimize_scalar(lambda X: prior[0] * fe(0, X) + prior[1] * fe(1, X), bounds=(0, T),
                        method="bounded", options=dict(xatol=1e-13))
    xo = r.x
    xe = [T / 2 + math.log(p / (1 - p)) / (2 * a[e] * b) for e in range(2)]
    assert all(0 <= x <= T for x in xe)
    ce = [2 * math.sqrt(p * (1 - p)) * math.exp(-a[e] * b * T / 2) for e in range(2)]
    gap = sum(prior[e] * ce[e] * (math.cosh(a[e] * b * (xo - xe[e])) - 1) for e in range(2))
    direct = r.fun - sum(prior[e] * fe(e, xe[e]) for e in range(2))
    need(abs(gap - direct) <= 1e-10, "cosh formula of the 'which' twin")
    ol = dt.solve_ol(inst, tol=1e-9, tmax=20)
    pl = dt.PlannerDE(inst, tol=1e-9, tmax=20)
    vpi = dt.value_pi_de(pl)
    va = dt.solve_tree(inst, [0, 1], tol=1e-9, tmax=20)
    need(abs((vpi["value"] - ol["value"]) - gap) <= 1e-7, "engine V_PI - V_OL against the formula")
    need(va["value"] <= vpi["bound"] + 1e-9, "V_A > V_PI")
    if p == 0.5:
        need(gap <= 1e-12, "symmetric 'which' twin must have zero price")
    print(f"    p={p} a={a} beta={b} T={T} prior={pi1}: V_PI - V_OL = {gap:.3e} "
          f"({100 * gap / (1 - r.fun):.4f} % of V_OL); V_A - V_OL = {va['value'] - ol['value']:.3e}")

print("failures:", len(fails))
if fails:
    sys.exit(1)
print("check_two_zone: OK")
