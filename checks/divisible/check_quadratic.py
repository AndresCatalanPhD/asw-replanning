"""Quadratic bound on the price of a weak signal (divisible-effort model):
Proposition "Accuracy and timing", part (d), of the paper.

With a single signal whose kernel is q_theta = (1 - theta) q0 + theta q1, where q0 does
not depend on the regime and has full support, the claim is

    0 <= V_A(theta) - V_OL <= (theta^2 / 2) sum_e pi_e exp(Zbar_e) chi2(q1(.|e) || q0),

with Zbar_e = sum_{j,t} max_c alpha_{j,t}(c, e) and chi2(r || q0) = sum_y (r(y) - q0(y))^2 / q0(y).
For the symmetric signal with m values and accuracy q in [1/m, 1] the right side is
sum_e pi_e exp(Zbar_e) (m q - 1)^2 / (2 (m - 1)).

The script checks the inequality on random instances (unstructured, platform-effect and
spatial-effect rates, two and three regimes, rates scaled down so that the bound is not
trivial), using the certified values of the engine: the lower end of V_A minus the upper
end of V_OL must not exceed the bound by more than the solver tolerance.  It also reports
the ratio price / theta^2 as theta decreases, which must stay bounded, and counts the two
behaviors that the paper reports: instances in which price / theta^2 has a positive limit,
and instances in which the price is zero for every sufficiently weak signal.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from de_tools import (Instance, alpha_of, confusion, rand_instance, scaled, solve_ol,  # noqa: E402
                      solve_tree)

TOL = 1e-8
need_fail = []


def need(cond, msg):
    if not cond:
        need_fail.append(msg)
        print("  FAIL:", msg)


def with_signal(inst, tau, kernel):
    return Instance(inst.name + f"_tau{tau}", inst.n, inst.adj, inst.T, inst.starts, inst.p0, inst.M,
                    inst.prior, inst.g, {tau: kernel}, meta=dict(inst.meta))


def chi2(r, q0):
    return float(((r - q0) ** 2 / q0).sum())


rng = np.random.default_rng(20261220)
worst = 0.0
ratios = []
n_quad = n_flat = 0
for k in range(36):
    kind = ("random", "which", "where")[k % 3]
    m = 2 if k % 2 == 0 else 3
    base = rand_instance(rng, kind=kind, m=m, T=int(rng.integers(3, 5)), n_epochs=1)
    eps = float(rng.choice([0.05, 0.2, 1.0]))
    base = scaled(base, eps)
    tau = int(rng.integers(1, base.T))
    ny = int(rng.integers(2, 4))
    q0 = rng.dirichlet(2 * np.ones(ny))
    q1 = rng.dirichlet(0.5 * np.ones(ny), size=m)
    zbar = alpha_of(base.g).max(-1).sum((1, 2))
    const = 0.5 * float(sum(base.prior[e] * np.exp(zbar[e]) * chi2(q1[e], q0) for e in range(m)))
    ol = solve_ol(base, tol=TOL, tmax=60)
    vals = []
    for th in (1.0, 0.5, 0.25, 0.1):
        kern = (1 - th) * np.tile(q0, (m, 1)) + th * q1
        inst = with_signal(base, tau, kern)
        va = solve_tree(inst, [0, tau], tol=TOL, tmax=60)
        price_lo = va["value"] - ol["bound"]
        price_hi = va["bound"] - ol["value"]
        bound = const * th ** 2
        need(price_lo <= bound + 1e-7, f"{base.name} theta={th}: price {price_lo:.3e} > bound {bound:.3e}")
        need(price_hi >= -1e-7, f"{base.name} theta={th}: negative price {price_hi:.3e}")
        worst = max(worst, price_lo / bound if bound > 0 else 0.0)
        vals.append((th, max(price_lo, 0.0), price_hi))
    r = [p / th ** 2 for th, p, _ in vals]
    if vals[0][1] > 1e-6 and r[-1] > 1e-6 and 0.5 <= r[-1] / r[-2] <= 2.0:
        n_quad += 1
    if vals[0][1] > 1e-6 and max(v[2] for v in vals[2:]) <= 1e-9:
        n_flat += 1
    ratios.append(r)
    print(f"{base.name:28s} eps {eps:4.2f} m {m} tau {tau} | price/theta^2 at theta 1, .5, .25, .1: "
          + " ".join(f"{x:.3e}" for x in r) + f" | bound const {const:.3e}")

# symmetric signals: the bound in the form of the paper
for k in range(8):
    m = 2 + k % 2
    base = scaled(rand_instance(rng, kind="where", m=m, T=4, n_epochs=1), 0.1)
    zbar = alpha_of(base.g).max(-1).sum((1, 2))
    ol = solve_ol(base, tol=TOL, tmax=60)
    for q in (1.0, 0.8, 0.6, 1.0 / m + 0.02):
        inst = with_signal(base, 2, confusion(m, q))
        va = solve_tree(inst, [0, 2], tol=TOL, tmax=60)
        bound = float((base.prior * np.exp(zbar)).sum()) * (m * q - 1) ** 2 / (2 * (m - 1))
        need(va["value"] - ol["bound"] <= bound + 1e-7, f"symmetric m={m} q={q}: price above bound")
    print(f"symmetric m={m}: ok")

print(f"largest ratio of price to bound: {worst:.3f}")
print(f"instances with a positive limit of price/theta^2: {n_quad}; "
      f"with zero price for theta <= 0.25 but a positive price at theta = 1: {n_flat}")
need(n_quad > 0 and n_flat > 0, "both behaviors should occur")
med = np.median(np.array(ratios), axis=0)
print("median of price/theta^2 at theta 1, .5, .25, .1:", " ".join(f"{x:.3e}" for x in med))
if need_fail:
    print(f"check_quadratic: {len(need_fail)} FAILURES")
    sys.exit(1)
print("check_quadratic: OK")
