"""Theorem "Linearization sandwich" of the paper and the chain of displacement bounds
(divisible-effort model).

For a fixed plan x (here an approximately optimal fixed plan) and the tree
objective Phi, with d = s - x and s the adapted vertex returned by one tree DP:

  (S1)  V_A <= Fbar(x) + Lam(x)                         (concavity)
  (S2)  Phi(x + g d) >= Fbar(x) + g Lam - g^2 C / 2     for g in [0, 1]
        hence V_A >= Fbar(x) + min{Lam/2, Lam^2/(2C)}
  (S3)  Lam <= Gam_sig <= Gam,  U0 - Fbar(x) <= Gam_sig,  V_PI - Fbar(x) <= Gam
  (S4)  mixture plan: V_PI - Fbar(xbar) <= sum_e pi_e <grad P_e(xbar), x_e - xbar>
  (S5)  gradient multipliers: V_A <= U_grad <= Fbar(x) + Lam',  Lam <= Lam'

Usage: python3 check_sandwich.py [number of instances per kind]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import de_tools as dt  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
rng = np.random.default_rng(20261212)
TOL = 2e-7
fails = []
rows = []


def need(cond, msg):
    if not cond:
        fails.append(msg)
        print("  FAIL:", msg)


def finite_difference_check(inst, X):
    """Gradient formula and concavity along a feasible direction."""
    tr = dt.adaptive_tree(inst)
    xt = dt.embed(tr, X)
    obj, G = tr.fgrad(xt)
    s = tr.lmo(rng.normal(size=G.shape))            # a random adapted vertex
    d = s - xt
    h = 1e-5
    fd = (tr.fval(xt + h * d)[0] - tr.fval(xt - h * d)[0]) / (2 * h)
    an = float((G * d).sum())
    need(abs(fd - an) <= 1e-7 * max(1.0, abs(an)), f"{inst.name}: gradient {fd} vs {an}")
    vals = [tr.fval(xt + g * d)[0] for g in np.linspace(0, 1, 11)]
    second = np.diff(vals, 2)
    need(second.min() >= -1e-12, f"{inst.name}: undetected mass not convex on a segment")


for kind in ("random", "where", "which"):
    for i in range(N):
        inst = dt.rand_instance(rng, kind)
        ol = dt.solve_ol(inst, tol=1e-8, tmax=20)
        X = ol["X"]
        fx = dt.Fbar(inst, X)
        va = dt.solve_tree(inst, [0] + inst.sig_periods, tol=1e-7, tmax=30)
        finite_difference_check(inst, X)

        lam, tr, xt, s = dt.lam_at(inst, X)
        gsig, gam = dt.gam_sig_at(inst, X), dt.gam_at(inst, X)
        C, _ = dt.curvature(inst)
        # (S1)
        need(va["value"] <= fx + lam + TOL, f"{inst.name}: V_A > Fbar + Lam")
        # (S2) evaluated directly on the segment, and against the bound of V_A
        d = s - xt
        for g in (0.0, 0.25, 0.5, 1.0, min(1.0, lam / C)):
            phi = 1.0 - tr.fval(xt + g * d)[0]
            need(phi >= fx + g * lam - g * g * C / 2 - 1e-12,
                 f"{inst.name}: quadratic lower bound fails at g={g}")
        low = min(lam / 2, lam * lam / (2 * C))
        need(va["bound"] >= fx + low - TOL, f"{inst.name}: V_A < Fbar + min(...)")
        # (S3)
        need(lam <= gsig + 1e-10 and gsig <= gam + 1e-10,
             f"{inst.name}: chain Lam <= Gam_sig <= Gam fails")
        u0v = u0b = 0.0
        for ys, lik in dt.signal_leaves(inst, inst.sig_periods):
            py = float((inst.prior * lik).sum())
            if py > 0:
                r = dt.solve_ol(inst, tol=1e-7, tmax=20, w=inst.prior * lik / py)
                u0v += py * r["value"]
                u0b += py * r["bound"]
        need(u0v <= fx + gsig + TOL, f"{inst.name}: U0 > Fbar + Gam_sig")
        need(va["value"] <= u0b + TOL, f"{inst.name}: V_A > U0")
        piv = pib = 0.0
        xbar = np.zeros_like(X)
        xe = []
        for e in range(inst.m):
            one = np.zeros(inst.m)
            one[e] = 1.0
            r = dt.solve_ol(inst, tol=1e-7, tmax=20, w=one)
            piv += inst.prior[e] * r["value"]
            pib += inst.prior[e] * r["bound"]
            xbar += inst.prior[e] * r["X"]
            xe.append(r["X"])
        need(piv <= fx + gam + TOL, f"{inst.name}: V_PI > Fbar + Gam")
        need(u0v <= pib + TOL, f"{inst.name}: U0 > V_PI")
        # (S4) mixture of the regime-optimal plans
        Gf = dt.regime_gradients(inst, xbar)              # grad f_e at xbar
        disp = 0.0
        for e in range(inst.m):
            de = np.transpose(xe[e] - xbar, (1, 0, 2))
            disp += inst.prior[e] * float(-(Gf[e] * de).sum())
        fbar_mix = dt.Fbar(inst, xbar)
        need(fbar_mix <= ol["bound"] + TOL, f"{inst.name}: mixture plan beats V_OL")
        need(piv - fbar_mix <= disp + TOL, f"{inst.name}: mixture displacement bound")
        # (S5) gradient multipliers
        gm = dt.grad_multiplier_bound(inst, X, tol_abs=1e-9)
        need(va["value"] <= gm["bound"] + TOL, f"{inst.name}: V_A > U_grad")
        need(gm["value"] <= fx + gm["lam_prime"] + TOL, f"{inst.name}: U_grad > Fbar + Lam'")
        need(lam <= gm["lam_prime"] + 1e-10, f"{inst.name}: Lam > Lam'")

        price = va["value"] - fx
        rows.append(dict(kind=kind, name=inst.name, vol=fx, price=price, lam=lam,
                         gsig=gsig, gam=gam, lamp=gm["lam_prime"], C=C,
                         u0=u0b - fx, ugrad=gm["bound"] - fx, pi=pib - fx,
                         mix=disp, zero=(lam <= 1e-9), free=inst.meta["free"]))

print(f"{len(rows)} instances; failures: {len(fails)}")
print("kind    price/V_OL   Lam/price  U0x/price  Ugrad/price  Gam_sig/price  Gam/price  (medians, instances with price > 1e-6)")
for kind in ("random", "where", "which"):
    R = [r for r in rows if r["kind"] == kind and r["price"] > 1e-6]
    if not R:
        print(f"{kind:7s} no instance with a positive price")
        continue
    med = lambda k: float(np.median([r[k] / r["price"] for r in R]))  # noqa: E731
    pr = float(np.median([r["price"] / r["vol"] for r in R]))
    print(f"{kind:7s} {100 * pr:8.3f} %  {med('lam'):9.3f}  {med('u0'):9.3f}  "
          f"{med('ugrad'):10.3f}  {med('gsig'):12.3f}  {med('gam'):9.3f}   n={len(R)}")
R = [r for r in rows if r["price"] > 1e-6]
print("U_grad <= U0 in", sum(r["ugrad"] <= r["u0"] + 1e-9 for r in R), "of", len(R),
      "| Fbar + Lam <= U0 in", sum(r["lam"] <= r["u0"] + 1e-9 for r in R),
      "| Lam' <= Gam_sig in", sum(r["lamp"] <= r["gsig"] + 1e-9 for r in rows), "of", len(rows))
print("max Lam/price:", max(r["lam"] / r["price"] for r in R),
      "| min Lam/price:", min(r["lam"] / r["price"] for r in R))
nz = [r for r in rows if r["zero"]]
print("instances with Lam = 0:", len(nz), "| largest price among them:",
      max([r["price"] for r in nz], default=0.0))
print("largest price when Lam <= 1e-9 must be ~0; smallest Lam when price <= 1e-9:",
      min([r["lam"] for r in rows if r["price"] <= 1e-9], default=None))
if fails:
    sys.exit(1)
print("check_sandwich: OK")
