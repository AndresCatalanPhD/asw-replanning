"""Divisible effort against integer effort: Proposition "Divisible against integer
effort" and Example "The price is not ordered between the two models" of the paper.

 A. V^DE >= V^int (no deconfliction) >= V^int (deconfliction) for the fixed
    plan, for one-epoch schedules and for the adaptive optimum: brute force on
    tiny random instances against DE certificates.  On integral plans the two
    objectives coincide, and a mixture of integer plans never beats the DE
    plan with the same marginals (Jensen).
 B. The price of not replanning is not ordered:
      star example      integer price 100 %, DE price sqrt(1 - gam);
      two-cell example  integer price 0,     DE price > 0;
      3x3 instance of the table of values and bounds (integer 7.8 %).

Usage: python3 check_de_int.py [random instances]
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import de_tools as dt  # noqa: E402
from asw_core import bf_value_schedule, plan_P, paper_3x3, all_continuations  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
rng = np.random.default_rng(5)
fails = []


def need(cond, msg):
    if not cond:
        fails.append(msg)
        print("  FAIL:", msg)


# A. inclusion ----------------------------------------------------------------------
print("--- A. V^DE >= V^int >= V^int with deconfliction (random tiny instances)")
dmin = []
for i in range(N):
    J = 1 + i % 2
    inst = dt.rand_instance(rng, "random", n=int(rng.integers(3, 5)), T=3, J=J, m=2,
                            n_epochs=int(rng.integers(1, 3)))
    if J == 2 and inst.starts[0] == inst.starts[1]:
        inst.starts = (inst.starts[0], (inst.starts[0] + 1) % inst.n)
    scheds = [[0], [0, inst.sig_periods[0]], [0] + inst.sig_periods]
    for S in scheds:
        inst.decon = False
        vi = bf_value_schedule(inst, S)
        inst.decon = True
        vd = bf_value_schedule(inst, S) if J == 2 else vi
        inst.decon = False
        de = dt.solve_tree(inst, S, tol=1e-6, tmax=5)
        need(vd <= vi + 1e-12, f"{inst.name} {S}: deconfliction raised the integer value")
        need(de["bound"] >= vi - 1e-9, f"{inst.name} {S}: V^DE < V^int (bound)")
        need(de["value"] >= vi - 2e-5, f"{inst.name} {S}: V^DE < V^int (value)")
        dmin.append(de["value"] - vi)
    # objectives coincide on integral plans; Jensen for mixtures of integer plans
    conts = all_continuations(inst, 0, inst.starts)
    k1, k2 = rng.integers(0, len(conts), size=2)
    X1, X2 = dt.plan_to_effort(inst, conts[k1]), dt.plan_to_effort(inst, conts[k2])
    need(np.abs(dt.detect_de(inst, X1) - plan_P(inst, conts[k1])).max() <= 1e-12,
         f"{inst.name}: DE and integer objectives differ on an integral plan")
    mix = 0.5 * (dt.detect_de(inst, X1) + dt.detect_de(inst, X2))
    need((dt.detect_de(inst, 0.5 * (X1 + X2)) >= mix - 1e-12).all(), f"{inst.name}: Jensen")
print(f"    {len(dmin)} comparisons; V^DE - V^int between {min(dmin):.2e} and {max(dmin):.4f}")

# B1. star: integer price 100 %, DE price sqrt(1 - gam) ---------------------------------
print("--- B1. star H-{A,B}, T=2, sensor in period 2 at A (regime 0) or B (regime 1), Y_1 perfect")
adj = [(0, 1, 2), (0, 1), (0, 2)]
for gam in (0.36, 0.75, 0.96):
    g = np.zeros((2, 1, 2, 3))
    g[0, 0, 1, 1] = gam
    g[1, 0, 1, 2] = gam
    inst = dt.Instance("star", 3, [adj], 2, (0,), [0, 0.5, 0.5], np.eye(3), [0.5, 0.5], g,
                       {1: dt.confusion(2, 1.0)})
    iol, iva = bf_value_schedule(inst, [0]), bf_value_schedule(inst, [0, 1])
    ol = dt.solve_ol(inst, tol=1e-9, tmax=10)
    va = dt.solve_tree(inst, [0, 1], tol=1e-9, tmax=10)
    need(abs(iol - gam / 4) <= 1e-12 and abs(iva - gam / 2) <= 1e-12, "star: integer closed forms")
    need(abs(ol["value"] - 0.5 * (1 - math.sqrt(1 - gam))) <= 1e-7, "star: DE fixed plan")
    need(abs(va["value"] - gam / 2) <= 1e-7, "star: DE adaptive")
    print(f"    gam={gam}: integer price {100 * (iva / iol - 1):.1f} %, DE price "
          f"{100 * (va['value'] / ol['value'] - 1):.1f} % (sqrt(1-gam) = {100 * math.sqrt(1 - gam):.1f} %)")

# B1b. same star with rates kappa*r and r (Proposition gap-de (b)): ratio V_A / V_OL
print("--- B1b. star with rates 3r in the favorable cell and r in the other: V_A / V_OL (limit 2k/(k+1) = 1.5)")
ratios = []
for r in (0.001, 0.05, 0.3, 1.0):
    al = np.zeros((2, 1, 2, 3))
    al[0, 0, 1, 1], al[0, 0, 1, 2] = 3 * r, r
    al[1, 0, 1, 1], al[1, 0, 1, 2] = r, 3 * r
    inst = dt.Instance("star_k", 3, [adj], 2, (0,), [0, 0.5, 0.5], np.eye(3), [0.5, 0.5],
                       1 - np.exp(-al), {1: dt.confusion(2, 1.0)})
    ol = dt.solve_ol(inst, tol=1e-10, tmax=10)
    va = dt.solve_tree(inst, [0, 1], tol=1e-10, tmax=10)
    ratios.append(va["value"] / ol["value"])
    need(va["value"] <= 1.5 * ol["bound"] + 1e-12, "star: V_A > rho V_OL")
print("    r = 0.001, 0.05, 0.3, 1.0: " + ", ".join(f"{x:.4f}" for x in ratios))
need(abs(ratios[0] - 1.5) <= 2e-3, "star: small-rate limit")
need(all(ratios[k] >= ratios[k + 1] - 1e-9 for k in range(3)), "star: ratio not decreasing on the grid")

# B2. two cells: integer price 0, DE price > 0 --------------------------------------------
print("--- B2. two cells, free movement, T=2, Y_1 perfect: g = (0.5, 0.3) or (0.5, 0.45) by regime")
g = np.zeros((2, 1, 2, 2))
g[0, 0, :, 0], g[0, 0, :, 1] = 0.5, 0.3
g[1, 0, :, 0], g[1, 0, :, 1] = 0.5, 0.45
inst = dt.Instance("two_cell", 2, [dt.path_adj(2, True)], 2, (0,), [0.5, 0.5], np.eye(2),
                   [0.5, 0.5], g, {1: dt.confusion(2, 1.0)})
iol, iva = bf_value_schedule(inst, [0]), bf_value_schedule(inst, [0, 1])
ol = dt.solve_ol(inst, tol=1e-9, tmax=10)
va = dt.solve_tree(inst, [0, 1], tol=1e-9, tmax=10)
print(f"    integer: V_OL = {iol:.6f}, V_A = {iva:.6f}; DE: V_OL = {ol['value']:.6f}, "
      f"V_A = {va['value']:.6f} (price {100 * (va['value'] / ol['value'] - 1):.3f} %)")
need(abs(iva - iol) <= 1e-12, "two-cell: integer price should be zero")
need(va["value"] - ol["bound"] > 1e-5, "two-cell: DE price should be positive")

# B3. the 3x3 instance of the table of values and bounds ----------------------------------------------------
print("--- B3. 3x3 instance of the table of values and bounds (integer: V_OL 0.1854, V_A 0.1999, price 7.8 %)")
inst = paper_3x3()
ol = dt.solve_ol(inst, tol=1e-6, tmax=60)
va = dt.solve_tree(inst, [0, 1, 2, 3], tol=1e-6, tmax=120)
lo = va["value"] / ol["bound"] - 1
hi = va["bound"] / ol["value"] - 1
print(f"    DE: V_OL = {ol['value']:.5f} [bound {ol['bound']:.5f}], V_A = {va['value']:.5f} "
      f"[bound {va['bound']:.5f}], price in [{100 * lo:.2f} %, {100 * hi:.2f} %]")
need(ol["bound"] >= 0.185398 - 1e-6 and va["bound"] >= 0.1999 - 1e-4, "3x3: DE below integer")

print("failures:", len(fails))
if fails:
    sys.exit(1)
print("check_de_int: OK")
