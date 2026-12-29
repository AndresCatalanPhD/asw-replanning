"""Checks of the bounds on the value of adaptivity (exact arithmetic unless noted):
the regime-separation lemma, Theorems "Multiplicative bound" and "Additive bound",
and the hub instances that attain the multiplicative factor.

(1) Regime-separation lemma: P_e(x) <= kappa P_e'(x) for every plan.
(2) Multiplicative bound: V_PI <= rho(kappa, prior) V_OL, hence V_A <= rho V_OL.
(3) Additive bound: V_A - V_OL <= (1-1/kappa) max_e V*_e E TV(pi_T, pi)
    and E TV <= sqrt(I/2) (float).
(4) Tight family: hub (star) instances with V_A = V_PI = rho(kappa, prior) V_OL
    exactly, for several (m, kappa, prior).
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

rng = random.Random(7)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
worst_ratio = Fr(0)

for it in range(N):
    kind, gargs = rng.choice([("grid", (2, 3)), ("path", (4,)), ("cycle", (5,))])
    T = rng.choice([3, 4])
    m = rng.choice([2, 3])
    inst = random_instance(rng, kind, gargs, T=T, m=m, p_signal=1.0,
                           gden=rng.choice([4, 10]))
    P = inst.Ptab()
    k = kappa(inst)
    for x in inst.plans():
        for e in range(m):
            for e2 in range(m):
                assert P[x][e][0] <= k * P[x][e2][0]
    VOL, VA, VPI = v_ol(inst)[0], v_adaptive(inst), v_pi(inst)
    r = rho(k, inst.prior)
    assert VPI <= r * VOL and VA <= r * VOL
    assert r <= k * m / (k + m - 1)
    worst_ratio = max(worst_ratio, (VPI / VOL) / r)
    vbar = max(P[x][e][0] for x in inst.plans() for e in range(m))
    tv = etv(inst, 0, T - 1)
    assert VA - VOL <= (1 - 1 / k) * vbar * tv, (it, VA - VOL, tv)
    assert ub0(inst) - VOL <= (1 - 1 / k) * vbar * tv
    assert float(tv) <= math.sqrt(mutual_info(inst, T - 1) / 2) + 1e-12

print("random instances ok; max (V_PI/V_OL)/rho =", float(worst_ratio))


def tight_instance(m, k, prior):
    """Star with hub 0 and leaves 1..m; the target appears on leaf c at
    period 2 with probability theta_c; the sensor is boosted by kappa on leaf
    e under regime e; Y_1 reveals the regime."""
    n, adj = graph("star", m)
    u = Fr(1) / (2 * k)
    inv = [1 / (1 + (k - 1) * p) for p in prior]
    Z = sum(inv)
    theta = [x / Z for x in inv]
    p0 = [Fr(1)] + [Fr(0)] * m
    M = [[Fr(0)] + theta] + [[Fr(int(c == c2)) for c2 in range(n)] for c in range(1, n)]
    g = [[[[Fr(0)] * n,
           [Fr(0)] + [k * u if c == e else u for c in range(m)]]]
         for e in range(m)]
    q = {1: [[Fr(int(y == e)) for y in range(m)] for e in range(m)]}
    return Inst(n, adj, 2, (0,), p0, M, prior, g, q)


for m, k, prior in [(2, Fr(2), [Fr(1, 2)] * 2), (3, Fr(3), [Fr(1, 3)] * 3),
                    (2, Fr(5), [Fr(9, 10), Fr(1, 10)]),
                    (4, Fr(7, 2), [Fr(1, 2), Fr(1, 4), Fr(1, 8), Fr(1, 8)]),
                    (3, Fr(100), [Fr(1, 3)] * 3)]:
    inst = tight_instance(m, k, prior)
    VOL, VA, VPI = v_ol(inst)[0], v_adaptive(inst), v_pi(inst)
    assert kappa(inst) == k
    assert VA == VPI == rho(k, prior) * VOL, (m, k)
    assert v_pomdp(inst) == VA
    if len(set(prior)) == 1:      # uniform prior: additive bound is tight too
        P = inst.Ptab()
        vbar = max(P[x][e][0] for x in inst.plans() for e in range(m))
        assert VA - VOL == (1 - 1 / k) * vbar * etv(inst, 0, 1)
    print(f"tight: m={m} kappa={k} prior={[str(p) for p in prior]} "
          f"V_A/V_OL={VA / VOL} = rho={rho(k, prior)}")

print("check_gap_bounds: all assertions passed")
