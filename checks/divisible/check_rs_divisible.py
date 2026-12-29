"""Re-solving at more epochs can lower the value under divisible effort.

The remark on divisible effort that follows the example "Re-solving more often can hurt" gives
an instance on the path L - L' - H - R' - R with one searcher that starts in H and T = 4.  The
target is stationary, in H with probability 0.4 and in L or R with probability 0.3 each, and
the two regimes are equally likely.  The glimpse probability is 0.15 in H in periods 1 and 2
only, and 0.3 at the favorable end (L under regime 1, R under regime 2) in every period.  The
signal Y_1 names the regime with probability 0.7, and Y_2 reveals it.

The script checks the values stated in the paper, with epochs {0,2} and {0,1,2}:
  1. in closed form.  With a_H and a_E the rates in H and at the ends, the fixed plan looks
     twice in H and then sends half of the effort to each end.  After Y_1 the re-solved plan
     sends a fraction f of the effort toward the likelier end in period 2 and the rest in
     period 3; f solves a scalar first-order condition;
  2. with the solvers of de_tools.py;
  3. in the integer model, by enumeration, where the additional epoch does not lower the value;
  4. in the divisible-effort version of the instance of the example itself, where it does not
     lower the value either.
A check that fails stops the script with an error.

Usage:  python3 check_rs_divisible.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "src")]
import de_tools as dt                                                                   # noqa: E402
from asw_core import bf_open_loop, bf_value_schedule, plan_P, posterior, signal_leaves  # noqa: E402

T = 4


def instance(name, p_hub, p_end, g_hub, g_end, hub_periods, accuracy):
    g = np.zeros((2, 1, T, 5))                      # regime, searcher, period, cell (L, L', H, R', R)
    g[:, 0, list(hub_periods), 2] = g_hub
    g[0, 0, :, 0] = g_end
    g[1, 0, :, 4] = g_end
    inst = dt.Instance(name, 5, [dt.path_adj(5)], T, (2,), [p_end, 0, p_hub, 0, p_end], np.eye(5),
                       [0.5, 0.5], g, {1: dt.confusion(2, accuracy), 2: dt.confusion(2, 1.0)})
    assert not inst.validate()
    return inst


def divisible(inst):
    pl = dt.PlannerDE(inst, tol=1e-10, tmax=60)
    return (dt.solve_ol(inst, tol=1e-10, tmax=60)["value"], dt.solve_tree(inst, [0, 1, 2], tol=1e-10, tmax=60)["value"],
            dt.evaluate_policy_de(inst, [0, 2], pl.open_loop), dt.evaluate_policy_de(inst, [0, 1, 2], pl.open_loop))


def integer_rs(inst, sched):
    def rec(i, prefix, ys, lik):
        s, s2 = sched[i], sched[i + 1] if i + 1 < len(sched) else inst.T
        cont = bf_open_loop(inst, s, prefix, posterior(inst, ys))[0]
        pre = tuple(prefix) + tuple(cont[: s2 - s])
        if s2 >= inst.T:
            return float((inst.prior * lik * plan_P(inst, pre)).sum())
        new = [t for t in inst.sig_periods if s < t <= s2]
        tot = 0.0
        for leaf, l2 in signal_leaves(inst, new):
            if float((inst.prior * lik * l2).sum()) > 0:
                tot += rec(i + 1, pre, {**ys, **dict(zip(new, leaf))}, lik * l2)
        return tot
    return rec(0, (), {}, np.ones(inst.m))


def main():
    aH, aE = -math.log(1 - 0.15), -math.log(1 - 0.3)
    fixed = 0.4 * (1 - math.exp(-2 * aH)) + 0.3 * (1 - math.exp(-aE / 2))
    two = 0.4 * (1 - math.exp(-2 * aH)) + 0.3 * 0.3
    f = (math.log(0.3 * 0.7 * aE / (0.4 * aH)) - aE + 2 * aH) / (aH + aE)
    # after Y_1 all the effort goes to the likelier end: its marginal gain there is the larger one even at full effort
    assert 0 < f < 1 and 0.7 * math.exp(-aE * (1 + f)) > 0.3
    three = (0.4 * (1 - math.exp(-aH * (2 - f)))
             + 0.3 * (0.7 * (1 - math.exp(-aE * (1 + f))) + 0.3 * (1 - math.exp(-aE * (1 - f)))))
    print(f"closed form:      V_OL {fixed:.6f}   RS{{0,2}} {two:.6f}   RS{{0,1,2}} {three:.6f}   effort moved after Y_1: {f:.3f}")
    inst = instance("variant", 0.4, 0.3, 0.15, 0.3, (0, 1), 0.7)
    ol, va, r02, r012 = divisible(inst)
    print(f"divisible effort: V_OL {ol:.6f}   RS{{0,2}} {r02:.6f}   RS{{0,1,2}} {r012:.6f}   V_A {va:.6f}")
    assert max(abs(ol - fixed), abs(r02 - two), abs(va - two), abs(r012 - three)) < 1e-5
    assert [f"{x:.4f}" for x in (ol, r02, va, r012)] == ["0.1600", "0.2010", "0.2010", "0.1966"]
    iol, iva = bf_value_schedule(inst, [0]), bf_value_schedule(inst, [0, 1, 2])
    i02, i012 = integer_rs(inst, [0, 2]), integer_rs(inst, [0, 1, 2])
    print(f"integer effort:   V_OL {iol:.6f}   RS{{0,2}} {i02:.6f}   RS{{0,1,2}} {i012:.6f}   V_A {iva:.6f}")
    assert abs(i02 - i012) < 1e-12 and abs(i012 - iva) < 1e-12
    ex = instance("example", 11 / 51, 20 / 51, 0.5, 0.5, range(T), 0.6)
    ol, va, r02, r012 = divisible(ex)
    print(f"instance of the example, divisible effort: V_OL {ol:.6f}   RS{{0,2}} {r02:.6f}   RS{{0,1,2}} {r012:.6f}   V_A {va:.6f}")
    assert r012 > r02
    assert abs(integer_rs(ex, [0, 2]) - 73 / 204) < 1e-12 and abs(integer_rs(ex, [0, 1, 2]) - 19 / 60) < 1e-12
    print("all checks passed")


if __name__ == "__main__":
    main()
