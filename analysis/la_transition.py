"""When does the look-ahead policy fail?  An exact sweep around the example in which it
misses the whole price (Example "Look-ahead can miss the whole price" of the paper).

    python3 analysis/la_transition.py

Instance: cells on a path L - L' - H - R' - R, one searcher that starts in H, T = 5, a
stationary target in L or R with probability 1/2, two equally likely regimes.  The sensor
works in L under regime 1 and in R under regime 2, with glimpse probability g_early in
periods 2 to 4 and 1/2 in period 5, and nowhere else.  A binary symmetric signal of
accuracy q2 arrives after period 2 and a perfect signal after period 3.  The example of
the paper is q2 = 1/2 (an uninformative first signal) and g_early = 0.05.

For every pair (q2, g_early) the script computes, with integer effort (by enumeration of
the routes) and with divisible effort (with the certified engine), the value of the best
fixed plan V_OL, of the optimal adaptive policy V_A, of the one-epoch look-ahead policy LA
and of the re-solving policy RS, and the fraction (V_LA - V_OL) / (V_A - V_OL) of the price
that the look-ahead policy captures.  It writes results/la_transition/la_transition.csv.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "checks", "divisible"))
import de_tools as dt  # noqa: E402
from asw_core import (all_continuations, bf_open_loop, bf_value_schedule, plan_P,  # noqa: E402
                      posterior, signal_leaves)

OUT = os.path.join(HERE, "..", "results", "la_transition")
os.makedirs(OUT, exist_ok=True)


def int_policy_value(inst, planner_kind):
    """Exact value of the integer re-solving (RS) or look-ahead (LA) policy, by enumeration."""
    sched = [0] + inst.sig_periods

    def best_two_stage(s, prefix, post, s2):
        best, bb = -1.0, None
        branch = [t for t in inst.sig_periods if s < t <= s2]
        seen = {}
        for cont in all_continuations(inst, s, prefix[-1] if prefix else inst.starts):
            seen.setdefault(cont[: s2 - s], []).append(cont)
        for key, conts in sorted(seen.items()):
            v = 0.0
            for leaf, lik in signal_leaves(inst, branch):
                w = post * lik
                if w.sum() <= 0:
                    continue
                v += max(float((w * plan_P(inst, tuple(prefix) + c)).sum()) for c in conts)
            if v > best + 1e-13:
                best, bb = v, key
        return bb

    def rec(i, prefix, ys, lik):
        s = sched[i]
        s2 = sched[i + 1] if i + 1 < len(sched) else inst.T
        post = posterior(inst, ys)
        fut = [t for t in inst.sig_periods if t > s]
        if planner_kind == "RS" or not fut:
            cont = bf_open_loop(inst, s, prefix, post)[0]
        else:
            cont = best_two_stage(s, prefix, post, fut[0])
        pre2 = tuple(prefix) + tuple(cont[: s2 - s])
        if s2 >= inst.T:
            return float((inst.prior * lik * plan_P(inst, pre2)).sum())
        tot = 0.0
        new = [t for t in inst.sig_periods if s < t <= s2]
        for leaf, l2 in signal_leaves(inst, new):
            if float((inst.prior * lik * l2).sum()) <= 0:
                continue
            y2 = dict(ys)
            y2.update(zip(new, leaf))
            tot += rec(i + 1, pre2, y2, lik * l2)
        return tot

    return rec(0, (), {}, np.ones(inst.m))


def instance(q2, g_early):
    g = np.zeros((2, 1, 5, 5))
    for e, c in ((0, 0), (1, 4)):
        g[e, 0, 1:4, c] = g_early
        g[e, 0, 4, c] = 0.5
    p0 = np.array([0.5, 0, 0, 0, 0.5])
    return dt.Instance(f"la_q{q2}_g{g_early}", 5, [dt.path_adj(5)], 5, (2,), p0, np.eye(5), [0.5, 0.5],
                       g, {2: dt.confusion(2, q2), 3: dt.confusion(2, 1.0)})


Q2 = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
GE = (0.005, 0.02, 0.05, 0.1, 0.2)
rows = []
for ge in GE:
    for q2 in Q2:
        inst = instance(q2, ge)
        sched = [0, 2, 3]
        iol, iva = bf_value_schedule(inst, [0]), bf_value_schedule(inst, sched)
        ila, irs = int_policy_value(inst, "LA"), int_policy_value(inst, "RS")
        pl = dt.PlannerDE(inst, tol=1e-9, tmax=30)
        ol = dt.solve_ol(inst, tol=1e-9, tmax=30)
        va = dt.solve_tree(inst, sched, tol=1e-9, tmax=60)
        la = dt.evaluate_policy_de(inst, sched, pl.lookahead)
        rs = dt.evaluate_policy_de(inst, sched, pl.open_loop)
        r = dict(q2=q2, g_early=ge,
                 int_V_OL=iol, int_V_A=iva, int_LA=ila, int_RS=irs,
                 int_capture_LA=(ila - iol) / (iva - iol), int_capture_RS=(irs - iol) / (iva - iol),
                 div_V_OL=ol["value"], div_V_A=va["value"], div_V_A_bound=va["bound"], div_LA=la, div_RS=rs,
                 div_capture_LA=(la - ol["value"]) / (va["value"] - ol["value"]),
                 div_capture_RS=(rs - ol["value"]) / (va["value"] - ol["value"]))
        rows.append(r)
        print(f"g_early {ge:5.3f} q2 {q2:.1f} | integer: price {100 * (iva / iol - 1):6.1f}% "
              f"LA captures {r['int_capture_LA']:6.3f}, RS {r['int_capture_RS']:6.3f} | divisible: price "
              f"{100 * (va['value'] / ol['value'] - 1):6.1f}% LA captures {r['div_capture_LA']:6.3f}, "
              f"RS {r['div_capture_RS']:6.3f}")
with open(os.path.join(OUT, "la_transition.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
print("written", os.path.abspath(os.path.join(OUT, "la_transition.csv")))
