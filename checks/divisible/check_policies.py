"""Replanning policies in the divisible-effort model: Propositions "Re-solving the
exact model", "Re-solving a surrogate model" and "Look-ahead", and Example
"Look-ahead can miss the whole price" of the paper.

 A. CE (plan for the most likely regime) can be arbitrarily worse than the
    best fixed plan: closed form and engine.
 B. RS (re-solve the mixture problem): V_OL <= V_RS(S) <= V(S); adding an
    epoch after the last one cannot hurt; adding an earlier one can.
 C. The instance of Example "Re-solving more often can hurt" in the DE model.
 D. NOMRS (re-solve with the posterior-mean glimpse) can fall below V_OL.
 E. LA (two-stage look-ahead on the next signal): V_LA >= V({0, s_1}) >= V_OL,
    optimal with one signal epoch.  LA-max: V >= max_s V({0, s}).
 F. An instance with two signal epochs where LA captures none of the price
    (integer and DE), and LA-max is optimal.

Usage: python3 check_policies.py [random instances]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import de_tools as dt  # noqa: E402
from asw_core import (bf_value_schedule, bf_open_loop, plan_P, posterior,  # noqa: E402
                      signal_leaves, all_continuations)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
rng = np.random.default_rng(11)
fails = []
TOLS = dict(tol=1e-6, tmax=6.0)


def need(cond, msg):
    if not cond:
        fails.append(msg)
        print("  FAIL:", msg)


# A. CE arbitrarily bad -----------------------------------------------------------
print("--- A. CE against the fixed plan: two cells, regime 0 (prior 0.6) sees only in A "
      "with rate eta, regime 1 only in B with rate 1")
for eta in (1.0, 0.1, 0.01):
    T = 2
    al = np.zeros((2, 1, T, 2))
    al[0, 0, :, 0] = eta
    al[1, 0, :, 1] = 1.0
    inst = dt.Instance("ce_bad", 2, [dt.path_adj(2, True)], T, (0,), [0.5, 0.5], np.eye(2),
                       [0.6, 0.4], 1 - np.exp(-al), {1: dt.confusion(2, 0.55)})
    pl = dt.PlannerDE(inst, **TOLS)
    vce = dt.evaluate_policy_de(inst, [0, 1], pl.ce)
    vrs = dt.evaluate_policy_de(inst, [0, 1], pl.open_loop)
    ol = dt.solve_ol(inst, **TOLS)
    closed = 0.6 * 0.5 * (1 - np.exp(-eta * T))
    lower = 0.4 * 0.5 * (1 - np.exp(-1.0 * T))
    need(abs(vce - closed) <= 1e-6, "CE closed form")
    need(ol["value"] >= lower - 1e-6, "fixed plan at least the all-B plan")
    need(vrs >= ol["value"] - 1e-5, "RS below V_OL")
    print(f"    eta={eta}: V_CE = {vce:.5f}, V_OL = {ol['value']:.5f}, V_RS = {vrs:.5f}, "
          f"V_CE / V_OL = {vce / ol['value']:.4f} (bound {closed / lower:.4f})")

# B and E on random instances -------------------------------------------------------
print("--- B, E. random instances with two signal epochs")
hurt = cnt = 0
worst_rs = worst_la = 1.0
for i in range(N):
    inst = dt.rand_instance(rng, ("random", "where")[i % 2], n_epochs=2,
                            T=4, n=int(rng.integers(3, 6)))
    s1, s2 = inst.sig_periods
    pl = dt.PlannerDE(inst, **TOLS)
    ol = dt.solve_ol(inst, **TOLS)
    V = {S: dt.solve_tree(inst, list(S), **TOLS) for S in ((0, s1), (0, s2), (0, s1, s2))}
    va = V[(0, s1, s2)]
    rs = {S: dt.evaluate_policy_de(inst, list(S), pl.open_loop) for S in V}
    la = dt.evaluate_policy_de(inst, [0, s1, s2], pl.lookahead)
    lamax = dt.evaluate_policy_de(inst, [0, s1, s2], dt.make_la_max(pl))
    slack = 4 * dt.max_gap(pl) + 1e-7
    for S in V:
        need(rs[S] >= ol["value"] - slack, f"{inst.name}: RS{S} < V_OL")
        need(rs[S] <= V[S]["bound"] + slack, f"{inst.name}: RS{S} > V(S)")
        need(V[S]["value"] <= va["bound"] + slack, f"{inst.name}: V(S) > V_A")
    need(rs[(0, s1, s2)] >= rs[(0, s1)] - slack, f"{inst.name}: epoch added at the end hurts RS")
    need(la >= V[(0, s1)]["value"] - slack, f"{inst.name}: LA < V(0,s1)")
    need(la <= va["bound"] + slack and lamax <= va["bound"] + slack, f"{inst.name}: LA > V_A")
    need(lamax >= max(V[(0, s1)]["value"], V[(0, s2)]["value"]) - slack,
         f"{inst.name}: LA-max < max_s V(0,s)")
    price = va["value"] - ol["value"]
    if price > 1e-4:
        cnt += 1
        hurt += rs[(0, s1, s2)] < rs[(0, s2)] - 1e-6
        worst_rs = min(worst_rs, (rs[(0, s1, s2)] - ol["value"]) / price)
        worst_la = min(worst_la, (la - ol["value"]) / price)
print(f"    {N} instances, {cnt} with price > 1e-4: RS with epochs (0,s1,s2) below RS with (0,s2) "
      f"in {hurt}; smallest capture RS {worst_rs:.3f}, LA {worst_la:.3f}")

# one signal epoch: LA is optimal
for i in range(max(2, N // 2)):
    inst = dt.rand_instance(rng, "random", n_epochs=1, T=4)
    pl = dt.PlannerDE(inst, **TOLS)
    va = dt.solve_tree(inst, [0] + inst.sig_periods, **TOLS)
    la = dt.evaluate_policy_de(inst, [0] + inst.sig_periods, pl.lookahead)
    need(abs(la - va["value"]) <= 4 * dt.max_gap(pl) + (va["bound"] - va["value"]) + 1e-7,
         f"{inst.name}: LA not optimal with one epoch")
print("    one signal epoch: LA equals V_A within the certificates")

# C. Example rs in the DE model -----------------------------------------------------
print("--- C. Example rs (path A-a-C-b-B, start C, T=4, Y_1 accuracy 0.6, Y_2 perfect)")
g = np.zeros((2, 1, 4, 5))
g[:, 0, :, 2] = 0.5
g[0, 0, :, 0] = 0.5
g[1, 0, :, 4] = 0.5
p0 = np.array([20, 0, 11, 0, 20]) / 51
ex = dt.Instance("ex_rs", 5, [dt.path_adj(5)], 4, (2,), p0, np.eye(5), [0.5, 0.5], g,
                 {1: dt.confusion(2, 0.6), 2: dt.confusion(2, 1.0)})
print("    integer: V_OL = %.5f, V(0,2) = %.5f, V_A = %.5f" % (
    bf_value_schedule(ex, [0]), bf_value_schedule(ex, [0, 2]), bf_value_schedule(ex, [0, 1, 2])))
pl = dt.PlannerDE(ex, tol=1e-7, tmax=20)
ol = dt.solve_ol(ex, tol=1e-7, tmax=20)
va = dt.solve_tree(ex, [0, 1, 2], tol=1e-7, tmax=30)
v02 = dt.solve_tree(ex, [0, 2], tol=1e-7, tmax=30)
rs02 = dt.evaluate_policy_de(ex, [0, 2], pl.open_loop)
rs012 = dt.evaluate_policy_de(ex, [0, 1, 2], pl.open_loop)
la = dt.evaluate_policy_de(ex, [0, 1, 2], pl.lookahead)
print(f"    DE: V_OL = {ol['value']:.5f}, V(0,2) = {v02['value']:.5f}, V_A = {va['value']:.5f}, "
      f"RS(0,2) = {rs02:.5f}, RS(0,1,2) = {rs012:.5f}, LA = {la:.5f}")
print(f"    DE: re-solving also at epoch 1 changes RS by {rs012 - rs02:+.5f} "
      f"({100 * (rs012 - rs02) / (va['value'] - ol['value']):+.1f} % of the price)")
need(rs012 >= ol["value"] - 1e-5 and rs02 >= ol["value"] - 1e-5, "Example rs: RS below V_OL in DE")

# D. NOMRS below the fixed plan --------------------------------------------------------
print("--- D. NOM / NOMRS: two cells, A with glimpse 0.9 or 0.1 by regime, B with 0.3, T=3")
for acc in (0.5, 0.6, 0.9):
    g = np.zeros((2, 1, 3, 2))
    g[0, 0, :, 0], g[1, 0, :, 0], g[:, 0, :, 1] = 0.9, 0.1, 0.3
    inst = dt.Instance("nom", 2, [dt.path_adj(2, True)], 3, (0,), [0.5, 0.5], np.eye(2),
                       [0.5, 0.5], g, {1: dt.confusion(2, acc)})
    pl = dt.PlannerDE(inst, tol=1e-7, tmax=10)
    ol = dt.solve_ol(inst, tol=1e-7, tmax=10)
    nom = dt.evaluate_policy_de(inst, [0], pl.nom)
    nomrs = dt.evaluate_policy_de(inst, [0, 1], pl.nom)
    rs = dt.evaluate_policy_de(inst, [0, 1], pl.open_loop)
    va = dt.solve_tree(inst, [0, 1], tol=1e-7, tmax=10)
    need(nom <= ol["bound"] + 1e-7, "NOM above V_OL")
    if acc == 0.5:
        need(nomrs < ol["value"] - 1e-4, "NOMRS not below V_OL with an uninformative signal")
        need(abs(nomrs - nom) <= 1e-5, "NOMRS differs from NOM with an uninformative signal")
    print(f"    signal accuracy {acc}: V_OL = {ol['value']:.5f}, NOM = {nom:.5f}, NOMRS = {nomrs:.5f}, "
          f"RS = {rs:.5f}, V_A = {va['value']:.5f}")

# F. LA loses the whole price with two epochs -------------------------------------------
print("--- F. path A-a-H-b-B, start H, T=5, sensor at the ends (glimpse gam in period 5, "
      "0.05 in periods 2-4), Y_2 uninformative, Y_3 perfect")


def int_policy_value(inst, planner_kind):
    """Integer RS / LA by brute force on this tiny instance."""
    sched = [0] + inst.sig_periods

    def best_two_stage(s, prefix, post, s2):
        best, bb = -1.0, None
        branch = [t for t in inst.sig_periods if s < t <= s2]
        seen = {}
        for cont in all_continuations(inst, s, prefix[-1] if prefix else inst.starts):
            key = cont[: s2 - s]
            seen.setdefault(key, []).append(cont)
        for key, conts in seen.items():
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
        for leaf, l2 in signal_leaves(inst, [t for t in inst.sig_periods if s < t <= s2]):
            if float((inst.prior * lik * l2).sum()) <= 0:
                continue
            y2 = dict(ys)
            y2.update(zip([t for t in inst.sig_periods if s < t <= s2], leaf))
            tot += rec(i + 1, pre2, y2, lik * l2)
        return tot

    return rec(0, (), {}, np.ones(inst.m))


for gam in (0.5, 0.9):
    g = np.zeros((2, 1, 5, 5))
    for e, c in ((0, 0), (1, 4)):
        g[e, 0, 1:4, c] = 0.05
        g[e, 0, 4, c] = gam
    p0 = np.array([0.5, 0, 0, 0, 0.5])
    inst = dt.Instance("la_bad", 5, [dt.path_adj(5)], 5, (2,), p0, np.eye(5), [0.5, 0.5], g,
                       {2: dt.confusion(2, 0.5), 3: dt.confusion(2, 1.0)})
    iol, iva = bf_value_schedule(inst, [0]), bf_value_schedule(inst, [0, 2, 3])
    ila, irs = int_policy_value(inst, "LA"), int_policy_value(inst, "RS")
    print(f"    gam={gam} integer: V_OL = {iol:.5f}, V_A = {iva:.5f}, LA = {ila:.5f}, RS = {irs:.5f}; "
          f"capture of LA = {(ila - iol) / (iva - iol):.3f}")
    pl = dt.PlannerDE(inst, tol=1e-7, tmax=20)
    ol = dt.solve_ol(inst, tol=1e-7, tmax=20)
    va = dt.solve_tree(inst, [0, 2, 3], tol=1e-7, tmax=30)
    la = dt.evaluate_policy_de(inst, [0, 2, 3], pl.lookahead)
    rs = dt.evaluate_policy_de(inst, [0, 2, 3], pl.open_loop)
    lamax = dt.evaluate_policy_de(inst, [0, 2, 3], dt.make_la_max(pl))
    cap = (la - ol["value"]) / (va["value"] - ol["value"])
    print(f"    gam={gam} DE:      V_OL = {ol['value']:.5f}, V_A = {va['value']:.5f}, LA = {la:.5f}, "
          f"RS = {rs:.5f}, LA-max = {lamax:.5f}; capture of LA = {cap:.3f}, "
          f"price = {100 * (va['value'] / ol['value'] - 1):.1f} %")
    need(cap <= 0.05, "LA should capture (almost) nothing in the DE example")
    need(lamax >= va["value"] - 1e-5, "LA-max should be optimal in the DE example")
    need((ila - iol) / (iva - iol) <= 0.05, "LA should capture nothing in the integer example")

print("failures:", len(fails))
if fails:
    sys.exit(1)
print("check_policies: OK")
