"""Ties in the program of the look-ahead policy, divisible effort.

Instance of Example "Look-ahead can miss the whole price" with a first signal of accuracy q2
after period 2 and a perfect signal after period 3 (the instance of analysis/la_transition.py).
In this instance the detection probability under regime e depends only on the effort in the
favorable end cell of e, so every value is 0.5 * (1 - exp(-Z_e)), with Z_e the exposure of
that cell.  For a first block xi (the effort of periods 1 and 2):

    A(xi)   value of the best continuation that ignores Y_3: the objective of the two-stage
            program that the look-ahead policy solves at its first epoch;
    A+(xi)  value of the best continuation that uses Y_3: the value of the look-ahead policy
            after xi, by part (a) of the proposition on look-ahead.

Both are concave, so the set of optimal first blocks {xi : A(xi) = A*} is convex.  The script
computes, as convex programs, the largest value of the policy over that set and its value at
the optimal blocks with the least and the most effort at the hub in period 2.  In the settings
cited in the paper the fraction of the price captured depends on the block that is followed.
A check that fails stops the script with an error.

Needs cvxpy with the Clarabel solver.

Usage:  python3 check_la_ties.py
"""
import warnings

import cvxpy as cp
import numpy as np

warnings.filterwarnings("ignore")
ADJ = [[0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4]]      # 0 L, 1 L', 2 H, 3 R', 4 R
MASK = np.zeros((5, 5))
for c in range(5):
    for c2 in ADJ[c]:
        MASK[c, c2] = 1.0
FAV = (0, 4)
H = 2


def flow(cons, src, dst):
    F = cp.Variable((5, 5), nonneg=True)
    cons += [cp.multiply(1 - MASK, F) == 0, cp.sum(F, axis=1) == src, cp.sum(F, axis=0) == dst]


def build(q2, g_early):
    a = np.zeros(6)
    a[2:5] = -np.log(1 - g_early)
    a[5] = -np.log(0.5)
    q = np.array([[q2, 1 - q2], [1 - q2, q2]])
    start = np.zeros(5)
    start[H] = 1.0
    cons = []
    x = {1: cp.Variable(5, nonneg=True), 2: cp.Variable(5, nonneg=True)}
    flow(cons, start, x[1])
    flow(cons, x[1], x[2])
    xa = {(t, y): cp.Variable(5, nonneg=True) for t in (3, 4, 5) for y in (0, 1)}
    xp = {(3, y): cp.Variable(5, nonneg=True) for y in (0, 1)}
    xp.update({(t, y, e): cp.Variable(5, nonneg=True) for t in (4, 5) for y in (0, 1) for e in (0, 1)})
    for y in (0, 1):
        flow(cons, x[2], xa[(3, y)])
        flow(cons, xa[(3, y)], xa[(4, y)])
        flow(cons, xa[(4, y)], xa[(5, y)])
        flow(cons, x[2], xp[(3, y)])
        for e in (0, 1):
            flow(cons, xp[(3, y)], xp[(4, y, e)])
            flow(cons, xp[(4, y, e)], xp[(5, y, e)])
    A, Ap = 0, 0
    for y in (0, 1):
        for e in (0, 1):
            w, c = 0.5 * q[e, y], FAV[e]
            pre = a[1] * x[1][c] + a[2] * x[2][c]
            Za = pre + sum(a[t] * xa[(t, y)][c] for t in (3, 4, 5))
            Zp = pre + a[3] * xp[(3, y)][c] + a[4] * xp[(4, y, e)][c] + a[5] * xp[(5, y, e)][c]
            A = A + w * 0.5 * (1 - cp.exp(-Za))
            Ap = Ap + w * 0.5 * (1 - cp.exp(-Zp))
    return A, Ap, cons, x


def opt(obj, cons, sense=cp.Maximize):
    p = cp.Problem(sense(obj), cons)
    p.solve(solver=cp.CLARABEL)
    return p.value


def analyse(q2, g_early):
    A, Ap, cons, x = build(q2, g_early)
    astar = opt(A, cons)
    A, Ap, cons, x = build(q2, g_early)
    va = opt(Ap, cons)
    # V_OL: the best fixed plan, which is the two-stage program with an uninformative first signal
    A0, _, cons0, _ = build(0.5, g_early)
    vol = opt(A0, cons0)
    caps = {}
    A, Ap, cons, x = build(q2, g_early)
    caps["largest"] = (opt(Ap, cons + [A >= astar - 1e-8]) - vol) / (va - vol)
    for name, sense in (("least hub effort", cp.Minimize), ("most hub effort", cp.Maximize)):
        A, Ap, cons, x = build(q2, g_early)
        p = cp.Problem(sense(x[2][H]), cons + [A >= astar - 1e-9])
        p.solve(solver=cp.CLARABEL)
        xi1, xi2 = x[1].value.copy(), x[2].value.copy()
        A, Ap, cons, x = build(q2, g_early)
        fix = [x[1] == np.clip(xi1, 0, None), x[2] == np.clip(xi2, 0, None)]
        a_val = opt(A, cons + fix)
        assert a_val >= astar - 1e-6, "the block is not optimal for the two-stage program"
        caps[name] = (opt(Ap, cons + fix) - vol) / (va - vol)
    return vol, va, astar, caps


print("divisible effort: fraction of the price captured by the look-ahead policy after an optimal first block")
results = {}
for g_early, q2 in ((0.2, 0.6), (0.05, 0.9), (0.1, 0.8), (0.1, 0.9), (0.2, 0.8), (0.2, 0.9)):
    vol, va, astar, caps = analyse(q2, g_early)
    results[(g_early, q2)] = caps
    print(f"  early glimpse {g_early:4.2f}, q2 {q2:.1f}: V_OL {vol:.6f}  V_A {va:.6f}  optimum of the program {astar:.6f} | "
          + ", ".join(f"{k} {v:.3f}" for k, v in caps.items()))



def integer_tied_values(q2, g_early):
    """Integer effort: policy values after each optimal first block of the two-stage program."""
    def routes(start, n):
        out = [((), start)]
        for _ in range(n):
            out = [(s + (c,), c) for s, p in out for c in ADJ[p]]
        return [s for s, _ in out]

    def P(route, e):
        miss = 1.0
        for t, c in enumerate(route, start=1):
            if c == FAV[e]:
                miss *= 1 - (g_early if t in (2, 3, 4) else 0.5 if t == 5 else 0.0)
        return 0.5 * (1 - miss)

    full = routes(H, 5)
    tab = {r: (P(r, 0), P(r, 1)) for r in full}
    res = {}
    for b in sorted(set(r[:2] for r in full)):
        conts = [r for r in full if r[:2] == b]
        A = Ap = 0.0
        for y in (0, 1):
            w = (0.5 * (q2 if y == 0 else 1 - q2), 0.5 * ((1 - q2) if y == 0 else q2))
            A += max(w[0] * tab[r][0] + w[1] * tab[r][1] for r in conts)
            Ap += max(w[0] * max(tab[r][0] for r in conts if r[2] == c3) + w[1] * max(tab[r][1] for r in conts if r[2] == c3)
                      for c3 in set(r[2] for r in conts))
        res[b] = (A, Ap)
    astar = max(a for a, _ in res.values())
    return {round(ap, 12) for a, ap in res.values() if a >= astar - 1e-12}


tied = [(g, q) for g in (0.005, 0.02, 0.05, 0.1, 0.2) for q in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0) if len(integer_tied_values(q, g)) > 1]
print(f"integer effort: settings of the sweep in which tied first blocks give different values: {tied}")
assert not tied, "integer ties with different values"

c = results[(0.2, 0.9)]
assert c["largest"] > 0.999 and min(c["least hub effort"], c["most hub effort"]) < 0.62, "tie at q2 = 0.9 not found"
c = results[(0.2, 0.8)]
assert abs(c["largest"] - 0.437) < 0.005 and min(c["least hub effort"], c["most hub effort"]) < 0.12, "tie at q2 = 0.8 not found"
c = results[(0.2, 0.6)]
assert max(abs(v) for v in c.values()) < 0.005, "at q2 = 0.6 every optimal first block should capture nothing"
print("check_la_ties: all assertions passed")
