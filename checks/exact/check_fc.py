"""Checks of an extension to false contacts that is not part of the paper (exact
arithmetic): false contacts act as disruptions, and a sandwich bound on the value.

Model FC(f, d): one searcher, one regime.  An active look in cell c detects
the target (if present) with probability g[c]; independently it produces a
false contact with probability f, which freezes the searcher for the next d
periods (no looks).  A real detection ends the search.

(1) Sandwich:  sum_t (1-f)^(t-1) dP0(t) <= V_SHIFT(x0) <= V_SHIFT <= V_A <= V0,
    where V0 and x0 are the value and an optimal plan without false contacts,
    and SHIFT resumes the same route after each false contact.
(2) d = 0 or f = 0: V_SHIFT = V_A = V0 (false contacts are irrelevant).
(3) V_A is nonincreasing in d and in f when the searcher may switch the
    sensor off (silent stay or move).
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


def propagate(u, M, n):
    return [sum(u[c] * M[c][c2] for c in range(n)) for c2 in range(n)]


def fc_adaptive(n, adj, T, start, p0, M, g, f, d, silent=False):
    def rec(t, pos, busy, u):
        if t == T:
            return Fr(0)
        if busy > 0:
            return rec(t + 1, pos, busy - 1, propagate(u, M, n))
        best = None
        for a in adj[pos]:
            det = u[a] * g[a]
            u2 = list(u)
            u2[a] -= det
            u3 = propagate(u2, M, n)
            val = det + (1 - f) * rec(t + 1, a, 0, u3)
            if f > 0:
                val += f * rec(t + 1, a, d, u3)
            if best is None or val > best:
                best = val
            if silent:
                val2 = rec(t + 1, a, 0, propagate(u, M, n))
                if val2 > best:
                    best = val2
        return best
    return rec(0, start, 0, list(p0))


def fc_shift(n, T, route, p0, M, g, f, d):
    """Fixed route followed one step per active period."""
    def rec(t, i, busy, u):
        if t == T:
            return Fr(0)
        if busy > 0:
            return rec(t + 1, i, busy - 1, propagate(u, M, n))
        a = route[i]
        det = u[a] * g[a]
        u2 = list(u)
        u2[a] -= det
        u3 = propagate(u2, M, n)
        val = det + (1 - f) * rec(t + 1, i + 1, 0, u3)
        if f > 0:
            val += f * rec(t + 1, i + 1, d, u3)
        return val
    return rec(0, 0, 0, list(p0))


def routes(adj, start, T):
    outs = [((), start)]
    for _ in range(T):
        outs = [(seq + (a,), a) for seq, p in outs for a in adj[p]]
    return [seq for seq, _ in outs]


rng = random.Random(5)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
worst = Fr(1)
for it in range(N):
    kind, gargs = rng.choice([("grid", (2, 2)), ("path", (4,)), ("cycle", (5,))])
    n, adj = graph(kind, *gargs)
    T = rng.choice([4, 5])
    inst = random_instance(rng, kind, gargs, T=T, m=1, p_signal=0.0)
    p0, M, g, start = inst.p0, inst.M, inst.g[0][0][0], inst.starts[0]
    f = Fr(rng.randint(1, 4), 10)
    d = rng.randint(1, 3)
    R = routes(adj, start, T)
    # no false contacts: open loop is optimal
    V0, x0 = max(((fc_shift(n, T, r, p0, M, g, Fr(0), 0), r) for r in R),
                 key=lambda p: p[0])
    assert V0 == fc_adaptive(n, adj, T, start, p0, M, g, Fr(0), 0)
    VA = fc_adaptive(n, adj, T, start, p0, M, g, f, d)
    VSH = max(fc_shift(n, T, r, p0, M, g, f, d) for r in R)
    dP0 = Inst(n, adj, T, (start,), p0, M, [Fr(1)], [[g]], {}).dP(0, tuple((c,) for c in x0))
    lower = sum((1 - f) ** t * dP0[t] for t in range(T))
    assert (1 - f) ** (T - 1) * V0 <= lower <= fc_shift(n, T, x0, p0, M, g, f, d) <= VSH <= VA <= V0
    worst = min(worst, VSH / VA)
    # d = 0: false contacts are irrelevant
    assert fc_adaptive(n, adj, T, start, p0, M, g, f, 0) == V0
    assert max(fc_shift(n, T, r, p0, M, g, f, 0) for r in R) == V0
    # monotonicity with the silent option
    vals_d = [fc_adaptive(n, adj, T, start, p0, M, g, f, dd, silent=True) for dd in range(0, 4)]
    assert all(vals_d[i] >= vals_d[i + 1] for i in range(3))
    vals_f = [fc_adaptive(n, adj, T, start, p0, M, g, Fr(k, 10), d, silent=True) for k in range(0, 6)]
    assert all(vals_f[i] >= vals_f[i + 1] for i in range(5))

print(f"random instances ok ({N}); min V_SHIFT/V_A = {float(worst):.4f}")

# illustration: gap V_A - V_SHIFT as a function of f and d on one instance
n, adj = graph("cycle", 6)
T = 6
p0 = [Fr(0), Fr(0), Fr(1, 2), Fr(0), Fr(1, 2), Fr(0)]
M = [[Fr(0)] * n for _ in range(n)]
for c in range(n):
    M[c][c] = Fr(1, 2)
    M[c][(c + 1) % n] = Fr(1, 2)
g = [Fr(3, 5)] * n
R = routes(adj, 0, T)
print("f     d   V_A      V_SHIFT  gap")
for f in (Fr(1, 20), Fr(1, 5), Fr(2, 5)):
    for d in (1, 2, 3):
        VA = fc_adaptive(n, adj, T, 0, p0, M, g, f, d)
        VSH = max(fc_shift(n, T, r, p0, M, g, f, d) for r in R)
        print(f"{float(f):.2f}  {d}   {float(VA):.4f}   {float(VSH):.4f}   {float(VA - VSH):.4f}")
print("check_fc: all assertions passed")
