"""Check of an information bound for signals that depend on the target, a result that
is not part of the paper: action-dependent cues about the TARGET (exact arithmetic).

One searcher, one regime.  After a failed look in cell a at period t the
searcher receives a binary cue Z_t with P(Z_t = 1 | target cell c, a) =
h1 if c is adjacent to a (c != a), h0 otherwise (false-alarm rate).  The
adaptive value is computed by a belief recursion over target paths; the bound
uses the fictitious-signal convention (cues generated whether or not a
detection occurred) under the optimal adaptive policy mu*:

    V_A - V_OL <= E_Z TV( P(path | Z), P(path) )     and     V_A <= Lambda V_OL,
    Lambda = max_{z, path} H(z | path) / Hbar(z).
"""
import random
import sys
from itertools import product
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

rng = random.Random(23)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
tightest = 0.0
for it in range(N):
    kind, gargs = rng.choice([("path", (4,)), ("cycle", (4,)), ("grid", (2, 2))])
    T = 3
    inst = random_instance(rng, kind, gargs, T=T, m=1, p_signal=0.0)
    n, adj, g, start = inst.n, inst.adj, inst.g[0][0], inst.starts[0]
    h1 = Fr(rng.randint(3, 9), 10)
    h0 = Fr(rng.randint(0, 3), 10)

    def h(z, c, a):
        p = h1 if (c != a and c in adj[a]) else h0
        return p if z == 1 else 1 - p

    paths, prob = [], []
    for om in product(range(n), repeat=T):
        p = inst.p0[om[0]]
        for t in range(T - 1):
            p *= inst.M[om[t]][om[t + 1]]
        if p > 0:
            paths.append(om)
            prob.append(p)
    K = len(paths)

    def rec(t, pos, zs, w):
        if t == T:
            return Fr(0)
        best, arg = None, None
        for a in adj[pos]:
            det = sum(w[i] * g[t][a] for i in range(K) if paths[i][t] == a)
            w2 = [w[i] * (1 - g[t][a]) if paths[i][t] == a else w[i] for i in range(K)]
            cont = Fr(0)
            if t + 1 < T:
                for z in (0, 1):
                    w3 = [w2[i] * h(z, paths[i][t], a) for i in range(K)]
                    cont += rec(t + 1, a, zs + (z,), w3)
            val = det + cont
            if best is None or val > best:
                best, arg = val, a
        return best

    VA = rec(0, start, (), list(prob))
    tree = {}        # optimal decision tree: cue history -> cell

    def build(t, pos, zs, w):
        if t == T:
            return
        best, arg = None, None
        for a in adj[pos]:
            det = sum(w[i] * g[t][a] for i in range(K) if paths[i][t] == a)
            w2 = [w[i] * (1 - g[t][a]) if paths[i][t] == a else w[i] for i in range(K)]
            cont = Fr(0)
            if t + 1 < T:
                for z in (0, 1):
                    cont += rec(t + 1, a, zs + (z,), [w2[i] * h(z, paths[i][t], a) for i in range(K)])
            if best is None or det + cont > best:
                best, arg = det + cont, a
        tree[zs] = arg
        a = arg
        w2 = [w[i] * (1 - g[t][a]) if paths[i][t] == a else w[i] for i in range(K)]
        if t + 1 < T:
            for z in (0, 1):
                build(t + 1, a, zs + (z,), [w2[i] * h(z, paths[i][t], a) for i in range(K)])

    build(0, start, (), list(prob))
    VOL = v_ol(inst)[0]
    assert VA >= VOL

    # fictitious-signal law under mu*: H(z | path) = prod_t h(z_t | path_t, a_t(z_<t))
    etv_val, Lam, VA_check = Fr(0), Fr(0), Fr(0)
    for zs in product((0, 1), repeat=T - 1):
        acts = [tree[zs[:t]] for t in range(T)]
        H = []
        for i in range(K):
            p = Fr(1)
            for t in range(T - 1):
                p *= h(zs[t], paths[i][t], acts[t])
            H.append(p)
        Hbar = sum(prob[i] * H[i] for i in range(K))
        etv_val += sum(abs(prob[i] * H[i] - prob[i] * Hbar) for i in range(K)) / 2
        if Hbar > 0:
            Lam = max(Lam, max(H) / Hbar)
        # value identity V(mu*) = E_s E_{Z~H} W(s, a(Z))
        for i in range(K):
            nd = Fr(1)
            for t in range(T):
                if paths[i][t] == acts[t]:
                    nd *= 1 - g[t][acts[t]]
            VA_check += prob[i] * H[i] * (1 - nd)
    assert VA_check == VA, "fictitious-signal representation"
    assert VA - VOL <= etv_val, (it, VA - VOL, etv_val)
    assert VA <= Lam * VOL
    if etv_val > 0:
        tightest = max(tightest, float((VA - VOL) / etv_val))

print(f"general-signal bound holds on {N} instances; max (V_A - V_OL)/E TV = {tightest:.3f}")

print("check_general_signals: all assertions passed")
