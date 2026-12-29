"""Exact tiny-instance engine for the ASW replanning checks.

All probabilities are fractions.Fraction, so every identity and inequality
tested by the check_*.py scripts is verified in exact arithmetic.

Model of the paper: cells 0..n-1, periods 1..T, searchers j with path
constraints given by an adjacency list (a searcher moves to a neighbour, then
looks), a target path with initial law p0 and transition matrix M, a regime e
with prior `prior`, glimpse probabilities g[e][j][t][c], and exogenous signals
Y_t (t = 1..T-1) with law q[t][e][y], observed after period t.
"""
from fractions import Fraction as Fr
from itertools import product
import math
import random


class Inst:
    def __init__(self, n, adj, T, starts, p0, M, prior, g, q, name=""):
        self.n, self.adj, self.T, self.starts = n, adj, T, tuple(starts)
        self.J = len(self.starts)
        self.p0, self.M, self.prior = p0, M, prior
        self.m = len(prior)
        # g may be given as g[e][j][c] (time-invariant) or g[e][j][t][c]
        if not isinstance(g[0][0][0], (list, tuple)):
            g = [[[list(g[e][j]) for _ in range(T)] for j in range(self.J)]
                 for e in range(self.m)]
        self.g = g
        self.q = q            # dict: t -> q[e][y]; missing t means no signal
        self.name = name
        self._plans = None
        self._P = None
        self._seq_cache = {}

    # ---------- signals ----------
    def ny(self, t):
        return len(self.q[t][0]) if t in self.q else 1

    def qv(self, t, e, y):
        return self.q[t][e][y] if t in self.q else Fr(1)

    def sig_seqs(self, a, b):
        """All (ys, mult) for signals Y_{a+1..b}; mult[e] = prod_t q_t(y_t|e)."""
        key = (a, b)
        if key not in self._seq_cache:
            out = []
            for ys in product(*[range(self.ny(t)) for t in range(a + 1, b + 1)]):
                mult = [Fr(1)] * self.m
                for k, y in enumerate(ys):
                    t = a + 1 + k
                    mult = [mult[e] * self.qv(t, e, y) for e in range(self.m)]
                out.append((ys, mult))
            self._seq_cache[key] = out
        return self._seq_cache[key]

    def weights(self, ys):
        """Unnormalised w_e = prior_e * prod_{t<=len(ys)} q_t(y_t|e)."""
        w = list(self.prior)
        for k, y in enumerate(ys):
            w = [w[e] * self.qv(k + 1, e, y) for e in range(self.m)]
        return w

    # ---------- plans ----------
    def ext(self, prefix, L):
        """Feasible joint extensions of length L of a joint prefix."""
        pos = prefix[-1] if prefix else self.starts
        outs = [((), pos)]
        for _ in range(L):
            new = []
            for seq, p in outs:
                for a in product(*[self.adj[p[j]] for j in range(self.J)]):
                    new.append((seq + (a,), a))
            outs = new
        return [seq for seq, _ in outs]

    def plans(self):
        if self._plans is None:
            self._plans = self.ext((), self.T)
        return self._plans

    # ---------- detection ----------
    def dP(self, e, seq):
        """First-detection probabilities per period for any joint cell
        sequence (path feasibility is not required)."""
        u = list(self.p0)
        out = []
        for t, a in enumerate(seq):
            det = Fr(0)
            for j in range(self.J):
                c = a[j]
                d = u[c] * self.g[e][j][t][c]
                det += d
                u[c] -= d
            out.append(det)
            u = [sum(u[c] * self.M[c][c2] for c in range(self.n))
                 for c2 in range(self.n)]
        return out

    def Ptab(self):
        """P[plan][e] = (total detection prob, tuple of per-period probs)."""
        if self._P is None:
            self._P = {}
            for x in self.plans():
                row = []
                for e in range(self.m):
                    d = self.dP(e, x)
                    row.append((sum(d), tuple(d)))
                self._P[x] = row
        return self._P

    def Pe(self, x, e):
        return self.Ptab()[x][e][0]


# ---------------------------------------------------------------- values
def v_ol(inst, w=None, prefix=()):
    """max_x sum_e w_e P_e(x) over plans extending prefix; returns (val, plan)."""
    w = inst.prior if w is None else w
    P = inst.Ptab()
    best, arg = None, None
    for x in inst.plans():
        if x[:len(prefix)] != prefix:
            continue
        val = sum(w[e] * P[x][e][0] for e in range(inst.m))
        if best is None or val > best:
            best, arg = val, x
    return best, arg


def v_sched(inst, S):
    """Optimal value over S-adapted policies (unnormalised recursion)."""
    S = sorted(S)
    assert S[0] == 0
    P, T = inst.Ptab(), inst.T

    def rec(mi, prefix, ys):
        s = S[mi]
        s_next = S[mi + 1] if mi + 1 < len(S) else T
        best = None
        for b in inst.ext(prefix, s_next - s):
            x = prefix + b
            if s_next == T:
                w = inst.weights(ys)
                val = sum(w[e] * P[x][e][0] for e in range(inst.m))
            else:
                val = sum(rec(mi + 1, x, ys + y2)
                          for y2, _ in inst.sig_seqs(s, s_next))
            if best is None or val > best:
                best = val
        return best

    return rec(0, (), ())


def v_adaptive(inst):
    return v_sched(inst, list(range(inst.T)))


def v_rs(inst, S):
    """Value of the re-solving (open-loop feedback) policy on schedule S."""
    S = sorted(S)
    P, T = inst.Ptab(), inst.T

    def rec(mi, prefix, ys):
        s = S[mi]
        s_next = S[mi + 1] if mi + 1 < len(S) else T
        w = inst.weights(ys)
        _, xbest = v_ol(inst, w, prefix)
        x = xbest[:s_next]
        if s_next == T:
            return sum(w[e] * P[x][e][0] for e in range(inst.m))
        return sum(rec(mi + 1, x, ys + y2) for y2, _ in inst.sig_seqs(s, s_next))

    return rec(0, (), ())


def v_pomdp(inst):
    """Ground truth: belief-state recursion on the original problem
    (detection terminates; signals observed after each failed period)."""
    n, m, T, J = inst.n, inst.m, inst.T, inst.J

    def rec(t, pos, beta):
        if t == T:
            return Fr(0)
        best = None
        for a in product(*[inst.adj[pos[j]] for j in range(J)]):
            b2 = [list(row) for row in beta]
            det = Fr(0)
            for j in range(J):
                c = a[j]
                for e in range(m):
                    d = b2[e][c] * inst.g[e][j][t][c]
                    det += d
                    b2[e][c] -= d
            b3 = [[sum(b2[e][c] * inst.M[c][c2] for c in range(n))
                   for c2 in range(n)] for e in range(m)]
            if t + 1 < T:
                cont = Fr(0)
                for y in range(inst.ny(t + 1)):
                    b4 = [[b3[e][c] * inst.qv(t + 1, e, y) for c in range(n)]
                          for e in range(m)]
                    cont += rec(t + 1, a, b4)
            else:
                cont = Fr(0)
            val = det + cont
            if best is None or val > best:
                best = val
        return best

    beta0 = [[inst.prior[e] * inst.p0[c] for c in range(n)] for e in range(m)]
    return rec(0, inst.starts, beta0)


# ---------------------------------------------------------------- bounds
def v_pi(inst):
    P = inst.Ptab()
    return sum(inst.prior[e] * max(P[x][e][0] for x in inst.plans())
               for e in range(inst.m))


def ub0(inst):
    """Wait-and-see bound: sum_y max_x sum_e w_e(y) P_e(x)."""
    tot = Fr(0)
    for ys, _ in inst.sig_seqs(0, inst.T - 1):
        tot += v_ol(inst, inst.weights(ys))[0]
    return tot


def ub1(inst):
    """Posterior-neutralised bound: sum_y p(y) max_x sum_t sum_e
    pi_e(y_{1:t-1}) dP_e(x;t)."""
    P, T, m = inst.Ptab(), inst.T, inst.m
    tot = Fr(0)
    for ys, _ in inst.sig_seqs(0, T - 1):
        py = sum(inst.weights(ys))
        if py == 0:
            continue
        post = []
        for t in range(T):
            w = inst.weights(ys[:t])
            sw = sum(w)
            post.append([w[e] / sw for e in range(m)])
        best = max(sum(post[t][e] * P[x][e][1][t]
                       for t in range(T) for e in range(m))
                   for x in inst.plans())
        tot += py * best
    return tot


def kappa(inst):
    """Smallest kappa with g(e) <= kappa g(e') for all looks; None if infinite."""
    k = Fr(1)
    for e in range(inst.m):
        for e2 in range(inst.m):
            for j in range(inst.J):
                for t in range(inst.T):
                    for c in range(inst.n):
                        a, b = inst.g[e][j][t][c], inst.g[e2][j][t][c]
                        if a > 0 and b == 0:
                            return None
                        if b > 0:
                            k = max(k, a / b)
    return k


def rho(k, prior):
    return sum(k * p / (1 + (k - 1) * p) for p in prior)


def etv(inst, a, b):
    """E TV(pi(.|Y_{1:b}), pi(.|Y_{1:a})) with signal-only posteriors."""
    tot = Fr(0)
    for ya, _ in inst.sig_seqs(0, a):
        wa = inst.weights(ya)
        sa = sum(wa)
        if sa == 0:
            continue
        for yb, mult in inst.sig_seqs(a, b):
            wb = [wa[e] * mult[e] for e in range(inst.m)]
            sb = sum(wb)
            tot += sum(abs(wb[e] - wa[e] / sa * sb) for e in range(inst.m)) / 2
    return tot


def mutual_info(inst, b):
    """I(e; Y_{1:b}) in nats (float)."""
    tot = 0.0
    for ys, _ in inst.sig_seqs(0, b):
        w = inst.weights(ys)
        py = float(sum(w))
        for e in range(inst.m):
            if w[e] > 0:
                tot += float(w[e]) * math.log(float(w[e]) / (float(inst.prior[e]) * py))
    return tot


def stale_bound(inst, S):
    """Staleness bound of Theorem (schedule): sum_m rho_m E TV(block m)."""
    S = sorted(S)
    P, T = inst.Ptab(), inst.T
    tot = Fr(0)
    for mi, s in enumerate(S):
        s_next = S[mi + 1] if mi + 1 < len(S) else T
        if s_next - 1 <= s:
            continue
        rho_m = max(P[x][e][0] - sum(P[x][e][1][:s])
                    for x in inst.plans() for e in range(inst.m))
        tot += rho_m * etv(inst, s, s_next - 1)
    return tot


# ---------------------------------------------------------------- generators
def graph(kind, *args):
    if kind == "path":
        n = args[0]
        adj = [tuple(sorted({c, max(c - 1, 0), min(c + 1, n - 1)})) for c in range(n)]
    elif kind == "cycle":
        n = args[0]
        adj = [tuple(sorted({c, (c - 1) % n, (c + 1) % n})) for c in range(n)]
    elif kind == "grid":
        r, cc = args
        n = r * cc
        adj = []
        for i in range(r):
            for k in range(cc):
                nb = {i * cc + k}
                if i > 0: nb.add((i - 1) * cc + k)
                if i < r - 1: nb.add((i + 1) * cc + k)
                if k > 0: nb.add(i * cc + k - 1)
                if k < cc - 1: nb.add(i * cc + k + 1)
                adj.append(tuple(sorted(nb)))
    elif kind == "star":
        leaves = args[0]
        n = leaves + 1
        adj = [tuple(range(n))] + [(0, c) for c in range(1, n)]
    else:
        raise ValueError(kind)
    return n, adj


def random_instance(rng, kind="grid", gargs=(2, 3), T=4, J=1, m=2, ny=2,
                    p_signal=0.8, gden=10):
    n, adj = graph(kind, *gargs)
    starts = tuple(rng.randrange(n) for _ in range(J))
    w0 = [rng.randint(0, 3) for _ in range(n)]
    if sum(w0) == 0:
        w0[0] = 1
    p0 = [Fr(x, sum(w0)) for x in w0]
    M = []
    for c in range(n):
        ws = {c2: rng.randint(1, 3) for c2 in adj[c]}
        tot = sum(ws.values())
        M.append([Fr(ws.get(c2, 0), tot) for c2 in range(n)])
    pw = [rng.randint(1, 4) for _ in range(m)]
    prior = [Fr(x, sum(pw)) for x in pw]
    g = [[[Fr(rng.randint(1, gden - 1), gden) for _ in range(n)]
          for _ in range(J)] for _ in range(m)]
    q = {}
    for t in range(1, T):
        if rng.random() < p_signal:
            rows = []
            for e in range(m):
                ws = [rng.randint(1, 4) for _ in range(ny)]
                rows.append([Fr(x, sum(ws)) for x in ws])
            q[t] = rows
    return Inst(n, adj, T, starts, p0, M, prior, g, q)


def all_schedules(T):
    for r in range(T):
        pass
    out = []
    for mask in range(2 ** (T - 1)):
        out.append([0] + [s for s in range(1, T) if mask >> (s - 1) & 1])
    return out


def identity(n):
    return [[Fr(int(i == k)) for k in range(n)] for i in range(n)]
