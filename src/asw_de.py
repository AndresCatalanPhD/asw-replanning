"""Divisible-effort (DE) version of the ASW search model.

Effort of each searcher is a flow on its movement graph (the convex hull of
its paths); detection in a cell follows the exponential law
    P(no detection | effort x) = exp(-sum_j alpha[e, j, t, c] x[j, t, c]),
alpha = -log(1 - g).  At integral effort the model coincides with the glimpse
model of asw_core (sharing of cells allowed).  Every tree problem is a convex
program solved by Frank-Wolfe with exact line search; the Frank-Wolfe dual
gap gives a certified upper bound.
"""
import itertools
import time

import numpy as np

from asw_core import Instance, signal_leaves, posterior

DE = {"tol": 1e-4, "max_iter": 20000, "tmax": 900.0, "ls_iter": 22}


def _adj_index(adj_j, n):
    maxd = max(len(a) for a in adj_j)
    A = np.full((n, maxd), -1, dtype=np.int64)
    for p, a in enumerate(adj_j):
        A[p, :len(a)] = a
    return A


def point_masses(inst, cells):
    d = np.zeros((inst.J, inst.n))
    for j, c in enumerate(cells):
        d[j, c] = 1.0
    return d


def alpha_of(g):
    return -np.log1p(-np.asarray(g, float))


class DETree:
    """max sum_{l,e} W[l,e] (sum Q0[e] - f_{l,e}(X_l)) over tree-adapted flows.

    t0     : decision epoch (periods t0+1..T are planned)
    d0     : (J, n) searcher distribution during period t0 (point masses at
             the start cells when t0 = 0)
    Q0     : (mm, n) undetected masses at the start of period t0+1
    w      : (mm,) weights (posterior or prior)
    stages : decision epochs, [t0, ..., T]
    sigp   : signal periods available to the tree
    alpha  : (mm, J, T, n) detection rates (defaults to the instance's)
    """

    def __init__(self, inst, t0, d0, Q0, w, stages, sigp, alpha=None):
        self.inst, self.t0 = inst, t0
        self.H = inst.T - t0
        a = alpha_of(inst.g) if alpha is None else np.asarray(alpha, float)
        self.alpha = np.ascontiguousarray(a[:, :, t0:, :])      # (mm, J, H, n)
        self.Q0 = np.asarray(Q0, float)
        self.mm = self.Q0.shape[0]
        self.stages = sorted(set(stages))
        self.sigp = [t for t in sigp if t0 < t <= self.stages[-2]]
        sizes = [inst.sig[t].shape[1] for t in self.sigp]
        leaves, W = [], []
        for leaf in (itertools.product(*[range(s) for s in sizes]) or [()]):
            lik = np.ones(self.mm)
            if self.mm == inst.m:
                for tt, y in zip(self.sigp, leaf):
                    lik = lik * inst.sig[tt][:, y]
            wl = np.asarray(w, float) * lik
            if wl.sum() > 0:
                leaves.append(leaf)
                W.append(wl)
        if not leaves:
            leaves, W = [()], [np.asarray(w, float)]
        self.leaves, self.W = leaves, np.array(W)
        L, H = len(leaves), self.H
        ids, id_h = {}, []
        self.idx = np.zeros((L, H), dtype=np.int64)
        for h in range(H):
            t = t0 + 1 + h
            k = self._stage_of(t)
            for li, leaf in enumerate(leaves):
                key = (h, tuple(y for tt, y in zip(self.sigp, leaf)
                                if tt <= self.stages[k]))
                if key not in ids:
                    ids[key] = len(ids)
                    id_h.append(h)
                self.idx[li, h] = ids[key]
        self.N = len(ids)
        self.id_h = np.array(id_h)
        self.parent = np.full(self.N, -1, dtype=np.int64)
        for li in range(L):
            for h in range(1, H):
                self.parent[self.idx[li, h]] = self.idx[li, h - 1]
        self.ids_at = [np.where(self.id_h == h)[0] for h in range(H)]
        self.A = [_adj_index(inst.adj[j], inst.n) for j in range(inst.J)]
        self.d0 = np.asarray(d0, float)
        self.total = self.W @ self.Q0.sum(1)
        self.M, self.MT = inst.M, np.ascontiguousarray(inst.M.T)
        self.flat_idx = self.idx.ravel()

    def _stage_of(self, t):
        for k in range(len(self.stages) - 1):
            if self.stages[k] < t <= self.stages[k + 1]:
                return k
        raise ValueError(t)

    # ---------------- objective (sum W f) and gradient ----------------
    def expo(self, x):
        """Exponent sum_j alpha x for every (leaf, regime, period, cell)."""
        return np.einsum("ejhc,lhjc->lehc", self.alpha, x[self.idx])

    def _forward(self, S):
        u = np.broadcast_to(self.Q0, (len(self.leaves),) + self.Q0.shape).copy()
        for h in range(self.H):
            u = u * S[:, :, h]
            if h < self.H - 1:
                u = u @ self.M
        return u.sum(-1)

    def fval(self, x):
        F = self._forward(np.exp(-self.expo(x)))
        return float((self.W * F).sum()), F

    def fval_e(self, E):
        return float((self.W * self._forward(np.exp(-E))).sum())

    def fgrad_e(self, E):
        S = np.exp(-E)
        L, H, n = len(self.leaves), self.H, self.inst.n
        U = np.empty((L, self.mm, H, n))
        u = np.broadcast_to(self.Q0, (L,) + self.Q0.shape).copy()
        for h in range(H):
            U[:, :, h] = u
            u = u * S[:, :, h]
            if h < H - 1:
                u = u @ self.M
        F = u.sum(-1)
        B = np.empty_like(U)
        b = np.ones((L, self.mm, n))
        for h in range(H - 1, -1, -1):
            B[:, :, h] = b
            b = (S[:, :, h] * b) @ self.MT
        core = self.W[:, :, None, None] * U * S * B
        Gl = -np.einsum("ejhc,lehc->lhjc", self.alpha, core)     # (L, H, J, n)
        G = np.zeros((self.N, self.inst.J, n))
        np.add.at(G, self.flat_idx, Gl.reshape(L * H, self.inst.J, n))
        return float((self.W * F).sum()), G

    def fgrad(self, x):
        return self.fgrad_e(self.expo(x))

    # ---------------- linear minimization oracle (tree DP) ----------------
    def lmo(self, G):
        inst, H, n = self.inst, self.H, self.inst.n
        x = np.zeros((self.N, inst.J, n))
        for j in range(inst.J):
            A = self.A[j]
            valid = A >= 0
            Ac = np.where(valid, A, 0)
            child = np.zeros((self.N, n))
            arg = [None] * H
            for h in range(H - 1, -1, -1):
                ids = self.ids_at[h]
                cur = G[ids, j, :] + child[ids]                  # (k, n)
                curp = np.where(valid[None], cur[:, Ac], np.inf)   # (k, n, d)
                a = curp.argmin(-1)
                arg[h] = np.take_along_axis(
                    np.broadcast_to(Ac, curp.shape), a[..., None], -1)[..., 0]
                if h > 0:
                    prev = np.take_along_axis(curp, a[..., None], -1)[..., 0]
                    np.add.at(child, self.parent[ids], prev)
            mass = np.zeros((self.N, n))
            mass[self.ids_at[0]] = self.d0[j]
            xj = np.zeros((self.N, n))
            for h in range(H):
                ids = self.ids_at[h]
                rows = np.repeat(ids, n)
                np.add.at(xj, (rows, arg[h].ravel()), mass[ids].ravel())
                if h < H - 1:
                    ch = self.ids_at[h + 1]
                    mass[ch] = xj[self.parent[ch]]
            x[:, j, :] = xj
        return x

    # ---------------- Frank-Wolfe with exact line search ----------------
    def solve(self, tol=None, max_iter=None, tmax=None, x0=None):
        tol = DE["tol"] if tol is None else tol
        max_iter = DE["max_iter"] if max_iter is None else max_iter
        tmax = DE["tmax"] if tmax is None else tmax
        t_start = time.time()
        x = self.lmo(np.zeros((self.N, self.inst.J, self.inst.n))) if x0 is None else x0
        E = self.expo(x)
        lb = -np.inf
        tot = float(self.total.sum())
        it, ub = 0, np.inf
        gr = 0.6180339887498949
        for it in range(1, max_iter + 1):
            obj, G = self.fgrad_e(E)
            s = self.lmo(G)
            d = s - x
            gap = float(-(G * d).sum())
            lb = max(lb, obj - gap)
            val, ub = tot - obj, tot - lb
            if ub - val <= tol * max(val, 1e-12) or time.time() - t_start > tmax:
                break
            Ed = self.expo(d)
            phi = lambda a: self.fval_e(E + a * Ed)     # noqa: E731
            lo, hi = 0.0, 1.0
            a1, a2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
            f1, f2 = phi(a1), phi(a2)
            for _ in range(DE["ls_iter"]):
                if f1 < f2:
                    hi, a2, f2 = a2, a1, f1
                    a1 = hi - gr * (hi - lo)
                    f1 = phi(a1)
                else:
                    lo, a1, f1 = a1, a2, f2
                    a2 = lo + gr * (hi - lo)
                    f2 = phi(a2)
            gam = 0.5 * (lo + hi)
            if phi(gam) > obj:                                   # safeguard
                gam = 0.0 if phi(1.0) > obj else 1.0
            x = x + gam * d
            E = E + gam * Ed
        obj = self.fval(x)[0]
        val = tot - obj
        ub = max(ub, val)
        return dict(value=val, bound=ub, gap=(ub - val) / max(val, 1e-12),
                    x=x, iters=it, time=time.time() - t_start)

    def leaf_plan(self, x, li):
        """Effort (J, H, n) executed in leaf li."""
        return np.transpose(x[self.idx[li]], (1, 0, 2))


# ----------------------------------------------------------------------------
# exact evaluation of divisible-effort plans and policies
# ----------------------------------------------------------------------------
def undetected_de(inst, X, alpha=None):
    """Undetected mass vectors (m, n) after the effort prefix X (J, s, n)."""
    a = alpha_of(inst.g) if alpha is None else alpha
    s = X.shape[1]
    u = np.tile(inst.p0, (a.shape[0], 1))
    for t in range(s):
        u = u * np.exp(-np.einsum("ejc,jc->ec", a[:, :, t, :], X[:, t, :]))
        u = u @ inst.M
    return u


def detect_de(inst, X):
    """Detection probability under each regime of a full plan X (J, T, n)."""
    a = alpha_of(inst.g)
    u = np.tile(inst.p0, (inst.m, 1))
    for t in range(inst.T):
        u = u * np.exp(-np.einsum("ejc,jc->ec", a[:, :, t, :], X[:, t, :]))
        if t < inst.T - 1:
            u = u @ inst.M
    return 1.0 - u.sum(1)


def _state(inst, X):
    s = X.shape[1]
    return point_masses(inst, inst.starts) if s == 0 else X[:, s - 1, :]


def _Q0_de(inst, X, post):
    Q = undetected_de(inst, X)
    return Q / max(float((post[:, None] * Q).sum()), 1e-300)


class PlannerDE:
    def __init__(self, inst, tol=None, tmax=None):
        self.inst, self.tol, self.tmax = inst, tol, tmax
        self.cache, self.stats = {}, []

    def _run(self, tree, tag):
        r = tree.solve(tol=self.tol, tmax=self.tmax)
        self.stats.append(dict(tag=tag, value=r["value"], bound=r["bound"],
                               gap=r["gap"], iters=r["iters"], time=r["time"],
                               nvars=tree.N * self.inst.J * self.inst.n,
                               leaves=len(tree.leaves)))
        return r

    @staticmethod
    def _key(X, ys):
        return (X.shape[1], hash(np.round(X, 10).tobytes()),
                tuple(sorted(ys.items())))

    def open_loop(self, s, X, ys, weights=None, alpha=None, tag="OL"):
        inst = self.inst
        post = posterior(inst, ys) if weights is None else np.asarray(weights, float)
        key = (tag, tuple(np.round(post, 12))) + self._key(X, ys)
        if key in self.cache:
            return self.cache[key]
        if alpha is None:
            tree = DETree(inst, s, _state(inst, X), _Q0_de(inst, X, post), post,
                          [s, inst.T], [])
        else:
            Q = undetected_de(inst, X, alpha)
            tree = DETree(inst, s, _state(inst, X), Q / Q.sum(), np.array([1.0]),
                          [s, inst.T], [], alpha=alpha)
        r = self._run(tree, tag)
        plan = tree.leaf_plan(r["x"], 0)
        self.cache[key] = plan
        return plan

    def ce(self, s, X, ys):
        post = posterior(self.inst, ys)
        one = np.zeros(self.inst.m)
        one[int(np.argmax(post))] = 1.0
        return self.open_loop(s, X, ys, weights=one, tag="CE")

    def nom(self, s, X, ys):
        post = posterior(self.inst, ys)
        gbar = np.tensordot(post, self.inst.g, axes=1)[None]
        return self.open_loop(s, X, ys, alpha=alpha_of(gbar), tag="NOM")

    def lookahead(self, s, X, ys):
        inst = self.inst
        nxt = [t for t in inst.sig_periods if t > s]
        if not nxt:
            return self.open_loop(s, X, ys, tag="LA0")
        key = ("LA",) + self._key(X, ys)
        if key in self.cache:
            return self.cache[key]
        post = posterior(inst, ys)
        tree = DETree(inst, s, _state(inst, X), _Q0_de(inst, X, post), post,
                      [s, nxt[0], inst.T], [nxt[0]])
        r = self._run(tree, "LA")
        plan = tree.leaf_plan(r["x"], 0)       # first block is common
        self.cache[key] = plan
        return plan


def evaluate_policy_de(inst, schedule, planner):
    """Exact value of the policy that re-plans at the epochs of `schedule`."""
    sched = sorted(set(schedule) | {0})
    sched = [s for s in sched if s < inst.T]
    sigp = inst.sig_periods
    total = 0.0

    def rec(i, X, ys, lik):
        nonlocal total
        s = sched[i]
        s2 = sched[i + 1] if i + 1 < len(sched) else inst.T
        cont = planner(s, X, dict(ys))
        X2 = np.concatenate([X, cont[:, : s2 - s, :]], axis=1)
        if s2 >= inst.T:
            total += float((inst.prior * lik * detect_de(inst, X2)).sum())
            return
        branch = [t for t in sigp if s < t <= s2]
        for leaf, l2 in signal_leaves(inst, branch):
            if float((inst.prior * lik * l2).sum()) <= 0.0:
                continue
            ys2 = dict(ys)
            ys2.update(zip(branch, leaf))
            rec(i + 1, X2, ys2, lik * l2)

    rec(0, np.zeros((inst.J, 0, inst.n)), {}, np.ones(inst.m))
    return total


def value_schedule_de(pl, S):
    inst = pl.inst
    stages = sorted(set(S) | {0})
    stages = [s for s in stages if s < inst.T] + [inst.T]
    tree = DETree(inst, 0, point_masses(inst, inst.starts),
                  np.tile(inst.p0, (inst.m, 1)), inst.prior, stages,
                  inst.sig_periods)
    r = pl._run(tree, f"V{tuple(stages[:-1])}")
    return dict(value=r["value"], bound=r["bound"], gap=r["gap"],
                time=r["time"], iters=r["iters"], leaves=len(tree.leaves))


def value_adaptive_de(pl):
    return value_schedule_de(pl, [0] + pl.inst.sig_periods)


def value_pi_de(pl):
    inst = pl.inst
    val, ub = 0.0, 0.0
    for e in range(inst.m):
        one = np.zeros(inst.m)
        one[e] = 1.0
        tree = DETree(inst, 0, point_masses(inst, inst.starts),
                      np.tile(inst.p0, (inst.m, 1)), one, [0, inst.T], [])
        r = pl._run(tree, f"PI{e}")
        val += inst.prior[e] * r["value"]
        ub += inst.prior[e] * r["bound"]
    return dict(value=val, bound=ub)


def bound_U0_de(pl):
    inst = pl.inst
    groups = {}
    for leaf, lik in signal_leaves(inst, inst.sig_periods):
        py = float((inst.prior * lik).sum())
        if py <= 0.0:
            continue
        post = inst.prior * lik / py
        key = tuple(np.round(post, 12))
        groups.setdefault(key, [0.0, post])[0] += py
    ub = 0.0
    for _, (py, post) in groups.items():
        tree = DETree(inst, 0, point_masses(inst, inst.starts),
                      np.tile(inst.p0, (inst.m, 1)), post, [0, inst.T], [])
        ub += py * pl._run(tree, "U0")["bound"]
    return dict(value=ub, groups=len(groups))


# ----------------------------------------------------------------------------
# F2 sweep family: platform correlation (rho) and spatial share (lam)
# ----------------------------------------------------------------------------
def make_f2_sweep(r, T, acc, variant, rho, lam, epochs=None):
    """F2 with two knobs fixed in the experimental plan of phase 2b.

    rho in [0,1]: 0 keeps the provisional (complementary) regime profiles of
       the three platforms; 1 aligns every platform to the frigate's profile
       (same mean and spread per platform, common ordering of regimes).
    lam in [0,1): spatial share of the regime effect; regime 0 multiplies the
       glimpse probability by (1+lam) in the west half and (1-lam) in the east
       half, regime 1 the reverse, regime 2 is spatially neutral.
    """
    from asw_core import ASW_DEFAULT, asw_instance
    cfg = dict(ASW_DEFAULT)
    cfg["r"], cfg["T"], cfg["signal_acc"] = r, T, acc
    cfg["signal_epochs"] = epochs or ([2, 5] if T >= 8 else [2, 4])
    cfg["starts"] = {"fragata": (r - 1, r // 2), "helicoptero": (r - 1, r // 2 - 1),
                     "avion": (0, 0)}
    if variant == 0:
        cfg["datum"], cfg["drift"] = ((r - 1) / 2, (r - 1) / 3), (-0.6, 0.3)
    else:
        cfg["datum"], cfg["drift"] = ((r - 1) / 3, (r - 1) / 2), (0.3, 0.6)
    cfg["datum_sd"] = max(0.8, r / 5)
    base = {p: np.array(v, float) for p, v in ASW_DEFAULT["g"].items()}
    z = base["fragata"] - base["fragata"].mean()
    z = z / z.std()
    g = {}
    for p, v in base.items():
        corr = v.mean() + v.std() * z
        g[p] = list((1 - rho) * v + rho * corr)
    cfg["g"] = g
    inst = asw_instance(cfg, f"r{r}_T{T}_acc{int(acc * 100)}_rho{rho}_lam{lam}_v{variant}")
    if lam > 0:
        west = (np.arange(inst.n) % r) < r / 2
        sgn = np.where(west, 1.0, -1.0)
        fac = np.ones((inst.m, inst.n))
        fac[0] = 1 + lam * sgn
        fac[1] = 1 - lam * sgn
        inst.g = np.minimum(inst.g * fac[:, None, None, :], 0.95)
    inst.name = "F2s_" + inst.name[3:]
    inst.meta.update(rho=rho, lam=lam, variant=variant)
    return inst
