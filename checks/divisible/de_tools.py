"""Shared tools for the checks of the divisible-effort results.

Everything is built on the divisible-effort engine (src/asw_de.py), which
solves tree problems by Frank-Wolfe and returns a feasible value together
with a certified upper bound.  Notation:

    Fbar(x)   = sum_e pi_e P_e(x)                      value of a fixed plan
    Lam(x)    = max over adapted z of E<g_Y, z(Y) - x>  (one tree DP)
    Gam_sig   = E max_z <g_Y, z - x>                    (one path DP per leaf)
    Gam       = sum_e pi_e max_z <g_e, z - x>
    C         = sum_e pi_e (sum_{j,t} max_c alpha_e(j,t,c))^2
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from asw_core import Instance, signal_leaves, posterior, confusion  # noqa: E402
from asw_de import (DETree, PlannerDE, point_masses, alpha_of, detect_de,  # noqa: E402
                    evaluate_policy_de, value_schedule_de, value_adaptive_de,
                    value_pi_de, bound_U0_de)

__all__ = ["Instance", "signal_leaves", "posterior", "confusion", "DETree",
           "PlannerDE", "point_masses", "alpha_of", "detect_de",
           "evaluate_policy_de", "value_schedule_de", "value_adaptive_de",
           "value_pi_de", "bound_U0_de"]


# ----------------------------------------------------------------------------
# trees
# ----------------------------------------------------------------------------
def ol_tree(inst, w=None):
    """Open-loop tree with regime weights w (default: the prior)."""
    w = inst.prior if w is None else np.asarray(w, float)
    return DETree(inst, 0, point_masses(inst, inst.starts),
                  np.tile(inst.p0, (inst.m, 1)), w, [0, inst.T], [])


def tree_of(inst, S):
    """Tree of the schedule S (epochs; 0 is added)."""
    stages = sorted(set(S) | {0})
    stages = [s for s in stages if s < inst.T] + [inst.T]
    return DETree(inst, 0, point_masses(inst, inst.starts),
                  np.tile(inst.p0, (inst.m, 1)), inst.prior, stages,
                  inst.sig_periods)


def adaptive_tree(inst):
    return tree_of(inst, [0] + inst.sig_periods)


def embed(tree, X):
    """Fixed plan X (J, T, n) as a (constant) plan on the tree."""
    return np.ascontiguousarray(np.transpose(X, (1, 0, 2))[tree.id_h])


def solve(tree, tol=1e-6, tmax=60.0, max_iter=200000):
    return tree.solve(tol=tol, tmax=tmax, max_iter=max_iter)


def solve_ol(inst, tol=1e-6, tmax=60.0, w=None):
    tr = ol_tree(inst, w)
    r = solve(tr, tol, tmax)
    return dict(value=r["value"], bound=r["bound"], X=tr.leaf_plan(r["x"], 0),
                iters=r["iters"])


def solve_tree(inst, S, tol=1e-6, tmax=60.0):
    tr = tree_of(inst, S)
    r = solve(tr, tol, tmax)
    return dict(value=r["value"], bound=r["bound"], x=r["x"], tree=tr,
                iters=r["iters"])


def Fbar(inst, X, w=None):
    w = inst.prior if w is None else np.asarray(w, float)
    return float((w * detect_de(inst, X)).sum())


# ----------------------------------------------------------------------------
# linearization quantities at a fixed plan
# ----------------------------------------------------------------------------
def lam_at(inst, X, S=None):
    """Lam(X): best adapted first-order improvement over the fixed plan X.

    Returns (Lam, tree, x_tree, s) with s the adapted vertex that attains it.
    """
    tr = adaptive_tree(inst) if S is None else tree_of(inst, S)
    xt = embed(tr, X)
    _, G = tr.fgrad(xt)
    s = tr.lmo(G)
    return float(-(G * (s - xt)).sum()), tr, xt, s


def gam_sig_at(inst, X):
    """E max_z <g_Y, z - X>: scenario-wise first-order improvement."""
    tot = 0.0
    for ys, lik in signal_leaves(inst, inst.sig_periods):
        py = float((inst.prior * lik).sum())
        if py <= 0:
            continue
        tr = ol_tree(inst, inst.prior * lik / py)
        xt = embed(tr, X)
        _, G = tr.fgrad(xt)
        s = tr.lmo(G)
        tot += py * float(-(G * (s - xt)).sum())
    return tot


def gam_at(inst, X):
    """sum_e pi_e max_z <g_e, z - X>."""
    tot = 0.0
    for e in range(inst.m):
        one = np.zeros(inst.m)
        one[e] = 1.0
        tr = ol_tree(inst, one)
        xt = embed(tr, X)
        _, G = tr.fgrad(xt)
        s = tr.lmo(G)
        tot += inst.prior[e] * float(-(G * (s - xt)).sum())
    return tot


def curvature(inst):
    a = alpha_of(inst.g)                          # (m, J, T, n)
    zbar = a.max(-1).sum((1, 2))                  # (m,)
    return float((inst.prior * zbar ** 2).sum()), zbar


def lin_values(inst, S=None):
    """W_OL and W_A of the linear routing problem with rewards alpha * p_t."""
    out = []
    for tr in (ol_tree(inst), adaptive_tree(inst) if S is None else tree_of(inst, S)):
        z = np.zeros((tr.N, inst.J, inst.n))
        _, G = tr.fgrad(z)
        s = tr.lmo(G)
        out.append(float(-(G * s).sum()))
    return out[0], out[1]


def scaled(inst, eps):
    """Same instance with every detection rate multiplied by eps."""
    g = 1.0 - np.exp(-eps * alpha_of(inst.g))
    return Instance(f"{inst.name}_eps{eps}", inst.n, inst.adj, inst.T,
                    inst.starts, inst.p0, inst.M, inst.prior, g, inst.sig,
                    meta=dict(inst.meta))


def regime_gradients(inst, X):
    """grad f_e(X) for every regime: array (m, T, J, n); grad P_e = -grad f_e."""
    out = []
    for e in range(inst.m):
        one = np.zeros(inst.m)
        one[e] = 1.0
        tr = ol_tree(inst, one)
        out.append(tr.fgrad(embed(tr, X))[1])
    return np.array(out)


def survival_spread(inst, X):
    """D = max_{t,c} (max_e S_e - min_e S_e)/2 with S_e(t,c) the probability
    of no detection over the horizon given the regime and omega_t = c."""
    a = alpha_of(inst.g)
    Gf = regime_gradients(inst, X)                 # (m, T, J, n) = -alpha * rho
    best = 0.0
    # rho_e(t,c) = -Gf / alpha (any searcher with a positive rate)
    marg = np.zeros((inst.T, inst.n))
    u = inst.p0.copy()
    for t in range(inst.T):
        marg[t] = u
        u = u @ inst.M
    rho = np.full((inst.m, inst.T, inst.n), np.nan)
    for e in range(inst.m):
        for t in range(inst.T):
            for c in range(inst.n):
                j = int(np.argmax(a[e, :, t, c]))
                if a[e, j, t, c] > 0:
                    rho[e, t, c] = -Gf[e, t, j, c] / a[e, j, t, c]
    for t in range(inst.T):
        for c in range(inst.n):
            if marg[t, c] > 1e-12 and not np.isnan(rho[:, t, c]).any():
                S = rho[:, t, c] / marg[t, c]
                best = max(best, (S.max() - S.min()) / 2)
    return best


# ----------------------------------------------------------------------------
# Pairwise Frank-Wolfe with a Newton line search (fast and precise on the tiny
# instances of the checks; the certificate is the same Frank-Wolfe dual bound)
# ----------------------------------------------------------------------------
def _line(tr, E, Ed, gam, lin_d=0.0):
    """Value, first and second derivative at gam of
    g -> sum W f(E + g Ed) + g lin_d  (E, Ed: exponents of x and of d)."""
    S = np.exp(-(E + gam * Ed))
    L = len(tr.leaves)
    u = np.broadcast_to(tr.Q0, (L,) + tr.Q0.shape).copy()
    r = np.zeros_like(u)
    q = np.zeros_like(u)
    for h in range(tr.H):
        dh, sh = Ed[:, :, h], S[:, :, h]
        q = (q - 2.0 * r * dh + u * dh * dh) * sh
        r = (r - u * dh) * sh
        u = u * sh
        if h < tr.H - 1:
            u, r, q = u @ tr.M, r @ tr.M, q @ tr.M
    W = tr.W
    return (float((W * u.sum(-1)).sum()), float((W * r.sum(-1)).sum()) + lin_d,
            float((W * q.sum(-1)).sum()))


def _argmin_line(tr, E, Ed, gmax, lin_d):
    """Minimizer on [0, gmax] of the convex function of _line."""
    _, d1, _ = _line(tr, E, Ed, gmax, lin_d)
    if d1 <= 0.0:
        return gmax
    _, d0, h0 = _line(tr, E, Ed, 0.0, lin_d)
    if d0 >= 0.0:
        return 0.0
    lo, hi = 0.0, gmax
    g = -d0 / h0 if h0 > 0 else 0.5 * gmax
    if not (lo < g < hi):
        g = 0.5 * (lo + hi)
    for _ in range(80):
        _, d, h2 = _line(tr, E, Ed, g, lin_d)
        if abs(d) <= 1e-13 * abs(d0):
            break
        if d > 0:
            hi = g
        else:
            lo = g
        gn = g - d / h2 if h2 > 0 else 0.5 * (lo + hi)
        if not (lo < gn < hi):
            gn = 0.5 * (lo + hi)
        if hi - lo <= 1e-15 * gmax:
            break
        g = gn
    return g


def pfw(tr, lin=None, tol_abs=None, tol_rel=None, max_iter=200000, tmax=60.0):
    """min over the tree polytope of sum W f(x) + <lin, x> by pairwise
    Frank-Wolfe.  Returns dict(x, obj, lb, iters, time): obj is the value at
    x and lb the best Frank-Wolfe dual (lower) bound on the minimum."""
    import time
    t0 = time.time()
    shape = (tr.N, tr.inst.J, tr.inst.n)
    lin0 = np.zeros(shape) if lin is None else lin
    tot = float(tr.total.sum())
    x = tr.lmo(tr.fgrad(np.zeros(shape))[1] + lin0)
    atoms, wts = [x.copy()], [1.0]
    keys = {np.round(x, 11).tobytes(): 0}
    E = tr.expo(x)
    lb, it, obj = -np.inf, 0, np.inf
    for it in range(1, max_iter + 1):
        o, G = tr.fgrad_e(E)
        G = G + lin0
        obj = o + float((lin0 * x).sum())
        s = tr.lmo(G)
        gap = float(-(G * (s - x)).sum())
        lb = max(lb, obj - gap)
        target = tol_abs if tol_abs is not None else tol_rel * max(tot - obj, 1e-12)
        if obj - lb <= target or time.time() - t0 > tmax:
            break
        A = np.stack([a.ravel() for a in atoms])
        k = int(np.argmax(A @ G.ravel()))
        d = s - atoms[k]
        if float((G * d).sum()) >= 0.0:
            break
        Ed = tr.expo(d)
        gam = _argmin_line(tr, E, Ed, wts[k], float((lin0 * d).sum()))
        if gam <= 0.0:
            break
        x = x + gam * d
        E = E + gam * Ed
        ks = np.round(s, 11).tobytes()
        if ks in keys:
            wts[keys[ks]] += gam
        else:
            keys[ks] = len(atoms)
            atoms.append(s.copy())
            wts.append(gam)
        wts[k] -= gam
        if wts[k] <= 1e-15:
            atoms.pop(k)
            wts.pop(k)
            keys = {np.round(a, 11).tobytes(): i for i, a in enumerate(atoms)}
        if it % 100 == 0:                       # remove accumulated round-off
            ws = np.array(wts)
            ws = ws / ws.sum()
            wts = list(ws)
            x = np.tensordot(ws, np.stack(atoms), axes=1)
            E = tr.expo(x)
    o = tr.fval(x)[0]
    obj = o + float((lin0 * x).sum())
    return dict(x=x, obj=obj, lb=min(lb, obj), iters=it, time=time.time() - t0)


def _solve_pfw(self, tol=None, max_iter=None, tmax=None, x0=None):
    """Drop-in replacement of DETree.solve (same return value)."""
    from asw_de import DE
    tol = DE["tol"] if tol is None else tol
    r = pfw(self, None, tol_rel=tol, max_iter=max_iter or 200000,
            tmax=DE["tmax"] if tmax is None else tmax)
    tot = float(self.total.sum())
    val, ub = tot - r["obj"], tot - r["lb"]
    return dict(value=val, bound=max(ub, val), gap=(ub - val) / max(val, 1e-12),
                x=r["x"], iters=r["iters"], time=r["time"])


DETree.solve_fw = DETree.solve          # the Frank-Wolfe of phase 2b
DETree.solve = _solve_pfw               # used by every check of this folder


def fw_min_linear(tr, lin, tol_abs=1e-9, max_iter=200000, tmax=30.0):
    """min of sum W f(x) + <lin, x>; returns (value, certified lower bound)."""
    r = pfw(tr, lin, tol_abs=tol_abs, max_iter=max_iter, tmax=tmax)
    return r["obj"], r["lb"]


def grad_multiplier_bound(inst, X, tol_abs=1e-9):
    """Gradient-multiplier bound U_grad and the scenario-wise value Lam'.

    lambda_t(y) = sum_e (pi_e(y) - pi_e(y_{1:t-1})) grad_t P_e(X)
    U_grad = E max_x { F(Y,x) - sum_t <lambda_t(Y), x_t - X_t> }  >= V_A.
    Returns dict(value=..., bound=..., lam_prime=...): `bound` uses the dual
    bounds of the inner problems and is a certified upper bound on V_A.
    """
    Gf = regime_gradients(inst, X)                 # grad f_e, (m, T, J, n)
    sigp = inst.sig_periods
    val = ub = lam_p = 0.0
    Xt = np.transpose(X, (1, 0, 2))                # (T, J, n)
    for ys, lik in signal_leaves(inst, sigp):
        py = float((inst.prior * lik).sum())
        if py <= 0:
            continue
        post = inst.prior * lik / py
        lin = np.zeros((inst.T, inst.J, inst.n))   # multiplier term, min form
        ghat = np.zeros((inst.T, inst.J, inst.n))  # belief-consistent grad f
        for t in range(1, inst.T + 1):
            seen = {tt: y for tt, y in zip(sigp, ys) if tt <= t - 1}
            pt = posterior(inst, seen)
            # lambda_t = -sum_e (post_e - pt_e) grad_t f_e ; min form adds +<lambda, x>
            lin[t - 1] = -np.tensordot(post - pt, Gf[:, t - 1], axes=1)
            ghat[t - 1] = np.tensordot(pt, Gf[:, t - 1], axes=1)
        tr = ol_tree(inst, post)
        v, lb = fw_min_linear(tr, lin, tol_abs=tol_abs)
        shift = float((lin * Xt).sum())
        val += py * (1.0 - (v - shift))
        ub += py * (1.0 - (lb - shift))
        s = tr.lmo(ghat)
        lam_p += py * float(-(ghat * (s - Xt)).sum())
    return dict(value=val, bound=ub, lam_prime=lam_p)


# ----------------------------------------------------------------------------
# tiny random instances
# ----------------------------------------------------------------------------
def path_adj(n, free=False):
    if free:
        return [tuple(range(n)) for _ in range(n)]
    return [tuple(sorted({c, max(c - 1, 0), min(c + 1, n - 1)})) for c in range(n)]


def rand_markov(rng, n, stay=0.5):
    M = np.zeros((n, n))
    for c in range(n):
        nb = sorted({max(c - 1, 0), min(c + 1, n - 1)} - {c})
        w = rng.dirichlet(np.ones(len(nb)))
        M[c, c] = stay
        for k, c2 in enumerate(nb):
            M[c, c2] += (1 - stay) * w[k]
    return M


def rand_signals(rng, m, T, n_epochs=None, ny=None):
    k = int(rng.integers(1, min(3, T))) if n_epochs is None else n_epochs
    eps = sorted(rng.choice(np.arange(1, T), size=min(k, T - 1), replace=False))
    sig = {}
    for t in eps:
        q = int(rng.integers(2, 4)) if ny is None else ny
        sig[int(t)] = rng.dirichlet(np.ones(q), size=m)
    return sig


def rand_instance(rng, kind="random", n=None, T=None, J=None, m=None,
                  free=None, n_epochs=None, lo=0.05, hi=0.9):
    """kind: 'random' (unstructured), 'which' (alpha = a_e(j) beta(j,t,c)),
    'where' (alpha = beta(j,t,c) m_e(c)), 'when' (alpha = a_e(j,t) beta(j,t,c))."""
    n = int(rng.integers(3, 7)) if n is None else n
    T = int(rng.integers(3, 5)) if T is None else T
    J = int(rng.integers(1, 3)) if J is None else J
    m = int(rng.integers(2, 4)) if m is None else m
    free = bool(rng.integers(0, 2)) if free is None else free
    adj = [path_adj(n, free) for _ in range(J)]
    p0 = rng.dirichlet(np.ones(n))
    M = rand_markov(rng, n, stay=float(rng.uniform(0.3, 1.0)))
    prior = rng.dirichlet(2 * np.ones(m))
    if kind == "random":
        g = rng.uniform(lo, hi, size=(m, J, T, n))
    else:
        beta = rng.uniform(0.1, 1.2, size=(J, T, n))
        if kind == "which":
            a = rng.uniform(0.3, 1.5, size=(m, J))[:, :, None, None]
            al = a * beta[None]
        elif kind == "when":
            a = rng.uniform(0.3, 1.5, size=(m, J, T))[:, :, :, None]
            al = a * beta[None]
        elif kind == "where":
            mm = rng.uniform(0.3, 1.5, size=(m, n))[:, None, None, :]
            al = mm * beta[None]
        else:
            raise ValueError(kind)
        g = 1.0 - np.exp(-al)
    sig = rand_signals(rng, m, T, n_epochs)
    starts = tuple(int(rng.integers(0, n)) for _ in range(J))
    meta = dict(kind=kind, free=free)
    if kind == "which":
        meta.update(a=a[:, :, 0, 0], beta=beta)
    inst = Instance(f"{kind}_n{n}_T{T}_J{J}_m{m}", n, adj, T, starts, p0, M,
                    prior, g, sig, meta=meta)
    errs = inst.validate()
    assert not errs, errs
    return inst


# ----------------------------------------------------------------------------
# look-ahead with the best single future epoch (LA-max) and small helpers
# ----------------------------------------------------------------------------
def make_la_max(pl):
    """Planner: at epoch s solve, for every future signal epoch s', the
    two-stage program that branches at s' on the signals of (s, s'], and
    follow the first block of the program with the largest value."""
    from asw_de import _state, _Q0_de
    inst = pl.inst

    def planner(s, X, ys):
        fut = [t for t in inst.sig_periods if t > s]
        if not fut:
            return pl.open_loop(s, X, ys, tag="LAmax0")
        post = posterior(inst, ys)
        best, plan = -np.inf, None
        for s2 in fut:
            tree = DETree(inst, s, _state(inst, X), _Q0_de(inst, X, post), post,
                          [s, s2, inst.T], [t for t in fut if t <= s2])
            r = pl._run(tree, "LAmax")
            if r["value"] > best + 1e-12:
                best, plan = r["value"], tree.leaf_plan(r["x"], 0)
        return plan

    return planner


def plan_to_effort(inst, plan):
    """Integer plan (tuple of joint actions) as a DE effort array (J, T, n)."""
    X = np.zeros((inst.J, inst.T, inst.n))
    for t, a in enumerate(plan):
        for j, c in enumerate(a):
            X[j, t, c] = 1.0
    return X


def max_gap(pl):
    """Largest absolute gap (bound - value) among the planner's solves."""
    return max([st["bound"] - st["value"] for st in pl.stats], default=0.0)


# ----------------------------------------------------------------------------
# gradient multipliers built from an adapted policy (leaf plans)
# ----------------------------------------------------------------------------
def policy_leaf_plans(inst, planner):
    """Plans (J, T, n) followed along every signal history by the policy that
    re-plans with `planner` at 0 and at every signal epoch."""
    sched = [0] + inst.sig_periods
    out = {}

    def rec(i, X, ys):
        s = sched[i]
        s2 = sched[i + 1] if i + 1 < len(sched) else inst.T
        cont = planner(s, X, dict(ys))
        X2 = np.concatenate([X, cont[:, : s2 - s, :]], axis=1)
        if s2 >= inst.T:
            out[tuple(ys[t] for t in inst.sig_periods)] = X2
            return
        for y in range(inst.sig[s2].shape[1]):
            ys2 = dict(ys)
            ys2[s2] = y
            if float((inst.prior * np.prod([inst.sig[t][:, v] for t, v in ys2.items()], axis=0)).sum()) > 0:
                rec(i + 1, X2, ys2)

    rec(0, np.zeros((inst.J, 0, inst.n)), {})
    return out


def tree_leaf_plans(tr, x):
    return {leaf: tr.leaf_plan(x, li) for li, leaf in enumerate(tr.leaves)}


def grad_multiplier_bound_policy(inst, plans, tol_abs=1e-9, tmax=30.0):
    """Multiplier bound with lambda_t(y) = grad_t F(y, x(y)) - E[grad_t F(Y, x(Y)) | Y_{1:t-1}]
    for the adapted policy given by its leaf plans.  Returns dict(value, bound, policy):
    `bound` is a certified upper bound on V_A, `policy` the value of the policy itself."""
    sigp = inst.sig_periods
    info = []
    for ys, lik in signal_leaves(inst, sigp):
        py = float((inst.prior * lik).sum())
        if py <= 0:
            continue
        post = inst.prior * lik / py
        tr = ol_tree(inst, post)
        X = plans[tuple(ys)]
        obj, G = tr.fgrad(embed(tr, X))                 # grad of sum_e post_e f_e, (T, J, n)
        info.append((ys, py, post, tr, G, 1.0 - obj))
    val = ub = pol = 0.0
    for ys, py, post, tr, G, fy in info:
        lin = np.zeros_like(G)
        for t in range(1, inst.T + 1):
            pref = tuple(y for tt, y in zip(sigp, ys) if tt <= t - 1)
            num, den = np.zeros_like(G[0]), 0.0
            for ys2, py2, _, _, G2, _ in info:
                if tuple(y for tt, y in zip(sigp, ys2) if tt <= t - 1) == pref:
                    num += py2 * G2[t - 1]
                    den += py2
            lin[t - 1] = num / den - G[t - 1]
        v, lb = fw_min_linear(tr, lin, tol_abs=tol_abs, tmax=tmax)
        val += py * (1.0 - v)
        ub += py * (1.0 - lb)
        pol += py * fy
    return dict(value=val, bound=ub, policy=pol)


# ----------------------------------------------------------------------------
# linear optimal penalty: gradient part + value functions of the linear
# routing problem on the tree (Proposition "A linear penalty" of the paper)
# ----------------------------------------------------------------------------
def tree_dp(tr, G):
    """Dynamic program of the linear problem min <G, z> on the tree.

    child[nu, j, c]  : optimal cost of searcher j after node nu when it is in
                       cell c at nu (sum over the children of nu);
    through[nu, j, c]: optimal cost of the subtree rooted at nu (node nu
                       included) when the searcher is in cell c at the parent.
    """
    inst, H, n = tr.inst, tr.H, tr.inst.n
    child = np.zeros((tr.N, inst.J, n))
    through = np.zeros((tr.N, inst.J, n))
    for j in range(inst.J):
        A = tr.A[j]
        valid = A >= 0
        Ac = np.where(valid, A, 0)
        cj = child[:, j, :]
        for h in range(H - 1, -1, -1):
            ids = tr.ids_at[h]
            cur = G[ids, j, :] + cj[ids]
            prev = np.where(valid[None], cur[:, Ac], np.inf).min(-1)
            through[ids, j, :] = prev
            if h > 0:
                np.add.at(cj, tr.parent[ids], prev)
    return child, through


def plans_to_tree(tr, plans):
    x = np.zeros((tr.N, tr.inst.J, tr.inst.n))
    for li, leaf in enumerate(tr.leaves):
        x[tr.idx[li]] = np.transpose(plans[leaf], (1, 0, 2))
    return x


def full_penalty_bound(inst, plans, tol_abs=1e-9, tmax=30.0, routing=True):
    """Upper bound on V_A from the linear penalty built at the adapted policy
    `plans` (leaf plans).  Returns dict(value, bound, policy, gap): `bound` is
    certified, `policy` is the value of the policy and `gap` its Frank-Wolfe
    gap on the tree, so that V_A <= bound <= policy + gap (up to solver
    tolerance).  routing=False keeps the gradient part only."""
    tr = adaptive_tree(inst)
    x = plans_to_tree(tr, plans)
    obj, G = tr.fgrad(x)
    s = tr.lmo(G)
    gap = float(-(G * (s - x)).sum())
    child, through = tree_dp(tr, G)
    pnode = np.zeros(tr.N)
    for li in range(len(tr.leaves)):
        pnode[tr.idx[li]] += tr.W[li].sum()
    val = ub = 0.0
    T = inst.T
    for li, leaf in enumerate(tr.leaves):
        py = float(tr.W[li].sum())
        trl = ol_tree(inst, tr.W[li] / py)
        _, Gl = trl.fgrad(embed(trl, plans[leaf]))
        lin = np.zeros((T, inst.J, inst.n))
        for h in range(T):
            nu = tr.idx[li, h]
            lin[h] = G[nu] / pnode[nu] - Gl[h]
            if routing and h < T - 1:
                nu2 = tr.idx[li, h + 1]
                lin[h] += child[nu] / pnode[nu] - through[nu2] / pnode[nu2]
        v, lb = fw_min_linear(trl, lin, tol_abs=tol_abs, tmax=tmax)
        val += py * (1.0 - v)
        ub += py * (1.0 - lb)
    return dict(value=val, bound=ub, policy=1.0 - obj, gap=gap)


def where_instance(rng, lam, q, tau, n=5, T=4, J=1, free=False):
    """Two equally likely regimes with spatial multipliers 1 +- lam * sigma(c),
    sigma = +-1, and one binary signal of accuracy q after period tau."""
    adj = [path_adj(n, free) for _ in range(J)]
    sigma = np.where(np.arange(n) < n / 2, 1.0, -1.0)
    beta = rng.uniform(0.1, 1.2, size=(J, T, n))
    al = np.stack([beta * (1 + lam * sigma), beta * (1 - lam * sigma)])
    inst = Instance(f"where2_n{n}_T{T}_J{J}_lam{lam}_q{q}_tau{tau}", n, adj, T,
                    tuple(int(rng.integers(0, n)) for _ in range(J)),
                    rng.dirichlet(np.ones(n)), rand_markov(rng, n, float(rng.uniform(0.3, 1.0))),
                    [0.5, 0.5], 1.0 - np.exp(-al), {tau: confusion(2, q)},
                    meta=dict(kind="where2", free=free, sigma=sigma, beta=beta, lam=lam))
    assert not inst.validate()
    return inst


def exposure_moments(inst, tr, x):
    """E Z, E Z^2 and E exp(-Z) of the exposure Z = Z_e(z(y), omega) of a tree
    plan x under the joint law of (signal leaf, regime, target path), by a
    forward recursion on the target's cell that carries the mass and the first
    two moments of the exposure collected so far.  Full-horizon trees only."""
    assert tr.t0 == 0 and tr.mm == inst.m
    al = alpha_of(inst.g)                                     # (m, J, T, n)
    m1 = m2 = lap = 0.0
    for li in range(len(tr.leaves)):
        X = tr.leaf_plan(x, li)                               # (J, T, n)
        for e in range(inst.m):
            w = tr.W[li, e]
            if w <= 0:
                continue
            A = np.einsum("jtc,jtc->tc", al[e], X)
            u0, u1, u2 = inst.p0.copy(), np.zeros(inst.n), np.zeros(inst.n)
            v = inst.p0.copy()
            for t in range(inst.T):
                u2 = u2 + 2 * A[t] * u1 + A[t] ** 2 * u0
                u1 = u1 + A[t] * u0
                v = v * np.exp(-A[t])
                if t < inst.T - 1:
                    u0, u1, u2, v = u0 @ inst.M, u1 @ inst.M, u2 @ inst.M, v @ inst.M
            m1 += w * u1.sum()
            m2 += w * u2.sum()
            lap += w * v.sum()
    return float(m1), float(m2), float(lap)


def max_exposure_plan(tr, inst):
    """A vertex of maximal expected exposure on the tree, and its value W(S)."""
    _, G0 = tr.fgrad(np.zeros((tr.N, inst.J, inst.n)))
    s = tr.lmo(G0)
    return s, float(-(G0 * s).sum())


def exposure_moments_by_regime(inst, X):
    """Per regime e: E_nu Z_e, E_nu Z_e^2 and E_nu exp(-Z_e) of the fixed plan
    X (J, T, n); arrays of length m (same forward recursion as above)."""
    al = alpha_of(inst.g)
    out = np.zeros((3, inst.m))
    for e in range(inst.m):
        A = np.einsum("jtc,jtc->tc", al[e], X)
        u0, u1, u2 = inst.p0.copy(), np.zeros(inst.n), np.zeros(inst.n)
        v = inst.p0.copy()
        for t in range(inst.T):
            u2 = u2 + 2 * A[t] * u1 + A[t] ** 2 * u0
            u1 = u1 + A[t] * u0
            v = v * np.exp(-A[t])
            if t < inst.T - 1:
                u0, u1, u2, v = u0 @ inst.M, u1 @ inst.M, u2 @ inst.M, v @ inst.M
        out[:, e] = u1.sum(), u2.sum(), v.sum()
    return out[0], out[1], out[2]


def fluid_solve(inst, tr, tol=1e-7, max_iter=20000):
    """Frank-Wolfe on the fluid problem over the tree tr,

        V^F = max_z sum_{leaf, e} W[leaf, e] (1 - exp(-<l_e, z(leaf)>)),

    l_e(j, t, c) = alpha_e(j, t, c) p_t(c) being the expected exposure per unit
    of effort.  Returns dict(value, gap, x, U, half_var): a feasible value, the
    Frank-Wolfe gap (value + gap is a certified upper bound on V^F), the plan,
    the expected exposures U (leaves, m), and (1/2) sum W Var_nu(Z_e(leaf plan)).
    Full-horizon trees only."""
    assert tr.t0 == 0 and tr.mm == inst.m
    al = alpha_of(inst.g)                                     # (m, J, T, n)
    marg = np.zeros((inst.T, inst.n))
    u = inst.p0.copy()
    for t in range(inst.T):
        marg[t] = u
        u = u @ inst.M
    ell = al * marg[None, None]
    L = len(tr.leaves)

    def expo(x):
        return np.einsum("ejhc,lhjc->le", ell, x[tr.idx])

    def grad(U):
        Gl = np.einsum("le,ejhc->lhjc", tr.W * np.exp(-U), ell)
        G = np.zeros((tr.N, inst.J, inst.n))
        np.add.at(G, tr.flat_idx, Gl.reshape(L * tr.H, inst.J, inst.n))
        return G

    x = max_exposure_plan(tr, inst)[0].astype(float)
    gap, it = np.inf, 0
    for it in range(max_iter):
        U = expo(x)
        G = grad(U)
        sv = tr.lmo(-G)
        gap = float((G * (sv - x)).sum())
        if gap <= tol:
            break
        D = expo(sv) - U
        lo, hi = 0.0, 1.0
        if float((tr.W * D * np.exp(-(U + D))).sum()) >= 0:
            lo = 1.0
        else:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if float((tr.W * D * np.exp(-(U + mid * D))).sum()) > 0:
                    lo = mid
                else:
                    hi = mid
        x = x + lo * (sv - x)
    U = expo(x)
    hv = 0.0
    for li in range(L):
        m1, m2, _ = exposure_moments_by_regime(inst, tr.leaf_plan(x, li))
        assert np.abs(m1 - U[li]).max() <= 1e-9 * max(1.0, float(np.abs(U).max()))
        hv += float(tr.W[li] @ (m2 - m1 * m1)) / 2
    return dict(value=float((tr.W * (1.0 - np.exp(-U))).sum()), gap=max(gap, 0.0), x=x, U=U,
                half_var=hv, iters=it + 1)
