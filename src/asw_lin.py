"""asw_lin.py -- phase 2c additions to the divisible-effort (DE) engine.

* Linear quantities of the section "Where versus which" of the paper: W_OL, W_A,
  Gamma_A = W_A - W_OL, Delta_A(x), the moments of the exposure under each
  regime, the plan of maximal expected exposure x^E and the fluid problem.
* The linear penalty of the proposition "A linear penalty", whose inner
  problems are solved by pairwise Frank-Wolfe with a certified dual bound.
* Policies: the look-ahead with the best single future epoch (LA+) and
  Stewart's rolling heuristic (re-solve the problem of maximal expected
  exposure in every period, with the target law conditioned on no detection).
* The instance families of phase 2c.

The tree programs of phase 2c are solved by the Frank-Wolfe method of phase 2b
(asw_de.py); pairwise Frank-Wolfe is used only for the inner problems of the
linear penalty.
"""
import time

import numpy as np

from asw_core import Instance, signal_leaves, posterior, confusion, grid_adj, f1_instance
from asw_de import (DETree, point_masses, alpha_of, detect_de, _state, _Q0_de,
                    make_f2_sweep)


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


def fbar(inst, X, w=None):
    w = inst.prior if w is None else np.asarray(w, float)
    return float((w * detect_de(inst, X)).sum())


# ----------------------------------------------------------------------------
# linear quantities
# ----------------------------------------------------------------------------
def lam_at(inst, X, S=None):
    """Delta_A(X) (Delta(S, X) for a schedule S): the best adapted first-order
    improvement over the fixed plan X, max_z E<g_Y(X), z(Y) - X>."""
    tr = adaptive_tree(inst) if S is None else tree_of(inst, S)
    xt = embed(tr, X)
    _, G = tr.fgrad(xt)
    s = tr.lmo(G)
    return float(-(G * (s - xt)).sum())


def lin_values(inst, S=None):
    """W_OL and W_A (W(S)) of the linear routing problem with rewards
    alpha_e * p_t, the expected exposure per unit of effort."""
    out = []
    for tr in (ol_tree(inst), adaptive_tree(inst) if S is None else tree_of(inst, S)):
        z = np.zeros((tr.N, inst.J, inst.n))
        _, G = tr.fgrad(z)
        s = tr.lmo(G)
        out.append(float(-(G * s).sum()))
    return out[0], out[1]


def max_exposure_plan(tr, inst):
    """A vertex of maximal expected exposure on the tree, and its value."""
    _, G0 = tr.fgrad(np.zeros((tr.N, inst.J, inst.n)))
    s = tr.lmo(G0)
    return s, float(-(G0 * s).sum())


def exposure_moments_by_regime(inst, X):
    """Per regime e: E_nu Z_e, E_nu Z_e^2 and E_nu exp(-Z_e) of the fixed plan
    X (J, T, n), by a forward recursion on the target's cell; arrays (m,)."""
    al = alpha_of(inst.g)
    out = np.zeros((3, inst.m))
    for e in range(inst.m):
        Ae = np.einsum("jtc,jtc->tc", al[e], X)
        u0, u1, u2 = inst.p0.copy(), np.zeros(inst.n), np.zeros(inst.n)
        v = inst.p0.copy()
        for t in range(inst.T):
            u2 = u2 + 2 * Ae[t] * u1 + Ae[t] ** 2 * u0
            u1 = u1 + Ae[t] * u0
            v = v * np.exp(-Ae[t])
            if t < inst.T - 1:
                u0, u1, u2, v = u0 @ inst.M, u1 @ inst.M, u2 @ inst.M, v @ inst.M
        out[:, e] = u1.sum(), u2.sum(), v.sum()
    return out[0], out[1], out[2]


def regime_max_exposure(inst):
    """m_e = max over fixed plans of the expected exposure under regime e."""
    out = np.zeros(inst.m)
    for e in range(inst.m):
        one = np.zeros(inst.m)
        one[e] = 1.0
        out[e] = max_exposure_plan(ol_tree(inst, one), inst)[1]
    return out


def fluid_solve(inst, tr, tol=2e-6, max_iter=4000):
    """Frank-Wolfe on the fluid problem over the tree tr,

        V^F = max_z sum_{leaf, e} W[leaf, e] (1 - exp(-<l_e, z(leaf)>)),

    l_e(j, t, c) = alpha_e(j, t, c) p_t(c).  Returns dict(value, gap, x,
    half_var, iters): a feasible value and the Frank-Wolfe gap (value + gap is
    a certified upper bound on V^F).  Full-horizon trees only."""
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
        Dl = expo(sv) - U
        lo, hi = 0.0, 1.0
        if float((tr.W * Dl * np.exp(-(U + Dl))).sum()) >= 0:
            lo = 1.0
        else:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if float((tr.W * Dl * np.exp(-(U + mid * Dl))).sum()) > 0:
                    lo = mid
                else:
                    hi = mid
        x = x + lo * (sv - x)
    U = expo(x)
    hv = 0.0
    for li in range(L):
        m1, m2, _ = exposure_moments_by_regime(inst, tr.leaf_plan(x, li))
        hv += float(tr.W[li] @ (m2 - m1 * m1)) / 2
    return dict(value=float((tr.W * (1.0 - np.exp(-U))).sum()), gap=max(gap, 0.0), x=x,
                half_var=hv, iters=it + 1)


# ----------------------------------------------------------------------------
# pairwise Frank-Wolfe with a Newton line search (inner problems of the
# linear penalty); the certificate is the Frank-Wolfe dual bound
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
    t0 = time.time()
    shape = (tr.N, tr.inst.J, tr.inst.n)
    size = tr.N * tr.inst.J * tr.inst.n
    lin0 = np.zeros(shape) if lin is None else lin
    linf = lin0.ravel()
    tot = float(tr.total.sum())
    x = tr.lmo(tr.fgrad(np.zeros(shape))[1] + lin0)
    # active atoms: rows 0..na-1 of Am, weights wts, key -> row and row -> key
    cap = 256
    Am = np.empty((cap, size))
    wts = np.empty(cap)
    Am[0], wts[0], na = x.ravel(), 1.0, 1
    k0 = np.round(x, 11).tobytes()
    keys, rowkey = {k0: 0}, [k0]
    E = tr.expo(x)
    lb, it, obj = -np.inf, 0, np.inf
    for it in range(1, max_iter + 1):
        o, G = tr.fgrad_e(E)
        G = G + lin0
        Gf = G.ravel()
        obj = o + float(linf @ x.ravel())
        s = tr.lmo(G)
        gap = float(-(Gf @ (s - x).ravel()))
        lb = max(lb, obj - gap)
        target = tol_abs if tol_abs is not None else tol_rel * max(tot - obj, 1e-12)
        if obj - lb <= target or time.time() - t0 > tmax:
            break
        k = int(np.argmax(Am[:na] @ Gf))
        d = s - Am[k].reshape(shape)
        if float(Gf @ d.ravel()) >= 0.0:
            break
        Ed = tr.expo(d)
        gam = _argmin_line(tr, E, Ed, wts[k], float(linf @ d.ravel()))
        if gam <= 0.0:
            break
        x = x + gam * d
        E = E + gam * Ed
        ks = np.round(s, 11).tobytes()
        if ks in keys:
            wts[keys[ks]] += gam
        else:
            if na == cap:
                cap *= 2
                Am2, w2 = np.empty((cap, size)), np.empty(cap)
                Am2[:na], w2[:na] = Am[:na], wts[:na]
                Am, wts = Am2, w2
            Am[na], wts[na] = s.ravel(), gam
            keys[ks] = na
            rowkey.append(ks)
            na += 1
        wts[k] -= gam
        if wts[k] <= 1e-15:                     # drop atom k (swap with the last row)
            last = na - 1
            del keys[rowkey[k]]
            if k != last:
                Am[k], wts[k] = Am[last], wts[last]
                rowkey[k] = rowkey[last]
                keys[rowkey[k]] = k
            rowkey.pop()
            na -= 1
        if it % 100 == 0:                       # remove accumulated round-off
            wts[:na] = wts[:na] / wts[:na].sum()
            x = (wts[:na] @ Am[:na]).reshape(shape)
            E = tr.expo(x)
    o = tr.fval(x)[0]
    obj = o + float(linf @ x.ravel())
    return dict(x=x, obj=obj, lb=min(lb, obj), iters=it, time=time.time() - t0)


def fw_min_linear(tr, lin, tol_abs=1e-9, max_iter=200000, tmax=30.0):
    """min of sum W f(x) + <lin, x>; returns (value, certified lower bound, iters)."""
    r = pfw(tr, lin, tol_abs=tol_abs, max_iter=max_iter, tmax=tmax)
    return r["obj"], r["lb"], r["iters"]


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
        Aj = tr.A[j]
        valid = Aj >= 0
        Ac = np.where(valid, Aj, 0)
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


def full_penalty_bound(inst, plans, tol_abs=1e-6, tmax=300.0, routing=True):
    """Upper bound U(a) on V_A from the linear penalty built at the adapted
    plan a given by its leaf plans `plans`.  Returns dict(value, bound,
    policy, gap, max_inner_gap, inner_iters, time): `bound` is certified (dual
    bounds of the inner problems), `value` uses their incumbents, `policy` is
    Phi(a), the value of the plan, and `gap` its Frank-Wolfe gap on the tree,
    so that V_A <= U(a) <= Phi(a) + gap(a) and value <= U(a) <= bound."""
    t0 = time.time()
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
    worst, iters = 0.0, 0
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
        v, lb, it = fw_min_linear(trl, lin, tol_abs=tol_abs, tmax=tmax)
        val += py * (1.0 - v)
        ub += py * (1.0 - lb)
        worst = max(worst, v - lb)
        iters = max(iters, it)
    return dict(value=val, bound=ub, policy=1.0 - obj, gap=gap, max_inner_gap=worst,
                inner_iters=iters, leaves=len(tr.leaves), time=time.time() - t0)


# ----------------------------------------------------------------------------
# policies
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
            lik = np.prod([inst.sig[t][:, v] for t, v in ys2.items()], axis=0)
            if float((inst.prior * lik).sum()) > 0:
                rec(i + 1, X2, ys2)

    rec(0, np.zeros((inst.J, 0, inst.n)), {})
    return out


def make_la_max(pl):
    """LA+: at epoch s solve, for every future signal epoch s', the two-stage
    program that branches at s' on the signals of (s, s'], and follow the
    first block of the program with the largest value."""
    inst = pl.inst

    def planner(s, X, ys):
        fut = [t for t in inst.sig_periods if t > s]
        if not fut:
            return pl.open_loop(s, X, ys, tag="LAmax0")
        key = ("LAmax",) + pl._key(X, ys)
        if key in pl.cache:
            return pl.cache[key]
        post = posterior(inst, ys)
        best, plan = -np.inf, None
        for s2 in fut:
            tree = DETree(inst, s, _state(inst, X), _Q0_de(inst, X, post), post,
                          [s, s2, inst.T], [t for t in fut if t <= s2])
            r = pl._run(tree, "LAmax")
            if r["value"] > best + 1e-12:
                best, plan = r["value"], tree.leaf_plan(r["x"], 0)
        pl.cache[key] = plan
        return plan

    return planner


def make_stewart(pl):
    """Stewart's rolling heuristic: at period s solve the problem of maximal
    expected exposure of periods s+1..T, under the joint law of (regime,
    target cell) conditioned on the signals and on no detection so far, and
    return its plan (the caller executes one period and calls again)."""
    inst = pl.inst

    def planner(s, X, ys):
        key = ("STW",) + pl._key(X, ys)
        if key in pl.cache:
            return pl.cache[key]
        post = posterior(inst, ys)
        tree = DETree(inst, s, _state(inst, X), _Q0_de(inst, X, post), post,
                      [s, inst.T], [])
        v, _ = max_exposure_plan(tree, inst)
        plan = tree.leaf_plan(v, 0)
        pl.cache[key] = plan
        return plan

    return planner


def make_stewart_seq(pl):
    """Sequential version of Stewart's heuristic for several searchers: the
    searchers are planned one after another, searcher j maximizing its expected
    exposure under the target law conditioned on no detection so far and on the
    planned paths of searchers 0..j-1 (the linearization at the partial plan).
    With one searcher it is Stewart's heuristic; with several it avoids sending
    every searcher along the same route."""
    inst = pl.inst

    def planner(s, X, ys):
        key = ("STWS",) + pl._key(X, ys)
        if key in pl.cache:
            return pl.cache[key]
        post = posterior(inst, ys)
        tree = DETree(inst, s, _state(inst, X), _Q0_de(inst, X, post), post,
                      [s, inst.T], [])
        x = np.zeros((tree.N, inst.J, inst.n))
        for j in range(inst.J):
            _, G = tree.fgrad(x)
            x[:, j, :] = tree.lmo(G)[:, j, :]
        plan = tree.leaf_plan(x, 0)
        pl.cache[key] = plan
        return plan

    return planner


# ----------------------------------------------------------------------------
# instance families of phase 2c
# ----------------------------------------------------------------------------
def make_f2_rates(r, T, acc, variant, rho, epochs=None):
    """F2s with lam = 0 and the platform effect defined on the rates (S2):
    alpha_e(j, t, c) = a_e(j) beta_j(c), with a_e(j) = -ln(1 - g_e(j)) from
    the (rho-mixed) deep-water glimpse probabilities of the phase-2b sweep
    and beta_j(c) the shelf factor of the frigate (0.7 in the shelf columns,
    applied to the rate instead of the glimpse probability) and 1 otherwise.
    Then Gamma_A = 0 and the platform-effect corollary applies exactly."""
    inst = make_f2_sweep(r, T, acc, variant, rho, 0.0, epochs=epochs)
    from asw_core import ASW_DEFAULT
    shelf = (np.arange(inst.n) % r) >= r - ASW_DEFAULT["shelf_cols"]
    deep = int(np.where(~shelf)[0][0])
    a = alpha_of(inst.g[:, :, 0, deep])                      # (m, J)
    beta = np.ones((inst.J, inst.n))
    beta[0, shelf] = ASW_DEFAULT["shelf_factor"]
    al = a[:, :, None, None] * beta[None, :, None, :] * np.ones((1, 1, T, 1))
    inst.g = 1.0 - np.exp(-al)
    inst.name = "F2r_" + inst.name[4:].replace("_lam0.0", "")
    inst.meta.update(platform_rates=True, a=a.tolist())
    return inst


SLOW_DESIGNS = {"A5": {1: 0.6, 4: 1.0}, "A6": {1: 0.6, 3: 0.8, 5: 1.0}}


def f1_slow(r, kappa, label, seed, T=8, J=2, designs=None):
    """F1 with slow searchers (S3): every searcher moves to an adjacent cell
    (Chebyshev radius 1, as the slowest searcher of F1) and all start in the
    corner cell 0; signals of design `label` (A5: accuracy 0.6 after period 1
    and perfect after period 4; A6: 0.6 after 1, 0.8 after 3, perfect after 5)."""
    des = (designs or SLOW_DESIGNS)[label]
    base = f1_instance(r, kappa, dict(kind="epochs", epochs=[1], acc=1.0, label=label),
                       seed, T=T, J=J)
    adj = [grid_adj(r, r, 1, "chebyshev") for _ in range(J)]
    sig = {t: confusion(2, q) for t, q in des.items()}
    meta = dict(base.meta, family="F1slow", signals=label, decon=False, slow=True)
    return Instance(f"F1slow_r{r}_T{T}_J{J}_k{kappa}_{label}_s{seed}", base.n, adj, T,
                    tuple([0] * J), base.p0, base.M, base.prior, base.g, sig, meta=meta)


def make_f2_big(r, T, acc, epochs, double_at=None, rho=0.5, lam=0.25, variant=0):
    """Scale instances of S4: the phase-2b sweep (rho 0.5, lam 0.25, variant 0)
    with ternary signals at `epochs`; if double_at is given, two conditionally
    independent ternary signals arrive after that period (9 outcomes)."""
    inst = make_f2_sweep(r, T, acc, variant, rho, lam, epochs=epochs)
    if double_at is not None:
        q = inst.sig[double_at]
        inst.sig[double_at] = np.einsum("ea,eb->eab", q, q).reshape(inst.m, -1)
        inst.name += f"_x2at{double_at}"
    inst.name = "F2big_" + inst.name[4:]
    n_leaves = int(np.prod([inst.sig[t].shape[1] for t in inst.sig_periods]))
    inst.meta.update(double_at=double_at, leaves=n_leaves)
    return inst


# ----------------------------------------------------------------------------
# instance families of phase 2c, priority 2
# ----------------------------------------------------------------------------
def f1_scaled(r, kappa, epochs, acc, label, seed, c, T=8, J=2):
    """S5: F1 with every detection rate multiplied by c (g -> 1 - (1 - g)^c).
    W_OL and W_A scale by c, so Gamma_A / W_OL does not depend on c."""
    inst = f1_instance(r, kappa, dict(kind="epochs", epochs=list(epochs), acc=acc, label=label),
                       seed, T=T, J=J)
    if c != 1:                                  # c = 1 keeps the F1 instance exactly
        inst.g = 1.0 - (1.0 - inst.g) ** c
    inst.name = f"F1c{c}_" + inst.name[3:]
    inst.meta.update(family="F1c", c=c)
    return inst


def f1_platform(r, kappa, seed, T=5, J=2, decon=True, sig_t=2):
    """S7: pure platform effect on the rates, for the integer model.  Grid,
    target, motion, searchers and start cells of F1 (spatially uniform base
    rates alpha(j) = -ln(1 - 0.6 (1, 0.8, 0.9)_j)); two regimes with prior
    1/2: regime 0 divides the rate of searcher 1 by kappa, regime 1 divides
    the rate of searcher 0 by kappa; searcher 2 (if J = 3) is the same in
    both.  A perfect signal arrives after period sig_t.  Without
    deconfliction the per-searcher feasible sets are a product and
    the platform-effect corollary applies; deconfliction couples the searchers."""
    base = f1_instance(r, 1, dict(kind="epochs", epochs=[sig_t], acc=1.0, label="P"),
                       seed, T=T, J=J)
    a = alpha_of(base.g[0, :, 0, 0])                          # (J,)
    fav = np.ones((2, J))
    fav[0, 1] = 1.0 / kappa
    fav[1, 0] = 1.0 / kappa
    al = fav[:, :, None, None] * a[None, :, None, None] * np.ones((1, 1, T, base.n))
    name = f"F1p_r{r}_T{T}_J{J}_k{kappa}_s{seed}_{'dc' if decon else 'nd'}"
    meta = dict(base.meta, family="F1p", kappa=kappa, decon=decon, platform=True)
    return Instance(name, base.n, base.adj, T, base.starts, base.p0, base.M, base.prior,
                    1.0 - np.exp(-al), base.sig, meta=meta)
