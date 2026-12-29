"""asw_core.py -- engine of the ASW replanning pilot (phase 2a).

Model (see the section "Model" of the paper): cells 0..n-1, periods 1..T, searchers j=0..J-1 with
one-period reachability lists adj[j][c] (staying included when allowed), a
Markov target (p0, M) independent of the acoustic regime e in 0..m-1, glimpse
probabilities g[e, j, t-1, c], and exogenous, conditionally independent
signals: sig[t] is an (m x ny) matrix q_t(y | e), received after period t.

All optimization problems are mixed-integer linear programs built on the
exact linearization of the undetected-mass recursion (one Q system per
regime and scenario leaf), with deconfliction (at most one searcher per cell
and period).  Policies are evaluated exactly by enumerating the signal tree.
"""
import itertools
import math
import time

import numpy as np
import scipy.sparse as sp

INF = float("inf")


# ----------------------------------------------------------------------------
# instance
# ----------------------------------------------------------------------------
class Instance:
    def __init__(self, name, n, adj, T, starts, p0, M, prior, g, sig,
                 meta=None):
        self.name, self.n, self.adj, self.T = name, n, adj, T
        self.starts = tuple(starts)
        self.J = len(self.starts)
        self.p0 = np.asarray(p0, float)
        self.M = np.asarray(M, float)
        self.prior = np.asarray(prior, float)
        self.m = len(self.prior)
        self.g = np.asarray(g, float)            # (m, J, T, n)
        self.sig = {int(t): np.asarray(q, float) for t, q in sig.items()}
        self.meta = meta or {}
        self.decon = bool(self.meta.get("decon", False))
        assert self.g.shape == (self.m, self.J, T, n), self.g.shape

    @property
    def sig_periods(self):
        return sorted(t for t in self.sig if 1 <= t <= self.T - 1)

    def validate(self):
        errs = []
        if abs(self.p0.sum() - 1) > 1e-9:
            errs.append("p0 does not sum to one")
        if np.abs(self.M.sum(1) - 1).max() > 1e-9:
            errs.append("M rows do not sum to one")
        if abs(self.prior.sum() - 1) > 1e-9 or (self.prior <= 0).any():
            errs.append("prior invalid")
        if (self.g < 0).any() or (self.g >= 1).any():
            errs.append("glimpse probabilities must lie in [0,1)")
        for t, q in self.sig.items():
            if q.shape[0] != self.m or np.abs(q.sum(1) - 1).max() > 1e-9:
                errs.append(f"signal kernel at t={t} invalid")
        for j in range(self.J):
            if len(self.adj[j]) != self.n:
                errs.append(f"adjacency of searcher {j} has wrong length")
        return errs

    def summary(self):
        return (f"{self.name}: n={self.n} T={self.T} J={self.J} m={self.m} "
                f"signals at {self.sig_periods}")


# ----------------------------------------------------------------------------
# exact evaluation of plans
# ----------------------------------------------------------------------------
def undetected_after(inst, prefix, e, u0=None):
    """Undetected mass vector at the start of period len(prefix)+1 under e."""
    u = inst.p0.copy() if u0 is None else u0.copy()
    for k, a in enumerate(prefix):
        fail = np.ones(inst.n)
        for j, c in enumerate(a):
            fail[c] *= 1.0 - inst.g[e, j, k, c]
        u = (u * fail) @ inst.M
    return u


def plan_dP(inst, plan, e):
    """First-detection probabilities per period of a full plan under e."""
    u = inst.p0.copy()
    out = np.zeros(inst.T)
    for k, a in enumerate(plan):
        fail = np.ones(inst.n)
        for j, c in enumerate(a):
            fail[c] *= 1.0 - inst.g[e, j, k, c]
        out[k] = (u * (1 - fail)).sum()
        u = (u * fail) @ inst.M
    return out


def plan_P(inst, plan):
    return np.array([plan_dP(inst, plan, e).sum() for e in range(inst.m)])


def signal_leaves(inst, periods):
    """All signal histories on `periods`, with likelihood vectors (m,)."""
    sizes = [inst.sig[t].shape[1] for t in periods]
    out = []
    for ys in itertools.product(*[range(s) for s in sizes]):
        lik = np.ones(inst.m)
        for t, y in zip(periods, ys):
            lik = lik * inst.sig[t][:, y]
        out.append((ys, lik))
    return out


# ----------------------------------------------------------------------------
# MILP builder on a scenario tree
# ----------------------------------------------------------------------------
class _Reg:
    def __init__(self):
        self.idx, self.lb, self.ub, self.int = {}, [], [], []

    def add(self, key, lb, ub, integer):
        self.idx[key] = len(self.lb)
        self.lb.append(lb)
        self.ub.append(ub)
        self.int.append(1 if integer else 0)
        return self.idx[key]


def reach_sets(inst, t0, pos0):
    """reach[j][t] = cells searcher j can occupy in period t (t0 < t <= T)."""
    reach = []
    for j in range(inst.J):
        r = {}
        cur = set(inst.adj[j][pos0[j]])
        for t in range(t0 + 1, inst.T + 1):
            r[t] = sorted(cur)
            nxt = set()
            for c in cur:
                nxt.update(inst.adj[j][c])
            cur = nxt
        reach.append(r)
    return reach


def build_tree_milp(inst, t0, pos0, Q0, w, stages, sig_periods, gmat=None,
                    wt=None):
    """Mixed-integer linear program on a scenario tree.

    t0         periods 1..t0 are already executed; decisions for t0+1..T
    pos0       searcher positions in period t0 (start cells if t0 == 0)
    Q0         array (mm, n): undetected mass at the start of period t0+1
    w          array (mm,): base weight of each regime row
    stages     [t0, s1, ..., T]: decision epochs; a stage-k block covers
               periods stages[k]+1..stages[k+1]
    sig_periods signal periods (t0 < t <= stages[-2]) on which the tree
               branches; leaf weights are w[e] * prod_t q_t(y_t | e)
    gmat       glimpse array (mm, J, T, n); default inst.g
    wt         optional (mm, T) time weights for a single-leaf problem
    Returns a dict with the matrices and the bookkeeping needed to read
    the solution.
    """
    g = inst.g if gmat is None else gmat
    mm = Q0.shape[0]
    T, n, J, M = inst.T, inst.n, inst.J, inst.M
    stages = list(stages)
    K = len(stages) - 1
    assert stages[0] == t0 and stages[-1] == T
    sig_periods = [t for t in sig_periods if t0 < t <= stages[-2]]
    sizes = [inst.sig[t].shape[1] for t in sig_periods]
    leaves = list(itertools.product(*[range(s) for s in sizes])) or [()]

    def stage_of(t):
        for k in range(K):
            if stages[k] < t <= stages[k + 1]:
                return k
        raise ValueError(t)

    def node_of(leaf, k):          # signals received up to epoch stages[k]
        return tuple(y for tt, y in zip(sig_periods, leaf) if tt <= stages[k])

    reach = reach_sets(inst, t0, pos0)
    reg = _Reg()
    nodes = [sorted({node_of(l, k) for l in leaves}) for k in range(K)]
    # X variables
    for k in range(K):
        for nd in nodes[k]:
            for j in range(J):
                for t in range(stages[k] + 1, stages[k + 1] + 1):
                    for c in reach[j][t]:
                        reg.add(("X", k, nd, j, t, c), 0.0, 1.0, True)

    def X(nd_leaf, j, t, c):
        k = stage_of(t)
        return reg.idx[("X", k, node_of(nd_leaf, k), j, t, c)]

    # propagation bound pbar_e(t)
    pbar = np.zeros((mm, T + 2, n))
    for e in range(mm):
        u = Q0[e].copy()
        for t in range(t0 + 1, T + 1):
            pbar[e, t] = u
            u = u @ M

    rows_le, cols_le, vals_le, rhs_le = [], [], [], []
    rows_eq, cols_eq, vals_eq, rhs_eq = [], [], [], []
    lower_rows = []

    def add_le(coefs, rhs):
        r = len(rhs_le)
        for col, v in coefs:
            rows_le.append(r); cols_le.append(col); vals_le.append(v)
        rhs_le.append(rhs)

    def add_eq(coefs, rhs):
        r = len(rhs_eq)
        for col, v in coefs:
            rows_eq.append(r); cols_eq.append(col); vals_eq.append(v)
        rhs_eq.append(rhs)

    # routing constraints per node
    for k in range(K):
        for nd in nodes[k]:
            rep = next(l for l in leaves if node_of(l, k) == nd)
            for j in range(J):
                for t in range(stages[k] + 1, stages[k + 1] + 1):
                    add_eq([(X(rep, j, t, c), 1.0) for c in reach[j][t]], 1.0)
                    if t > t0 + 1:
                        prev = reach[j][t - 1]
                        for c2 in reach[j][t]:
                            coefs = [(X(rep, j, t, c2), 1.0)]
                            for c in prev:
                                if c2 in inst.adj[j][c]:
                                    coefs.append((X(rep, j, t - 1, c), -1.0))
                            add_le(coefs, 0.0)
            if J > 1:                       # deconfliction
                for t in range(stages[k] + 1, stages[k + 1] + 1):
                    cnt = {}
                    for j in range(J):
                        for c in reach[j][t]:
                            cnt.setdefault(c, []).append(j)
                    for c, js in cnt.items():
                        if len(js) > 1:
                            add_le([(X(rep, j, t, c), 1.0) for j in js], 1.0)

    # detection system per leaf and regime row
    obj = {}
    leaf_w = []
    for leaf in leaves:
        lik = np.ones(mm)
        if mm == inst.m:
            for tt, y in zip(sig_periods, leaf):
                lik = lik * inst.sig[tt][:, y]
        leaf_w.append(w * lik)
    for li, leaf in enumerate(leaves):
        for e in range(mm):
            if leaf_w[li][e] <= 0 and wt is None:
                continue
            # Q variables for t >= t0+2 (period t0+1 is the constant Q0)
            Qcol = {}
            for t in range(t0 + 2, T + 1):
                for c in range(n):
                    if pbar[e, t, c] > 0:
                        Qcol[(t, c)] = reg.add(("Q", li, e, t, c), 0.0,
                                               pbar[e, t, c], False)
            Rcol = {}
            for t in range(t0 + 1, T + 1):
                for j in range(J):
                    for c in reach[j][t]:
                        gg = g[e, j, t - 1, c]
                        pb = pbar[e, t, c]
                        if gg <= 0 or pb <= 0:
                            continue
                        col = reg.add(("R", li, e, j, t, c), 0.0, gg * pb,
                                      False)
                        Rcol[(j, t, c)] = col
                        xc = X(leaf, j, t, c)
                        if t == t0 + 1:          # Q is the constant Q0
                            q0 = Q0[e, c]
                            # R <= g q0 (bound), R <= g pb X, R >= g q0 X
                            add_le([(col, 1.0), (xc, -gg * q0)], 0.0)
                            add_le([(col, -1.0), (xc, gg * q0)], 0.0)
                        else:
                            qc = Qcol[(t, c)]
                            add_le([(col, 1.0), (qc, -gg)], 0.0)
                            add_le([(col, 1.0), (xc, -gg * pb)], 0.0)
                            lower_rows.append(len(rhs_le))
                            add_le([(col, -1.0), (qc, gg), (xc, gg * pb)],
                                   gg * pb)
                        wgt = (wt[e, t - 1] if wt is not None
                               else leaf_w[li][e])
                        obj[col] = obj.get(col, 0.0) - wgt
            # dynamics Q(t+1, c2) = sum_c M[c, c2] (Q(t, c) - sum_j R(j, t, c))
            for t in range(t0 + 1, T):
                for c2 in range(n):
                    if (t + 1, c2) not in Qcol:
                        continue
                    coefs = [(Qcol[(t + 1, c2)], 1.0)]
                    rhs = 0.0
                    for c in np.nonzero(M[:, c2])[0]:
                        mc = M[c, c2]
                        if t == t0 + 1:
                            rhs += mc * Q0[e, c]
                        elif (t, c) in Qcol:
                            coefs.append((Qcol[(t, c)], -mc))
                        for j in range(J):
                            if (j, t, c) in Rcol:
                                coefs.append((Rcol[(j, t, c)], mc))
                    add_eq(coefs, rhs)
    nv = len(reg.lb)
    cvec = np.zeros(nv)
    for col, v in obj.items():
        cvec[col] = v
    A_le = sp.csr_matrix((vals_le, (rows_le, cols_le)), shape=(len(rhs_le), nv))
    A_eq = sp.csr_matrix((vals_eq, (rows_eq, cols_eq)), shape=(len(rhs_eq), nv))
    return dict(c=cvec, A_le=A_le, b_le=np.array(rhs_le), A_eq=A_eq,
                b_eq=np.array(rhs_eq), lb=np.array(reg.lb),
                ub=np.array(reg.ub), integ=np.array(reg.int), reg=reg,
                leaves=leaves, sig_periods=sig_periods, stages=stages,
                reach=reach, t0=t0, leaf_w=leaf_w, nodes=nodes,
                node_of=node_of, stage_of=stage_of,
                lower_rows=np.array(lower_rows, dtype=int))


# ----------------------------------------------------------------------------
# solvers
# ----------------------------------------------------------------------------
SOLVER = {"name": "highs", "threads": 0}
_GP = {"ok": None}


def _gurobi():
    if _GP["ok"] is None:
        try:
            import gurobipy as gp
            gp.setParam("OutputFlag", 0)
            _GP["gp"] = gp
            _GP["ok"] = True
        except Exception:           # noqa: BLE001
            _GP["ok"] = False
    return _GP["gp"] if _GP["ok"] else None


def solve_milp(P, time_limit=600.0, gap=1e-6):
    """Solve min c x; returns dict(obj=max value, bound=upper bound, x, ...)."""
    t_start = time.time()
    if SOLVER["name"] == "gurobi":
        gp = _gurobi()
        if gp is not None:
            try:
                return _solve_gurobi(gp, P, time_limit, gap, t_start)
            except Exception as exc:  # noqa: BLE001 -- fall back to HiGHS
                SOLVER["last_error"] = repr(exc)
    return _solve_highs(P, time_limit, gap, t_start)


def _solve_gurobi(gp, P, time_limit, gap, t_start):
    m = gp.Model()
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = gap
    if SOLVER.get("threads"):
        m.Params.Threads = SOLVER["threads"]
    vt = np.where(P["integ"] == 1, gp.GRB.BINARY, gp.GRB.CONTINUOUS)
    x = m.addMVar(len(P["c"]), lb=P["lb"], ub=P["ub"], vtype=vt)
    if P["A_le"].shape[0]:
        m.addMConstr(P["A_le"], x, "<", P["b_le"])
    if P["A_eq"].shape[0]:
        m.addMConstr(P["A_eq"], x, "=", P["b_eq"])
    m.setObjective(P["c"] @ x, gp.GRB.MINIMIZE)
    if P.get("start") is not None:
        st = np.full(len(P["c"]), gp.GRB.UNDEFINED)
        for col, v in P["start"].items():
            st[col] = v
        x.Start = st
    m.optimize()
    if m.SolCount == 0:
        raise RuntimeError(f"gurobi status {m.Status}, no solution")
    out = dict(obj=-m.ObjVal, bound=-m.ObjBound, x=np.array(x.X),
               status=int(m.Status), solver="gurobi",
               time=time.time() - t_start)
    out["gap"] = abs(out["bound"] - out["obj"]) / max(abs(out["obj"]), 1e-12)
    m.dispose()
    return out


def _solve_highs(P, time_limit, gap, t_start):
    from scipy.optimize import Bounds, LinearConstraint, milp
    cons = []
    if P["A_le"].shape[0]:
        cons.append(LinearConstraint(P["A_le"], -np.inf, P["b_le"]))
    if P["A_eq"].shape[0]:
        cons.append(LinearConstraint(P["A_eq"], P["b_eq"], P["b_eq"]))
    res = milp(P["c"], integrality=P["integ"], bounds=Bounds(P["lb"], P["ub"]),
               constraints=cons,
               options=dict(time_limit=time_limit, mip_rel_gap=gap,
                            disp=False))
    if res.x is None:
        raise RuntimeError(f"HiGHS failed: {res.message}")
    bound = getattr(res, "mip_dual_bound", None)
    bound = -bound if bound is not None and np.isfinite(bound) else -res.fun
    out = dict(obj=-res.fun, bound=bound, x=res.x, status=int(res.status),
               solver="highs", time=time.time() - t_start)
    out["gap"] = abs(out["bound"] - out["obj"]) / max(abs(out["obj"]), 1e-12)
    return out


def read_plans(P, x):
    """Plan (tuple of joint actions for periods t0+1..T) of every leaf."""
    reg, plans = P["reg"], {}
    for leaf in P["leaves"]:
        acts = []
        for t in range(P["t0"] + 1, len(P["reach"][0]) + P["t0"] + 1):
            a = []
            for j in range(len(P["reach"])):
                k = P["stage_of"](t)
                nd = P["node_of"](leaf, k)
                best, bv = None, -1.0
                for c in P["reach"][j][t]:
                    v = x[reg.idx[("X", k, nd, j, t, c)]]
                    if v > bv:
                        best, bv = c, v
                a.append(best)
            acts.append(tuple(a))
        plans[leaf] = tuple(acts)
    return plans


# ----------------------------------------------------------------------------
# planners (return the continuation plan from epoch s)
# ----------------------------------------------------------------------------
def posterior(inst, ys):
    """ys: dict t -> y. Posterior of the regime given the signals."""
    w = inst.prior.copy()
    for t, y in ys.items():
        w = w * inst.sig[t][:, y]
    return w / w.sum()


def _start(inst, prefix):
    return prefix[-1] if prefix else inst.starts


def _Q0(inst, prefix, post):
    """Undetected masses after the prefix, scaled to total mass one."""
    Q = np.array([undetected_after(inst, prefix, e) for e in range(inst.m)])
    scale = float((post[:, None] * Q).sum())
    return Q / max(scale, 1e-300)


class Planner:
    """Planners with memoization; `stats` records every solve."""

    def __init__(self, inst, time_limit=600.0, gap=1e-6, log=None):
        self.inst, self.tl, self.gap, self.log = inst, time_limit, gap, log
        self.cache, self.stats = {}, []

    def solve_tree(self, t0, pos0, Q0, w, stages, sigp, gmat=None, tag=""):
        """Dispatch to the outer-approximation or the linearized engine.
        Returns (value, bound, plans, leaf_weights)."""
        inst = self.inst
        if ENGINE["name"] == "hybrid":
            return self._solve_hybrid(t0, pos0, Q0, w, stages, sigp, gmat, tag)
        if ENGINE["name"] == "oa":
            tree = TreeOA(inst, t0, pos0, Q0, w, stages, sigp, gmat=gmat,
                          decon=inst.decon)
            r = solve_tree_oa(tree, self.tl, self.gap)
            self.stats.append(dict(tag=tag, obj=r["obj"], bound=r["bound"],
                                   gap=r["gap"], time=r["time"],
                                   solver=r["solver"], nvars=tree.nx,
                                   nrows=r.get("ncuts", 0),
                                   fw_ub=r.get("fw_ub")))
            return r["obj"], r["bound"], oa_plans(tree, r["x"]), tree.W
        assert inst.decon or inst.J == 1, "linearized engine needs deconfliction"
        P = build_tree_milp(inst, t0, pos0, Q0, w, stages, sigp, gmat=gmat)
        r = self._solve(P, tag)
        return (r["obj"], r["bound"], read_plans(P, r["x"]),
                np.array(P["leaf_w"]))

    def _solve_hybrid(self, t0, pos0, Q0, w, stages, sigp, gmat, tag):
        inst = self.inst
        t_start = time.time()
        tree = TreeOA(inst, t0, pos0, Q0, w, stages, sigp, gmat=gmat,
                      decon=True)
        fw_lb, pts, verts = tree.frank_wolfe()
        fw_ub = float(tree.total.sum() - fw_lb)
        best_x, best_v, seen = None, -np.inf, set()
        for v in verts:
            key = tuple(np.nonzero(v)[0])
            if key in seen or not _decon_ok(tree, v):
                continue
            seen.add(key)
            val = _vertex_value(tree, v)
            if val > best_v:
                best_x, best_v = v.copy(), val
        P = drop_lower_rows(build_tree_milp(inst, t0, pos0, Q0, w, stages,
                                            sigp, gmat=gmat))
        P = add_oa_cuts(P, tree, pts)
        if best_x is not None:
            reg = P["reg"]
            P["start"] = {reg.idx[("X",) + key]: float(best_x[col])
                          for key, col in tree.col.items()}
        rem = max(5.0, self.tl - (time.time() - t_start))
        r = solve_milp(P, rem, self.gap)
        plans = read_plans(P, r["x"])
        obj = float(r["obj"])
        if best_x is not None and best_v > obj + 1e-12:
            plans, obj = oa_plans(tree, best_x), best_v
        bound = min(float(r["bound"]), fw_ub)
        gap = abs(bound - obj) / max(abs(obj), 1e-12)
        self.stats.append(dict(tag=tag, obj=obj, bound=bound, gap=gap,
                               time=time.time() - t_start,
                               solver=r["solver"] + "-hyb", nvars=len(P["c"]),
                               nrows=P["A_le"].shape[0] + P["A_eq"].shape[0],
                               fw_ub=fw_ub, milp_bound=float(r["bound"])))
        return obj, bound, plans, tree.W

    def _solve(self, P, tag):
        r = solve_milp(P, self.tl, self.gap)
        self.stats.append(dict(tag=tag, obj=r["obj"], bound=r["bound"],
                               gap=r["gap"], time=r["time"],
                               solver=r["solver"], nvars=len(P["c"]),
                               nrows=P["A_le"].shape[0] + P["A_eq"].shape[0]))
        return r

    def open_loop(self, s, prefix, ys, weights=None, gmat=None, tag="OL"):
        inst = self.inst
        post = posterior(inst, ys) if weights is None else np.asarray(weights)
        key = ("OL", tag, s, tuple(prefix), tuple(sorted(ys.items())),
               tuple(np.round(post, 12)))
        if key in self.cache:
            return self.cache[key]
        if gmat is None:
            Q0 = _Q0(inst, prefix, post)
            _, _, plans, _ = self.solve_tree(s, _start(inst, prefix), Q0, post,
                                             [s, inst.T], [], tag=tag)
        else:                           # single pseudo-regime (NOM)
            Q0 = np.array([undetected_after_g(inst, prefix, gmat[0])])
            Q0 = Q0 / Q0.sum()
            _, _, plans, _ = self.solve_tree(s, _start(inst, prefix), Q0,
                                             np.array([1.0]), [s, inst.T], [],
                                             gmat=gmat, tag=tag)
        plan = plans[()]
        self.cache[key] = plan
        return plan

    def ce(self, s, prefix, ys):
        post = posterior(self.inst, ys)
        one = np.zeros(self.inst.m)
        one[int(np.argmax(post))] = 1.0
        return self.open_loop(s, prefix, ys, weights=one, tag="CE")

    def nom(self, s, prefix, ys):
        post = posterior(self.inst, ys)
        gbar = np.tensordot(post, self.inst.g, axes=1)[None]
        return self.open_loop(s, prefix, ys, gmat=gbar, tag="NOM")

    def lookahead(self, s, prefix, ys):
        inst = self.inst
        nxt = [t for t in inst.sig_periods if t > s]
        if not nxt:
            return self.open_loop(s, prefix, ys, tag="LA0")
        s2 = nxt[0]
        key = ("LA", s, tuple(prefix), tuple(sorted(ys.items())))
        if key in self.cache:
            return self.cache[key]
        post = posterior(inst, ys)
        Q0 = _Q0(inst, prefix, post)
        _, _, plans, _ = self.solve_tree(s, _start(inst, prefix), Q0, post,
                                         [s, s2, inst.T], [s2], tag="LA")
        plan = plans[sorted(plans)[0]]
        self.cache[key] = plan
        return plan


def undetected_after_g(inst, prefix, gj):
    u = inst.p0.copy()
    for k, a in enumerate(prefix):
        fail = np.ones(inst.n)
        for j, c in enumerate(a):
            fail[c] *= 1.0 - gj[j, k, c]
        u = (u * fail) @ inst.M
    return u


# ----------------------------------------------------------------------------
# exact evaluation of a policy on the signal tree
# ----------------------------------------------------------------------------
def evaluate_policy(inst, schedule, planner):
    """Exact value of the policy that calls planner(s, prefix, ys) at the
    epochs of `schedule` and follows the returned plan until the next one.
    Returns (value, plans) with plans[ys_tuple] the executed plan."""
    sched = sorted(set(schedule) | {0})
    sched = [s for s in sched if s < inst.T]
    sigp = inst.sig_periods
    plans = {}
    total = 0.0

    def rec(i, prefix, ys, lik):
        nonlocal total
        s = sched[i]
        s2 = sched[i + 1] if i + 1 < len(sched) else inst.T
        cont = planner(s, tuple(prefix), dict(ys))
        prefix2 = list(prefix) + list(cont[: s2 - s])
        if s2 >= inst.T:
            P = plan_P(inst, tuple(prefix2))
            total += float((inst.prior * lik * P).sum())
            plans[tuple(sorted(ys.items()))] = tuple(prefix2)
            return
        branch = [t for t in sigp if s < t <= s2]
        for leaf, l2 in signal_leaves(inst, branch):
            if float((inst.prior * lik * l2).sum()) <= 0.0:
                continue                      # history of probability zero
            ys2 = dict(ys)
            ys2.update(zip(branch, leaf))
            rec(i + 1, prefix2, ys2, lik * l2)

    rec(0, [], {}, np.ones(inst.m))
    return total, plans


# ----------------------------------------------------------------------------
# values and bounds
# ----------------------------------------------------------------------------
def value_schedule(pl, S):
    """Optimal value V(S) of the schedule (extensive form)."""
    inst = pl.inst
    stages = sorted(set(S) | {0})
    stages = [s for s in stages if s < inst.T] + [inst.T]
    Q0 = _Q0(inst, (), inst.prior)
    obj, bound, plans, W = pl.solve_tree(0, inst.starts, Q0, inst.prior,
                                         stages, inst.sig_periods,
                                         tag=f"V{tuple(stages[:-1])}")
    val = 0.0
    leaves = list(plans)
    for li, leaf in enumerate(leaves):
        val += float((W[li] * plan_P(inst, plans[leaf])).sum())
    st = pl.stats[-1]
    return dict(value=val, bound=bound, gap=st["gap"], time=st["time"])


def value_adaptive(pl):
    return value_schedule(pl, [0] + pl.inst.sig_periods)


def value_pi(pl):
    inst, tot = pl.inst, 0.0
    for e in range(inst.m):
        one = np.zeros(inst.m)
        one[e] = 1.0
        plan = pl.open_loop(0, (), {}, weights=one, tag=f"PI{e}")
        tot += inst.prior[e] * plan_P(inst, plan)[e]
    return dict(value=tot)


def bound_U0(pl):
    """Wait-and-see bound E[v(pi(Y))]; leaves grouped by posterior."""
    inst = pl.inst
    groups = {}
    for leaf, lik in signal_leaves(inst, inst.sig_periods):
        py = float((inst.prior * lik).sum())
        if py <= 0.0:
            continue                          # history of probability zero
        post = inst.prior * lik / py
        key = tuple(np.round(post, 12))
        groups.setdefault(key, [0.0, post])[0] += py
    ub = 0.0
    for key, (py, post) in groups.items():
        Q0 = _Q0(inst, (), post)
        _, bound, _, _ = pl.solve_tree(0, inst.starts, Q0, post, [0, inst.T],
                                       [], tag="U0")
        ub += py * bound
    return dict(value=ub, groups=len(groups))


def bound_U1(pl):
    """Belief-consistent credit bound; one problem per signal history."""
    inst = pl.inst
    sigp = inst.sig_periods
    ub = 0.0
    for leaf, lik in signal_leaves(inst, sigp):
        py = float((inst.prior * lik).sum())
        if py <= 0.0:
            continue
        ys = dict(zip(sigp, leaf))
        wt = np.zeros((inst.m, inst.T))
        for t in range(1, inst.T + 1):
            wt[:, t - 1] = posterior(inst, {tt: y for tt, y in ys.items()
                                            if tt <= t - 1})
        Q0 = np.array([inst.p0.copy() for _ in range(inst.m)])
        P = build_tree_milp(inst, 0, inst.starts, Q0, inst.prior,
                            [0, inst.T], [], wt=wt)
        r = pl._solve(P, "U1")
        ub += py * r["bound"]
    return dict(value=ub, leaves=len(signal_leaves(inst, sigp)))


# ----------------------------------------------------------------------------
# brute force (validation on tiny instances only)
# ----------------------------------------------------------------------------
def all_continuations(inst, s, pos):
    outs = [((), pos)]
    for _ in range(inst.T - s):
        new = []
        for seq, p in outs:
            for a in itertools.product(*[inst.adj[j][p[j]] for j in range(inst.J)]):
                if inst.decon and len(set(a)) < len(a):   # deconfliction
                    continue
                new.append((seq + (a,), a))
        outs = new
    return [seq for seq, _ in outs]


def bf_open_loop(inst, s, prefix, weights):
    best, bp = -1.0, None
    for cont in all_continuations(inst, s, _start(inst, prefix)):
        v = float((weights * plan_P(inst, tuple(prefix) + cont)).sum())
        if v > best + 1e-15:
            best, bp = v, cont
    return bp, best


def bf_value_schedule(inst, S):
    """Exact V(S) by dynamic programming over blocks (enumeration)."""
    stages = sorted(set(S) | {0})
    stages = [s for s in stages if s < inst.T] + [inst.T]
    sigp = inst.sig_periods

    def blocks(pos, L):
        outs = [((), pos)]
        for _ in range(L):
            new = []
            for seq, p in outs:
                for a in itertools.product(*[inst.adj[j][p[j]] for j in range(inst.J)]):
                    if inst.decon and len(set(a)) < len(a):
                        continue
                    new.append((seq + (a,), a))
            outs = new
        return [s for s, _ in outs]

    def rec(k, prefix, lik):
        s, s2 = stages[k], stages[k + 1]
        best = -1.0
        for b in blocks(_start(inst, prefix), s2 - s):
            pre2 = tuple(prefix) + b
            if s2 == inst.T:
                v = float((inst.prior * lik * plan_P(inst, pre2)).sum())
            else:
                v = 0.0
                branch = [t for t in sigp if s < t <= s2]
                for leaf, l2 in signal_leaves(inst, branch):
                    v += rec(k + 1, pre2, lik * l2)
            best = max(best, v)
        return best

    return rec(0, (), np.ones(inst.m))


# ----------------------------------------------------------------------------
# instance generators
# ----------------------------------------------------------------------------
def grid_adj(r, cc, radius=1, metric="manhattan", stay=True):
    n = r * cc
    adj = []
    for i in range(r):
        for k in range(cc):
            nb = []
            for i2 in range(r):
                for k2 in range(cc):
                    d = (abs(i - i2) + abs(k - k2) if metric == "manhattan"
                         else max(abs(i - i2), abs(k - k2)))
                    if d <= radius and (stay or d > 0):
                        nb.append(i2 * cc + k2)
            adj.append(tuple(nb))
    return adj


def markov_grid(r, cc, stay, drift=(0.0, 0.0)):
    """Random walk on the 4-neighbourhood with a drift (d_row, d_col)."""
    n = r * cc
    M = np.zeros((n, n))
    for i in range(r):
        for k in range(cc):
            c = i * cc + k
            moves = []
            for di, dk in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                i2, k2 = i + di, k + dk
                if 0 <= i2 < r and 0 <= k2 < cc:
                    wgt = math.exp(drift[0] * di + drift[1] * dk)
                    moves.append((i2 * cc + k2, wgt))
            tot = sum(wv for _, wv in moves)
            M[c, c] = stay
            for c2, wv in moves:
                M[c, c2] += (1 - stay) * wv / tot
    return M


def gaussian_p0(r, cc, center, sd):
    p = np.zeros(r * cc)
    for i in range(r):
        for k in range(cc):
            p[i * cc + k] = math.exp(-((i - center[0]) ** 2 +
                                       (k - center[1]) ** 2) / (2 * sd * sd))
    return p / p.sum()


def confusion(m, acc):
    q = np.full((m, m), (1 - acc) / (m - 1))
    np.fill_diagonal(q, acc)
    return q


def paper_3x3():
    """Showcase instance of the theory (Table tab:tiny)."""
    adj1 = grid_adj(3, 3, 1, "manhattan")
    M = np.zeros((9, 9))
    for c in range(9):
        nb = [c2 for c2 in adj1[c] if c2 != c]
        M[c, c] = 0.5
        for c2 in nb:
            M[c, c2] = 0.5 / len(nb)
    g = np.zeros((2, 1, 4, 9))
    for c in range(9):
        g[0, 0, :, c] = 0.8 if c < 3 else 0.2
        g[1, 0, :, c] = 0.8 if c >= 6 else 0.2
    sig = {t: confusion(2, 0.7) for t in (1, 2, 3)}
    return Instance("paper3x3", 9, [adj1], 4, (4,), np.full(9, 1 / 9), M,
                    [0.5, 0.5], g, sig)


def f1_instance(r, kappa, sigcfg, seed, T=8, J=2):
    """Grid family F1: two regimes favouring opposite halves of the area."""
    rng = np.random.default_rng(seed)
    n = r * r
    adj = [grid_adj(r, r, 1, "chebyshev"), grid_adj(r, r, 2, "chebyshev"),
           grid_adj(r, r, 3, "chebyshev")][:J]
    center = (r / 2 - 0.5 + rng.uniform(-0.5, 0.5),
              r / 2 - 0.5 + rng.uniform(-0.5, 0.5))
    p0 = gaussian_p0(r, r, center, r / 4)
    M = markov_grid(r, r, 0.5, drift=(rng.uniform(-0.5, 0.5),
                                       rng.uniform(-0.5, 0.5)))
    ghi = 0.6
    g = np.zeros((2, J, T, n))
    for j in range(J):
        base = ghi * (1.0, 0.8, 0.9)[j]
        for c in range(n):
            west = (c % r) < r / 2
            g[0, j, :, c] = base if west else base / kappa
            g[1, j, :, c] = base / kappa if west else base
    sig = {}
    if sigcfg["kind"] == "epochs":
        for t in sigcfg["epochs"]:
            sig[t] = confusion(2, sigcfg["acc"])
    else:
        for t in range(1, T):
            sig[t] = confusion(2, sigcfg["acc"])
    starts = tuple([(r - 1) * r + r // 2, (r - 1) * r + r // 2 - 1, 0][:J])
    name = f"F1_r{r}_T{T}_J{J}_k{kappa}_{sigcfg['label']}_s{seed}"
    return Instance(name, n, adj, T, starts, p0, M, [0.5, 0.5], g, sig,
                    meta=dict(family="F1", r=r, T=T, J=J, kappa=kappa,
                              seed=seed, signals=sigcfg["label"], decon=True))


ASW_DEFAULT = dict(
    r=7, cell_nm=5.0, T=10, period_h=1.0,
    regimes=["shallow layer, strong thermocline", "deep mixed layer",
             "surface duct"],
    prior=[0.4, 0.35, 0.25],
    # glimpse probability per period and regime (deep water); illustrative values,
    # not derived from operational data
    g={"fragata": [0.25, 0.70, 0.50],
       "helicoptero": [0.60, 0.60, 0.45],
       "avion": [0.50, 0.40, 0.60]},
    shelf_cols=2, shelf_factor=0.7,      # shallow water near the coast (east)
    move={"fragata": ("chebyshev", 1), "helicoptero": ("chebyshev", 3),
          "avion": ("chebyshev", 99)},
    starts={"fragata": (6, 3), "helicoptero": (6, 3), "avion": (0, 0)},
    target_stay=0.4, datum=(3.0, 2.0), datum_sd=1.2, drift=(-0.6, 0.3),
    signal_epochs=[2, 5], signal_acc=0.8,
)


def asw_instance(cfg, label):
    r, T = cfg["r"], cfg["T"]
    n = r * r
    names = ["fragata", "helicoptero", "avion"]
    adj = [grid_adj(r, r, cfg["move"][p][1], cfg["move"][p][0]) for p in names]
    m = len(cfg["prior"])
    g = np.zeros((m, 3, T, n))
    for j, p in enumerate(names):
        for e in range(m):
            for c in range(n):
                fac = cfg["shelf_factor"] if (c % r) >= r - cfg["shelf_cols"] else 1.0
                g[e, j, :, c] = cfg["g"][p][e] * (fac if p == "fragata" else 1.0)
    p0 = gaussian_p0(r, r, cfg["datum"], cfg["datum_sd"])
    M = markov_grid(r, r, cfg["target_stay"], cfg["drift"])
    sig = {t: confusion(m, cfg["signal_acc"]) for t in cfg["signal_epochs"]}
    st = []
    for p in names:
        i, k = cfg["starts"][p]
        st.append(i * r + k)
    # deconfliction forbids equal cells: shift the helicopter if needed
    if st[1] == st[0]:
        st[1] = st[0] - 1
    return Instance(f"F2_{label}", n, adj, T, tuple(st), p0, M, cfg["prior"],
                    g, sig, meta=dict(family="F2", label=label, r=r, T=T, J=3,
                                      acc=cfg["signal_acc"],
                                      epochs=cfg["signal_epochs"], decon=True))


def make_f2(r, T, acc=0.8, variant=0, epochs=None):
    """F2 instance scaled to an r x r area (cells of 5 nm)."""
    cfg = dict(ASW_DEFAULT)
    cfg["r"], cfg["T"] = r, T
    cfg["signal_acc"] = acc
    cfg["signal_epochs"] = epochs or ([2, 4] if T >= 6 else [1, 2])
    cfg["starts"] = {"fragata": (r - 1, r // 2), "helicoptero": (r - 1, r // 2 - 1),
                     "avion": (0, 0)}
    if variant == 0:
        cfg["datum"], cfg["drift"] = ((r - 1) / 2, (r - 1) / 3), (-0.6, 0.3)
    else:
        cfg["datum"], cfg["drift"] = ((r - 1) / 3, (r - 1) / 2), (0.3, 0.6)
    cfg["datum_sd"] = max(0.8, r / 5)
    return asw_instance(cfg, f"r{r}_T{T}_acc{int(acc * 100)}_v{variant}")


# ============================================================================
# outer-approximation engine (convex formulation; sharing of cells allowed)
# ============================================================================
ENGINE = {"name": "hybrid", "fw_iters": 150, "fw_cut_every": 3}


class TreeOA:
    """Scenario-tree problem  max sum_{leaf,e} W[leaf,e] (sum Q0_e - f_{leaf,e}(X))
    with f the (convex) undetected mass at the end of the horizon."""

    def __init__(self, inst, t0, pos0, Q0, w, stages, sig_periods, gmat=None,
                 decon=False):
        self.inst, self.t0, self.pos0 = inst, t0, tuple(pos0)
        self.g = inst.g if gmat is None else gmat
        self.alpha = -np.log1p(-self.g)
        self.Q0 = np.asarray(Q0, float)
        self.mm = self.Q0.shape[0]
        self.stages = list(stages)
        self.K = len(self.stages) - 1
        self.sig_periods = [t for t in sig_periods
                            if t0 < t <= self.stages[-2]]
        sizes = [inst.sig[t].shape[1] for t in self.sig_periods]
        self.leaves = list(itertools.product(*[range(s) for s in sizes])) or [()]
        self.W = np.zeros((len(self.leaves), self.mm))
        for li, leaf in enumerate(self.leaves):
            lik = np.ones(self.mm)
            if self.mm == inst.m:
                for tt, y in zip(self.sig_periods, leaf):
                    lik = lik * inst.sig[tt][:, y]
            self.W[li] = np.asarray(w, float) * lik
        self.decon = decon
        self.reach = reach_sets(inst, t0, self.pos0)
        self.H = inst.T - t0                       # number of periods
        self.nodes = [sorted({self.node_of(l, k) for l in self.leaves})
                      for k in range(self.K)]
        # variable indexing
        self.col = {}
        for k in range(self.K):
            for nd in self.nodes[k]:
                for j in range(inst.J):
                    for t in range(self.stages[k] + 1, self.stages[k + 1] + 1):
                        for c in self.reach[j][t]:
                            self.col[(k, nd, j, t, c)] = len(self.col)
        self.nx = len(self.col)
        # leaf -> list of (col, j, tau, c) to scatter/gather leaf plans
        self.leaf_cols = []
        for leaf in self.leaves:
            lst = []
            for t in range(t0 + 1, inst.T + 1):
                k = self.stage_of(t)
                nd = self.node_of(leaf, k)
                for j in range(inst.J):
                    for c in self.reach[j][t]:
                        lst.append((self.col[(k, nd, j, t, c)], j, t - t0 - 1, c))
            arr = np.array(lst, dtype=int)
            self.leaf_cols.append(arr)
        self.total = self.W @ self.Q0.sum(1)        # weights x initial masses

    def stage_of(self, t):
        for k in range(self.K):
            if self.stages[k] < t <= self.stages[k + 1]:
                return k
        raise ValueError(t)

    def node_of(self, leaf, k):
        return tuple(y for tt, y in zip(self.sig_periods, leaf)
                     if tt <= self.stages[k])

    # ---------------- function and gradient ----------------
    def leaf_X(self, x, li):
        X = np.zeros((self.inst.J, self.H, self.inst.n))
        a = self.leaf_cols[li]
        X[a[:, 1], a[:, 2], a[:, 3]] = x[a[:, 0]]
        return X

    def f_grad_leaf(self, X, e):
        al = self.alpha[e][:, self.t0:, :]          # (J, H, n)
        surv = np.exp(-(al * X).sum(0))             # (H, n)
        M = self.inst.M
        U = np.zeros((self.H, self.inst.n))
        u = self.Q0[e].copy()
        for k in range(self.H):
            U[k] = u
            u = (u * surv[k]) @ M if k < self.H - 1 else u * surv[k]
        f = float(u.sum())
        B = np.zeros((self.H, self.inst.n))
        b = np.ones(self.inst.n)
        for k in range(self.H - 1, -1, -1):
            B[k] = b
            b = M @ (surv[k] * b)
        grad = -al * (U * surv * B)[None]
        return f, grad

    def f_grad(self, x, need_grad=True):
        """Weighted objective sum W f and gradient w.r.t. x; also per-term f."""
        F = np.zeros((len(self.leaves), self.mm))
        G = np.zeros(self.nx) if need_grad else None
        grads = {}
        for li in range(len(self.leaves)):
            X = self.leaf_X(x, li)
            for e in range(self.mm):
                if self.W[li, e] <= 0:
                    continue
                f, gr = self.f_grad_leaf(X, e)
                F[li, e] = f
                if need_grad:
                    a = self.leaf_cols[li]
                    gv = gr[a[:, 1], a[:, 2], a[:, 3]]
                    grads[(li, e)] = gv
                    np.add.at(G, a[:, 0], self.W[li, e] * gv)
        return F, G, grads

    # ---------------- linear minimization oracle (tree DP) ----------------
    def lmo(self, G):
        inst = self.inst
        x = np.zeros(self.nx)
        for j in range(inst.J):
            choice = {}

            def solve_node(k, nd):
                """cost[p] = best cost of the subtree rooted at node nd when
                the searcher is at p at period stages[k] (or pos0)."""
                s0, s1 = self.stages[k], self.stages[k + 1]
                child_cost = np.zeros(inst.n)
                if k + 1 < self.K:
                    for ch in self.nodes[k + 1]:
                        if ch[:len(nd)] == nd:
                            child_cost = child_cost + solve_node(k + 1, ch)
                # backward DP over the block
                ctg = {s1: child_cost}
                arg = {}
                for t in range(s1, s0, -1):
                    nxt = ctg[t]
                    cur = np.full(inst.n, np.inf)
                    a = np.zeros(inst.n, int)
                    for c in self.reach[j][t]:
                        cur[c] = G[self.col[(k, nd, j, t, c)]] + nxt[c]
                    # cur[c]: cost when occupying c at t; position before t
                    prev = np.full(inst.n, np.inf)
                    for p in range(inst.n):
                        best, bc = np.inf, -1
                        for c in inst.adj[j][p]:
                            if cur[c] < best:
                                best, bc = cur[c], c
                        prev[p] = best
                        a[p] = bc
                    ctg[t - 1] = prev
                    arg[t] = a
                choice[(k, nd)] = arg
                return ctg[s0]

            root_cost = solve_node(0, ())
            # recover paths for every leaf (top-down)
            for leaf in self.leaves:
                p = self.pos0[j]
                for t in range(self.t0 + 1, inst.T + 1):
                    k = self.stage_of(t)
                    nd = self.node_of(leaf, k)
                    c = choice[(k, nd)][t][p]
                    x[self.col[(k, nd, j, t, c)]] = 1.0
                    p = c
        return x

    # ---------------- Frank-Wolfe on the relaxation ----------------
    def frank_wolfe(self, iters=None, cut_every=None):
        iters = ENGINE["fw_iters"] if iters is None else iters
        cut_every = ENGINE["fw_cut_every"] if cut_every is None else cut_every
        x = self.lmo(np.zeros(self.nx))
        points, verts = [x.copy()], [x.copy()]
        lb = -np.inf                                 # lower bound on min sum W f
        for k in range(iters):
            F, G, _ = self.f_grad(x)
            fval = float((self.W * F).sum())
            s = self.lmo(G)
            gap = float(G @ (x - s))
            lb = max(lb, fval - gap)
            verts.append(s)
            x = x + 2.0 / (k + 2) * (s - x)
            if k % cut_every == 0:
                points.append(x.copy())
        points.append(x.copy())
        return lb, points, verts


def _vertex_value(tree, x):
    F, _, _ = tree.f_grad(x, need_grad=False)
    return float(tree.total.sum() - (tree.W * F).sum())


def solve_tree_oa(tree, time_limit=600.0, gap=1e-6, log=None):
    """Exact solution by outer approximation; returns obj (exact value of the
    incumbent), bound (valid upper bound), x and timing."""
    t_start = time.time()
    fw_lb, points, verts = tree.frank_wolfe()
    fw_ub = float(tree.total.sum() - fw_lb)
    # best integral FW vertex as incumbent
    inc_x, inc_v = None, -np.inf
    seen = set()
    for v in verts:
        key = tuple(np.nonzero(v)[0])
        if key in seen:
            continue
        seen.add(key)
        if tree.decon and not _decon_ok(tree, v):
            continue
        val = _vertex_value(tree, v)
        if val > inc_v:
            inc_x, inc_v = v.copy(), val
    cuts = []                                       # (li, e, grad, rhs)
    for p in points + ([inc_x] if inc_x is not None else []):
        F, _, grads = tree.f_grad(p)
        for (li, e), gv in grads.items():
            a = tree.leaf_cols[li][:, 0]
            cuts.append((li, e, a, gv, float(F[li, e] - gv @ p[a])))
    if SOLVER["name"] == "gurobi" and _gurobi() is not None:
        try:
            out = _oa_gurobi(tree, cuts, inc_x, time_limit, gap, t_start)
            out["fw_ub"] = fw_ub
            out["bound"] = min(out["bound"], fw_ub)
            return out
        except Exception as exc:  # noqa: BLE001
            SOLVER["last_error"] = repr(exc)
    out = _oa_highs(tree, cuts, inc_x, inc_v, time_limit, gap, t_start)
    out["fw_ub"] = fw_ub
    out["bound"] = min(out["bound"], fw_ub)
    return out


def _decon_ok(tree, x):
    inst = tree.inst
    for leaf_i in range(len(tree.leaves)):
        X = tree.leaf_X(x, leaf_i)
        if (X.sum(0) > 1.5).any():
            return False
    return True


def _routing_rows(tree):
    """Routing constraints as (A_le, b_le, A_eq, b_eq) over the x columns."""
    inst = tree.inst
    rl, cl, vl, bl = [], [], [], []
    re_, ce_, ve, be = [], [], [], []
    for k in range(tree.K):
        for nd in tree.nodes[k]:
            for j in range(inst.J):
                for t in range(tree.stages[k] + 1, tree.stages[k + 1] + 1):
                    r = len(be)
                    for c in tree.reach[j][t]:
                        re_.append(r); ce_.append(tree.col[(k, nd, j, t, c)]); ve.append(1.0)
                    be.append(1.0)
                    if t > tree.t0 + 1:
                        kp = tree.stage_of(t - 1)
                        cnt = sum(1 for tt in tree.sig_periods
                                  if tt <= tree.stages[kp])
                        ndp = nd[:cnt]
                        for c2 in tree.reach[j][t]:
                            r = len(bl)
                            rl.append(r); cl.append(tree.col[(k, nd, j, t, c2)]); vl.append(1.0)
                            for c in tree.reach[j][t - 1]:
                                if c2 in inst.adj[j][c]:
                                    rl.append(r); cl.append(tree.col[(kp, ndp, j, t - 1, c)]); vl.append(-1.0)
                            bl.append(0.0)
            if tree.decon and inst.J > 1:
                for t in range(tree.stages[k] + 1, tree.stages[k + 1] + 1):
                    cnt = {}
                    for j in range(inst.J):
                        for c in tree.reach[j][t]:
                            cnt.setdefault(c, []).append(j)
                    for c, js in cnt.items():
                        if len(js) > 1:
                            r = len(bl)
                            for j in js:
                                rl.append(r); cl.append(tree.col[(k, nd, j, t, c)]); vl.append(1.0)
                            bl.append(1.0)
    return rl, cl, vl, bl, re_, ce_, ve, be


def _oa_matrices(tree, cuts):
    """Master over z = (x, eta): minimize sum W eta subject to routing and cuts."""
    nx = tree.nx
    terms = [(li, e) for li in range(len(tree.leaves)) for e in range(tree.mm)
             if tree.W[li, e] > 0]
    eta_col = {te: nx + i for i, te in enumerate(terms)}
    nz = nx + len(terms)
    rl, cl, vl, bl, re_, ce_, ve, be = _routing_rows(tree)
    for (li, e, a, gv, rhs) in cuts:
        r = len(bl)
        # f(xbar) + g (x - xbar) <= eta   ->   g x - eta <= -(f - g xbar)
        rl.extend([r] * len(a)); cl.extend(a.tolist()); vl.extend(gv.tolist())
        rl.append(r); cl.append(eta_col[(li, e)]); vl.append(-1.0)
        bl.append(-rhs)
    c = np.zeros(nz)
    lb = np.zeros(nz)
    ub = np.ones(nz)
    integ = np.zeros(nz, int)
    integ[:nx] = 1
    for (li, e), col in eta_col.items():
        c[col] = tree.W[li, e]
        ub[col] = tree.Q0[e].sum()
    A_le = sp.csr_matrix((vl, (rl, cl)), shape=(len(bl), nz))
    A_eq = sp.csr_matrix((ve, (re_, ce_)), shape=(len(be), nz))
    return dict(c=c, lb=lb, ub=ub, integ=integ, A_le=A_le, b_le=np.array(bl),
                A_eq=A_eq, b_eq=np.array(be), eta_col=eta_col, terms=terms)


def _oa_gurobi(tree, cuts, inc_x, time_limit, gap, t_start):
    gp = _gurobi()
    D = _oa_matrices(tree, cuts)
    m = gp.Model()
    m.Params.TimeLimit = max(1.0, time_limit - (time.time() - t_start))
    m.Params.MIPGap = gap
    m.Params.LazyConstraints = 1
    if SOLVER.get("threads"):
        m.Params.Threads = SOLVER["threads"]
    nz = len(D["c"])
    vt = [gp.GRB.BINARY] * tree.nx + [gp.GRB.CONTINUOUS] * (nz - tree.nx)
    z = m.addVars(nz, lb=D["lb"].tolist(), ub=D["ub"].tolist(), vtype=vt)
    zl = [z[i] for i in range(nz)]
    A = D["A_le"].tocsr()
    for r in range(A.shape[0]):
        s, e_ = A.indptr[r], A.indptr[r + 1]
        m.addLConstr(gp.LinExpr(A.data[s:e_].tolist(), [zl[i] for i in A.indices[s:e_]]),
                     gp.GRB.LESS_EQUAL, float(D["b_le"][r]))
    A = D["A_eq"].tocsr()
    for r in range(A.shape[0]):
        s, e_ = A.indptr[r], A.indptr[r + 1]
        m.addLConstr(gp.LinExpr(A.data[s:e_].tolist(), [zl[i] for i in A.indices[s:e_]]),
                     gp.GRB.EQUAL, float(D["b_eq"][r]))
    m.setObjective(gp.LinExpr(D["c"].tolist(), zl), gp.GRB.MINIMIZE)
    if inc_x is not None:
        for i in range(tree.nx):
            zl[i].Start = float(inc_x[i])
    xs = zl[:tree.nx]
    eta = D["eta_col"]
    stats = {"lazy": 0}

    def cb(model, where):
        if where == gp.GRB.Callback.MIPSOL:
            vals = np.array(model.cbGetSolution(xs))
            F, _, grads = tree.f_grad(vals)
            etas = model.cbGetSolution([zl[eta[te]] for te in D["terms"]])
            for (te, ev) in zip(D["terms"], etas):
                li, e = te
                f = F[li, e]
                if ev < f - 1e-10 * max(1.0, tree.Q0[e].sum()):
                    a = tree.leaf_cols[li][:, 0]
                    gv = grads[te]
                    rhs = float(f - gv @ vals[a])
                    model.cbLazy(gp.LinExpr(gv.tolist(), [xs[i] for i in a])
                                 - zl[eta[te]] <= -rhs)
                    stats["lazy"] += 1

    m.optimize(cb)
    if m.SolCount == 0:
        raise RuntimeError(f"gurobi OA status {m.Status}")
    x = np.array([v.X for v in xs]).round()
    val = _vertex_value(tree, x)
    bound = float(tree.total.sum() - m.ObjBound)
    out = dict(obj=val, bound=bound, x=x, status=int(m.Status),
               solver="gurobi-oa", time=time.time() - t_start,
               lazy=stats["lazy"], ncuts=len(cuts))
    out["gap"] = abs(out["bound"] - out["obj"]) / max(abs(out["obj"]), 1e-12)
    m.dispose()
    return out


def _oa_highs(tree, cuts, inc_x, inc_v, time_limit, gap, t_start):
    """Iterative outer approximation with HiGHS (no callbacks)."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    cuts = list(cuts)
    best_x, best_v = inc_x, inc_v
    bound = np.inf
    it = 0
    while True:
        it += 1
        D = _oa_matrices(tree, cuts)
        rem = time_limit - (time.time() - t_start)
        if rem <= 1:
            break
        res = milp(D["c"], integrality=D["integ"], bounds=Bounds(D["lb"], D["ub"]),
                   constraints=[LinearConstraint(D["A_le"], -np.inf, D["b_le"]),
                                LinearConstraint(D["A_eq"], D["b_eq"], D["b_eq"])],
                   options=dict(time_limit=rem, mip_rel_gap=gap / 10, disp=False))
        if res.x is None:
            break
        db = getattr(res, "mip_dual_bound", None)
        lbmin = db if (db is not None and np.isfinite(db)) else res.fun
        bound = min(bound, float(tree.total.sum() - lbmin))
        x = res.x[:tree.nx].round()
        val = _vertex_value(tree, x)
        if val > best_v:
            best_x, best_v = x, val
        F, _, grads = tree.f_grad(x)
        added = 0
        for te in D["terms"]:
            li, e = te
            if res.x[D["eta_col"][te]] < F[li, e] - 1e-10 * max(1.0, tree.Q0[e].sum()):
                a = tree.leaf_cols[li][:, 0]
                gv = grads[te]
                cuts.append((li, e, a, gv, float(F[li, e] - gv @ x[a])))
                added += 1
        if added == 0 or (bound - best_v) <= gap * max(best_v, 1e-12):
            break
    out = dict(obj=best_v, bound=bound, x=best_x, status=0, solver="highs-oa",
               time=time.time() - t_start, iters=it, ncuts=len(cuts))
    out["gap"] = abs(out["bound"] - out["obj"]) / max(abs(out["obj"]), 1e-12)
    return out


def oa_plans(tree, x):
    plans = {}
    inst = tree.inst
    for li, leaf in enumerate(tree.leaves):
        X = tree.leaf_X(x, li)
        acts = []
        for tau in range(tree.H):
            acts.append(tuple(int(np.argmax(X[j, tau])) for j in range(inst.J)))
        plans[leaf] = tuple(acts)
    return plans


# ============================================================================
# hybrid: exact linearization strengthened with outer-approximation cuts
# ============================================================================
def add_oa_cuts(P, tree, points):
    """Append the valid inequalities  sum R_{leaf,e} <= sum Q0_e - f(xbar)
    - grad f(xbar) (X - xbar)  to the linearized problem P."""
    reg = P["reg"]
    rows, cols, vals, rhs = [], [], [], []
    r0 = P["A_le"].shape[0]
    # columns of R per (leaf, e)
    rcols = {}
    for key, col in reg.idx.items():
        if key[0] == "R":
            rcols.setdefault((key[1], key[2]), []).append(col)
    xmap = np.array([reg.idx[("X",) + key] for key in tree.col], dtype=int)
    for p in points:
        F, _, grads = tree.f_grad(p)
        for (li, e), gv in grads.items():
            if (li, e) not in rcols:
                continue
            a = tree.leaf_cols[li][:, 0]
            r = r0 + len(rhs)
            for col in rcols[(li, e)]:
                rows.append(r); cols.append(col); vals.append(1.0)
            for colx, gx in zip(xmap[a], gv):
                if gx != 0.0:
                    rows.append(r); cols.append(colx); vals.append(float(gx))
            rhs.append(float(tree.Q0[e].sum() - F[li, e] + gv @ p[a]))
    if not rhs:
        return P
    nv = len(P["c"])
    extra = sp.csr_matrix((vals, (np.array(rows) - r0, cols)), shape=(len(rhs), nv))
    P = dict(P)
    P["A_le"] = sp.vstack([P["A_le"], extra]).tocsr()
    P["b_le"] = np.concatenate([P["b_le"], rhs])
    return P


def drop_lower_rows(P):
    """Drop the rows R >= gQ - g pbar (1 - X) (only needed for time weights)."""
    keep = np.setdiff1d(np.arange(P["A_le"].shape[0]), P["lower_rows"])
    P = dict(P)
    P["A_le"] = P["A_le"][keep]
    P["b_le"] = P["b_le"][keep]
    return P
