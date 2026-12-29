"""Checks of the certified bounds of the paper (exact arithmetic): weak duality, the
inner problems, belief-consistent credit and strong duality.  UB0 and UB1 below are
the bounds U_0 and U_1 of the paper.

Information-relaxation bounds on the adaptive value V_A:
  UB0     zero penalty (wait-and-see)          = E max_x sum_e pi_e(Y) P_e(x)
  UB1     penalty from v = accrued detection   (posterior-neutralised objective)
  UBref   penalty from v = value of switching to a reference plan
  UBideal penalty from the optimal value function: inner max equals V_A for
          every signal path (strong duality)
and the ordering V_A <= {UB1, UBref, UB0} <= ..., UB0 <= V_PI.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


def adaptive_table(inst):
    """U[(prefix, ys)] = unnormalised optimal value-to-go before choosing a_t,
    t = len(prefix)+1, given signals ys = y_{1:t-1}."""
    P, T, U = inst.Ptab(), inst.T, {}

    def rec(prefix, ys):
        key = (prefix, ys)
        if key in U:
            return U[key]
        t = len(prefix) + 1
        best = None
        for b in inst.ext(prefix, 1):
            x = prefix + b
            if t == T:
                w = inst.weights(ys)
                val = sum(w[e] * P[x][e][0] for e in range(inst.m))
            else:
                val = sum(rec(x, ys + (y,)) for y in range(inst.ny(t)))
            if best is None or val > best:
                best = val
        U[key] = best
        return best

    rec((), ())
    return U, rec


def penalised_bound(inst, vfun):
    """E_y max_x [F(y,x) - z(y,x)] with z built from an arbitrary function
    vfun(t, ys_{1:t}, x_{1:t}) (normalised units), t = 1..T-1.  Returns the
    bound and the list of inner optimal values."""
    P, T, m = inst.Ptab(), inst.T, inst.m
    tot, inner_vals = Fr(0), []
    for ys, _ in inst.sig_seqs(0, T - 1):
        w = inst.weights(ys)
        py = sum(w)
        if py == 0:
            continue
        best = None
        for x in inst.plans():
            F = sum(w[e] * P[x][e][0] for e in range(m)) / py
            z = Fr(0)
            for t in range(1, T):
                wprev = inst.weights(ys[:t - 1])
                sprev = sum(wprev)
                cond = Fr(0)
                for y2 in range(inst.ny(t)):
                    pr = sum(wprev[e] * inst.qv(t, e, y2) for e in range(m)) / sprev
                    if pr > 0:
                        cond += pr * vfun(t, ys[:t - 1] + (y2,), x[:t])
                z += vfun(t, ys[:t], x[:t]) - cond
            val = F - z
            if best is None or val > best:
                best = val
        inner_vals.append(best)
        tot += py * best
    return tot, inner_vals


rng = random.Random(3)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
stats = {"ub1<ub0": 0, "ub1>ub0": 0, "ubref<ub0": 0, "ubref>ub0": 0}
gaps = {"ub0": [], "ub1": [], "ubref": []}
for it in range(N):
    kind, gargs = rng.choice([("grid", (2, 2)), ("path", (4,)), ("cycle", (4,))])
    T = rng.choice([3, 4])
    m = 2
    inst = random_instance(rng, kind, gargs, T=T, m=m, p_signal=1.0)
    P = inst.Ptab()
    VA = v_adaptive(inst)
    VOL, xo = v_ol(inst)
    VPI, U0 = v_pi(inst), ub0(inst)
    U, rec = adaptive_table(inst)

    def post(ys):
        w = inst.weights(ys)
        s = sum(w)
        return [w[e] / s for e in range(m)]

    # --- UB1: v_{t+1}(y_{1:t}, x_{1:t}) = sum_e pi_e(y_{1:t}) P_e(x_{1:t})
    def v_accrued(t, ys, xp):
        pe = post(ys)
        return sum(pe[e] * sum(inst.dP(e, xp)) for e in range(m))
    U1, _ = penalised_bound(inst, v_accrued)
    assert U1 == ub1(inst), "closed form of the neutralised objective"

    # --- UBref: v = sum_e pi_e P_e(x_{1:t} + reference tail)
    def v_ref(t, ys, xp):
        pe = post(ys)
        seq = xp + xo[t:]
        return sum(pe[e] * sum(inst.dP(e, seq)) for e in range(m))
    Uref, _ = penalised_bound(inst, v_ref)

    # --- ideal penalty: v = optimal value function
    def v_star(t, ys, xp):
        return rec(xp, ys) / sum(inst.weights(ys))
    Uid, inner = penalised_bound(inst, v_star)

    assert VA <= U1 and VA <= Uref and VA <= U0 <= VPI
    assert Uid == VA and all(v == VA for v in inner), "strong duality, pathwise"
    for name, val in (("ub0", U0), ("ub1", U1), ("ubref", Uref)):
        gaps[name].append(float(val - VA))
    stats["ub1<ub0"] += U1 < U0
    stats["ub1>ub0"] += U1 > U0
    stats["ubref<ub0"] += Uref < U0
    stats["ubref>ub0"] += Uref > U0

print("instances:", N, stats)
for k, v in gaps.items():
    print(f"mean gap {k} - V_A: {sum(v) / len(v):.5f}   max: {max(v):.5f}")
print("check_ir: all assertions passed")
