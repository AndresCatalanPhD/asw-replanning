"""Checks of the model results and of the hierarchy of values (exact arithmetic):
Propositions "Feedback redundancy", "Reduction", "Replanning is needed only when
information arrives" and "Hierarchy" of the paper, and the monotonicity of V(S) in
nested schedules.

(1) Feedback redundancy + reduction: the belief-state value of the original
    problem equals the value of the reduced multistage program over the
    exogenous signal tree; with no signals it equals the open-loop value.
(2) Hierarchy V_OL <= V_RS(S) <= V(S) <= V_A <= UB0 <= V_PI.
(3) Nesting: S subset S' implies V(S) <= V(S').
(4) Replanning at information epochs is enough: if S contains every period
    with an informative signal, V(S) = V_A.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

rng = random.Random(20261210)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
cnt = {"reduction": 0, "nosignal": 0, "hier": 0, "nest": 0, "infoepochs": 0}

for it in range(N):
    kind, gargs = rng.choice([("grid", (2, 2)), ("grid", (2, 3)), ("path", (4,)),
                              ("cycle", (5,))])
    T = rng.choice([3, 4])
    J = 2 if (kind, gargs) == ("grid", (2, 2)) and rng.random() < 0.5 else 1
    m = rng.choice([2, 3])
    inst = random_instance(rng, kind, gargs, T=T, J=J, m=m,
                           p_signal=rng.choice([0.5, 0.8, 1.0]))
    VA = v_adaptive(inst)
    VP = v_pomdp(inst)
    assert VA == VP, ("reduction", it, VA, VP)
    cnt["reduction"] += 1

    VOL = v_ol(inst)[0]
    U0, VPI = ub0(inst), v_pi(inst)
    scheds = all_schedules(T)
    vals = {tuple(S): v_sched(inst, S) for S in scheds}
    assert vals[(0,)] == VOL and vals[tuple(range(T))] == VA
    for S in scheds:
        VRS = v_rs(inst, S)
        assert VOL <= VRS <= vals[tuple(S)] <= VA <= U0 <= VPI, ("hier", it, S)
        cnt["hier"] += 1
    for S in scheds:
        for S2 in scheds:
            if set(S) <= set(S2):
                assert vals[tuple(S)] <= vals[tuple(S2)], ("nest", it, S, S2)
                cnt["nest"] += 1
    info = [0] + sorted(t for t in inst.q)       # epochs right after each signal
    assert vals[tuple(sorted(set(info)))] == VA, ("infoepochs", it)
    cnt["infoepochs"] += 1

    # same instance without signals: adaptive = open loop, also with an unknown regime
    inst0 = Inst(inst.n, inst.adj, inst.T, inst.starts, inst.p0, inst.M,
                 inst.prior, inst.g, {})
    assert v_pomdp(inst0) == v_ol(inst0)[0], ("nosignal", it)
    cnt["nosignal"] += 1

print("check_reduction: all assertions passed", cnt)
