"""Checks of the results on replanning schedules (exact arithmetic): Examples "A shorter
period is not always better", "No diminishing returns" and "Re-solving more often can
hurt", and Theorem "Staleness bound" of the paper.

(1) V_k is not monotone in k: an instance with V_3 > V_2.
(2) V(S) is neither submodular nor supermodular in the set of epochs.
(3) The re-solving policy is not monotone under refinement: an instance with
    S subset S' and V_RS(S') < V_RS(S)  (replanning more often can hurt).
(4) Staleness bound: V_A - V(S) <= sum_m rho_m E TV(block m) on random
    instances with conditionally independent signals, for every schedule S.
"""
import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

half = Fr(1, 2)

# ---------- (1) non-monotone in k ------------------------------------------
n, adj = graph("star", 2)                       # hub 0, leaves 1 (A) and 2 (B)
T = 4
p0 = [Fr(0), half, half]
g = [[[[Fr(0)] * 3] * 3 + [[Fr(0), Fr(int(e == 0)), Fr(int(e == 1))]]]
     for e in range(2)]                         # sensor works only at t=4, on leaf e
q = {3: [[Fr(1), Fr(0)], [Fr(0), Fr(1)]]}       # Y_3 reveals the regime
inst = Inst(n, adj, T, (0,), p0, identity(3), [half, half], g, q)
V2, V3 = v_sched(inst, [0, 2]), v_sched(inst, [0, 3])
VOL, VA = v_ol(inst)[0], v_adaptive(inst)
assert V2 == VOL == Fr(1, 4) and V3 == VA == Fr(1, 2)
assert VA - V2 == stale_bound(inst, [0, 2]), "staleness bound is tight here"
print(f"(1) V_2 = {V2} < V_3 = {V3}  (k=2 is not better than k=3); "
      f"staleness bound for S={{0,2}} = {stale_bound(inst, [0, 2])} is attained")

# ---------- (2a) complementary epochs (violates submodularity) ------------
# binary tree: 0 root; 1,2 inner; 3,4 under 1; 5,6 under 2
adj = [(0, 1, 2), (0, 1, 3, 4), (0, 2, 5, 6), (1, 3), (1, 4), (2, 5), (2, 6)]
quarter = Fr(1, 4)
p0 = [Fr(0)] * 3 + [quarter] * 4
g = [[[[Fr(0)] * 7] * 3 + [[Fr(int(c == 3 + e)) for c in range(7)]]]
     for e in range(4)]
q = {1: [[Fr(int(y == e // 2)) for y in range(2)] for e in range(4)],   # side
     3: [[Fr(int(y == e % 2)) for y in range(2)] for e in range(4)]}    # leaf
inst = Inst(7, adj, 4, (0,), p0, identity(7), [quarter] * 4, g, q)
v = {tuple(S): v_sched(inst, S) for S in all_schedules(4)}
gain_small = v[(0, 3)] - v[(0,)]
gain_large = v[(0, 1, 3)] - v[(0, 1)]
assert gain_large > gain_small
print(f"(2a) marginal value of epoch 3: {gain_small} given {{0}}, "
      f"{gain_large} given {{0,1}}  -> not submodular")

# ---------- (2b) substitute epochs (violates supermodularity) -------------
n, adj = graph("star", 2)
p0 = [Fr(0), half, half]
g = [[[[Fr(0)] * 3] * 2 + [[Fr(0), Fr(int(e == 0)), Fr(int(e == 1))]]]
     for e in range(2)]
q = {1: [[Fr(1), Fr(0)], [Fr(0), Fr(1)]]}
inst = Inst(n, adj, 3, (0,), p0, identity(3), [half, half], g, q)
v = {tuple(S): v_sched(inst, S) for S in all_schedules(3)}
assert v[(0, 2)] - v[(0,)] > v[(0, 1, 2)] - v[(0, 1)]
print(f"(2b) marginal value of epoch 2: {v[(0, 2)] - v[(0,)]} given {{0}}, "
      f"{v[(0, 1, 2)] - v[(0, 1)]} given {{0,1}}  -> not supermodular")

# ---------- (3) re-solving trap --------------------------------------------
# path A - a - C - b - B  (cells 0..4), searcher starts at C
n, adj = graph("path", 5)
th, thC = Fr(20, 51), Fr(11, 51)
p0 = [th, Fr(0), thC, Fr(0), th]
g = [[[half * int(e == 0), Fr(0), half, Fr(0), half * int(e == 1)]]
     for e in range(2)]
q = {1: [[Fr(3, 5), Fr(2, 5)], [Fr(2, 5), Fr(3, 5)]],     # weak signal
     2: [[Fr(1), Fr(0)], [Fr(0), Fr(1)]]}                 # regime revealed
inst = Inst(n, adj, 4, (2,), p0, identity(5), [half, half], g, q)
rs_coarse, rs_fine = v_rs(inst, [0, 2]), v_rs(inst, [0, 1, 2])
assert rs_fine < rs_coarse
assert v_sched(inst, [0, 2]) <= v_sched(inst, [0, 1, 2])
print(f"(3) V_RS({{0,2}}) = {rs_coarse} ~ {float(rs_coarse):.4f} > "
      f"V_RS({{0,1,2}}) = {rs_fine} ~ {float(rs_fine):.4f};  "
      f"V_OL = {float(v_ol(inst)[0]):.4f}, V({{0,2}}) = {float(v_sched(inst, [0, 2])):.4f}, "
      f"V_A = {float(v_adaptive(inst)):.4f}")

# ---------- (4) staleness bound on random instances ------------------------
rng = random.Random(11)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
tight = Fr(0)
nonmono_rs = 0
for it in range(N):
    kind, gargs = rng.choice([("grid", (2, 3)), ("path", (4,)), ("cycle", (5,))])
    T = rng.choice([3, 4])
    inst = random_instance(rng, kind, gargs, T=T, m=rng.choice([2, 3]), p_signal=0.9)
    VA = v_adaptive(inst)
    rs = {}
    for S in all_schedules(T):
        VS = v_sched(inst, S)
        B = stale_bound(inst, S)
        assert VA - VS <= B, (it, S, VA - VS, B)
        if B > 0:
            tight = max(tight, (VA - VS) / B)
        rs[tuple(S)] = v_rs(inst, S)
    for S in rs:
        for S2 in rs:
            if set(S) < set(S2) and rs[S2] < rs[S]:
                nonmono_rs += 1
print(f"(4) staleness bound holds on {N} random instances; "
      f"max (V_A - V(S))/bound = {float(tight):.3f}; "
      f"random pairs with V_RS decreasing under refinement: {nonmono_rs}")
print("check_schedules: all assertions passed")
