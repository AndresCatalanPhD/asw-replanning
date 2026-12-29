"""The 3x3 instance of the table of values and bounds of the paper (T = 4, two
acoustic regimes) and the expected-detections (ED) surrogate example of the model
section.  Exact arithmetic; floats are
printed only for readability.

Usage:  python3 dp_tiny.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

half = Fr(1, 2)

# ------------------------------------------------------------------ showcase
n, adj = graph("grid", 3, 3)
T = 4
hi, lo = Fr(4, 5), Fr(1, 5)
g = [[[hi if c < 3 else lo for c in range(9)]],        # regime 0: north row is good
     [[hi if c >= 6 else lo for c in range(9)]]]       # regime 1: south row is good
M = []
for c in range(9):
    nb = [c2 for c2 in adj[c] if c2 != c]
    row = [Fr(0)] * 9
    row[c] = half
    for c2 in nb:
        row[c2] = half / len(nb)
    M.append(row)
p0 = [Fr(1, 9)] * 9
acc = Fr(7, 10)
q = {t: [[acc, 1 - acc], [1 - acc, acc]] for t in (1, 2, 3)}
inst = Inst(9, adj, T, (4,), p0, M, [half, half], g, q, name="grid3x3")

VOL, xo = v_ol(inst)
VA = v_adaptive(inst)
assert VA == v_pomdp(inst)
k = kappa(inst)
P = inst.Ptab()
vbar = max(P[x][e][0] for x in inst.plans() for e in range(2))
rows = [("V_OL (fixed plan)", VOL)]
for S in ([0, 2], [0, 3], [0, 1], [0, 1, 2], [0, 1, 2, 3]):
    rows.append((f"V(S={S})", v_sched(inst, S)))
    rows.append((f"  re-solving on S={S}", v_rs(inst, S)))
rows += [("V_A (fully adaptive)", VA), ("UB1 (neutralised)", ub1(inst)),
         ("UB0 (wait-and-see)", ub0(inst)), ("V_PI (regime known)", v_pi(inst)),
         ("rho(kappa,prior) * V_OL", rho(k, inst.prior) * VOL)]
print(f"Showcase: 3x3 grid, T=4, kappa={k}, rho={rho(k, inst.prior)}")
for name, val in rows:
    print(f"  {name:32s} {float(val):.6f}")
tv = etv(inst, 0, T - 1)
print(f"  V_A - V_OL = {float(VA - VOL):.6f}  <=  (1-1/kappa) Vbar E TV = "
      f"{float((1 - 1 / k) * vbar * tv):.6f}   (E TV = {float(tv):.4f}, "
      f"sqrt(I/2) = {math.sqrt(mutual_info(inst, T - 1) / 2):.4f})")
for S in ([0], [0, 2], [0, 3], [0, 1]):
    print(f"  staleness bound S={S}: V_A - V(S) = {float(VA - v_sched(inst, S)):.6f} "
          f"<= {float(stale_bound(inst, S)):.6f}")

# early, fully revealing signal: adaptivity is worth much more
q2 = {1: [[Fr(1), Fr(0)], [Fr(0), Fr(1)]]}
inst2 = Inst(9, adj, T, (4,), p0, M, [half, half], g, q2)
print(f"  same instance, regime revealed after period 1: V_OL = {float(v_ol(inst2)[0]):.6f}, "
      f"V_A = {float(v_adaptive(inst2)):.6f}, V_PI = {float(v_pi(inst2)):.6f}")

# ------------------------------------------------------- ED surrogate example
# Two cells, stationary target with law (3/5, 2/5), glimpse 9/10, T = 2,
# free movement, no signals.  PD-optimal planning needs no replanning; the
# ED-optimal fixed plan is poor, and re-solving ED on the failure-updated
# belief repairs it without any new information.
adj2 = [(0, 1), (0, 1)]
g2 = [[[Fr(9, 10), Fr(9, 10)]]]
e2 = Inst(2, adj2, 2, (0,), [Fr(3, 5), Fr(2, 5)], identity(2), [Fr(1)], g2, {})
P2 = e2.Ptab()


def ed(x):                      # expected number of detections of plan x
    return sum(e2.p0[a[0]] * Fr(9, 10) for a in x)


x_ed = max(e2.plans(), key=ed)
pd_ed_fixed = P2[x_ed][0][0]
# ED re-solved after the first failed look
first = x_ed[0][0]
u = list(e2.p0)
u[first] *= Fr(1, 10)
second = max((0, 1), key=lambda c: u[c])
pd_ed_replan = e2.Pe(((first,), (second,)), 0)
pd_opt = v_ol(e2)[0]
assert pd_ed_fixed == Fr(297, 500) and pd_ed_replan == pd_opt == Fr(9, 10)
print(f"ED example: PD of ED-optimal fixed plan = {pd_ed_fixed}; "
      f"PD after ED re-solving = {pd_ed_replan}; PD-optimal fixed plan = {pd_opt}")
print("dp_tiny: done")
