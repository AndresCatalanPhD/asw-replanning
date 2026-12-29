"""Information-relaxation bounds under divisible effort, with penalties that are
linear in the plan (Proposition "A linear penalty" of the paper).

For an adapted plan a(.) (leaf plans), G^y = grad F(y, a(y)), r_t = E[G_t | Y_{1:t-1}]
and w_t = continuation values of the linear routing problem with rewards r:

  V_A <= U(a) <= Phi(a) + gap(a),      U(a) = V_A when a is optimal.

Checked on random tiny instances with two signal epochs, for a = optimal
fixed plan, the re-solving plan, the look-ahead plan and the optimal plan, all
with certified inner bounds.  The script also reports (exploratory) how the
bounds compare: excess over V_A as a fraction of the price V_A - V_OL, for U0
(wait-and-see), the gradient part alone and the full penalty.

Usage: python3 check_duality.py [instances]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import de_tools as dt  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
rng = np.random.default_rng(3)
rows = []
KEYS = ("u0", "fix", "opt", "rs", "la", "f_fix", "f_opt", "f_rs", "f_la", "gap_rs", "gap_la")
for i in range(N):
    inst = dt.rand_instance(rng, ("random", "where")[i % 2], n_epochs=2, T=4,
                            n=int(rng.integers(3, 6)))
    ol = dt.solve_ol(inst, tol=1e-9, tmax=20)
    va = dt.solve_tree(inst, [0] + inst.sig_periods, tol=1e-9, tmax=30)
    price = va["value"] - ol["value"]
    if price < 1e-5:
        continue
    u0 = 0.0
    for ys, lik in dt.signal_leaves(inst, inst.sig_periods):
        py = float((inst.prior * lik).sum())
        if py > 0:
            u0 += py * dt.solve_ol(inst, tol=1e-9, tmax=20, w=inst.prior * lik / py)["bound"]
    g_fix = dt.grad_multiplier_bound(inst, ol["X"])["bound"]
    g_opt = dt.grad_multiplier_bound_policy(inst, dt.tree_leaf_plans(va["tree"], va["x"]))
    pl = dt.PlannerDE(inst, tol=1e-8, tmax=10)
    g_rs = dt.grad_multiplier_bound_policy(inst, dt.policy_leaf_plans(inst, pl.open_loop))
    g_la = dt.grad_multiplier_bound_policy(inst, dt.policy_leaf_plans(inst, pl.lookahead))
    f_opt = dt.full_penalty_bound(inst, dt.tree_leaf_plans(va["tree"], va["x"]))
    f_la = dt.full_penalty_bound(inst, dt.policy_leaf_plans(inst, pl.lookahead))
    f_rs = dt.full_penalty_bound(inst, dt.policy_leaf_plans(inst, pl.open_loop))
    f_fix = dt.full_penalty_bound(inst, {leaf: ol["X"] for leaf in va["tree"].leaves})
    for b in (u0, g_fix, g_opt["bound"], g_rs["bound"], g_la["bound"], f_opt["bound"],
              f_la["bound"], f_rs["bound"], f_fix["bound"]):
        assert b >= va["value"] - 1e-7, (inst.name, b, va["value"])
    for f in (f_opt, f_la, f_rs, f_fix):
        assert f["value"] <= f["policy"] + f["gap"] + 1e-7, (inst.name, f)
    assert f_opt["bound"] - va["value"] <= 2e-7, (inst.name, "not tight at the optimum", f_opt)
    assert abs(f_fix["policy"] - ol["value"]) <= 1e-9
    assert abs(g_la["bound"] - dt.full_penalty_bound(inst, dt.policy_leaf_plans(inst, pl.lookahead),
                                                     routing=False)["bound"]) <= 1e-7
    rows.append(dict(name=inst.name, rel=price / ol["value"],
                     u0=(u0 - va["value"]) / price, fix=(g_fix - va["value"]) / price,
                     opt=(g_opt["bound"] - va["value"]) / price,
                     rs=(g_rs["bound"] - va["value"]) / price,
                     la=(g_la["bound"] - va["value"]) / price,
                     f_opt=(f_opt["bound"] - va["value"]) / price,
                     f_la=(f_la["bound"] - va["value"]) / price,
                     f_rs=(f_rs["bound"] - va["value"]) / price,
                     f_fix=(f_fix["bound"] - va["value"]) / price,
                     gap_la=(f_la["policy"] + f_la["gap"] - va["value"]) / price,
                     gap_rs=(f_rs["policy"] + f_rs["gap"] - va["value"]) / price,
                     rs_loss=(va["value"] - g_rs["policy"]) / price,
                     la_loss=(va["value"] - g_la["policy"]) / price))
    r = rows[-1]
    print(f"{r['name']:22s} price {100 * r['rel']:6.3f} % | excess/price: U0 {r['u0']:6.3f}  "
          f"fixed-plan grad {r['fix']:6.3f}  opt-policy grad {r['opt']:6.3f}  RS grad {r['rs']:6.3f}  "
          f"LA grad {r['la']:6.3f} || full penalty: fixed {r['f_fix']:6.3f} opt {r['f_opt']:7.4f} RS {r['f_rs']:6.3f} "
          f"LA {r['f_la']:6.3f} | FW-gap certificate: RS {r['gap_rs']:6.3f} LA {r['gap_la']:6.3f} "
          f"| policy loss/price: RS {r['rs_loss']:6.3f}  LA {r['la_loss']:6.3f}")
print("medians of excess/price:", {k: round(float(np.median([r[k] for r in rows])), 4)
                                    for k in KEYS})
print("maxima  of excess/price:", {k: round(float(np.max([r[k] for r in rows])), 4)
                                    for k in KEYS})
print("check_duality: OK")
