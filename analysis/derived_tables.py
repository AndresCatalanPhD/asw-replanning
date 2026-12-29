"""Build the derived tables of the computational study from the run records.

    python3 analysis/derived_tables.py

Reads results/phase2b/ckpt and results/phase2c/ckpt and writes

    results/phase2b/phase2b_reference.json   V_OL and V_A, with their certified bounds,
                                             of the 74 divisible-effort instances of
                                             phase 2b (read by experiment S1)
    results/phase2b/phase2b_int_reference.json
                                             exact integer values of the 24 3x3 instances
                                             of phase 2b (read by phase 3, section R2)
    results/phase2c/phase2c_instances.csv    one row per instance of S1 to S4 and of
                                             the scale test
    results/phase2c/phase2c_S5.csv           amount of effort
    results/phase2c/phase2c_S6.csv           accuracy and timing of a single signal
    results/phase2c/phase2c_S7.csv           deconfliction in the integer model
    results/phase3/phase3_implementation.csv divisible values and bounds, and exact values of
                                             the rounded integer policies (R1, R2, R4)
    results/phase3/phase3_deconfliction.csv  integer values with deconfliction that binds (R3)

Column glossary (values are probabilities of detection unless stated otherwise):
    V_OL, V_OL_bound      value of the best fixed plan found and the certified upper
                          bound on the optimal fixed-plan value
    V_A, V_A_bound        the same for the optimal adaptive policy
    P_pct                 100 (V_A / V_OL - 1), the price of not replanning
    W_OL, W_A, Gamma_rel  linear quantities; Gamma_rel = (W_A - W_OL) / W_OL
    Jensen_price          Jensen-corrected first-order price
    fluid_price           midpoint of the certified interval of the fluid price
    Delta_A, Delta_A_rel  Frank-Wolfe gap of the adaptive problem at the optimal fixed
                          plan, and Delta_A / V_OL
    saturation            V_OL / W_OL
    dispersion            dispersion of the expected exposure across regimes
    J_w                   bound of the platform-effect corollary
    RS, LA, LA_plus, STW, STWs, VPI
                          exact values of re-solving, one-epoch look-ahead, look-ahead
                          with the best second epoch, the rolling heuristic of Stewart
                          (simultaneous and sequential), and perfect information
    U0, U_fixed, U_LA     information-relaxation bounds: no penalty, linear penalty at
                          the fixed plan, linear penalty at the look-ahead plan
    LA_of_PLA, gap_LA     value of the look-ahead policy computed in the penalty run,
                          and the Frank-Wolfe gap of its plan on the tree of signals
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def load(phase, prefix):
    out = {}
    for fn in glob.glob(os.path.join(RES, phase, "ckpt", prefix + "*.json")):
        with open(fn) as fh:
            r = json.load(fh)
        out[(r["name"], r["method"])] = r
    return out


def fmt(x):
    if x is None:
        return ""
    return f"{x:.8g}" if isinstance(x, float) else x


# ---------------- phase 2b reference values ----------------
de = load("phase2b", "de_")
ref = {}
for (n, m), r in de.items():
    if m in ("OL", "VA") and r["case"]["fam"] in ("F1", "F2s") and not r["case"].get("scale"):
        d = ref.setdefault(n, {})
        d[m] = r["value"]
        d[m + "_bound"] = r["bound"]
ref = {n: ref[n] for n in sorted(ref)}
assert len(ref) == 74 and all(len(v) == 4 for v in ref.values()), len(ref)
with open(os.path.join(RES, "phase2b", "phase2b_reference.json"), "w") as fh:
    json.dump(dict(ref=ref, source="phase-2b run records (Frank-Wolfe tolerance 1e-4)"), fh, indent=0)
print("phase2b_reference.json:", len(ref), "instances")

# exact integer values of the 3x3 instances of phase 2b (read by phase 3, section R2)
iref = {}
for fn in sorted(glob.glob(os.path.join(RES, "phase2b", "ckpt", "int_*.json"))):
    with open(fn) as fh:
        r = json.load(fh)
    iref[r["name"]] = {k: r[k] for k in ("int_OL", "int_OL_bound", "int_OL_gap", "int_VA", "int_VA_bound",
                                         "int_VA_gap", "int_RS", "int_LA")}
with open(os.path.join(RES, "phase2b", "phase2b_int_reference.json"), "w") as fh:
    json.dump(dict(ref=iref, source="phase-2b run records, exact integer model (section 4)"), fh, indent=0)
print("phase2b_int_reference.json:", len(iref), "instances")

# ---------------- phase 2c ----------------
recs = load("phase2c", "c3_")


def g(n, m):
    return recs.get((n, m))


def val(n, m, k="value"):
    r = g(n, m)
    return r.get(k) if r else None


def price_2b(n):
    return ref[n]["VA"] / ref[n]["OL"] - 1


names = sorted({n for n, _ in recs})
p1 = [n for n in names
      if (n.startswith("F2s_") or (n.startswith("F1_") and "_q" not in n) or n.startswith("F2r_")
          or n.startswith("F1slow_") or n.startswith("F2big_"))]
cols = ["instance", "section", "V_OL", "V_OL_bound", "V_A", "V_A_bound", "P_pct", "P_phase2b_pct",
        "W_OL", "W_A", "Gamma_rel", "Jensen_price", "fluid_price", "Delta_A", "Delta_A_rel",
        "saturation", "dispersion", "J_w", "RS", "LA", "LA_plus", "STW", "STWs", "VPI",
        "U0", "U_fixed", "U_LA", "LA_of_PLA", "gap_LA"]
rows = []
for n in p1:
    sec = ("S1" if (n.startswith("F2s_") or n.startswith("F1_")) else "S2" if n.startswith("F2r")
           else "S3" if n.startswith("F1slow") else "scale")
    if sec == "S1" and g(n, "PLA"):
        sec = "S1+S4"
    lin = g(n, "LIN")
    olv = val(n, "OL") if g(n, "OL") else (lin["value"] if lin else val(n, "PFX", "OL"))
    olb = val(n, "OL", "bound") if g(n, "OL") else (lin["bound"] if lin else val(n, "PFX", "OL_bound"))
    va, vab = val(n, "VA"), val(n, "VA", "bound")
    row = dict(instance=n, section=sec, V_OL=olv, V_OL_bound=olb, V_A=va, V_A_bound=vab,
               P_pct=(100 * (va / olv - 1) if va and olv else None),
               P_phase2b_pct=(100 * price_2b(n) if n in ref else None),
               RS=val(n, "RS"), LA=val(n, "LA"), LA_plus=val(n, "LAP"), STW=val(n, "STW"),
               STWs=val(n, "STWS"), VPI=val(n, "VPI"), U0=val(n, "U0"), U_fixed=val(n, "PFX"),
               U_LA=val(n, "PLA"), LA_of_PLA=val(n, "PLA", "LA"), gap_LA=val(n, "PLA", "gap"))
    if lin:
        row.update(W_OL=lin["W_OL"], W_A=lin["W_A"], Gamma_rel=lin["gam_rel"],
                   Jensen_price=lin["jensen_price"], fluid_price=0.5 * (lin["fluid_lo"] + lin["fluid_hi"]),
                   Delta_A=lin["Delta_A"], Delta_A_rel=lin["Delta_A"] / lin["value"],
                   saturation=lin["sat"], dispersion=lin["disp"], J_w=lin["J_w"])
    rows.append(row)
with open(os.path.join(RES, "phase2c", "phase2c_instances.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: fmt(r.get(k)) for k in cols})
print("phase2c_instances.csv:", len(rows), "rows;",
      {s: sum(r["section"] == s for r in rows) for s in ("S1", "S1+S4", "S2", "S3", "scale")})

# S5: amount of effort
s5 = [n for n in names if n.startswith("F1c")]
with open(os.path.join(RES, "phase2c", "phase2c_S5.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "kappa", "design", "seed", "c", "V_OL", "V_A", "P_pct", "Gamma_rel_pct",
                "Delta_A_rel_pct", "V_OL_over_W_OL", "capture_LA", "capture_RS"])
    for n in s5:
        lin, va, la, rs = g(n, "LIN"), g(n, "VA"), g(n, "LA"), g(n, "RS")
        c = lin["case"]
        ol = lin["value"]
        den = va["value"] - ol
        w.writerow([n, c["kappa"], c["label"], c["seed"], c["c"], f"{ol:.6f}", f"{va['value']:.6f}",
                    f"{100 * (va['value'] / ol - 1):.4f}", f"{100 * lin['gam_rel']:.4f}",
                    f"{100 * lin['Delta_A'] / ol:.4f}", f"{lin['sat']:.4f}",
                    f"{(la['value'] - ol) / den:.4f}", f"{(rs['value'] - ol) / den:.4f}"])
print("phase2c_S5.csv:", len(s5), "rows")

# S6: accuracy and timing of a single signal (all 20 runs share the fixed plan)
s6 = [n for n in names if n.startswith("F1_r6_T8_J2_k4_q")]
vol = g("F1_r6_T8_J2_k4_q0.55t1_s0", "OL")["value"]
price = {}
for n in s6:
    va = g(n, "VA")
    c = va["case"]
    price[(c["acc"], c["epochs"][0])] = va["value"] - vol
with open(os.path.join(RES, "phase2c", "phase2c_S6.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["q", "tau", "V_OL", "V_A", "V_A_bound", "price", "P_pct", "price_over_price_q1",
                "two_q_minus_1_squared"])
    for (q, t) in sorted(price):
        va = g(f"F1_r6_T8_J2_k4_q{q}t{t}_s0", "VA")
        w.writerow([q, t, f"{vol:.6f}", f"{va['value']:.6f}", f"{va['bound']:.6f}", f"{price[(q, t)]:.6f}",
                    f"{100 * price[(q, t)] / vol:.4f}", f"{price[(q, t)] / price[(1.0, t)]:.4f}",
                    f"{(2 * q - 1) ** 2:.4f}"])
print("phase2c_S6.csv:", len(price), "rows")

# S7: deconfliction in the integer model
s7 = sorted({n.rsplit("_", 1)[0] for n in names if n.startswith("F1p_")})
with open(os.path.join(RES, "phase2c", "phase2c_S7.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "deconfliction", "V_OL", "V_OL_bound", "V_A", "V_A_bound", "P_pct", "gap_OL",
                "gap_VA", "time_s", "Gamma_rel_divisible", "V_OL_divisible"])
    for b in s7:
        for tag in ("dc", "nd"):
            r, ln = g(b + "_" + tag, "INT"), g(b + "_nd", "LIN")
            w.writerow([b, tag == "dc", f"{r['int_OL']:.6f}", f"{r['int_OL_bound']:.6f}", f"{r['value']:.6f}",
                        f"{r['bound']:.6f}", f"{100 * (r['value'] / r['int_OL'] - 1):.4f}",
                        f"{r['int_OL_gap']:.2e}", f"{r['int_VA_gap']:.2e}", f"{r['time']:.0f}",
                        f"{ln['gam_rel']:.1e}", f"{ln['value']:.6f}"])
print("phase2c_S7.csv:", 2 * len(s7), "rows")

# ---------------- phase 3 ----------------
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import asw_cases as C  # noqa: E402
from asw_exp4 import key4  # noqa: E402


def rec4(case, method):
    fn = os.path.join(RES, "phase3", "ckpt", key4(case, method) + ".json")
    if not os.path.exists(fn):
        return None
    with open(fn) as fh:
        return json.load(fh)


with open(os.path.join(RES, "phase3", "phase3_implementation.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "section", "deconfliction", "div_V_OL", "div_V_OL_bound", "div_V_A", "div_V_A_bound",
                "int_OL_rounded", "int_VA_rounded", "int_LA_rounded", "best_from", "int_OL_exact", "int_VA_exact"])
    n = 0
    for sec, cases in (("R1", C.R1), ("R2", C.R2)):
        for c in cases:
            r, rl = rec4(c, "RND"), rec4(c, "RLA")
            if not r:
                continue
            ex = r.get("int_exact", {})
            w.writerow([r["name"], sec, r["decon"], f"{r['de_OL']:.6f}", f"{r['de_OL_bound']:.6f}", f"{r['de_VA']:.6f}",
                        f"{r['de_VA_bound']:.6f}", f"{r['int_OL_round']:.6f}", f"{r['int_VA_round']:.6f}",
                        f"{rl['int_LA_round']:.6f}" if rl else "", r["round_VA"]["best_from"],
                        f"{ex['int_OL']:.6f}" if ex else "", f"{ex['int_VA']:.6f}" if ex else ""])
            n += 1
print("phase3_implementation.csv:", n, "rows")
with open(os.path.join(RES, "phase3", "phase3_deconfliction.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["instance", "deconfliction", "V_OL", "V_OL_bound", "V_A", "V_A_bound", "P_pct", "time_s"])
    n = 0
    for c in C.R3:
        r = rec4(c, "INT")
        if not r:
            continue
        w.writerow([r["name"], c["decon"], f"{r['int_OL']:.6f}", f"{r['int_OL_bound']:.6f}", f"{r['value']:.6f}",
                    f"{r['bound']:.6f}", f"{100 * (r['value'] / r['int_OL'] - 1):.4f}", f"{r['time']:.0f}"])
        n += 1
print("phase3_deconfliction.csv:", n, "rows")
