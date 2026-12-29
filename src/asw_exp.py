"""asw_exp.py -- experiment drivers of the ASW pilot (phase 2a).

Every unit of work (one instance x one method) is checkpointed as a JSON file,
so that `Run all` resumes without repeating finished work.
"""
import json
import os
import time
import traceback

import numpy as np

import asw_core as A


class Runner:
    def __init__(self, base):
        self.base = base
        self.ckdir = os.path.join(base, "ckpt")
        os.makedirs(self.ckdir, exist_ok=True)
        self.log_path = os.path.join(base, "run_log.txt")

    def log(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(self.log_path, "a") as fh:      # open and close each line
            fh.write(line + "\n")

    def _path(self, key):
        return os.path.join(self.ckdir, key.replace("/", "_") + ".json")

    def done(self, key):
        return os.path.exists(self._path(key))

    def load(self, key):
        with open(self._path(key)) as fh:
            return json.load(fh)

    def save(self, key, obj):
        with open(self._path(key), "w") as fh:
            json.dump(obj, fh, indent=1, default=float)

    def all_records(self, prefix):
        out = []
        for fn in sorted(os.listdir(self.ckdir)):
            if fn.startswith(prefix) and fn.endswith(".json"):
                with open(os.path.join(self.ckdir, fn)) as fh:
                    out.append(json.load(fh))
        return out


# ----------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------
TABLE = {"V_OL": 0.185398148148, "V({0,2})": 0.194617085648,
         "V({0,1,2})": 0.199637178241, "V_RS({0,2})": 0.194617085648,
         "V_RS({0,1,2})": 0.197531996914, "V_RS({0,1,2,3})": 0.197840852469,
         "V_A": 0.199906250463, "U1": 0.210557255556, "U0": 0.221291679012,
         "V_PI": 0.260745679012}


def validate_table(R):
    inst = A.paper_3x3()
    pl = A.Planner(inst, time_limit=300, gap=1e-9)
    got = {
        "V_OL": A.evaluate_policy(inst, [0], pl.open_loop)[0],
        "V({0,2})": A.value_schedule(pl, [0, 2])["value"],
        "V({0,1,2})": A.value_schedule(pl, [0, 1, 2])["value"],
        "V_RS({0,2})": A.evaluate_policy(inst, [0, 2], pl.open_loop)[0],
        "V_RS({0,1,2})": A.evaluate_policy(inst, [0, 1, 2], pl.open_loop)[0],
        "V_RS({0,1,2,3})": A.evaluate_policy(inst, [0, 1, 2, 3], pl.open_loop)[0],
        "V_A": A.value_adaptive(pl)["value"],
        "U1": A.bound_U1(pl)["value"],
        "U0": A.bound_U0(pl)["value"],
        "V_PI": A.value_pi(pl)["value"],
    }
    ok = True
    for k, v in TABLE.items():
        flag = abs(got[k] - v) < 1e-7
        ok = ok and flag
        R.log(f"  3x3 {k:16s} {got[k]:.9f} expected {v:.9f} {'OK' if flag else 'MISMATCH'}")
    return ok, got


def validate_bruteforce(R, trials=3, seed=7):
    rng = np.random.default_rng(seed)
    ok = True
    for trial in range(trials):
        r, T, J, n = 3, 3, 2, 9
        adj = [A.grid_adj(r, r, 1, "manhattan"), A.grid_adj(r, r, 1, "chebyshev")]
        p0 = rng.dirichlet(np.ones(n))
        M = A.markov_grid(r, r, 0.4, drift=tuple(rng.uniform(-1, 1, 2)))
        g = rng.uniform(0.05, 0.9, size=(2, J, T, n))
        sig = {1: A.confusion(2, 0.75), 2: A.confusion(2, 0.9)}
        inst = A.Instance(f"tiny{trial}", n, adj, T, (7, 1), p0, M, [0.6, 0.4],
                          g, sig, meta=dict(decon=True))
        pl = A.Planner(inst, time_limit=300, gap=1e-9)

        def bf_ol(s, prefix, ys, inst=inst):
            return A.bf_open_loop(inst, s, prefix, A.posterior(inst, ys))[0]

        pairs = {
            "V_OL": (A.evaluate_policy(inst, [0], pl.open_loop)[0],
                     A.bf_value_schedule(inst, [0])),
            "V(0,2)": (A.value_schedule(pl, [0, 2])["value"],
                       A.bf_value_schedule(inst, [0, 2])),
            "V_A": (A.value_adaptive(pl)["value"],
                    A.bf_value_schedule(inst, [0, 1, 2])),
            "RS": (A.evaluate_policy(inst, [0, 1, 2], pl.open_loop)[0],
                   A.evaluate_policy(inst, [0, 1, 2], bf_ol)[0]),
        }
        for k, (a, b) in pairs.items():
            flag = abs(a - b) < 1e-8
            ok = ok and flag
            R.log(f"  brute {trial} {k:7s} engine={a:.10f} brute={b:.10f} "
                  f"{'OK' if flag else 'MISMATCH'}")
    return ok


# ----------------------------------------------------------------------------
# instances
# ----------------------------------------------------------------------------
def make_case(case):
    if case["fam"] == "F1":
        sigcfg = dict(kind="epochs", epochs=case.get("epochs", [2, 4]),
                      acc=case.get("acc", 0.8),
                      label=case.get("label", "A2"))
        return A.f1_instance(case["r"], case.get("kappa", 4), sigcfg,
                             case.get("seed", 0), T=case["T"], J=case["J"])
    return A.make_f2(case["r"], case["T"], acc=case.get("acc", 0.8),
                     variant=case.get("variant", 0), epochs=case.get("epochs"))


def case_key(case):
    return "_".join(f"{k}{case[k]}" for k in sorted(case))


# ----------------------------------------------------------------------------
# scale curve
# ----------------------------------------------------------------------------
def scale_ol(R, case, engine, tl):
    key = f"scaleOL_{engine}_{case_key(case)}"
    if R.done(key):
        return R.load(key)
    inst = make_case(case)
    errs = inst.validate()
    if errs:
        raise ValueError(f"{inst.name}: {errs}")
    A.ENGINE["name"] = engine
    pl = A.Planner(inst, time_limit=tl, gap=1e-6)
    t = time.time()
    plan = pl.open_loop(0, (), {})
    val = float((inst.prior * A.plan_P(inst, plan)).sum())
    st = pl.stats[-1]
    rec = dict(section="scale_ol", engine=engine, case=case, name=inst.name,
               value=val, bound=st["bound"], gap=st["gap"], time=time.time() - t,
               nvars=st["nvars"], nrows=st["nrows"], solver=st["solver"],
               fw_ub=st.get("fw_ub"))
    A.ENGINE["name"] = "hybrid"
    R.save(key, rec)
    R.log(f"  OL[{engine}] {inst.name}: value {val:.5f} bound {st['bound']:.5f} "
          f"gap {st['gap']:.4f} time {rec['time']:.0f}s vars {st['nvars']}")
    return rec


def scale_va(R, case, tl):
    key = f"scaleVA_{case_key(case)}"
    if R.done(key):
        return R.load(key)
    inst = make_case(case)
    A.ENGINE["name"] = "hybrid"
    pl = A.Planner(inst, time_limit=tl, gap=1e-6)
    t = time.time()
    va = A.value_adaptive(pl)
    st = pl.stats[-1]
    rec = dict(section="scale_va", case=case, name=inst.name, value=va["value"],
               bound=va["bound"], gap=st["gap"], time=time.time() - t,
               nvars=st["nvars"], nrows=st["nrows"], solver=st["solver"],
               fw_ub=st.get("fw_ub"), leaves=len(A.signal_leaves(inst, inst.sig_periods)))
    R.save(key, rec)
    R.log(f"  V_A {inst.name}: value {va['value']:.5f} bound {va['bound']:.5f} "
          f"gap {st['gap']:.4f} time {rec['time']:.0f}s vars {st['nvars']}")
    return rec


# ----------------------------------------------------------------------------
# pilot of policies
# ----------------------------------------------------------------------------
METHODS = ["OL", "NOM", "CE", "RS", "LA", "VA", "VPI", "U0"]


def pilot_method(R, case, method, tl):
    key = f"pilot_{method}_{case_key(case)}"
    if R.done(key):
        return R.load(key)
    inst = make_case(case)
    A.ENGINE["name"] = "hybrid"
    pl = A.Planner(inst, time_limit=tl, gap=1e-6)
    sched = [0] + inst.sig_periods
    t = time.time()
    extra = {}
    if method == "OL":
        v = A.evaluate_policy(inst, [0], pl.open_loop)[0]
    elif method == "NOM":
        v = A.evaluate_policy(inst, [0], pl.nom)[0]
    elif method == "CE":
        v = A.evaluate_policy(inst, sched, pl.ce)[0]
    elif method == "RS":
        v = A.evaluate_policy(inst, sched, pl.open_loop)[0]
    elif method == "LA":
        v = A.evaluate_policy(inst, sched, pl.lookahead)[0]
    elif method == "VA":
        r = A.value_adaptive(pl)
        v, extra = r["value"], dict(va_bound=r["bound"])
    elif method == "VPI":
        v = A.value_pi(pl)["value"]
    elif method == "U0":
        r = A.bound_U0(pl)
        v, extra = r["value"], dict(groups=r["groups"])
    else:
        raise ValueError(method)
    gaps = [s["gap"] for s in pl.stats] or [0.0]
    rec = dict(section="pilot", case=case, name=inst.name, method=method,
               value=float(v), time=time.time() - t, solves=len(pl.stats),
               max_gap=float(max(gaps)),
               bound0=float(pl.stats[0]["bound"]) if pl.stats else None, **extra)
    R.save(key, rec)
    R.log(f"  {method:4s} {inst.name}: {v:.5f}  solves {len(pl.stats)}  max gap "
          f"{max(gaps):.4f}  time {rec['time']:.0f}s")
    return rec


def run_safely(R, fn, *args):
    try:
        return fn(R, *args)
    except Exception as exc:  # noqa: BLE001 -- one failure must not stop the rest
        R.log(f"  ERROR in {fn.__name__}{args[:1]}: {exc!r}")
        R.log(traceback.format_exc().replace("\n", " | "))
        return None


# ----------------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------------
def summarize(R):
    lines = []
    sc = R.all_records("scaleOL_")
    if sc:
        lines.append("== Scale: fixed plan (OL) ==")
        lines.append(f"{'instance':34s} {'engine':7s} {'value':>8s} {'bound':>8s} "
                     f"{'gap':>7s} {'sec':>6s} {'vars':>6s}")
        for r in sorted(sc, key=lambda r: (r["name"], r["engine"])):
            lines.append(f"{r['name']:34s} {r['engine']:7s} {r['value']:8.5f} "
                         f"{r['bound']:8.5f} {r['gap']:7.4f} {r['time']:6.0f} "
                         f"{r['nvars']:6d}")
    sv = R.all_records("scaleVA_")
    if sv:
        lines.append("")
        lines.append("== Scale: adaptive optimum (extensive form) ==")
        lines.append(f"{'instance':34s} {'leaves':>5s} {'value':>8s} {'bound':>8s} "
                     f"{'gap':>7s} {'sec':>6s} {'vars':>6s}")
        for r in sorted(sv, key=lambda r: r["name"]):
            lines.append(f"{r['name']:34s} {r['leaves']:5d} {r['value']:8.5f} "
                         f"{r['bound']:8.5f} {r['gap']:7.4f} {r['time']:6.0f} "
                         f"{r['nvars']:6d}")
    pi = R.all_records("pilot_")
    if pi:
        lines.append("")
        lines.append("== Policy pilot (exact value of each policy) ==")
        by = {}
        for r in pi:
            by.setdefault(r["name"], {})[r["method"]] = r
        hdr = f"{'instance':34s} " + " ".join(f"{m:>8s}" for m in METHODS)
        lines.append(hdr + "   VA_inf   VA_sup   price_pol   price_max     max_gap")
        for name in sorted(by):
            d = by[name]
            vals = [d[m]["value"] if m in d else float("nan") for m in METHODS]
            ol = max([d[m]["value"] for m in ("OL", "NOM") if m in d]
                     or [float("nan")])           # best fixed plan found
            best = max(d[m]["value"] for m in ("RS", "LA", "CE") if m in d) \
                if any(m in d for m in ("RS", "LA", "CE")) else float("nan")
            ub = min([d["VA"].get("va_bound", np.inf) if "VA" in d else np.inf,
                      d["U0"]["value"] if "U0" in d else np.inf])
            mg = max(r["max_gap"] for r in d.values())
            lo = max([d[m]["value"] for m in ("VA", "RS", "LA", "CE") if m in d]
                     or [float("nan")])
            lines.append(f"{name:34s} " + " ".join(f"{v:8.5f}" for v in vals) +
                         f"  {lo:7.5f}  {ub:7.5f}"
                         f"   {100 * (best - ol) / ol:9.2f}%  {100 * (ub - ol) / ol:9.2f}%"
                         f"  {mg:9.4f}")
        lines.append("VA_inf: best exact value of an adaptive policy (VA, RS, LA or CE); "
                     "VA_sup: min(solver bound on VA, U0).")
        lines.append("Reference OL: the best fixed plan found (OL or NOM).")
        lines.append("price_pol: best implementable policy (RS, LA or CE) over OL; "
                     "price_max: certified upper bound on (V_A - V_OL)/V_OL, "
                     "using the exact value of the fixed plan found.")
    txt = "\n".join(lines)
    with open(os.path.join(R.base, "all_summaries.txt"), "w") as fh:
        fh.write(txt + "\n")
    return txt
