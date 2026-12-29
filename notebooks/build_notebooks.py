"""Build the five experiment notebooks from the modules in ../src.

    python3 build_notebooks.py

Each notebook embeds the modules with %%writefile, so that it runs on its own in Google
Colab or in a local Jupyter session.  The four notebooks are the phases of the
computational study of the paper:

    phase2a_integer_pilot.ipynb     integer model: validation, scale, and a pilot of policies
    phase2b_divisible_study.ipynb   divisible effort: F1, F2s, scale, exact integer validation
    phase2c_priority1.ipynb         experiments S1 to S4 (linear quantities, exact platform
                                    effect, look-ahead stress test, linear penalty)
    phase2c_priority2.ipynb         experiments S5 to S7 (amount of effort, accuracy and
                                    timing of a signal, deconfliction)
    phase3_integer_implementation.ipynb
                                    sections R1 to R4 (integer implementation of divisible
                                    solutions, deconfliction that binds)

Every unit of work (one instance and one method) is saved as a JSON record in ckpt/, so
that running the notebook again resumes an interrupted run without repeating work.
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "src")
DATA = os.path.join(HERE, "..", "results", "phase2b")   # embedded reference values


def read(name):
    path = os.path.join(DATA if name.endswith(".json") else SRC, name)
    with open(path) as fh:
        return fh.read()


ENV = """# ---------------- environment, solver license and packages ----------------
# On Google Colab the working folder is placed in Google Drive, so that a run that is
# interrupted can be resumed; elsewhere it is a local folder.  A Gurobi license file named
# gurobi.lic is used if one is found in Drive (or through GRB_LICENSE_FILE); otherwise the
# integer programs are solved with HiGHS.
import glob, subprocess
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/asw-replanning/{phase}'
    lic = glob.glob('/content/drive/MyDrive/**/gurobi.lic', recursive=True)
    if lic:
        os.environ['GRB_LICENSE_FILE'] = lic[0]
        print('Gurobi license:', lic[0])
    else:
        print('No gurobi.lic found: the integer programs use HiGHS')
    for pkg, mod in (('gurobipy', 'gurobipy'), ('highspy', 'highspy')):
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=False)
else:
    BASE = os.path.abspath('./asw_{phase}_local')
os.makedirs(BASE, exist_ok=True)
os.chdir(BASE)
print('Working folder:', BASE)"""

GUROBI = """def gurobi_full():
    \"\"\"True if Gurobi solves a model larger than the size-limited license allows.\"\"\"
    try:
        import gurobipy as gp
        gp.setParam('OutputFlag', 0)
        m = gp.Model()
        x = m.addVars(2500)
        m.addConstr(x.sum() <= 1)
        m.setObjective(x.sum(), gp.GRB.MAXIMIZE)
        m.optimize()
        return True, gp.gurobi.version()
    except Exception as exc:
        return False, repr(exc)
"""

THREADS = """import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')      # one thread per process: units run in parallel
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
IN_COLAB = 'google.colab' in sys.modules
DRY = not IN_COLAB            # outside Colab: a minimal test run with tiny instances
"""

FAMILIES = """F2S = [dict(fam='F2s', r=7, T=10, acc=0.8, rho=rho, lam=lam, variant=v)
       for rho in (0.0, 0.5, 1.0) for lam in (0.0, 0.25, 0.5) for v in (0, 1)] + \\
      [dict(fam='F2s', r=7, T=10, acc=1.0, rho=rho, lam=lam, variant=0)
       for rho in (0.0, 1.0) for lam in (0.0, 0.5)]
DESIGNS = dict(A1=([2], 1.0), A2=([2, 4], 0.8), A3=([5], 0.8), A4=([2, 4], 0.65))
F1M = [dict(fam='F1', r=6, T=8, J=2, kappa=k, epochs=DESIGNS[d][0], acc=DESIGNS[d][1], label=d, seed=s)
       for k in (1.5, 2, 4, 8) for d in ('A1', 'A2', 'A3', 'A4') for s in (0, 1, 2)]
F1L = [dict(fam='F1', r=8, T=10, J=3, kappa=k, epochs=DESIGNS[d][0], acc=DESIGNS[d][1], label=d, seed=0)
       for k in (2, 4) for d in ('A1', 'A2')]
"""

PHASE2C_FAMILIES = FAMILIES + """S1 = F2S + F1M + F1L          # the 74 divisible-effort instances of phase 2b
# S2: exact platform effect on the rates (family F2r), 7x7, T = 10, signals after periods 2 and 5
S2 = [dict(fam='F2r', r=7, T=10, acc=acc, rho=rho, variant=v, epochs=[2, 5])
      for rho in (0.0, 0.5, 1.0) for v in (0, 1) for acc in (0.8, 1.0)]
# S3: slow searchers from a corner (family F1slow), 6x6, T = 8, J = 2; design A5 = (accuracy 0.6
#     after period 1, perfect after 4), A6 = (0.6 after 1, 0.8 after 3, perfect after 5); seeds 0 to 3
S3 = [dict(fam='F1slow', r=6, T=8, J=2, kappa=k, label=d, seed=s)
      for d in ('A5', 'A6') for k in (2, 4) for s in (0, 1, 2, 3)]
# S4: linear penalty; F1 6x6 with kappa 4 and 8, A1 and A2, seeds 0-2; F2s accuracy 0.8,
#     lam 0 and 0.5, rho 0 and 1, variants 0 and 1
S4 = [c for c in F1M if c['kappa'] in (4, 8) and c['label'] in ('A1', 'A2')] + \\
     [c for c in F2S if c['acc'] == 0.8 and c['lam'] in (0.0, 0.5) and c['rho'] in (0.0, 1.0)]
# scale test: F2 10x10, T = 12, ternary signals after periods 2, 5 and 8 (27 leaves);
#     with two signals after period 5 (81 leaves)
SCALE = [dict(fam='F2big', r=10, T=12, acc=0.8, epochs=[2, 5, 8]),
         dict(fam='F2big', r=10, T=12, acc=0.8, epochs=[2, 5, 8], double_at=5)]
"""

PHASE2C_DRY = """    S1 = [dict(fam='F2s', r=3, T=5, acc=0.8, rho=0.0, lam=0.5, variant=0, epochs=[2, 3]),
          dict(fam='F1', r=4, T=5, J=2, kappa=4, epochs=[2, 3], acc=0.8, label='A2', seed=0)]
    S2 = [dict(fam='F2r', r=3, T=5, acc=acc, rho=0.5, variant=0, epochs=[2, 3]) for acc in (0.8, 1.0)]
    S3 = [dict(fam='F1slow', r=4, T=6, J=2, kappa=4, label=d, seed=0) for d in ('A5', 'A6')]
    S4 = [S1[1], S1[0]]
    SCALE = [dict(fam='F2big', r=3, T=6, acc=0.8, epochs=[1, 3, 4]),
             dict(fam='F2big', r=3, T=6, acc=0.8, epochs=[1, 3, 4], double_at=3)]
"""


def notebook(cells, path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, path)
    print(os.path.basename(path), "written,", len(cells), "cells")


def md(cells, s):
    cells.append(nbf.v4.new_markdown_cell(s))


def code(cells, s):
    cells.append(nbf.v4.new_code_cell(s))


def embed(cells, names):
    for name in names:
        code(cells, f"%%writefile {name}\n" + read(name))


# =====================================================================================
# phase 2a
# =====================================================================================
c = []
md(c, """# Phase 2a: integer model, validation, scale and a pilot of policies

1. Validates the engine: it reproduces the values of the $3\\times3$ instance of the paper and agrees with brute force.
2. Measures up to which size the fixed-plan problem and the extensive form of the adaptive problem are solved to optimality.
3. Runs a small pilot of policies (fixed plan, nominal plan, most likely regime, re-solving, one-epoch look-ahead) with their exact values.

Run all cells. Each finished unit is stored in `ckpt/`; running the notebook again resumes an interrupted run. The last cell writes `all_summaries.txt` and a zip archive of the records.""")
code(c, "# ---------------- configuration ----------------\n" + THREADS + """
RUN = dict(validation=True, estimate=True, scale_ol=True, pilot=True, scale_va=True)
TL_OL, TL_VA, TL_PLAN = 180, 600, 60      # time limits per solve (s)
BUDGET_H = dict(scale_ol=1.5, pilot=4.0, scale_va=2.5)  # time budget per section (h)
ENGINES = ['hybrid', 'linear']            # formulations compared in the scale test

SCALE_CASES = [dict(fam='F1', r=r, T=T, J=J) for (r, T, J) in
               [(4, 6, 2), (5, 6, 2), (5, 7, 2), (6, 7, 2), (6, 8, 2), (5, 7, 3)]] + \\
              [dict(fam='F2', r=r, T=T) for (r, T) in [(4, 6), (5, 7), (5, 8), (6, 8)]]
PILOT_CASES = [dict(fam='F1', r=4, T=6, J=2, kappa=k, epochs=ep, acc=acc, label=lab, seed=s)
               for k in (2, 4) for (ep, acc, lab) in (([2], 1.0, 'A1'), ([2, 4], 0.8, 'A2'))
               for s in (0, 1)] + \\
              [dict(fam='F2', r=4, T=6, acc=acc, variant=v) for acc in (0.8, 1.0) for v in (0, 1)]

if DRY:
    TL_OL, TL_VA, TL_PLAN = 20, 30, 20
    ENGINES = ['hybrid']
    SCALE_CASES = [dict(fam='F1', r=3, T=4, J=2), dict(fam='F2', r=3, T=4)]
    PILOT_CASES = [dict(fam='F1', r=3, T=4, J=2, kappa=4, epochs=[1, 2], acc=0.8, label='A2', seed=0),
                   dict(fam='F2', r=3, T=4, acc=0.8, variant=0)]
print('Colab:', IN_COLAB, '| test run:', DRY)""")
code(c, ENV.format(phase="phase2a"))
embed(c, ("asw_core.py", "asw_exp.py"))
code(c, """# ---------------- solver ----------------
import importlib, time
import numpy as np
import asw_core as A, asw_exp as E
importlib.reload(A); importlib.reload(E)
R = E.Runner(BASE)

""" + GUROBI + """
ok, info = gurobi_full()
A.SOLVER['name'] = 'gurobi' if ok else 'highs'
A.ENGINE['name'] = 'hybrid'
R.log(f'Solver: {A.SOLVER["name"]} ({info}) | test run: {DRY}')""")
code(c, """# ---------------- 1. validation (must pass before the study) ----------------
if RUN['validation']:
    if R.done('validation'):
        V = R.load('validation'); R.log(f'Validation already done: {V}')
    else:
        R.log('Validation: 3x3 instance of the paper')
        ok1, got = E.validate_table(R)
        R.log('Validation: brute force with two searchers')
        ok2 = E.validate_bruteforce(R)
        V = dict(table=ok1, brute=ok2)
        R.save('validation', V)
    if not (V['table'] and V['brute']):
        raise RuntimeError('Validation failed; see run_log.txt')
    R.log('Validation OK')""")
code(c, """# ---------------- 2. time estimate ----------------
if RUN['estimate']:
    t = time.time()
    rec = E.run_safely(R, E.scale_ol, SCALE_CASES[0], 'hybrid', TL_OL)
    dt = time.time() - t
    n_ol = len(SCALE_CASES) * len(ENGINES)
    worst = dict(scale_ol=n_ol * TL_OL / 3600, pilot=len(PILOT_CASES) * 25 * TL_PLAN / 3600,
                 scale_va=len(SCALE_CASES) * TL_VA / 3600)
    R.log(f'First scale case: {dt:.0f} s. Worst case per section (h): '
          + ', '.join(f'{k} {v:.1f} (budget {BUDGET_H[k]})' for k, v in worst.items()))
    R.log('Each section stops when its budget is exhausted; pending units resume on the next run.')""")
code(c, """# ---------------- 3. scale test: fixed plan ----------------
if RUN['scale_ol']:
    t0 = time.time()
    for case in SCALE_CASES:
        for eng in ENGINES:
            if time.time() - t0 > BUDGET_H['scale_ol'] * 3600:
                R.log('scale_ol: budget exhausted'); break
            E.run_safely(R, E.scale_ol, case, eng, TL_OL)""")
code(c, """# ---------------- 4. pilot of policies ----------------
if RUN['pilot']:
    t0 = time.time()
    stop = False
    for case in PILOT_CASES:
        for meth in E.METHODS:
            if time.time() - t0 > BUDGET_H['pilot'] * 3600:
                R.log('pilot: budget exhausted'); stop = True; break
            E.run_safely(R, E.pilot_method, case, meth, TL_PLAN)
        if stop:
            break""")
code(c, """# ---------------- 5. scale test: adaptive optimum ----------------
if RUN['scale_va']:
    t0 = time.time()
    for case in SCALE_CASES:
        if time.time() - t0 > BUDGET_H['scale_va'] * 3600:
            R.log('scale_va: budget exhausted'); break
        E.run_safely(R, E.scale_va, case, TL_VA)""")
code(c, """# ---------------- 6. summaries and archive ----------------
import shutil
txt = E.summarize(R)
print(txt)
zpath = shutil.make_archive(os.path.join(BASE, 'phase2a_records'), 'zip', root_dir=BASE, base_dir='ckpt')
R.log(f'Done. Summary: {os.path.join(BASE, "all_summaries.txt")}; records: {zpath}; log: {R.log_path}')""")
notebook(c, os.path.join(HERE, "phase2a_integer_pilot.ipynb"))

# =====================================================================================
# phase 2b
# =====================================================================================
c = []
md(c, """# Phase 2b: divisible-effort study

1. Validates the integer engine on the $3\\times3$ instance of the paper and the divisible-effort engine.
2. **Section 2.** Sweep of the three-platform family F2s: platform correlation $\\rho$ and spatial share $\\lambda$ of the regime effect.
3. **Section 3.** Grid family F1: regime contrast and signal design, three seeds.
4. **Section 4.** Exact validation of the integer model on small instances.
5. **Section 5.** Large F1 instances. **Section 6.** Pending units of the integer pilot. **Section 7.** Scale of the divisible-effort model.

Run all cells; a run that is interrupted resumes from `ckpt/`. Sections are in order of priority, and each can be switched off with its flag in `RUN`. The last cell writes `all_summaries.txt` and a zip archive of the records.""")
code(c, "# ---------------- configuration ----------------\n" + THREADS + """
RUN = dict(validation=True, estimate=True, f2_sweep=True, f1_main=True, int_small=True,
           f1_large=True, pilot_rest=True, scale=True)
BUDGET_H = dict(f2_sweep=4.0, f1_main=3.0, int_small=1.0, f1_large=1.0, pilot_rest=0.5, scale=1.5)
TMAX = 1800          # time limit per divisible-effort solve (s)
TL_INT = 300         # time limit per integer solve (s)
WORKERS = None       # None = all cores

""" + FAMILIES + """INTS = [dict(fam='F1', r=3, T=5, J=J, kappa=k, epochs=ep, acc=acc, label=lab, seed=s)
        for J in (1, 2) for k in (2, 4) for (ep, acc, lab) in (([2], 1.0, 'A1'), ([2, 3], 0.8, 'A2'))
        for s in (0, 1, 2)]
PILOT_REST = [(dict(fam='F2', r=4, T=6, acc=1.0, variant=v), m) for v in (0, 1) for m in ('RS', 'LA', 'U0')]
SCALE = [dict(fam='F2s', r=r, T=T, acc=0.8, rho=0.5, lam=0.25, variant=0, epochs=ep, scale=True)
         for (r, T, ep) in ((8, 10, [2, 5]), (10, 12, [2, 5]), (12, 12, [2, 5]), (10, 12, [2, 5, 8]))]

if DRY:
    BUDGET_H = {k: 0.25 for k in BUDGET_H}
    TMAX, TL_INT, WORKERS = 120, 60, 2
    F2S = [dict(fam='F2s', r=4, T=6, acc=0.8, rho=rho, lam=lam, variant=0, epochs=[2, 4])
           for (rho, lam) in ((0.0, 0.0), (1.0, 0.5))]
    F1M = [dict(fam='F1', r=4, T=6, J=2, kappa=4, epochs=[2, 4], acc=0.8, label='A2', seed=0)]
    INTS = [dict(fam='F1', r=3, T=4, J=1, kappa=4, epochs=[2], acc=1.0, label='A1', seed=0)]
    F1L = [dict(fam='F1', r=5, T=6, J=2, kappa=2, epochs=[2], acc=1.0, label='A1', seed=0)]
    PILOT_REST = [(dict(fam='F2', r=3, T=4, acc=1.0, variant=0), 'RS')]
    SCALE = [dict(fam='F2s', r=5, T=6, acc=0.8, rho=0.5, lam=0.25, variant=0, epochs=[2, 4], scale=True)]
print('Colab:', IN_COLAB, '| test run:', DRY, '| cores:', os.cpu_count())""")
code(c, ENV.format(phase="phase2b"))
embed(c, ("asw_core.py", "asw_exp.py", "asw_de.py", "asw_exp2.py"))
code(c, """# ---------------- solver and validation (must pass before the study) ----------------
import importlib, time
import numpy as np
import asw_core as A, asw_exp as E, asw_de as D, asw_exp2 as X
for mod in (A, E, D, X):
    importlib.reload(mod)
R = E.Runner(BASE)

""" + GUROBI + """
ok, info = gurobi_full()
A.SOLVER['name'] = 'gurobi' if ok else 'highs'
A.ENGINE['name'] = 'hybrid'
R.log(f'Integer solver: {A.SOLVER["name"]} ({info}) | test run: {DRY} | cores: {os.cpu_count()}')
if RUN['validation']:
    if R.done('validation2'):
        V = R.load('validation2'); R.log(f'Validation already done: {V}')
    else:
        R.log('Validation: 3x3 instance (integer engine)')
        ok1, _ = E.validate_table(R)
        R.log('Validation: divisible-effort engine')
        ok2 = X.validate_de(R)
        V = dict(table=ok1, de=ok2)
        R.save('validation2', V)
    if not (V['table'] and V['de']):
        raise RuntimeError('Validation failed; see run_log.txt')
    R.log('Validation OK')""")
code(c, """# ---------------- time estimate ----------------
if RUN['estimate']:
    case = F1M[0]
    t = time.time()
    for m in ('OL', 'VA'):
        E.run_safely(R, X.de_unit, case, m, TMAX)
    dt = time.time() - t
    w = WORKERS or os.cpu_count() or 1
    n2 = sum(len(X.methods_for(c)) for c in F2S)
    n3 = sum(len(X.methods_for(c)) for c in F1M)
    R.log(f'OL+VA of the first F1 instance: {dt:.0f} s. Units: section 2 = {n2}, section 3 = {n3}; '
          f'parallel processes: {w}.')
    R.log('Reference (one core): a complete F2s 7x7 instance takes about 12-15 min, an F1 6x6 about 3 min, '
          'an F1 8x8 about 10 min. Each section stops when its budget is exhausted.')""")
code(c, """# ---------------- 2. F2s sweep ----------------
if RUN['f2_sweep']:
    R.log('Section 2: F2s sweep')
    X.run_de_units(R, [(c, m) for c in F2S for m in X.methods_for(c)], TMAX, BUDGET_H['f2_sweep'], WORKERS)""")
code(c, """# ---------------- 3. F1 ----------------
if RUN['f1_main']:
    R.log('Section 3: F1')
    X.run_de_units(R, [(c, m) for c in F1M for m in X.methods_for(c)], TMAX, BUDGET_H['f1_main'], WORKERS)""")
code(c, """# ---------------- 4. exact integer validation (sequential) ----------------
if RUN['int_small']:
    R.log('Section 4: exact integer validation')
    t0 = time.time()
    for c in INTS:
        if time.time() - t0 > BUDGET_H['int_small'] * 3600:
            R.log('int_small: budget exhausted'); break
        E.run_safely(R, X.int_small_unit, c, TL_INT)""")
code(c, """# ---------------- 5. large F1 ----------------
if RUN['f1_large']:
    R.log('Section 5: large F1')
    X.run_de_units(R, [(c, m) for c in F1L for m in X.methods_for(c)], TMAX, BUDGET_H['f1_large'], WORKERS)""")
code(c, """# ---------------- 6. pending units of the integer pilot (sequential) ----------------
if RUN['pilot_rest']:
    R.log('Section 6: pending units of the integer pilot')
    t0 = time.time()
    for c, m in PILOT_REST:
        if time.time() - t0 > BUDGET_H['pilot_rest'] * 3600:
            R.log('pilot_rest: budget exhausted'); break
        E.run_safely(R, E.pilot_method, c, m, 60)""")
code(c, """# ---------------- 7. scale of the divisible-effort model ----------------
if RUN['scale']:
    R.log('Section 7: scale of the divisible-effort model')
    X.run_de_units(R, [(c, m) for c in SCALE for m in ('OL', 'VA')], TMAX, BUDGET_H['scale'], WORKERS)""")
code(c, """# ---------------- 8. summaries and archive ----------------
import shutil
txt = X.summarize2(R)
print(txt)
zpath = shutil.make_archive(os.path.join(BASE, 'phase2b_records'), 'zip', root_dir=BASE, base_dir='ckpt')
R.log(f'Done. Summary: {os.path.join(BASE, "all_summaries.txt")}; records: {zpath}; log: {R.log_path}')""")
notebook(c, os.path.join(HERE, "phase2b_divisible_study.ipynb"))

# =====================================================================================
# phase 2c, priority 1
# =====================================================================================
MODS2C = ("asw_core.py", "asw_exp.py", "asw_de.py", "asw_exp2.py", "asw_lin.py", "asw_exp3.py",
          "phase2b_reference.json")
c = []
md(c, """# Phase 2c, priority 1: experiments S1 to S4

The scenarios and criteria of these experiments were fixed before any of their values was seen. All of them use the divisible-effort model.

1. **Validation** of the divisible-effort engine of phase 2b and of the new code on tiny instances; the notebook stops if it fails.
2. **S1.** The 74 instances of phase 2b: optimal fixed plan and linear quantities ($W_{OL}$, $W_A$, $\\Gamma_A/W_{OL}$, Jensen-corrected price, fluid price, $\\Delta_A(x^\\circ)$, saturation, dispersion). The prices of phase 2b are read from `phase2b_reference.json`.
3. **S2.** Exact platform effect on the rates (family F2r): 12 instances.
4. **S3.** Stress test of the look-ahead policy with slow searchers (family F1slow), with $LA^+$ and the rolling heuristic of Stewart: 16 instances.
5. **S4.** Certificates with the linear penalty at the fixed plan and at the look-ahead plan, against $U_0$: 20 instances, and a scale test with 27 and 81 signal histories.

Run all cells; a run that is interrupted resumes from `ckpt/`. The last cell writes `all_summaries.txt` and a zip archive of the records.""")
code(c, "# ---------------- configuration ----------------\n" + THREADS + """
RUN = dict(validation=True, estimate=True, s1=True, s2=True, s3=True, s4=True, s4_scale=True)
BUDGET_H = dict(s1=1.0, s2=1.5, s3=2.0, s4=1.5, s4_scale=1.5)
TMAX = 1800          # time limit per tree program (s)
WORKERS = None       # None = all cores

""" + PHASE2C_FAMILIES + """
if DRY:
    BUDGET_H = {k: 0.25 for k in BUDGET_H}
    TMAX, WORKERS = 120, 2
""" + PHASE2C_DRY + """print('Colab:', IN_COLAB, '| test run:', DRY, '| cores:', os.cpu_count())
print('Instances: S1', len(S1), '| S2', len(S2), '| S3', len(S3), '| S4', len(S4), '| scale', len(SCALE))""")
code(c, ENV.format(phase="phase2c"))
embed(c, MODS2C)
code(c, """# ---------------- solver and validation (must pass before the study) ----------------
import importlib, time
import numpy as np
import asw_core as A, asw_exp as E, asw_de as D, asw_exp2 as X, asw_lin as L, asw_exp3 as X3
for mod in (A, E, D, X, L, X3):
    importlib.reload(mod)
R = X3.Runner(BASE)

""" + GUROBI + """
ok, info = gurobi_full()
A.SOLVER['name'] = 'gurobi' if ok else 'highs'
R.log(f'Phase 2c. Integer solver (not used in S1 to S4): {A.SOLVER["name"]} ({info}) | '
      f'test run: {DRY} | cores: {os.cpu_count()}')
if RUN['validation']:
    if R.done('validation3'):
        V = R.load('validation3'); R.log(f'Validation already done: {V}')
    else:
        R.log('Validation: divisible-effort engine of phase 2b (3x3 instance)')
        ok1 = X.validate_de(R)
        R.log('Validation: new code of phase 2c (tiny instances, about 3 minutes)')
        ok2 = X3.validate3(R)
        V = dict(de=ok1, phase2c=ok2)
        R.save('validation3', V)
    if not all(V.values()):
        raise RuntimeError('Validation failed; see run_log.txt')
    R.log('Validation OK')""")
code(c, """# ---------------- time estimate ----------------
# Runs and stores three real units and compares them with reference times on one core;
# REF_H is a rough estimate of the hours per section with two cores.
REF_S = {('S1', 'LIN'): 15.0, ('S2', 'OL'): 15.0, ('S2', 'VA'): 42.0}
REF_H = dict(s1=0.1, s2=0.9, s3=0.35, s4=1.1, s4_scale=1.9)
if RUN['estimate']:
    meas = {}
    for (sec, m), case in ((('S1', 'LIN'), S1[0]), (('S2', 'OL'), S2[0]), (('S2', 'VA'), S2[0])):
        rec = E.run_safely(R, X3.unit3, case, m, TMAX)
        if rec:
            meas[(sec, m)] = rec['time']
    fac = float(np.median([meas[k] / REF_S[k] for k in meas])) if meas else 1.0
    w = WORKERS or os.cpu_count() or 1
    R.log('Measured times (s): ' + ', '.join(f'{k[0]} {k[1]} {v:.0f}' for k, v in meas.items())
          + f' | factor against the reference: {fac:.2f} | parallel processes: {w}')
    tot = 0.0
    for s, h in REF_H.items():
        est = h * fac * 2 / w
        tot += est
        R.log(f'  {s}: about {est:.1f} h (section budget: {BUDGET_H[s]} h)')
    R.log(f'  estimated total: about {tot:.1f} h. Each section stops launching units when its budget '
          'is exhausted; pending units resume on the next run.')
    n = dict(s1=len(X3.units_s1(S1)), s2=len(X3.units_s2(S2)), s3=len(X3.units_s3(S3)),
             s4=len(X3.units_s4(S4)), s4_scale=len(X3.units_scale(SCALE)))
    R.log('Units per section: ' + ', '.join(f'{k} {v}' for k, v in n.items()))""")
code(c, """# ---------------- S1. the instances of phase 2b ----------------
if RUN['s1']:
    R.log('S1: optimal fixed plan and linear quantities of the phase-2b instances')
    X3.run_units(R, X3.units_s1(S1), TMAX, BUDGET_H['s1'], WORKERS)""")
code(c, """# ---------------- S2. exact platform effect ----------------
if RUN['s2']:
    R.log('S2: platform effect on the rates')
    X3.run_units(R, X3.units_s2(S2), TMAX, BUDGET_H['s2'], WORKERS)""")
code(c, """# ---------------- S3. stress test of the look-ahead ----------------
if RUN['s3']:
    R.log('S3: slow searchers; LA, LA+ and the rolling heuristic of Stewart')
    X3.run_units(R, X3.units_s3(S3), TMAX, BUDGET_H['s3'], WORKERS)""")
code(c, """# ---------------- S4. certificates with the linear penalty ----------------
if RUN['s4']:
    R.log('S4: linear penalty at the fixed plan and at the look-ahead plan, against U0')
    X3.run_units(R, X3.units_s4(S4), TMAX, BUDGET_H['s4'], WORKERS)""")
code(c, """# ---------------- S4, scale test (27 and 81 leaves) ----------------
if RUN['s4_scale']:
    R.log('S4: scale test')
    X3.run_units(R, X3.units_scale(SCALE), TMAX, BUDGET_H['s4_scale'], WORKERS)""")
code(c, """# ---------------- summaries and archive ----------------
import shutil
txt = X3.summarize3(R, S1, S2, S3, S4, SCALE, ref_path=os.path.join(BASE, 'phase2b_reference.json'))
print(txt)
zpath = shutil.make_archive(os.path.join(BASE, 'phase2c_records'), 'zip', root_dir=BASE, base_dir='ckpt')
R.log(f'Done. Summary: {os.path.join(BASE, "all_summaries.txt")}; records: {zpath}; log: {R.log_path}')""")
notebook(c, os.path.join(HERE, "phase2c_priority1.ipynb"))

# =====================================================================================
# phase 2c, priority 2
# =====================================================================================
c = []
md(c, """# Phase 2c, priority 2: amount of effort, signal accuracy and timing, deconfliction

This notebook uses the same working folder as priority 1, so the units already finished are not repeated.

1. **Validation** of the new code on tiny instances; the notebook stops if it fails.
2. **S5.** Amount of effort: F1 $6\\times6$ with every rate multiplied by $c\\in\\{0.25,0.5,1,2,4\\}$ (family F1c, 40 runs).
3. **S6.** Accuracy and timing of a single signal: $q\\in\\{0.55,0.65,0.8,0.9,1\\}$ and $\\tau\\in\\{1,2,4,6\\}$ (family F1q, 20 runs).
4. **S7.** Deconfliction in the integer model, with and without the constraint of one searcher per cell: $3\\times3$, $T=4$, $J=2$, 12 instances (family F1p). The size was reduced from $4\\times4$, at which the integer problem does not close, before the experiment was run.
5. **S4.** Units of S4 that were not finished in priority 1.

Run all cells; a run that is interrupted resumes from `ckpt/`. Only S7 uses an integer solver. The last cell writes `all_summaries.txt`, now covering all of phase 2c, and a zip archive of the records.""")
code(c, "# ---------------- configuration ----------------\n" + THREADS + """
RUN = dict(validation=True, estimate=True, s5=True, s6=True, s7=True, s4=True)
BUDGET_H = dict(s5=2.5, s6=0.5, s7=1.5, s4=3.0)
TMAX = 1800          # time limit per tree program (s)
S7_R, S7_T, S7_J, S7_SEEDS = 3, 4, 2, (0, 1, 2, 3, 4, 5)   # design of S7
WORKERS = None       # None = all cores

""" + PHASE2C_FAMILIES + """# ---- priority 2 ----
# S5: F1 6x6, T = 8, J = 2, kappa 2 and 4, designs A1 and A2, seeds 0 and 1, rates times c
S5 = [dict(fam='F1c', r=6, T=8, J=2, kappa=k, epochs=DESIGNS[d][0], acc=DESIGNS[d][1], label=d, seed=s, c=c)
      for k in (2, 4) for d in ('A1', 'A2') for s in (0, 1) for c in (0.25, 0.5, 1, 2, 4)]
# S6: F1 6x6, T = 8, J = 2, kappa 4, seed 0, one signal of accuracy q after period tau
S6 = [dict(fam='F1', r=6, T=8, J=2, kappa=4, epochs=[tau], acc=q, label=f'q{q}t{tau}', seed=0)
      for tau in (1, 2, 4, 6) for q in (0.55, 0.65, 0.8, 0.9, 1.0)]
# S7: integer model, pure platform effect, perfect signal after period 2, with (dc) and without (nd) deconfliction
S7 = [dict(fam='F1p', r=S7_R, T=S7_T, J=S7_J, kappa=k, seed=s, decon=dc, sig_t=2)
      for k in (2, 4) for s in S7_SEEDS for dc in (True, False)]

if DRY:
    BUDGET_H = {k: 0.25 for k in BUDGET_H}
    TMAX, WORKERS = 120, 2
""" + PHASE2C_DRY + """    S5 = [dict(fam='F1c', r=4, T=5, J=2, kappa=4, epochs=[2, 3], acc=0.8, label='A2', seed=0, c=c)
          for c in (0.25, 1, 4)]
    S6 = [dict(fam='F1', r=3, T=5, J=2, kappa=4, epochs=[tau], acc=q, label=f'q{q}t{tau}', seed=0)
          for tau in (1, 3) for q in (0.65, 1.0)]
    S7 = [dict(fam='F1p', r=2, T=3, J=2, kappa=2, seed=0, decon=dc, sig_t=1) for dc in (True, False)]
print('Colab:', IN_COLAB, '| test run:', DRY, '| cores:', os.cpu_count())
print('Instances: S5', len(S5), '| S6', len(S6), '| S7', len(S7), '| S4', len(S4))""")
code(c, ENV.format(phase="phase2c"))
embed(c, MODS2C)
code(c, """# ---------------- solver and validation (must pass before the study) ----------------
import importlib, time
import numpy as np
import asw_core as A, asw_exp as E, asw_de as D, asw_exp2 as X, asw_lin as L, asw_exp3 as X3
for mod in (A, E, D, X, L, X3):
    importlib.reload(mod)
R = X3.Runner(BASE)

""" + GUROBI + """
ok, info = gurobi_full()
if DRY and not ok:                     # test run: the size-limited license suffices for tiny instances
    try:
        import gurobipy
        ok, info = True, 'size-limited license (test run)'
    except ImportError:
        pass
A.SOLVER['name'] = 'gurobi' if ok else 'highs'
R.log(f'Phase 2c, priority 2. Integer solver (S7): {A.SOLVER["name"]} ({info}) | '
      f'test run: {DRY} | cores: {os.cpu_count()}')
if RUN['validation']:
    if R.done('validation3'):
        V = R.load('validation3'); R.log(f'Validation already done: {V}')
    else:
        R.log('Validation: divisible-effort engine of phase 2b (3x3 instance)')
        ok1 = X.validate_de(R)
        R.log('Validation: new code of phase 2c (tiny instances, about 3 minutes)')
        ok2 = X3.validate3(R)
        V = dict(de=ok1, phase2c=ok2)
        R.save('validation3', V)
    if R.done('validation_p2'):
        V2 = R.load('validation_p2'); R.log(f'Validation of priority 2 already done: {V2}')
    else:
        R.log('Validation: code of priority 2 (S5, S6 and S7; about 5 minutes)')
        V2 = dict(p2=X3.validate_p2(R))
        R.save('validation_p2', V2)
    if not (all(V.values()) and V2["p2"]):
        raise RuntimeError('Validation failed; see run_log.txt')
    R.log('Validation OK')""")
code(c, """# ---------------- time estimate ----------------
# Hours with two cores, from the times per unit measured on Colab in priority 1.
COLAB_H = dict(s5=1.6, s6=0.3, s7=0.3, s4=2.3)
UNITS = dict(s5=X3.units_s5(S5), s6=X3.units_s6(S6), s7=X3.units_s7(S7), s4=X3.units_s4(S4))
if RUN['estimate']:
    tot = 0.0
    for s, us in UNITS.items():
        left = sum(not R.done(X3.key3(c, m)) for c, m in us)
        est = COLAB_H[s] * left / max(len(us), 1)
        tot += est
        R.log(f'  {s}: {left} of {len(us)} units pending, about {est:.1f} h (budget: {BUDGET_H[s]} h)')
    R.log(f'  estimated total: about {tot:.1f} h. Each section stops launching units when its budget '
          'is exhausted; pending units resume on the next run.')""")
code(c, """# ---------------- S5. amount of effort ----------------
if RUN['s5']:
    R.log('S5: rates multiplied by c')
    X3.run_units(R, UNITS['s5'], TMAX, BUDGET_H['s5'], WORKERS)""")
code(c, """# ---------------- S6. accuracy and timing of the signal ----------------
if RUN['s6']:
    R.log('S6: accuracy q and timing tau of a single signal')
    X3.run_units(R, UNITS['s6'], TMAX, BUDGET_H['s6'], WORKERS)""")
code(c, """# ---------------- S7. deconfliction (integer model, sequential) ----------------
if RUN['s7']:
    R.log(f'S7: deconfliction in the integer model ({A.SOLVER["name"]}, {X3.INT_TL:.0f} s per problem)')
    X3.run_units(R, UNITS['s7'], TMAX, BUDGET_H['s7'], workers=1)""")
code(c, """# ---------------- S4. units not finished in priority 1 ----------------
if RUN['s4']:
    R.log('S4: pending units of the linear penalty')
    X3.run_units(R, UNITS['s4'], TMAX, BUDGET_H['s4'], WORKERS)""")
code(c, """# ---------------- summaries and archive (all of phase 2c) ----------------
import shutil
txt = X3.summarize3(R, S1, S2, S3, S4, SCALE, ref_path=os.path.join(BASE, 'phase2b_reference.json'),
                    S5=S5, S6=S6, S7=S7)
print(txt)
zpath = shutil.make_archive(os.path.join(BASE, 'phase2c_records'), 'zip', root_dir=BASE, base_dir='ckpt')
R.log(f'Done. Summary: {os.path.join(BASE, "all_summaries.txt")}; records: {zpath}; log: {R.log_path}')""")
notebook(c, os.path.join(HERE, "phase2c_priority2.ipynb"))

# =====================================================================================
# phase 3
# =====================================================================================
MODS3 = ("asw_core.py", "asw_exp.py", "asw_de.py", "asw_exp2.py", "asw_lin.py", "asw_exp3.py",
         "asw_exp4.py", "asw_cases.py", "phase2b_int_reference.json")
c = []
md(c, """# Phase 3: integer implementation of divisible-effort solutions, and deconfliction that binds

The sections and criteria of this phase were fixed before any of their values was seen.

1. **Validation** of the divisible-effort engine and of the rounding code on tiny instances, against enumeration; the notebook stops if it fails.
2. **R1.** Integer implementation at full size (44 instances of F1, F2s, F1slow and F1 on an $8\\times8$ grid with three searchers). The divisible fixed plan and adaptive policy are turned into integer routes and integer adapted policies, which are evaluated exactly. Since every value is at least as large with divisible effort, the divisible bounds give certified intervals for the integer optimum and the integer price.
3. **R2.** The same rounding on the 24 $3\\times3$ instances of phase 2b, whose integer optimum is known (`phase2b_int_reference.json`).
4. **R3.** Deconfliction that binds: family F1d (a stationary target concentrated in two cells, three searchers, a pure platform effect, a perfect signal), integer $V_{OL}$ and $V_A$ with and without deconfliction: 24 integer problems.
5. **R4.** Integer implementation of the look-ahead policy, on the designs with two or more signal epochs: 24 instances.

Run all cells; a run that is interrupted resumes from `ckpt/`. Sections are in order of priority, and each can be switched off with its flag in `RUN`. Only R3 uses an integer solver. The last cell writes `all_summaries.txt` and a zip archive of the records.""")
code(c, "# ---------------- configuration ----------------\n" + THREADS + """
RUN = dict(validation=True, estimate=True, r1=True, r2=True, r3=True, r4=True)
BUDGET_H = dict(r1=3.5, r2=0.3, r3=1.5, r4=1.0)
TMAX = 1800          # time limit per tree program (s)
WORKERS = None       # None = all cores
print('Colab:', IN_COLAB, '| test run:', DRY, '| cores:', os.cpu_count())""")
code(c, ENV.format(phase="phase3"))
embed(c, MODS3)
code(c, """# ---------------- instances ----------------
import importlib
import asw_cases as C
importlib.reload(C)
R1, R2, R3, R4 = C.R1, C.R2, C.R3, C.R4
if DRY:
    BUDGET_H = {k: 0.25 for k in BUDGET_H}
    TMAX, WORKERS = 120, 2
    R1 = [dict(fam='F1', r=4, T=5, J=2, kappa=4, epochs=[2, 3], acc=0.8, label='A2', seed=0),
          dict(fam='F2s', r=3, T=5, acc=0.8, rho=0.0, lam=0.5, variant=0, epochs=[2, 3]),
          dict(fam='F1slow', r=4, T=6, J=2, kappa=4, label='A5', seed=0)]
    R2 = C.R2[:2]
    R3 = [dict(fam='F1d', r=3, T=3, J=3, kappa=4, seed=0, decon=dc, sig_t=1) for dc in (True, False)]
    R4 = R1[:1] + R1[2:]
print('Instances: R1', len(R1), '| R2', len(R2), '| R3', len(R3), '| R4', len(R4))""")
code(c, """# ---------------- solver and validation (must pass before the study) ----------------
import time
import numpy as np
import asw_core as A, asw_exp as E, asw_de as D, asw_exp2 as X, asw_lin as L, asw_exp3 as X3, asw_exp4 as X4
for mod in (A, E, D, X, L, X3, X4):
    importlib.reload(mod)
R = X4.Runner(BASE)
REF = os.path.join(BASE, 'phase2b_int_reference.json')
X4.load_reference(REF)

""" + GUROBI + """
ok, info = gurobi_full()
if DRY and not ok:                     # test run: the size-limited license suffices for tiny instances
    try:
        import gurobipy
        ok, info = True, 'size-limited license (test run)'
    except ImportError:
        pass
A.SOLVER['name'] = 'gurobi' if ok else 'highs'
R.log(f'Phase 3. Integer solver (R3): {A.SOLVER["name"]} ({info}) | test run: {DRY} | cores: {os.cpu_count()}')
if RUN['validation']:
    if R.done('validation4'):
        V = R.load('validation4'); R.log(f'Validation already done: {V}')
    else:
        R.log('Validation: divisible-effort engine (3x3 instance)')
        ok1 = X.validate_de(R)
        R.log('Validation: rounding against enumeration (tiny instances, about a minute)')
        ok2 = X4.validate4(R)
        V = dict(de=ok1, rounding=ok2)
        R.save('validation4', V)
    if not all(V.values()):
        raise RuntimeError('Validation failed; see run_log.txt')
    R.log('Validation OK')""")
code(c, """# ---------------- time estimate ----------------
# Hours with two cores, from the times per unit of phases 2b and 2c; the first unit of R1 is
# run and stored to calibrate them.
REF_H = dict(r1=2.6, r2=0.1, r3=1.0, r4=0.4)
UNITS = dict(r1=X4.units_r1(R1), r2=X4.units_r1(R2), r3=X4.units_r3(R3), r4=X4.units_r4(R4))
if RUN['estimate']:
    case = R1[0]
    t = time.time()
    rec = E.run_safely(R, X4.unit4, case, 'RND', TMAX)
    dt = time.time() - t
    fac = (dt / 240.0) if not DRY else 1.0      # reference: about 4 min for the first F1 instance
    tot = 0.0
    for s, us in UNITS.items():
        left = sum(not R.done(X4.key4(c_, m)) for c_, m in us)
        est = REF_H[s] * fac * left / max(len(us), 1)
        tot += est
        R.log(f'  {s}: {left} of {len(us)} units pending, about {est:.1f} h (budget: {BUDGET_H[s]} h)')
    R.log(f'  first unit: {dt:.0f} s; estimated total: about {tot:.1f} h. Each section stops launching '
          'units when its budget is exhausted; pending units resume on the next run.')""")
code(c, """# ---------------- R1. integer implementation at full size ----------------
if RUN['r1']:
    R.log('R1: rounding of the divisible fixed plan and adaptive policy, exact integer values')
    X4.run_units(R, UNITS['r1'], TMAX, BUDGET_H['r1'], WORKERS, ref=REF)""")
code(c, """# ---------------- R2. rounding against the exact integer optimum ----------------
if RUN['r2']:
    R.log('R2: 3x3 instances of phase 2b')
    X4.run_units(R, UNITS['r2'], TMAX, BUDGET_H['r2'], WORKERS, ref=REF)""")
code(c, """# ---------------- R3. deconfliction that binds (integer model, sequential) ----------------
if RUN['r3']:
    R.log(f'R3: integer model with and without deconfliction ({A.SOLVER["name"]}, {X4.INT_TL:.0f} s per problem)')
    X4.run_units(R, UNITS['r3'], TMAX, BUDGET_H['r3'], workers=1, ref=REF)""")
code(c, """# ---------------- R4. integer implementation of the look-ahead policy ----------------
if RUN['r4']:
    R.log('R4: rounding of the divisible look-ahead policy')
    X4.run_units(R, UNITS['r4'], TMAX, BUDGET_H['r4'], WORKERS, ref=REF)""")
code(c, """# ---------------- summaries and archive ----------------
import shutil
txt = X4.summarize4(R, R1, R2, R3, R4)
print(txt)
zpath = shutil.make_archive(os.path.join(BASE, 'phase3_records'), 'zip', root_dir=BASE, base_dir='ckpt')
R.log(f'Done. Summary: {os.path.join(BASE, "all_summaries.txt")}; records: {zpath}; log: {R.log_path}')""")
notebook(c, os.path.join(HERE, "phase3_integer_implementation.ipynb"))
