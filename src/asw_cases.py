"""asw_cases.py -- the instance families of the computational study, at full size.

These are the same lists that the notebooks define in their configuration cells.
They are used by the scripts in analysis/ to rebuild the summaries and tables from
the run records in results/.
"""

DESIGNS = dict(A1=([2], 1.0), A2=([2, 4], 0.8), A3=([5], 0.8), A4=([2, 4], 0.65))

# ---------------- phase 2a (integer model) ----------------
SCALE_CASES_2A = [dict(fam='F1', r=r, T=T, J=J) for (r, T, J) in
                  [(4, 6, 2), (5, 6, 2), (5, 7, 2), (6, 7, 2), (6, 8, 2), (5, 7, 3)]] + \
                 [dict(fam='F2', r=r, T=T) for (r, T) in [(4, 6), (5, 7), (5, 8), (6, 8)]]
PILOT_CASES_2A = [dict(fam='F1', r=4, T=6, J=2, kappa=k, epochs=ep, acc=acc, label=lab, seed=s)
                  for k in (2, 4) for (ep, acc, lab) in (([2], 1.0, 'A1'), ([2, 4], 0.8, 'A2'))
                  for s in (0, 1)] + \
                 [dict(fam='F2', r=4, T=6, acc=acc, variant=v) for acc in (0.8, 1.0) for v in (0, 1)]

# ---------------- phase 2b (divisible effort) ----------------
F2S = [dict(fam='F2s', r=7, T=10, acc=0.8, rho=rho, lam=lam, variant=v)
       for rho in (0.0, 0.5, 1.0) for lam in (0.0, 0.25, 0.5) for v in (0, 1)] + \
      [dict(fam='F2s', r=7, T=10, acc=1.0, rho=rho, lam=lam, variant=0)
       for rho in (0.0, 1.0) for lam in (0.0, 0.5)]
F1M = [dict(fam='F1', r=6, T=8, J=2, kappa=k, epochs=DESIGNS[d][0], acc=DESIGNS[d][1], label=d, seed=s)
       for k in (1.5, 2, 4, 8) for d in ('A1', 'A2', 'A3', 'A4') for s in (0, 1, 2)]
F1L = [dict(fam='F1', r=8, T=10, J=3, kappa=k, epochs=DESIGNS[d][0], acc=DESIGNS[d][1], label=d, seed=0)
       for k in (2, 4) for d in ('A1', 'A2')]
INTS = [dict(fam='F1', r=3, T=5, J=J, kappa=k, epochs=ep, acc=acc, label=lab, seed=s)
        for J in (1, 2) for k in (2, 4) for (ep, acc, lab) in (([2], 1.0, 'A1'), ([2, 3], 0.8, 'A2'))
        for s in (0, 1, 2)]
PILOT_REST = [(dict(fam='F2', r=4, T=6, acc=1.0, variant=v), m) for v in (0, 1) for m in ('RS', 'LA', 'U0')]
SCALE_2B = [dict(fam='F2s', r=r, T=T, acc=0.8, rho=0.5, lam=0.25, variant=0, epochs=ep, scale=True)
            for (r, T, ep) in ((8, 10, [2, 5]), (10, 12, [2, 5]), (12, 12, [2, 5]), (10, 12, [2, 5, 8]))]

# ---------------- phase 2c ----------------
S1 = F2S + F1M + F1L
S2 = [dict(fam='F2r', r=7, T=10, acc=acc, rho=rho, variant=v, epochs=[2, 5])
      for rho in (0.0, 0.5, 1.0) for v in (0, 1) for acc in (0.8, 1.0)]
S3 = [dict(fam='F1slow', r=6, T=8, J=2, kappa=k, label=d, seed=s)
      for d in ('A5', 'A6') for k in (2, 4) for s in (0, 1, 2, 3)]
S4 = [c for c in F1M if c['kappa'] in (4, 8) and c['label'] in ('A1', 'A2')] + \
     [c for c in F2S if c['acc'] == 0.8 and c['lam'] in (0.0, 0.5) and c['rho'] in (0.0, 1.0)]
SCALE_2C = [dict(fam='F2big', r=10, T=12, acc=0.8, epochs=[2, 5, 8]),
            dict(fam='F2big', r=10, T=12, acc=0.8, epochs=[2, 5, 8], double_at=5)]
S5 = [dict(fam='F1c', r=6, T=8, J=2, kappa=k, epochs=DESIGNS[d][0], acc=DESIGNS[d][1], label=d, seed=s, c=c)
      for k in (2, 4) for d in ('A1', 'A2') for s in (0, 1) for c in (0.25, 0.5, 1, 2, 4)]
S6 = [dict(fam='F1', r=6, T=8, J=2, kappa=4, epochs=[tau], acc=q, label=f'q{q}t{tau}', seed=0)
      for tau in (1, 2, 4, 6) for q in (0.55, 0.65, 0.8, 0.9, 1.0)]
S7 = [dict(fam='F1p', r=3, T=4, J=2, kappa=k, seed=s, decon=dc, sig_t=2)
      for k in (2, 4) for s in (0, 1, 2, 3, 4, 5) for dc in (True, False)]

# ---------------- phase 3 ----------------
# R1: integer implementation at full size
R1 = ([c for c in F1M if c['seed'] == 0] +
      [c for c in F2S if c['acc'] == 0.8 and c['lam'] in (0.0, 0.5) and c['rho'] in (0.0, 1.0)] +
      S3 + F1L)
# R2: the 3x3 instances of phase 2b, whose integer optimum is known
R2 = INTS
# R3: deconfliction that binds (integer model)
R3 = [dict(fam='F1d', r=3, T=3, J=3, kappa=k, seed=s, decon=dc, sig_t=1)
      for k in (2, 4) for s in range(6) for dc in (True, False)]
# R4: integer implementation of the look-ahead policy (designs with two or more epochs)
R4 = S3 + [c for c in F1M if c['seed'] == 0 and c['label'] in ('A2', 'A4')]
