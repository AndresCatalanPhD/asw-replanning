"""Proposition "Replanning is needed only when information arrives" needs conditional
independence of the signals: the counterexample of the model section, in exact arithmetic.

A searcher starts at a hub H adjacent to two cells L and R (which are not adjacent to each
other); T = 3; a stationary target is in L or R with probability 1/2; two equally likely
regimes.  The glimpse probability is zero in period 1, 1/2 in L and in R under both regimes
in period 2, and in period 3 it is one in L under regime 0 and in R under regime 1.  The
signal Y_1 is a fair coin, independent of everything; Y_2 reveals the regime if Y_1 = 1 and
is a fair coin if Y_1 = 0.  Only period 2 is informative in the sense of the proposition
(q_2 depends on the regime), and S = {0, 2} contains it, yet V({0, 2}) = 3/8 < V_A = 7/16.

Values are computed by a direct recursion on the partially observed model (weights of the
latent states multiplied by the failure probability of every look and by the likelihood of
every signal), without the reduction to the tree of signal histories.

Usage:  python3 check_epochs_ci.py
"""
from fractions import Fraction as Fr
from itertools import product

H, L, R = 0, 1, 2
ADJ = {H: (H, L, R), L: (L, H), R: (R, H)}
T = 3
STATES = [(c, e, Fr(1, 4)) for c in (L, R) for e in (0, 1)]      # (target cell, regime, prob)


def glimpse(e, t, c):
    if c == H or t == 1:
        return Fr(0)
    if t == 2:
        return Fr(1, 2)
    return Fr(1) if c == (L if e == 0 else R) else Fr(0)


def signal_prob(t, y, e, yhist):
    if t == 1:
        return Fr(1, 2)
    if yhist[0] == 1:
        return Fr(1) if y == e else Fr(0)
    return Fr(1, 2)


def look(t, a, w):
    """Detection probability of the look in cell a at period t, and the updated weights."""
    det, w2 = Fr(0), []
    for wi, (c, e, _) in zip(w, STATES):
        g = glimpse(e, t, a) if c == a else Fr(0)
        det += wi * g
        w2.append(wi * (1 - g))
    return det, w2


def split(t, w, yhist):
    return [(y, [wi * signal_prob(t, y, e, yhist) for wi, (_, e, _) in zip(w, STATES)]) for y in (0, 1)]


def value_adaptive():
    def rec(t, pos, w, yhist):
        best = None
        for a in ADJ[pos]:
            det, w2 = look(t, a, w)
            v = det if t == T else det + sum(rec(t + 1, a, ww, yhist + (y,)) for y, ww in split(t, w2, yhist))
            best = v if best is None or v > best else best
        return best
    return rec(1, H, [p for _, _, p in STATES], ())


def value_schedule_0_2():
    """Periods 1 and 2 fixed at epoch 0; period 3 chosen after Y_1 and Y_2."""
    best = None
    for a1, a2 in product(ADJ[H], repeat=2):
        if a2 not in ADJ[a1]:
            continue
        d1, w1 = look(1, a1, [p for _, _, p in STATES])
        tot = d1
        for y1, wa in split(1, w1, ()):
            d2, w2 = look(2, a2, wa)
            tot += d2
            for y2, wb in split(2, w2, (y1,)):
                tot += max(look(3, a3, wb)[0] for a3 in ADJ[a2])
        best = tot if best is None or tot > best else best
    return best


va, v02 = value_adaptive(), value_schedule_0_2()
print(f"V_A = {va}, V({{0,2}}) = {v02}")
assert va == Fr(7, 16) and v02 == Fr(3, 8)
print("check_epochs_ci: all assertions passed")
