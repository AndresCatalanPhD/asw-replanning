#!/bin/sh
# Runs every check with the default (small) sizes; pass a number to scale up.
set -e
cd "$(dirname "$0")"
N=${1:-}
python3 check_reduction.py $N
python3 check_gap_bounds.py $N
python3 check_schedules.py $N
python3 check_general_signals.py $N
python3 check_ir.py ${N:+$((N/5+1))}
python3 check_fc.py ${N:+$((N/10+1))}
python3 dp_tiny.py
python3 check_epochs_ci.py
