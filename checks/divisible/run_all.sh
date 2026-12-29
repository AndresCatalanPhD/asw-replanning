#!/bin/sh
# Runs every check of the divisible-effort results (about two minutes on two cores).
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY check_sandwich.py 8
$PY check_first_order.py 6
$PY check_jensen.py 6
$PY check_two_zone.py
$PY check_policies.py 8
$PY check_de_int.py 6
$PY check_duality.py 14
$PY check_quadratic.py
$PY check_rs_divisible.py
if $PY -c "import cvxpy, clarabel" 2>/dev/null; then $PY check_la_ties.py; else echo "check_la_ties.py skipped: it needs cvxpy and clarabel"; fi
