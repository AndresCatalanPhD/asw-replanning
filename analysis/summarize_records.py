"""Rebuild the text summary of each phase from its run records.

    python3 analysis/summarize_records.py

Writes results/phase2a/all_summaries.txt, results/phase2b/all_summaries.txt,
results/phase2c/all_summaries.txt and results/phase3/all_summaries.txt with the same
summary functions that the notebooks call in their last cell.  Run analysis/derived_tables.py first: the phase-2c summary
reads results/phase2b/phase2b_reference.json.  No solver is needed.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import asw_cases as C  # noqa: E402
import asw_exp as E  # noqa: E402
import asw_exp2 as X  # noqa: E402
import asw_exp3 as X3  # noqa: E402
import asw_exp4 as X4  # noqa: E402

E.summarize(E.Runner(os.path.join(RES, "phase2a")))
X.summarize2(E.Runner(os.path.join(RES, "phase2b")))
X3.summarize3(X3.Runner(os.path.join(RES, "phase2c")), C.S1, C.S2, C.S3, C.S4, C.SCALE_2C,
              ref_path=os.path.join(RES, "phase2b", "phase2b_reference.json"),
              S5=C.S5, S6=C.S6, S7=C.S7)
X4.summarize4(X4.Runner(os.path.join(RES, "phase3")), C.R1, C.R2, C.R3, C.R4)
for p in ("phase2a", "phase2b", "phase2c", "phase3"):
    path = os.path.join(RES, p, "all_summaries.txt")
    with open(path) as fh:
        print(f"{p}/all_summaries.txt: {sum(1 for _ in fh)} lines")
