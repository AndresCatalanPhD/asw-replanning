"""Run a notebook of notebooks/ in its test mode, without Jupyter.

    python3 tests/dry_run.py notebooks/phase2a_integer_pilot.ipynb [work_folder]

Outside Google Colab every notebook runs a minimal test with tiny instances (DRY = True).
This script executes its cells in order in one namespace: a %%writefile cell writes its
file into the work folder, and every other cell is executed as Python.  The notebook
creates its own working folder inside the work folder (default: a new temporary folder).
"""
import os
import sys
import tempfile
import time

import nbformat


def main():
    nb_path = os.path.abspath(sys.argv[1])
    work = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix="asw_dry_")
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    nb = nbformat.read(nb_path, as_version=4)
    ns = {"__name__": "__main__"}
    t0 = time.time()
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source
        if src.startswith("%%writefile"):
            first, body = src.split("\n", 1)
            name = first.split()[1]
            with open(os.path.join(os.getcwd(), name), "w") as fh:
                fh.write(body)
            if os.getcwd() not in sys.path:
                sys.path.insert(0, os.getcwd())
            continue
        exec(compile(src, f"{os.path.basename(nb_path)}[cell {i}]", "exec"), ns)
    print(f"dry run of {os.path.basename(nb_path)} finished in {time.time() - t0:.0f} s; folder {os.getcwd()}")


if __name__ == "__main__":
    main()
