"""run_all.py --- regenerate every saved output of the code packet of
"Exactly three channels generate F_4-equivariant pair transport, and invariant scores
cannot see its rotation: an attention layer on the Albert algebra".

Runs each script below with the current Python, from this directory, and writes its
standard output and standard error to <script>_output.txt.  The two figure scripts
also rewrite the plates in ../figs (they need LuaLaTeX and the author's Etch & Sketch
style kit, which is not public; set ES_KIT to its python folder).  fig_plates.py is asked only for the three plates this
paper uses (separation, gauge, boundary).
Prints one line per script with its exit status, wall time and the number of PASS and
FAIL lines it printed, and exits nonzero if any script failed or printed a FAIL line.
Run from this directory:  python run_all.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    # exact rational arithmetic
    ("battery.py", []), ("returns.py", []), ("compiler.py", []), ("exact_rows.py", []),
    ("quartic_compact_term.py", []), ("edge_bidegree.py", []),
    # floating-point regression and rank checks
    ("p1checks.py", []), ("p1checks_gaps.py", []), ("regression_checks.py", []),
    ("polar_rows.py", []), ("block_rows.py", []), ("albert_roleleading.py", []),
    ("leftonly_rolecomplete.py", []),
    # run times of the cost table
    ("cost_timing.py", []),
    # figures
    ("fig_plates.py", ["separation", "gauge", "boundary"]), ("fig_closure.py", []),
]

status = 0
for name, args in SCRIPTS:
    t0 = time.time()
    outname = os.path.join(HERE, name[:-3] + "_output.txt")
    with open(outname, "w", encoding="utf-8") as out:
        rc = subprocess.call([sys.executable, name] + args, cwd=HERE, stdout=out,
                             stderr=subprocess.STDOUT)
    text = open(outname, encoding="utf-8").read()
    n_pass = sum(line.startswith("PASS") for line in text.splitlines())
    n_fail = sum(line.startswith("FAIL") for line in text.splitlines())
    print("%-26s exit %d  %6.1f s  PASS %3d  FAIL %d"
          % (name, rc, time.time() - t0, n_pass, n_fail), flush=True)
    status |= rc != 0 or n_fail > 0
sys.exit(status)
