#!/usr/bin/env python3
# cb-grade.py UART PRED OUTDIR : run-one-i calls its grader as GRADER uart ARGS...; grade-lineb.py wants
# "grade uart pred outdir". Pass through, keep its exit code (0 equal, 1 a cell differs, 2 a stage absent).
import subprocess, sys
import os
GL = os.environ["CAPSTONE_HDD"] + "/nested/b5b2/corpus/grade-lineb.py"   # the orchestrator exports CAPSTONE_HDD
if len(sys.argv) != 4:
    print("usage: cb-grade.py UART PRED OUTDIR"); sys.exit(2)
import os
out = sys.argv[3]; k = 1
while os.path.exists(out):   # a rerun after a failed start finds the first attempt's dir
    k += 1; out = f"{sys.argv[3]}.{k}"
r = subprocess.call([sys.executable, "-I", GL, "grade", sys.argv[1], sys.argv[2], out])
print(f"CB-GRADE exit {r}")
sys.exit(r)
