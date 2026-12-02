#!/usr/bin/env python3
"""polgate2.py REF_DIR:REF_ARM DIR:ARM ... : placement-policy step 2's gate 2. Each DIR is a spec8 four-stage twin boot
(c4/spec8/<DIR>) of perf/cclever/arms/<ARM>'s natives, read at shift 1 by polcount.py. Per stage:
  - counts: every arm's image count within +-0.001 % of the FIRST arm's (POL0 in the PREREG);
  - outputs: every arm's @@SPEC-HASH set (sorted, tick lines removed) equal to REF's (S4-LSHOFFL in the PREREG).
Prints each arm's counts and its difference, and each stage's verdict. Missing data is an ERROR (exit 2).
POLGATE_STAGES (space-separated) restricts the stages read, for the gcc-only re-gate (Amendment 3).
Exit 0 = PASS on every stage."""
import os, re, subprocess, sys
H = os.environ['CAPSTONE_HDD']; HERE = os.path.dirname(os.path.abspath(__file__)); STAGES = os.environ.get('POLGATE_STAGES', '544.nab_r 502.gcc_r 538.imagick_r 500.perlbench_r').split()
def counts(d, arm):
    r = subprocess.run([sys.executable, HERE + '/polcount.py', f'{H}/c4/spec8/{d}', arm, '1'], capture_output=True, text=True)
    if r.returncode: print('POLGATE2 ERROR:', d, r.stdout[-300:], r.stderr[-300:]); sys.exit(2)
    c = {m[1]: int(m[2].replace(',', '')) for m in re.finditer(r'^(\S+)\s+image\s+([\d,]+)', r.stdout, re.M)}
    if not set(STAGES) <= set(c): print('POLGATE2 ERROR:', d, 'stages read', sorted(c)); sys.exit(2)
    return c
def hashes(d):
    t = open(f'{H}/c4/spec8/{d}/boot.log', 'rb').read().decode(errors='replace').replace('\r', '')
    out = {}
    for m in re.finditer(r'@@SC-BEGIN (\S+)\n(.*?)@@SC-END \1 rc=(\d+)', t, re.S):
        h = re.search(r'@@SPEC-HASH-BEGIN \S+\n(.*?)@@SPEC-HASH-END', m[2], re.S)
        if h: out[m[1]] = sorted(l for l in h[1].split('\n') if l and not l.startswith('TRAPTEST: tick '))
    if not out: print('POLGATE2 ERROR: no hash sets in', d); sys.exit(2)
    return out
ref_dir, _ = sys.argv[1].split(':'); arms = [a.split(':') for a in sys.argv[2:]]
R = hashes(ref_dir); C = {d: counts(d, a) for d, a in arms}; HS = {d: hashes(d) for d, _ in arms}
ok = True
for s in STAGES:
    base = C[arms[0][0]][s]; good = True; row = []
    for d, _ in arms:
        c = C[d][s]; rel = (c - base) / base * 100
        same = s in HS[d] and s in R and HS[d][s] == R[s]
        good &= abs(rel) <= 0.001 and same
        row.append(f'{d} {c:,} ({rel:+.5f} %{"" if same else ", OUTPUTS DIFFER"})')
    ok &= good
    print(f'{s}: {"PASS" if good else "FAIL"}'); [print('   ', x) for x in row]
print('POLGATE2', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
