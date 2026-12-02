#!/usr/bin/env python3
"""polcheck.py ARM... : the placement policy's static twin gate. For each board native (cpugcc_r, imagick_r,
perlbench_r, nab_r) of each arm (perf/cclever/arms/<ARM>/exes/<exe>.full), the multiset of every FUNC symbol's (name,
size, address mod 256): a multiset, since static functions repeat names across objects (72 in perlbench). The gate
holds when every arm's multiset equals the first arm's; it prints the functions, how many are unmatched, and the
text span. Run over the PL arms (unpoliced) it must
fail. Missing exes or no symbols is an ERROR (exit 2). Exit 0 = IDENTICAL for every native."""
import os, subprocess, sys, collections
H = os.environ['CAPSTONE_HDD']; NM = H + '/llvm-c4/bin/llvm-readelf'
def syms(path):
    if not os.path.exists(path): print('POLCHECK ERROR: no', path); sys.exit(2)
    out = subprocess.run([NM, '-sW', path], capture_output=True, text=True, check=True).stdout
    d = collections.Counter(); lo, hi = None, 0
    for l in out.splitlines():
        w = l.split()
        if len(w) >= 8 and w[3] == 'FUNC' and w[6] != 'UND':
            a, s = int(w[1], 16), int(w[2]); d[(w[7], s, a % 256)] += 1
            lo = a if lo is None else min(lo, a); hi = max(hi, a + s)
    if not d: print('POLCHECK ERROR: no FUNC symbols in', path); sys.exit(2)
    return d, hi - lo
arms = sys.argv[1:]; ok = True
for exe in ('cpugcc_r', 'imagick_r', 'perlbench_r', 'nab_r'):
    S = {a: syms(f'{H}/perf/cclever/arms/{a}/exes/{exe}.full') for a in arms}
    ref = S[arms[0]][0]
    unmatched = max(sum(((S[a][0] - ref) + (ref - S[a][0])).values()) for a in arms)
    good = unmatched == 0; ok &= good
    print(f'{exe:12} functions {sum(ref.values()):6,}  unmatched (name, size, mod 256), worst arm {unmatched:6,}  '
          f'text span {[S[a][1] for a in arms]}  {"IDENTICAL" if good else "DIFFER"}')
print('POLCHECK', 'IDENTICAL' if ok else 'DIFFER')
sys.exit(0 if ok else 1)
