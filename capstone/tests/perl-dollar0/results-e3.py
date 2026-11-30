#!/usr/bin/env python3
"""HDD=<hdd>/capstone results-e3.py TWINDIR: the result lines of one env1 twin boot. It prints results-e2.txt's
lines (grade, PROBE lines, fault count, test.out hash), then the unified diff of test.out against SPEC's and every
sselect line of test.out and test.err. Run on twin-e2, it reproduces results-e2.txt's lines (the control)."""
import difflib, hashlib, os, re, sys

D = sys.argv[1]
H = os.environ['HDD']
REF = f'{H}/spec/tree-board/SPEC17/benchspec/CPU/500.perlbench_r/data/test/output/test.out'
F = f'{D}/grade/B5TLP-500.perlbench_r/files/capstone-lifetimes'
sh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
raw = open(f'{D}/boot.log', 'rb').read().decode(errors='replace')
print(f'capture sha256 {sh(D + "/boot.log")[:16]}  initramfs {sh(D + "/initramfs.cpio.gz")[:16]}')
for l in open(f'{D}/grade.txt').read().splitlines():
    s = l.strip()
    if s.startswith(('C ', 'S ', 'B5B2-SPECCHAIN', 'READ ', 'run0:', 'run1:', 'specdiff')):
        print(s)
for l in raw.replace('\r', '').splitlines():
    m = re.search(r'(PROBE (native|domain) .*)$', l)
    if m and not l.startswith('@@'):
        print(m.group(1).rstrip())
print(f'fault lines (sublet: fault) in the capture: {raw.count("sublet: fault")}')
t = open(F + '/test.out', 'rb').read()
print(f'B5TLP test.out {sh(F + "/test.out")[:16]} {len(t)} B; makerand.out {sh(F + "/makerand.out")[:16]}')
r = open(REF, 'rb').read()
print(f'SPEC test.out {hashlib.sha256(r).hexdigest()[:16]} {len(r)} B; test.out {"EQUALS" if r == t else "DIFFERS from"} SPEC\'s')
for l in difflib.unified_diff(r.decode().splitlines(), t.decode().splitlines(), 'SPEC', 'B5TLP', n=0, lineterm=''):
    print('  diff:', l)
for l in t.decode().splitlines():
    if 'sselect' in l:
        print('  B5TLP test.out:', l.rstrip())
for l in open(F + '/test.err', errors='replace').read().splitlines():
    if 'sselect' in l or ('Failed' in l and 'okay' in l) or 'select(' in l:
        print('  B5TLP test.err:', l.rstrip())
