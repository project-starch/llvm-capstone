#!/usr/bin/env python3
"""HDD=<hdd>/capstone results-ft.py BOOTLOG GRADEDIR STAGE (nested lane, 2026-12-01): the result lines of one perl
full-test boot: the control line, the loader's directed check (@@PSEL), the stage's bound and rc, each command's
@@SPEC-END, the grader's lines (GRADEDIR/../grade.txt), every `sublet: fault` line (distinct pids), test.out's and
makerand.out's hash against SPEC's, and the unified diff of test.out against SPEC's. results-e3.py's lines,
generalised to a stage name and a capture; exit 2 when the capture has no @@SPEC-END for command 1 (test.pl)."""
import difflib, hashlib, os, re, sys
log, gd, stage = sys.argv[1], sys.argv[2], sys.argv[3]
H = os.environ['HDD']
REF = f'{H}/spec/tree-board/SPEC17/benchspec/CPU/500.perlbench_r/data/test/output'
sh = lambda b: hashlib.sha256(b).hexdigest()
raw = open(log, 'rb').read().decode(errors='replace').replace('\r', '')
print(f'capture sha256 {sh(open(log, "rb").read())[:16]}')
for l in raw.splitlines():
    if re.search(r'TRAPTEST: control |@@PSEL |TRAPTEST: stage .* (bound|rc=)|@@SPEC-END |TRAPTEST: watchdog|TRAPTEST: done', l) \
            and not l.startswith('@@SPEC-FILE'):
        print(l.strip()[:300])
if not re.search(r'^@@SPEC-END 1 ', raw, re.M):
    print('ERROR no @@SPEC-END for test.pl'); sys.exit(2)
g = os.path.join(os.path.dirname(gd.rstrip('/')), 'grade.txt')
if os.path.exists(g):
    for l in open(g).read().splitlines():
        s = l.strip()
        if s.startswith(('C ', 'S ', 'READ ', 'run0:', 'run1:', 'specdiff', 'T ')):
            print('grade:', s[:300])
faults = re.findall(r'sublet: fault (cause=\d+) pc=(0x[0-9a-f]+) .*?pid=(\d+) comm=(\S+)', raw)
pids = {}
for c, pc, pid, comm in faults:
    pids.setdefault(pid, (c, pc, comm))
print(f'sublet: fault lines {len(faults)}, distinct pids {len(pids)}')
for pid, (c, pc, comm) in sorted(pids.items(), key=lambda x: int(x[0])):
    print(f'  fault pid {pid} {c} pc {pc} comm {comm}')
F = None
for r, ds, fs in os.walk(gd):
    if 'test.out' in fs:
        F = r
if F is None:
    print('ERROR no test.out under', gd); sys.exit(2)
for name in ('makerand.out', 'test.out'):
    t, r = open(f'{F}/{name}', 'rb').read(), open(f'{REF}/{name}', 'rb').read()
    print(f'{name} {sh(t)[:16]} {len(t)} B; SPEC {sh(r)[:16]} {len(r)} B; {"EQUALS" if t == r else "DIFFERS from"} SPEC\'s')
t, r = open(f'{F}/test.out', 'rb').read(), open(f'{REF}/test.out', 'rb').read()
for l in difflib.unified_diff(r.decode().splitlines(), t.decode().splitlines(), 'SPEC', stage, n=0, lineterm=''):
    print('  diff:', l)
