#!/usr/bin/env python3
"""icread.py [--synthetic FILE]: the placement-calibration reading (placement-policy PREREG d285d0c4b085, Amendment 1
bb9914876fa6). For each of KT1, PLT1..PLT5: the commands are enumerated from c4/spec8/IMG/root (each "$S/mark1" line
of each stage's run.sh, stage order from stages.order), and the k-th command's user I$ misses are SNAP 2k (mark2)
minus SNAP 2k-1 (mark1) of c4/placement/IMG/icmark.txt. The windows read are the board's timed ones: perlbench's
first command (makerand, @@SPEC-END run 0) and nab's only command. The rule per stage: Spearman rho >= 0.83 against
the board times (LSHOFFL's first boot) and a miss range >= 7.1 M (perlbench) / 1.4 M (nab). Perlbench's rho over
LSHOFFL, PL3-PL5 is printed as the sensitivity. Missing data, a mark-order error or a zero count is an ERROR (exit 2).
--synthetic FILE reads 'IMG perl_misses nab_misses' lines instead, to test the rule arithmetic."""
import re, sys
import os
H = os.environ['CAPSTONE_HDD'] + '/c4'  # the HDD's capstone root
IMGS = ['KT1', 'PLT1', 'PLT2', 'PLT3', 'PLT4', 'PLT5']
BOARD = {'perl': [279.16, 272.21, 269.79, 277.70, 281.17, 279.98], 'nab': [727.50, 729.64, 727.84, 727.43, 727.57, 727.92]}
MINR = {'perl': 7.1e6, 'nab': 1.4e6}
def die(m): print('ICREAD ERROR:', m); sys.exit(2)
def commands(img):
    D = f'{H}/spec8/{img}/root'; out = []
    for st in open(f'{D}/stages.order').read().split():
        L = open(f'{D}/stages/{st}/stage/run.sh').read().split('\n')
        for i, l in enumerate(L):
            if l == '"$S/mark1"':
                m = re.search(r'/tmp/nt/b/(\S+)_base\.native', L[i + 1]); out.append((st, m[1] if m else L[i + 1].split()[0][:24]))
    return out
def read(img):
    cmds = commands(img); S = []; f = f'{H}/placement/{img}/icmark.txt'
    if not os.path.exists(f): die(f'{img}: no {f}')
    for l in open(f):
        if l.startswith('SNAP '):
            w = l.split()
            if w[2] != 'user' or w[5] != 'kernel': die(f'{img}: bad SNAP line {l!r}')
            S.append((int(w[1]), int(w[3]), int(w[4])))
    if len(S) != 2 * len(cmds): die(f'{img}: {len(S)} SNAP lines for {len(cmds)} commands {cmds}')
    got = {}
    for k, (st, exe) in enumerate(cmds):
        a, b = S[2 * k], S[2 * k + 1]
        if (a[0], b[0]) != (1, 2): die(f'{img}: SNAP pair {2 * k + 1},{2 * k + 2} reads marks {a[0]},{b[0]}')
        acc, mis = b[1] - a[1], b[2] - a[2]
        if acc <= 0 or mis <= 0: die(f'{img}: command {k} ({st} {exe}) accesses {acc} misses {mis}')
        key = {'500.perlbench_r': 'perl', '544.nab_r': 'nab'}.get(st)
        print(f'{img:5} {st:16} {exe:12} user accesses {acc:>15,} misses {mis:>13,}')
        if key and key not in got: got[key] = mis   # the stage's first command: the board's timed window
    if set(got) != {'perl', 'nab'}: die(f'{img}: windows read {got}')
    return got
def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r
def rho(a, b):
    ra, rb = ranks(a), ranks(b); n = len(a); ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((p - ma) * (q - mb) for p, q in zip(ra, rb))
    den = (sum((p - ma) ** 2 for p in ra) * sum((q - mb) ** 2 for q in rb)) ** 0.5
    return num / den if den else float('nan')
if '--synthetic' in sys.argv:
    M = {}
    for l in open(sys.argv[sys.argv.index('--synthetic') + 1]):
        w = l.split(); M[w[0]] = {'perl': int(w[1]), 'nab': int(w[2])}
else:
    M = {i: read(i) for i in IMGS}
ok = {}
for s in ('perl', 'nab'):
    m = [M[i][s] for i in IMGS]; r = rho(m, BOARD[s]); rng = max(m) - min(m)
    ok[s] = r >= 0.83 and rng >= MINR[s]
    print(f'{s}: misses {m}; rho {r:.3f} (need >= 0.83); range {rng:,} (need >= {MINR[s]:,.0f}); '
          f'proxy {"HOLDS" if ok[s] else "FAILS"}')
    if s == 'perl':
        sel = [0, 3, 4, 5]
        print(f'perl sensitivity (LSHOFFL, PL3-PL5): rho {rho([m[i] for i in sel], [BOARD[s][i] for i in sel]):.3f}')
print('ICREAD', ' '.join(f'{s}={"HOLDS" if ok[s] else "FAILS"}' for s in ok))
