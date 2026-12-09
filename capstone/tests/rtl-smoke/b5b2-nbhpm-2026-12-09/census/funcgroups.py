#!/usr/bin/env python3
"""funcgroups.py BENCH: Full against Plain by FUNCTION, folding encodings: a capability load (LDC) counts with loads, STC
with stores, MOVC with moves (c.mv), CINCOFFSET/CINCOFFSETIMM with adds; SHRINK and SCC are 'bounds/cursor'. Needs the
funct7 census (r7-F-*) for Full; Plain from run-P-*."""
import re, sys
b = sys.argv[1]
def rd(p, tag='W', ctag='C'):
    t = open(p).read(); w = {}; c = {}; r = {}
    for op, f3, n in re.findall(rf'^{tag} op=0x([0-9a-f]+) f3=(\d) (\d+)$', t, re.M): w[(int(op, 16), int(f3))] = int(n)
    for q, f3, n in re.findall(rf'^{ctag} q=(\d) f3=(\d) (\d+)$', t, re.M): c[(int(q), int(f3))] = int(n)
    for f7, n in re.findall(r'^R5B f7=0x([0-9a-f]+) (\d+)$', t, re.M): r[int(f7, 16)] = int(n)
    return w, c, r
def groups(w, c, r):
    g = {}
    def add(k, n): g[k] = g.get(k, 0) + n
    for (op, f3), n in w.items():
        if op == 0x03: add('load', n)
        elif op == 0x23: add('store', n)
        elif op in (0x07,): add('fp load', n)
        elif op in (0x27,): add('fp store', n)
        elif op == 0x5b and f3 == 3: add('load', n)            # LDC
        elif op == 0x5b and f3 == 4: add('store', n)           # STC
        elif op == 0x5b and f3 == 2: add('add/addi', n)        # CINCOFFSETIMM
        elif op == 0x5b and f3 == 1: pass                      # split by funct7 below
        elif op == 0x5b: add('cap other', n)
        elif op in (0x13, 0x1b, 0x33, 0x3b): add('add/addi', n) if op in (0x13, 0x1b) else add('alu reg', n)
        elif op in (0x37, 0x17, 0x2b): add('address (lui/auipc/auipcgp)', n)
        elif op in (0x63,): add('branch', n)
        elif op in (0x67, 0x6f): add('jump', n)
        elif op in (0x43, 0x47, 0x4b, 0x4f, 0x53): add('fp', n)
        else: add(f'op {op:#x}', n)
    for f7, n in r.items():
        add({0x0a: 'move', 0x0c: 'alu reg', 0x01: 'bounds/cursor', 0x05: 'bounds/cursor'}.get(f7, 'cap other'), n)
    for (q, f3), n in c.items():
        k = {(0, 0): 'add/addi', (0, 1): 'fp load', (0, 2): 'load', (0, 3): 'load', (0, 5): 'fp store', (0, 6): 'store', (0, 7): 'store',
             (1, 0): 'add/addi', (1, 1): 'add/addi', (1, 2): 'add/addi', (1, 3): 'address (lui/auipc/auipcgp)', (1, 4): 'alu reg', (1, 5): 'jump',
             (1, 6): 'branch', (1, 7): 'branch', (2, 0): 'alu reg', (2, 1): 'fp load', (2, 2): 'load', (2, 3): 'load', (2, 4): 'move',
             (2, 5): 'fp store', (2, 6): 'store', (2, 7): 'store'}[(q, f3)]
        add(k, n)
    return g
F = groups(*rd(f'r7-F-B5TL1-{b}/mix.txt')); P = groups(*rd(f'run-P-PLM-{b}/mix.txt'))
ft, pt = sum(F.values()), sum(P.values())
print(f'{b}: Full {ft:,} Plain {pt:,} ratio {ft / pt:.4f}')
for k in sorted(set(F) | set(P), key=lambda k: -(F.get(k, 0) - P.get(k, 0))):
    d = F.get(k, 0) - P.get(k, 0)
    print(f'  {k:30s} F {F.get(k, 0):>14,} P {P.get(k, 0):>14,} delta {100 * d / pt:+6.2f} % of Plain')
