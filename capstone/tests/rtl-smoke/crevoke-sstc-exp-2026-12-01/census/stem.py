#!/usr/bin/env python3
"""stem.py <dump> [<dump2>]: cells under rev_node by name stem and class (LUT / FF / CARRY / MUX / other).
One dump: the table. Two: base vs gate, every stem whose LUT or FF count moved, sorted by |LUT delta|.
Stem: the name below rev_node/, first hierarchy level only, bus indices, _reg, _i_<n>, _<n> suffixes removed."""
import re, sys, collections
def cls(ref):
    if ref.startswith('LUT'): return 'LUT'
    if ref.startswith('FD'): return 'FF'
    if ref.startswith('CARRY'): return 'CARRY'
    if ref.startswith('MUXF'): return 'MUX'
    return 'other'
def stem(name):
    s = name.split('/ex_stage_i/rev_node/', 1)[1]
    s = s.split('/')[0]
    s = re.sub(r'\[[^\]]*\]', '', s)
    while True:
        t = re.sub(r'(_i_\d+|_reg|_\d+|_rep(__\d+)?|__\d+)$', '', s)
        if t == s: break
        s = t
    return s
def load(p):
    d = collections.defaultdict(collections.Counter); n = 0
    for ln in open(p):
        parts = ln.split()
        if len(parts) != 2 or '/ex_stage_i/rev_node/' not in parts[0]: continue
        d[stem(parts[0])][cls(parts[1])] += 1; n += 1
    if n == 0: sys.exit(f'NO CELLS in {p}')
    return d
def tot(d, k): return sum(c[k] for c in d.values())
def main():
    a = load(sys.argv[1])
    if len(sys.argv) == 2:
        print('total', {k: tot(a, k) for k in ('LUT', 'FF', 'CARRY', 'MUX', 'other')})
        for s, c in sorted(a.items(), key=lambda x: -x[1]['LUT']): print(f"{s:40s} LUT {c['LUT']:5d} FF {c['FF']:5d} CARRY {c['CARRY']:4d} MUX {c['MUX']:4d}")
        return
    b = load(sys.argv[2])
    print('base ', {k: tot(a, k) for k in ('LUT', 'FF', 'CARRY', 'MUX', 'other')})
    print('gate ', {k: tot(b, k) for k in ('LUT', 'FF', 'CARRY', 'MUX', 'other')})
    rows = []
    for s in set(a) | set(b):
        dl = b[s]['LUT'] - a[s]['LUT']; df = b[s]['FF'] - a[s]['FF']
        if dl or df: rows.append((s, a[s]['LUT'], b[s]['LUT'], dl, a[s]['FF'], b[s]['FF'], df))
    for r in sorted(rows, key=lambda r: (-abs(r[3]), -abs(r[6]))):   # every moved stem: a cut at N rows hid FF-only stems
        print(f"{r[0]:40s} LUT {r[1]:5d} -> {r[2]:5d} ({r[3]:+5d})  FF {r[4]:5d} -> {r[5]:5d} ({r[6]:+5d})")
main()
