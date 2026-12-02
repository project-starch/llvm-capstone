#!/usr/bin/env python3
"""tabdiff.py <base table> <gate table>: two stem.py single-dump tables; every stem whose LUT or FF moved, by |LUT delta|,
then the totals. Exit 1 when either table has no rows."""
import re, sys, collections
def load(p):
    d = {}
    for ln in open(p):
        m = re.match(r'(\S+)\s+LUT\s+(\d+)\s+FF\s+(\d+)\s+CARRY\s+(\d+)', ln)
        if m: d[m.group(1)] = tuple(int(x) for x in m.group(2, 3, 4))
    if not d: sys.exit(f'NO ROWS in {p}')
    return d
def main():
    a, b = load(sys.argv[1]), load(sys.argv[2]); z = (0, 0, 0); rows = []
    for s in set(a) | set(b):
        x, y = a.get(s, z), b.get(s, z)
        if x[:2] != y[:2]: rows.append((s, x, y))
    for s, x, y in sorted(rows, key=lambda r: -abs(r[2][0] - r[1][0])):
        print(f"{s:40s} LUT {x[0]:5d} -> {y[0]:5d} ({y[0]-x[0]:+5d})  FF {x[1]:5d} -> {y[1]:5d} ({y[1]-x[1]:+5d})")
    ta = [sum(v[i] for v in a.values()) for i in range(3)]; tb = [sum(v[i] for v in b.values()) for i in range(3)]
    print(f"TOTAL LUT {ta[0]} -> {tb[0]} ({tb[0]-ta[0]:+d})  FF {ta[1]} -> {tb[1]} ({tb[1]-ta[1]:+d})  CARRY {ta[2]} -> {tb[2]}")
main()
