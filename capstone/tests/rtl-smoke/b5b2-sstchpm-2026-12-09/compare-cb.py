#!/usr/bin/env python3
# sstchpm: r = cycles(c)/cycles(b) per arm and stage, board-constant (F b1, S b2, P b3), and Full/Plain under (b) and (c).
# (b) = nbhpm's HPM boots; (c) = sstchpm's. perlbench (c) = mean of its boots. Missing data is reported, never zero.
import glob, re, sys, statistics as st
import os; H = os.environ['CAPSTONE_HDD']
def read(pat):
    d = {}
    for f in sorted(glob.glob(pat)):
        for m in re.finditer(r'^\s+(?:B5TL1|PLM)-(\d+\.\w+): cycles=(\d+) instret=(\d+)', open(f).read(), re.M):
            d.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3)), f.split('/')[-1]))
    return d
arms = {'F': 'b1', 'S': 'b2', 'P': 'b3'}
B = {a: read(f'{H}/nbhpm/run/{a}-{b}-20261209T0216-*.hpm.txt') for a, b in arms.items()}
C = {a: read(f'{H}/sstchpm/run/{a}-{b}-20261209T1258-*-HPMc{a}-*.hpm.txt') for a, b in arms.items()}
stages = sorted(set(k for a in arms for k in B[a]))
cyc = lambda L: st.mean(c for c, i, f in L)
print(f"{'stage':18} " + ' '.join(f'{a}:r(c/b)' for a in arms) + '   F/P(b)  F/P(c)')
for s in stages:
    row, fp = [], {}
    for a in arms:
        b, c = B[a].get(s), C[a].get(s)
        if not b: row.append('no-(b)'.rjust(9)); continue
        if not c: row.append('pending'.rjust(9)); continue
        row.append(f'{cyc(c)/cyc(b):9.4f}'); fp[a] = (cyc(b), cyc(c))
    fpb = f"{fp['F'][0]/fp['P'][0]:.4f}" if 'F' in fp and 'P' in fp else '-'
    fpc = f"{fp['F'][1]/fp['P'][1]:.4f}" if 'F' in fp and 'P' in fp else '-'
    print(f'{s:18} ' + ' '.join(row) + f'   {fpb:7} {fpc:7}')
