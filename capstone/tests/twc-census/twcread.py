#!/usr/bin/env python3
"""twcread.py CENSUS BOOTLOG: the lever-1 tag-word census (tests/twc-census/PREREG.md). Reads twcensus.so's SNAP 1 and
SNAP 2 (gcc train01's mark1/mark2) and subtracts. Prints the controls (executed U-mode store classes against the U-mode
writes the census saw), the N = 8 and N = 32 window statistics and the run-length histogram, and gcc's .s hash from the
boot log. Missing data, a SNAP count other than 2, or a missing hash is an ERROR (exit 1)."""
import re, sys
def die(m): print('ERROR', m); sys.exit(1)
L = open(sys.argv[1]).read().splitlines()
if not L or not L[0].startswith('TWCENSUS '): die('no TWCENSUS header in ' + sys.argv[1])
snaps = [l for l in L if l.startswith('SNAP ')]
if [s.split()[1] for s in snaps] != ['1', '2']: die(f'SNAP labels {[s.split()[1] for s in snaps]}, want [1, 2]')
def parse(l):
    t = l.split(); d = {}; i = 2
    while i < len(t):
        k = t[i]
        if k in ('h8', 'h32', 'run'):
            n = {'h8': 9, 'h32': 33, 'run': 65}[k]; d[k] = [int(x) for x in t[i + 1:i + 1 + n]]; i += 1 + n
        else:
            d[k] = int(t[i + 1]); i += 2
    return d
a, b = parse(snaps[0]), parse(snaps[1])
D = {k: ([y - x for x, y in zip(a[k], b[k])] if isinstance(a[k], list) else b[k] - a[k]) for k in a}
print('controls (gcc train01 window, U-mode):')
for k in ('store', 'amo', 'lr', 'sc', 'stc', 'cstraw'): print(f'  executed {k:7} {D[k]:>15,}')
print(f'  census writes: TCG {D["tcg_w"]:,}, capability (hook) {D["cap_w"]:,}, total {D["seen"]:,}')
lo, hi = D['store'] + D['amo'], D['store'] + D['amo'] + D['sc']
print(f'  TCG writes against executed store+amo [+sc]: {D["tcg_w"]:,} in [{lo:,} - faulting re-executions, {hi:,}]: '
      f'{D["tcg_w"] - lo:+,} against store+amo')
print(f'  hook writes against executed stc+cstraw: {D["cap_w"]:,} against {D["stc"] + D["cstraw"]:,} ({D["cap_w"] - D["stc"] - D["cstraw"]:+,})')
print(f'  outside U in the window: hook {D["cap_other"]:,}; I/O writes {D["io_w"]:,}; no-hwaddr writes {D["nohw_w"]:,}')
if D['seen'] != D['tcg_w'] + D['cap_w']: die('seen != tcg_w + cap_w')
if D['seen'] <= 0: die('no stores in the window')
for n, k in ((8, 'h8'), (32, 'h32')):
    h = D[k]; w = sum(h)
    if w <= 0: die(f'no N={n} windows')
    md = sum(i * c for i, c in enumerate(h)) / w
    mr = sum(n / i * c for i, c in enumerate(h) if i) / w
    print(f'N={n}: {w:,} windows; mean distinct tag words {md:.3f}; N/mean(distinct) {n / md:.3f}; mean(N/distinct) {mr:.3f}')
    print('  distinct histogram (share of windows): ' + ' '.join(f'{i}:{100 * c / w:.2f}%' for i, c in enumerate(h) if c))
r = D['run']; nr = sum(r)
if nr <= 0: die('no closed runs')
ms = sum(i * c for i, c in enumerate(r)) / nr
print(f'runs: {nr:,} closed; mean length {ms:.3f} (runs >= 64 counted as 64); stores in runs of length 1: '
      f'{100 * r[1] / sum(i * c for i, c in enumerate(r)):.2f}%')
print('  run-length histogram (share of runs): ' + ' '.join(f'{i}:{100 * c / nr:.3f}%' for i, c in enumerate(r) if c and (i <= 16 or i == 64)))
t = open(sys.argv[2], 'rb').read().decode(errors='replace')
m = re.search(r'([0-9a-f]{64})  \./train01\.opts-O3_-finline-limit_50000\.s', t)
if not m: die('no gcc .s hash in ' + sys.argv[2])
print('gcc .s', m[1][:16], 'REFERENCE' if m[1].startswith('c786c07f51d56232') else 'NOT THE REFERENCE')
