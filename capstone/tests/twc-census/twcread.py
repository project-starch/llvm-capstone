#!/usr/bin/env python3
"""twcread.py CENSUS BOOTLOG (v2): the lever-1 tag-write census (tests/twc-census/PREREG.md, Amendment 1). Reads
twcensus.so v2's SNAP 1 and SNAP 2 (gcc train01's mark1/mark2) and subtracts.
Prints:
  - the controls: executed U-mode access classes against the accesses the census saw;
  - the model's counts: marked-page stores, freed, TAG_WR and TAG_FILL; TWC fills;
  - coalescing: TAG_WRs with an earlier TAG_WR to the same word in the previous 7 / 31 stores;
  - per stream (tw: TAG_WR, us: U-mode stores), the N = 8 and N = 32 window statistics and the run histogram;
  - gcc's .s hash.
Missing data, a SNAP count other than 2, or a missing hash is an ERROR (exit 1)."""
import re, sys
def die(m): print('ERROR', m); sys.exit(1)
L = open(sys.argv[1]).read().splitlines()
if not L or not L[0].startswith('TWCENSUS v2 insns cptag '): die('no TWCENSUS v2 (insns, cptag) header in ' + sys.argv[1])
snaps = [l for l in L if l.startswith('SNAP ')]
if [s.split()[1] for s in snaps] != ['1', '2']: die(f'SNAP labels {[s.split()[1] for s in snaps]}, want [1, 2]')
W = {'tcg_ld': 4, 'tcg_st': 4, 'cap_ld': 4, 'cap_st': 4, 'freed': 4, 'tagwr': 4}
for s in ('tw', 'us'): W.update({s + '.h8': 9, s + '.h32': 33, s + '.run': 65})
def parse(l):
    t = l.split(); d = {}; i = 2
    while i < len(t):
        k = t[i]
        if k in W: d[k] = [int(x) for x in t[i + 1:i + 1 + W[k]]]; i += 1 + W[k]
        else: d[k] = int(t[i + 1]); i += 2
    return d
a, b = parse(snaps[0]), parse(snaps[1])
if set(a) != set(b): die('SNAP fields differ')
D = {k: ([y - x for x, y in zip(a[k], b[k])] if isinstance(a[k], list) else b[k] - a[k]) for k in a}
P = ['U', 'S', 'M', 'other']
def pp(v): return ', '.join(f'{p} {x:,}' for p, x in zip(P, v) if x or p == 'U')
print('controls (gcc train01 window):')
for k in ('load', 'store', 'amo', 'ldc', 'stc', 'cldraw', 'cstraw'): print(f'  executed U {k:7} {D["x." + k]:>15,}')
for k in ('tcg_ld', 'tcg_st', 'cap_ld', 'cap_st'): print(f'  seen {k}: {pp(D[k])}')
def rel(x, y): return f'{x - y:+,} ({100 * (x - y) / y:+.4f} %)' if y else 'n/a'
print(f'  U TCG loads against executed loads: {rel(D["tcg_ld"][0], D["x.load"])}')
print(f'  U TCG stores against executed stores: {rel(D["tcg_st"][0], D["x.store"])}')
print(f'  U capability loads (hook) against executed ldc+cldraw: {rel(D["cap_ld"][0], D["x.ldc"] + D["x.cldraw"])}')
print(f'  U capability stores (hook) against executed stc+cstraw: {rel(D["cap_st"][0], D["x.stc"] + D["x.cstraw"])}')
print(f'  out of scope {D["out_scope"]:,}; I/O {D["io"]:,}; no hwaddr {D["nohw"]:,}')
st = D['stores']; wr = sum(D['tagwr']); fr = sum(D['freed'])
if st <= 0: die('no in-scope stores in the window')
print('the model (all privileges, in scope):')
print(f'  stores {st:,}; on marked pages {D["st_marked"]:,} ({100 * D["st_marked"] / st:.2f} %); TAG_FILL {D["tagfill"]:,}')
print(f'  TAG_WR {wr:,} ({pp(D["tagwr"])}); freed by the TWC {fr:,} ({pp(D["freed"])})')
if wr + fr: print(f'  freed share of marked-page tag operations: {100 * fr / (wr + fr):.2f} %')
print(f'  loads on marked pages {D["ld_marked"]:,}; TWC fills {D["twc_fill"]:,}; boundary invalidations {D["twc_inval"]:,}')
if wr <= 0: die('no TAG_WR in the window')
print(f'coalescing: TAG_WRs with an earlier TAG_WR to the same word within the previous 7 stores: {D["co8"]:,} '
      f'({100 * D["co8"] / wr:.2f} %); within 31: {D["co32"]:,} ({100 * D["co32"] / wr:.2f} %)')
for s, name in (('tw', 'TAG_WR stream'), ('us', 'U-mode store stream (v1 upper bound)')):
    print(f'{name}: {D[s + ".seen"]:,} members')
    for n in (8, 32):
        h = D[f'{s}.h{n}']; w = sum(h)
        if w <= 0: die(f'{s}: no N={n} windows')
        md = sum(i * c for i, c in enumerate(h)) / w
        mr = sum(n / i * c for i, c in enumerate(h) if i) / w
        print(f'  N={n}: {w:,} windows; mean distinct {md:.3f}; N/mean(distinct) {n / md:.3f}; mean(N/distinct) {mr:.3f}')
        print('    distinct (share of windows): ' + ' '.join(f'{i}:{100 * c / w:.2f}%' for i, c in enumerate(h) if c))
    r = D[s + '.run']; nr = sum(r)
    if nr <= 0: die(f'{s}: no closed runs')
    print(f'  runs: {nr:,} closed; mean length {sum(i * c for i, c in enumerate(r)) / nr:.3f} (>= 64 as 64)')
    print('    run lengths (share of runs): ' + ' '.join(f'{i}:{100 * c / nr:.3f}%' for i, c in enumerate(r) if c and (i <= 16 or i == 64)))
ins = D['insns']
if ins <= 0: die('no instructions in the window')
k = 1000 / ins
print(f'per 1,000 instructions ({ins:,} executed in the window, any privilege), beside silicon TAGF-gtr:')
print(f'  ev24 tag reads (TWC fills)          {D["twc_fill"] * k:8.3f}   silicon 4.137')
print(f'  ev25 marked-page loads freed        {(D["ld_marked"] - D["twc_fill"]) * k:8.3f}   silicon 22.454')
print(f'  ev26 tag writes (per store, unmerged) {wr * k:6.3f}   silicon 26.782 (per D$ write request)')
print(f'  ev27 page fills                     {D["tagfill"] * k:8.3f}')
print(f'  ev6-like: TCG stores, any privilege (no AMOs) {sum(D["tcg_st"]) * k:.3f}   silicon 47.127')
print(f'CPTAG executed: query {D["cptag_q"]:,}, acknowledge {D["cptag_a"]:,}, other immediates {D["cptag_other"]:,}')
t = open(sys.argv[2], 'rb').read().decode(errors='replace')
pg = re.findall(r'@@PGFREE-(BEGIN|END) pgfree (\d+)', t)
if [x[0] for x in pg] != ['BEGIN', 'END']: die(f'pgfree lines {pg}')
print(f'pgfree across the window: {int(pg[1][1]) - int(pg[0][1]):,} (begin {int(pg[0][1]):,}, end {int(pg[1][1]):,})')
m = re.search(r'([0-9a-f]{64})  \./train01\.opts-O3_-finline-limit_50000\.s', t)
if not m: die('no gcc .s hash in ' + sys.argv[2])
print('gcc .s', m[1][:16], 'REFERENCE' if m[1].startswith('c786c07f51d56232') else 'NOT THE REFERENCE')
