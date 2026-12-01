#!/usr/bin/env python3
"""polcount.py DIR ARM SHIFT: a spec8 four-stage twin boot (DIR/boot.log, DIR/prof.capmix, DIR/root) of ARM's natives
(perf/cclever/arms/ARM/exes/<exe>.full), read with lbcount.py's method at capmix shift SHIFT. Every native is a .dom.
lbcount.py's header follows.
lbcount.py DIR: the Line B codegen count boot (make.sh), read with spec8-twin-count's method (count8.py).

The k-th command's count is SNAP 2k (mark2) minus SNAP 2k-1 (mark1). Only bin/native commands are read.
- A .dom command (stages *-b5, 525.x264_r-w) is summed over its image range: from the base its sublet "enters" line
  reports to the ELF's loaded span (link base 0x10000), as count8.py.
- A Plain-matched command (stages PLM-*) is a static EXEC linked at 0x10000 and is summed over [0x10000, end of its
  LOAD segments). It prints no enters line.
Also per command: kernel instructions (buckets at or above 2^38), firmware ([0x80000000, 0x81000000), as
faultesc/compare.py; P1's reader counts it as kernel) and every other bucket below 2^38 ("other-user": other processes). A native command with no SNAP pair, a missing enters line or a zero count is an ERROR.
Outputs: each stage's @@SPEC-HASH set (tick lines removed)."""
import re, sys, subprocess, collections
D, ARM, SHIFT = sys.argv[1], sys.argv[2], int(sys.argv[3])
import os
H = os.environ['CAPSTONE_HDD']
PT = H + '/c4/plain/tree-plain-matched/SPEC17/benchspec/CPU'
ELF = {'538.imagick_r-b5': H + '/perf/cclever/arms/LSHOFF/exes/imagick_r.full',
       '502.gcc_r-b5': H + '/perf/cclever/arms/B5TL1/exes/cpugcc_r.full',
       '525.x264_r-w': H + '/c4/x264fix/525.x264_r/x264_r'}


def die(m):
    sys.exit('polcount: ' + m)


def segs(elf):
    out = subprocess.run([H + '/llvm-c9/bin/llvm-readelf', '-l', '-W', elf], capture_output=True, text=True).stdout
    s = [(int(m[1], 16), int(m[2], 16)) for m in re.finditer(r'^\s+LOAD\s+\S+\s+(0x[0-9a-f]+)\s+\S+\s+\S+\s+(0x[0-9a-f]+)', out, re.M)]
    if not s: die(f'no LOAD segments in {elf}')
    lo = min(v for v, _ in s)
    if lo != 0x10000: die(f'{elf}: link base {lo:#x}, not 0x10000')
    return lo, max(v + n for v, n in s)


def elf_of(st, exe):
    if st.startswith('PLM-'):
        return f'{PT}/{st[4:]}/exe/{exe}_base.plain-matched'
    return H + f'/perf/cclever/arms/{ARM}/exes/{exe}.full'


def commands():
    out = []
    for st in open(f'{D}/root/stages.order').read().split():
        L = open(f'{D}/root/stages/{st}/stage/run.sh').read().split('\n')
        for i, l in enumerate(L):
            if l == '"$S/mark1"':
                m = re.search(r'"/tmp/nt/b/(\S+)_base\.native"', L[i + 1])
                out.append((st, m[1] if m else None))
    return out


def main():
    cmds = commands()
    log = open(f'{D}/boot.log', 'rb').read().decode(errors='replace').replace('\r', '')
    enters, seen = [], set()
    for m in re.finditer(r'^(?!TRAPTEST).*?sublet: (\S+)\[(\d+)\] enters (0x[0-9a-f]+)', log, re.M):
        if m[2] not in seen: seen.add(m[2]); enters.append((m[1], int(m[2]), int(m[3], 16)))
    doms = [i for i, (st, e) in enumerate(cmds) if e and not st.startswith('PLM-')]
    full = {f'{cmds[i][1]}_base.native' for i in doms}
    nat = [x for x in enters if any(f.startswith(x[0]) for f in full)]
    if len(nat) != len(doms): die(f'{len(doms)} .dom commands but {len(nat)} native enters lines: {[x[0] for x in enters]}')
    ranges = {}
    for i, (name, pid, base) in zip(doms, nat):
        if not name.startswith(cmds[i][1]): die(f'command {i} runs {cmds[i][1]}, enters line names {name}')
        lo, hi = segs(elf_of(*cmds[i]))
        ranges[i] = (base >> SHIFT, (base + hi - lo + (1 << SHIFT) - 1) >> SHIFT)
    for i, (st, e) in enumerate(cmds):
        if e and st.startswith('PLM-'):
            lo, hi = segs(elf_of(st, e)); ranges[i] = (lo >> SHIFT, (hi + (1 << SHIFT) - 1) >> SHIFT)
    top = (1 << 38) >> SHIFT
    FW0, FW1 = 0x80000000 >> SHIFT, 0x81000000 >> SHIFT  # M-mode firmware at its physical address (as faultesc/compare.py)
    S = []; cur = None
    for line in open(f'{D}/prof.capmix'):
        if line.startswith('B ') and cur is not None:
            w = line.split(); k = int(w[1], 16); n = sum(map(int, w[2:16]))
            if k >= top: cur[3] += n
            elif lo <= k < hi: cur[1] += n
            elif FW0 <= k < FW1: cur[4] += n
            else: cur[2] += n
        elif line.startswith('SNAP '):
            lo, hi = ranges.get(len(S) // 2, (-1, -1))
            cur = [int(line.split()[2]), 0, 0, 0, 0]; S.append(cur)
        elif line.startswith(('END', 'FINAL')):
            cur = None
    if len(S) < 2 * len(cmds):
        if '--partial' not in sys.argv: die(f'{len(S)} SNAP tables for {len(cmds)} commands')
        print(f'PARTIAL: {len(S)} SNAP tables for {len(cmds)} commands; reading the first {len(S) // 2}')
        cmds = cmds[:len(S) // 2]
    per = collections.defaultdict(lambda: [0, 0, 0, 0])
    for i, (st, e) in enumerate(cmds):
        a, b = S[2 * i], S[2 * i + 1]
        if (a[0], b[0]) != (1, 2): die(f'SNAP pair {2 * i + 1},{2 * i + 2} reads marks {a[0]},{b[0]}')
        if e:
            c = b[1] - a[1]
            if c <= 0: die(f'command {i} ({st} {e}) counts {c}')
            p = per[st]; p[0] += c; p[1] += b[3] - a[3]; p[2] += b[2] - a[2]; p[3] += b[4] - a[4]
    hashes = {}
    for m in re.finditer(r'@@SC-BEGIN (\S+)\n(.*?)@@SC-END \1 rc=(\d+)', log, re.S):
        h = re.search(r'@@SPEC-HASH-BEGIN \S+\n(.*?)@@SPEC-HASH-END', m[2], re.S)
        hashes[m[1]] = (int(m[3]), sorted(l for l in h[1].split('\n') if l and not l.startswith('TRAPTEST: tick ')) if h else None,
                        'watchdog killed' in m[2])
    for st, (img, ker, rest, fw) in per.items():
        rc, hs, cut = hashes.get(st, ('?', None, '?'))
        print(f'{st:22} image {img:>17,}  kernel {ker:>15,}  firmware {fw:>13,}  other-user {rest:>11,}  rc={rc} cut={cut} hashfiles={len(hs) if hs else None}')
    for st, (rc, hs, cut) in hashes.items():
        if hs:
            for l in hs:
                if 'BuckBunny_New.264' in l or 'test_output' in l: print(f'  {st}: {l}')


main()
