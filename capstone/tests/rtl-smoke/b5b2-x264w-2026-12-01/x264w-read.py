#!/usr/bin/env python3
"""x264w-read.py NEW_BOOTLOG REF_BOOTLOG: the patched-x264 (WORD_SIZE = sizeof(intptr_t)) x264b image's twin, read against
the campaign twin of the same arm's x264b image. Requires: smoke.dom rc=7, both SPEC-END rc=0, QSTEP-END rc=0; the
encoded stream BuckBunny_New.264 equal to Plain's eddbb331...; every other file of the hash block equal to REF's, except
log.dec (decoder timing) and x264's .err (its fps line). Prints every file; missing data is an ERROR. Exit 0 = READS."""
import re, sys
PLAIN = 'eddbb3318627f3b0'
MAY_DIFFER = {'./log.dec', './run_000-156_x264_r_base.capstone-lifetimes_x264.err'}
def read(p):
    t = open(p, 'rb').read().decode(errors='replace').replace('\r', '')
    m = re.findall(r'@@SPEC-HASH-BEGIN \S+\n(.*?)@@SPEC-HASH-END', t, re.S)
    h = {}
    for blk in m[-1:]:
        for l in blk.splitlines():
            x = re.match(r'([0-9a-f]{64})  (\S+)$', l.strip())
            if x: h[x[2]] = x[1]
    return t, h, len(m)
new, hn, nn = read(sys.argv[1]); ref, hr, nr = read(sys.argv[2])
bad = []
if nn != 1: bad.append(f'new log has {nn} hash blocks')
if nr != 1: bad.append(f'ref log has {nr} hash blocks')
if 'TRAPTEST: control smoke.dom rc=7' not in new: bad.append('no smoke rc=7')
ends = re.findall(r'@@SPEC-END (\d+) (gen|run) \S+ \d+ rc=(\d+) up0=([\d.]+) up1=([\d.]+)', new)
if [(e[1], e[2]) for e in ends] != [('gen', '0'), ('run', '0')]: bad.append(f'SPEC-END lines {ends}')
if not re.search(r'@@QSTEP-END B5TL1-525.x264_r rc=0', new): bad.append('no QSTEP-END rc=0')
for e in ends: print(f'{e[1]}: rc={e[2]} t={float(e[4]) - float(e[3]):.2f} s (twin time, not a prediction)')
for f in sorted(set(hn) | set(hr)):
    a, b = hn.get(f), hr.get(f)
    if f == './BuckBunny_New.264':
        st = 'PLAIN' if a and a.startswith(PLAIN) else 'NOT PLAIN'
        if st != 'PLAIN': bad.append(f'stream {a and a[:16]}')
        print(f'{f}: new {a and a[:16]} ref {b and b[:16]} -> {st}')
        continue
    st = 'equal' if a and a == b else ('MISSING' if not a or not b else 'differ')
    if st != 'equal' and not (st == 'differ' and f in MAY_DIFFER): bad.append(f'{f} {st}')
    print(f'{f}: {st}' + ('' if st == 'equal' else f' (new {a and a[:16]}, ref {b and b[:16]})'))
if not hn: bad.append('no hash block in new log')
print('X264W', 'READS' if not bad else 'DOES NOT READ: ' + '; '.join(bad))
sys.exit(0 if not bad else 1)
