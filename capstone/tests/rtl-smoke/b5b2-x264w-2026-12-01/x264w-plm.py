#!/usr/bin/env python3
"""x264w-plm.py NEW_BOOTLOG COUNT_BOOTLOG: the x264w twin's hash set against Plain-matched x264's (stage PLM-525.x264_r
of the codegen count boot, c4/lbcount/img/boot.log). Every file in PLM's set must be in NEW's with the same hash,
x264's .err included (the count boot's 525.x264_r-w, the same binary, matched it). Files only in NEW are listed, not
graded. Missing data is an ERROR. Exit 0 = EQUAL."""
import re, sys
def sets(p):
    t = open(p, 'rb').read().decode(errors='replace').replace('\r', '')
    out = {}
    for m in re.finditer(r'@@SC-BEGIN (\S+)(.*?)@@SC-END', t, re.S):
        hb = re.findall(r'@@SPEC-HASH-BEGIN \S+\n(.*?)@@SPEC-HASH-END', m[2], re.S)
        if hb: out[m[1]] = dict((b, a) for a, b in re.findall(r'^([0-9a-f]{64})  (\S+)$', hb[-1], re.M))
    hb = re.findall(r'@@SPEC-HASH-BEGIN \S+\n(.*?)@@SPEC-HASH-END', t, re.S)
    return out, len(hb), (dict((b, a) for a, b in re.findall(r'^([0-9a-f]{64})  (\S+)$', hb[-1], re.M)) if hb else {})
_, nn, N = sets(sys.argv[1]); c, _, _ = sets(sys.argv[2]); P = c.get('PLM-525.x264_r', {})
bad = []
if nn != 1: bad.append(f'new log has {nn} hash blocks')
if len(P) != 11: bad.append(f'PLM set has {len(P)} files, expected 11')
for f in sorted(set(P) | set(N)):
    a, b = N.get(f), P.get(f)
    st = 'only in new (not graded)' if b is None else ('EQUAL' if a == b else 'DIFFER')
    if b is not None and a != b: bad.append(f)
    print(f'{f:58s} new {(a or "-")[:16]} plm {(b or "-")[:16]} {st}')
print('X264W-PLM', 'EQUAL' if not bad else f'NOT EQUAL {bad}')
sys.exit(0 if not bad else 1)
