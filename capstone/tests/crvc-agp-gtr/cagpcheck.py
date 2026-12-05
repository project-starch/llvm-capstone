#!/usr/bin/env python3
"""cagpcheck.py LOG REFLOG: crvc-agp-gtr PREREG's five-part twin bar. REFLOG (BTG-ON) gives imagick's hash lines.
Exit 0 only if all five hold; prints each."""
import re, sys
def load(p):
    t = open(p, 'rb').read().decode('utf-8', 'replace').replace('\r', '')
    if 'TRAPTEST' not in t: print('ERROR no TRAPTEST lines in', p); sys.exit(2)
    return t
def stage_hashes(t, stage):
    m = re.search(r'TRAPTEST: stage ' + re.escape(stage) + r' begin\n(.*?)TRAPTEST: stage ' + re.escape(stage) + r' rc=', t, re.S)
    if not m: return None
    blk = m[1]; hb = re.search(r'@@SPEC-HASH-BEGIN[^\n]*\n(.*?)@@SPEC-HASH-END', blk, re.S)
    return [l.split() for l in hb[1].strip().splitlines()] if hb else None
t, r = load(sys.argv[1]), load(sys.argv[2])
ok = {}
rcs = re.findall(r'TRAPTEST: stage (\S+) rc=(\d+)', t)
ok['1 done, every stage rc 0, 0 faults'] = ('TRAPTEST: done' in t and len(rcs) == 3 and all(x == '0' for _, x in rcs)
    and t.count('sublet: fault') == 0, f"done={'TRAPTEST: done' in t} rcs={rcs} faults={t.count('sublet: fault')}")
g = stage_hashes(t, 'B5TL1-502.gcc_r') or []
s = [h for h, f in g if f.endswith('.s')]
ok['2 gcc .s = c786c07f51d56232'] = (s == ['c786c07f51d5623261300cf0ee89a1642300a2957b13a723b4bf2043efad1ab1'], f's={[x[:16] for x in s]}')
a, b = stage_hashes(t, 'B5TL1-538.imagick_r'), stage_hashes(r, 'B5TL1-538.imagick_r')
ok['3 imagick hashes = reference'] = (a is not None and a == b, f'{len(a or [])} lines, ref {len(b or [])}')
probe = 'the CRVC mode is present' in t
bg = len(set(re.findall(r'\] sublet: cpugcc_r_base\.n\[\d+\] binds in the CRVC mode', t)))
bi = len(set(re.findall(r'\] sublet: imagick_r_base\.\[\d+\] binds in the CRVC mode', t)))
ok['4 mode present, gcc and imagick bind'] = (probe and bg >= 1 and bi >= 1, f'probe={probe} gcc={bg} imagick={bi}')
m = re.search(r'TRAPTEST: stage K-crvcmis begin\n(.*?)TRAPTEST: stage K-crvcmis rc=', t, re.S)
w = m[1] if m else ''
red = len(re.findall(r'^FWCRVC redirect=1 emulate-u=0$', w, re.M)); anyred = len(re.findall(r'^FWCRVC redirect=', w, re.M))
rc135 = len(re.findall(r'^@@CRVCMIS rc=135$', w, re.M))
ok['5 crvcmis: one redirect, rc 135'] = (bool(m) and red == 1 and anyred == 1 and rc135 == 1, f'window={bool(m)} redirect=1:{red} any:{anyred} rc135={rc135}')
for k, (v, d) in ok.items(): print('HOLDS' if v else 'FAILS', k, '|', d)
allok = all(v for v, _ in ok.values()); print('BAR', 'PASSES' if allok else 'FAILS'); sys.exit(0 if allok else 1)
