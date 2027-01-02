#!/usr/bin/env python3
"""k1check.py LOG KIND(gcc|perl|mcf|imagick|any): the CRVC twin bar for the single-stage CRVC (c) images (compiler lane, 2027-01-01),
from G-CRVCLPD-KL-sstc's TWIN-BAR.txt. Checks: (1) TRAPTEST: done, every stage rc 0; (2) outputs: gcc's .s hash line
c786c07f51d56232 (SPEC train01); perl makerand.out 539d02dc10fabf70 and test.out 5c09361dad6ff2ed (this footing's, see
TWIN-CTL.txt) or d9e88cdc9c12ac02 (silicon's); mcf inp.out/mcf.out by the SPEC hashes given in env MCF_HASHES
("sha16:file ..."); (3) 'the CRVC mode is present' and the stage's native binds in the CRVC mode; (4) within K-crvcmis
exactly one 'FWCRVC redirect=1 emulate-u=0' and '@@CRVCMIS rc=135'; (5) the Sstc timer line. Prints each check; exit 0 iff
all pass, 2 on no data."""
import sys, re, os
L, K = sys.argv[1], sys.argv[2]
t = open(L, 'rb').read().decode('utf-8', 'replace').replace('\r', '')
if 'OpenSBI' not in t: print('NO DATA'); sys.exit(2)
ok = {}
st = re.findall(r'TRAPTEST: stage (\S+) rc=(\d+)', t)
ok['1 done, stages rc 0'] = ('TRAPTEST: done' in t) and bool(st) and all(r == '0' for _, r in st) and 'K-crvcmis' in [s for s, _ in st]
h = dict((f, s[:16]) for s, f in re.findall(r'^([0-9a-f]{64})  \./(\S+)$', t, re.M))
if K == 'gcc': ok['2 outputs'] = any(v == 'c786c07f51d56232' for f, v in h.items() if f.endswith('.s'))
elif K == 'perl': ok['2 outputs'] = h.get('makerand.out') == '539d02dc10fabf70' and h.get('test.out') in ('5c09361dad6ff2ed', 'd9e88cdc9c12ac02')
elif K == 'imagick': ok['2 outputs'] = h.get('test_output.tga') == '3f70992184b213de' and h.get('test_validate.out') == 'c3bfd816afd261fd'
elif K == 'mcf':
    want = dict(x.split(':')[::-1] for x in os.environ.get('MCF_HASHES', '').split())
    ok['2 outputs'] = bool(want) and all(h.get(f) == v for f, v in want.items())
nat = {'gcc': 'cpugcc_r_base.n', 'perl': '.perl-native', 'mcf': 'mcf_r_base.nati'}.get(K)
ok['3 CRVC mode + bind'] = 'the CRVC mode is present' in t and (nat is None or re.search(re.escape(nat) + r'\[\d+\] binds in the CRVC mode', t) is not None)
m = re.search(r'TRAPTEST: stage K-crvcmis begin(.*?)TRAPTEST: stage K-crvcmis rc=', t, re.S)
w = m.group(1) if m else ''
ok['4 crvcmis'] = bool(m) and w.count('FWCRVC redirect=1 emulate-u=0') == 1 and w.count('@@CRVCMIS rc=135') == 1
ok['5 sstc'] = 'Timer interrupt in S-mode is available via sstc extension' in t
for k, v in ok.items(): print(('PASS ' if v else 'FAIL ') + k)
print('hashes', {f: v for f, v in h.items() if f.endswith(('.s', '.out'))})
sys.exit(0 if all(ok.values()) else 1)
