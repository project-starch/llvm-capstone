#!/usr/bin/env python3
"""nbread.py ROOT SESSION: read nb-full's three CRVC boots (03 G-LSHOFFL-K, 04 G-CRVCBN-K, 05 G-CRVCAGP-K) from their uart
captures, independently of the board lane's grader. Missing data is an ERROR (exit 1)."""
import re, sys, hashlib
R, SES = sys.argv[1], sys.argv[2]; REF = 'c786c07f51d5623261300cf0ee89a1642300a2957b13a723b4bf2043efad1ab1'
def die(m): print('ERROR', m); sys.exit(1)
def read(b):
    raw = open(f'{R}/{SES}-{b}/uart.txt', 'rb').read(); t = raw.decode(errors='replace'); st = {}
    for m in re.finditer(r'@@SPEC-STAGE (\d+\.\w+) .*?@@SPEC-DONE', t, re.S):
        blk = m[0]; ends = re.findall(r'@@SPEC-END (\d+) (run|val) \S+ \d+ rc=(\d+) up0=([\d.]+) up1=([\d.]+)', blk)
        st[m[1]] = dict(ends=[(k, int(rc), float(b1) - float(b0)) for _, k, rc, b0, b1 in ends],
                        hashes=re.findall(r'([0-9a-f]{64})  \./(\S+)', blk))
    w = t.split('@@CRVCMIS-BEGIN')[-1] if '@@CRVCMIS-BEGIN' in t else ''
    return dict(sha=hashlib.sha256(raw).hexdigest()[:16], st=st, done='TRAPTEST: done' in t,
                rcs=re.findall(r'TRAPTEST: stage (\S+) rc=(\d+)', t), faults=t.count('sublet: fault'),
                crvcmis=re.findall(r'@@CRVCMIS rc=\d+', t), fw=len(re.findall(r'FWCRVC redirect=1 emulate-u=0', t)),
                present=t.count('the CRVC mode is present'), binds=re.findall(r'(\S+) binds in the CRVC mode', t),
                refused=t.count('CRVC image refused'))
B = ['03-G-LSHOFFL-K', '04-G-CRVCBN-K', '05-G-CRVCAGP-K']; D = {b: read(b) for b in B}; g = {}; ih = {}
for b in B:
    d = D[b]
    for s in ('502.gcc_r', '538.imagick_r'):
        if s not in d['st']: die(f'{b}: {s} missing')
    ge, ie = d['st']['502.gcc_r'], d['st']['538.imagick_r']
    gr = [e for e in ge['ends'] if e[0] == 'run']; ir = [e for e in ie['ends'] if e[0] == 'run']; vv = [e for e in ie['ends'] if e[0] == 'val']
    if len(gr) != 1 or len(ir) != 1 or len(vv) != 1: die(f'{b}: end lines')
    s = [h for h, f in ge['hashes'] if f.endswith('.s')]
    g[b] = gr[0][2]; ih[b] = sorted(ie['hashes'])
    print(f'{b:15} uart {d["sha"]} gcc t={g[b]:.2f} rc={gr[0][1]} .s={"REF" if s == [REF] else s} imagick t={ir[0][2]:.2f} '
          f'rc={ir[0][1]} val={vv[0][2]:.2f} rc={vv[0][1]} done={d["done"]} stage-rcs={sorted(set(r for _, r in d["rcs"]))} '
          f'faults={d["faults"]} crvcmis={d["crvcmis"]} fw-redirect={d["fw"]} present={d["present"]} refused={d["refused"]} '
          f'binds={d["binds"]} imagick-hashes={len(ih[b])}')
off, bn, agp = (g[b] for b in B)
print(f'BN vs OFF {bn-off:+.2f} s ({(bn-off)/off*100:+.3f} %); AGP vs OFF {agp-off:+.2f} s ({(agp-off)/off*100:+.3f} %); '
      f'AGP vs BN {agp-bn:+.2f} s ({(agp-bn)/bn*100:+.3f} %)')
print('imagick hash lines equal across the three:', ih[B[0]] == ih[B[1]] == ih[B[2]])
