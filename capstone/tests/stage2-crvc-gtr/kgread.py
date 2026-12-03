#!/usr/bin/env python3
"""kgread.py ROOT: grade stage2-crvc-gtr (PREREG f9b8534e2763 + Amd 1 c69e5851e053) from the seven uart captures.
Missing data is an ERROR (exit 1)."""
import re, sys, hashlib, statistics as S
R = sys.argv[1]; REF = 'c786c07f51d5623261300cf0ee89a1642300a2957b13a723b4bf2043efad1ab1'
def die(m): print('ERROR', m); sys.exit(1)
def read(b):
    p = f'{R}/kg-b2-20261203T0607-{b}/uart.txt'; raw = open(p, 'rb').read(); t = raw.decode(errors='replace')
    st = {}
    for m in re.finditer(r'@@SPEC-STAGE (\d+\.\w+) .*?@@SPEC-DONE', t, re.S):
        blk = m[0]; ends = re.findall(r'@@SPEC-END (\d+) (run|val) \S+ \d+ rc=(\d+) up0=([\d.]+) up1=([\d.]+)', blk)
        hs = re.findall(r'([0-9a-f]{64})  \./(\S+)', blk)
        st[m[1]] = dict(ends=[(k, int(rc), float(b1) - float(b0)) for _, k, rc, b0, b1 in ends], hashes=hs)
    rcs = dict(re.findall(r'TRAPTEST: stage (\S+) rc=(\d+)', t))
    return dict(sha=hashlib.sha256(raw).hexdigest()[:16], st=st, rcs=rcs, done='TRAPTEST: done' in t,
                faults=t.count('sublet: fault'), crvcmis=re.findall(r'@@CRVCMIS rc=\d+', t),
                fw=len(re.findall(r'FWCRVC redirect=1 emulate-u=0', t)), refused=len(re.findall(r'CRVC image refused', t)),
                binds=len(re.findall(r'binds in the CRVC mode', t)))
B = ['K0', 'OFF1', 'ON1', 'OFF2', 'ON2', 'OFF3', 'ON3']; D = {b: read(b) for b in B}
g, im, iv = {}, {}, {}
for b in B:
    d = D[b]
    if '502.gcc_r' not in d['st'] or '538.imagick_r' not in d['st']: die(f'{b}: stage missing')
    ge = d['st']['502.gcc_r']; ie = d['st']['538.imagick_r']
    gr = [e for e in ge['ends'] if e[0] == 'run']; ir = [e for e in ie['ends'] if e[0] == 'run']; vv = [e for e in ie['ends'] if e[0] == 'val']
    if len(gr) != 1 or len(ir) != 1 or len(vv) != 1: die(f'{b}: end lines {ge["ends"]} {ie["ends"]}')
    s = [h for h, f in ge['hashes'] if f.endswith('.s')]
    sok = len(s) == 1 and s[0] == REF
    g[b], im[b], iv[b] = gr[0][2], ir[0][2], vv[0][2]
    print(f'{b:5} uart {d["sha"]} gcc t={g[b]:.2f} rc={gr[0][1]} .s={"REF" if sok else s} imagick t={im[b]:.2f} val={iv[b]:.2f} '
          f'rcs={d["rcs"]} done={d["done"]} faults={d["faults"]} {d["crvcmis"]} FWCRVC-redirect={d["fw"]} refused={d["refused"]} binds={d["binds"]}')
    if not sok or gr[0][1] or ir[0][1] or not d['done']: print(f'  {b}: OUTPUT/RC MISS')
OFF = ['OFF1', 'OFF2', 'OFF3']; ON = ['ON1', 'ON2', 'ON3']
def st(x, ks): v = [x[k] for k in ks]; return S.mean(v), max(v) - min(v), min(v), max(v)
mo, ro, lo, ho = st(g, OFF); mn, rn, ln, hn = st(g, ON); dl = mn - mo
print(f'gcc OFF mean {mo:.3f} range {ro:.2f} [{lo:.2f},{ho:.2f}]; ON mean {mn:.3f} range {rn:.2f} [{ln:.2f},{hn:.2f}]; Delta {dl:+.3f} ({100*dl/mo:+.3f} %)')
r1a = hn < lo - 0.02; r1b = -dl >= 0.01 * mo
print(f'rule 1: max(ON) {hn:.2f} < min(OFF)-0.02 {lo-0.02:.2f}: {r1a}; -Delta {-dl:.3f} >= 1 % of mean(OFF) {0.01*mo:.3f}: {r1b}')
a, ar, _, _ = st(im, OFF); b_, _, _, _ = st(im, ON); di = b_ - a; bnd = 0.0005 * a + ar + 0.02
print(f'rule 2: imagick OFF mean {a:.3f} range {ar:.2f}; ON mean {b_:.3f}; Delta {di:+.3f} <= {bnd:.3f}: {di <= bnd}')
va, vr, _, _ = st(iv, OFF); vb, _, _, _ = st(iv, ON); dv = abs(vb - va)
print(f'rule 3: val OFF mean {va:.3f} range {vr:.2f}; ON mean {vb:.3f}; |diff| {dv:.3f} <= {vr+0.02:.3f}: {dv <= vr + 0.02}')
print(f'seal: mean(OFF on N) {mo:.3f} - K0 {g["K0"]:.2f} = {mo-g["K0"]:+.3f} s ({100*(mo-g["K0"])/g["K0"]:+.3f} %); imagick {a-im["K0"]:+.3f}; val {va-iv["K0"]:+.3f}')
