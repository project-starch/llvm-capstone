#!/usr/bin/env python3
"""zgread.py ROOT SESSION: grade zcb-gtr (PREREG 76f12558c45c's parent registration with its Amendment 1) from the six
uart captures ROOT/SESSION-<OFF1..ON3>/uart.txt. t = up1 - up0 on each @@SPEC-END line. Missing data is an ERROR
(exit 1); a boot whose outputs or rc miss prints OUTPUT/RC MISS and the verdict is withheld (exit 2)."""
import re, sys, hashlib, statistics as S
R, SES = sys.argv[1], sys.argv[2]; REF = 'c786c07f51d5623261300cf0ee89a1642300a2957b13a723b4bf2043efad1ab1'
def die(m): print('ERROR', m); sys.exit(1)
def read(b):
    p = f'{R}/{SES}-{b}/uart.txt'; raw = open(p, 'rb').read(); t = raw.decode(errors='replace')
    st = {}
    for m in re.finditer(r'@@SPEC-STAGE (\d+\.\w+) .*?@@SPEC-DONE', t, re.S):
        blk = m[0]; ends = re.findall(r'@@SPEC-END (\d+) (run|val) \S+ \d+ rc=(\d+) up0=([\d.]+) up1=([\d.]+)', blk)
        st[m[1]] = dict(ends=[(k, int(rc), float(b1) - float(b0)) for _, k, rc, b0, b1 in ends],
                        hashes=re.findall(r'([0-9a-f]{64})  \./(\S+)', blk))
    return dict(sha=hashlib.sha256(raw).hexdigest()[:16], st=st, rcs=dict(re.findall(r'TRAPTEST: stage (\S+) rc=(\d+)', t)),
                done='TRAPTEST: done' in t, faults=t.count('sublet: fault'))
B = ['OFF1', 'ON1', 'OFF2', 'ON2', 'OFF3', 'ON3']; D = {b: read(b) for b in B}
g, im, iv, bad = {}, {}, {}, []
for b in B:
    d = D[b]
    if '502.gcc_r' not in d['st'] or '538.imagick_r' not in d['st']: die(f'{b}: stage missing')
    ge, ie = d['st']['502.gcc_r'], d['st']['538.imagick_r']
    gr = [e for e in ge['ends'] if e[0] == 'run']; ir = [e for e in ie['ends'] if e[0] == 'run']; vv = [e for e in ie['ends'] if e[0] == 'val']
    if len(gr) != 1 or len(ir) != 1 or len(vv) != 1: die(f'{b}: end lines {ge["ends"]} {ie["ends"]}')
    s = [h for h, f in ge['hashes'] if f.endswith('.s')]; sok = len(s) == 1 and s[0] == REF
    g[b], im[b], iv[b] = gr[0][2], ir[0][2], vv[0][2]
    print(f'{b:5} uart {d["sha"]} gcc t={g[b]:.2f} rc={gr[0][1]} .s={"REF" if sok else s} imagick t={im[b]:.2f} '
          f'rc={ir[0][1]} val={iv[b]:.2f} rcs={d["rcs"]} done={d["done"]} faults={d["faults"]}')
    if not sok or gr[0][1] or ir[0][1] or vv[0][1] or not d['done'] or any(v != '0' for v in d['rcs'].values()):
        print(f'  {b}: OUTPUT/RC MISS'); bad.append(b)
OFF, ON = B[0::2], B[1::2]
def st(x, ks): v = [x[k] for k in ks]; return S.mean(v), max(v) - min(v), min(v), max(v)
mo, ro, lo, ho = st(g, OFF); mn, rn, ln, hn = st(g, ON); dl = mn - mo
print(f'gcc OFF mean {mo:.3f} range {ro:.2f} [{lo:.2f},{ho:.2f}]; ON mean {mn:.3f} range {rn:.2f} [{ln:.2f},{hn:.2f}]; '
      f'Delta {dl:+.3f} ({100 * dl / mo:+.3f} %)')
r1 = hn < lo - 0.02 and -dl >= 0.001 * mo
print(f'rule 1: max(ON) {hn:.2f} < min(OFF)-0.02 {lo - 0.02:.2f}: {hn < lo - 0.02}; -Delta {-dl:.3f} >= 0.1 % of mean(OFF) '
      f'{0.001 * mo:.3f}: {-dl >= 0.001 * mo}')
a, ar, _, _ = st(im, OFF); b_ = st(im, ON)[0]; di = b_ - a; bnd = 0.0005 * a + ar + 0.02; r2 = di <= bnd
print(f'rule 2: imagick OFF mean {a:.3f} range {ar:.2f}; ON mean {b_:.3f}; Delta {di:+.3f} <= {bnd:.3f}: {r2}')
va, vr, _, _ = st(iv, OFF); vb = st(iv, ON)[0]; dv = abs(vb - va); r3 = dv <= vr + 0.02
print(f'rule 3: val OFF mean {va:.3f} range {vr:.2f}; ON mean {vb:.3f}; |diff| {dv:.3f} <= {vr + 0.02:.3f}: {r3}')
if bad: print(f'VERDICT WITHHELD: rule 4 misses on {bad} (VOID, re-run once)'); sys.exit(2)
print('VERDICT', 'UNDECIDED (drift control fired)' if not r3 else 'GO on gcc train01' if r1 and r2 else
      'NO-GO' if r2 else 'neither (rule 2 fails)')
