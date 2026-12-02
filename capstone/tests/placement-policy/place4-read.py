#!/usr/bin/env python3
"""place4-read.py LABEL=BOOTDIR ... : placement-policy step 2's board reading (PREREG-step2.md, Amendment 4).

Each BOOTDIR is a board-lane boot directory (uart.txt, run.log), with its v2 grade beside it at BOOTDIR.grade.txt.
LABELs are LSHOFFL, POL0..POL5 and LSHOFFL2. Per boot, it checks:
  - the image: run.log's "image fw_payload.bin sha256" line names the label's payload (Amendment 4's table);
  - the bitstream: run.log's resident line names b42c8c644;
  - the control: smoke.dom rc=7;
  - the graders: v2's last line has PASS on all four stages and done=yes;
  - the outputs: each stage's @@SPEC-HASH block (sorted, tick lines removed) equals LSHOFFL's.
A stage that fails the grader or the hashes is UNDECIDED for that boot and enters no spread. This reader's choice,
beyond the PREREG: a rule stage with ANY undecided POL boot is UNDECIDED, rather than read over fewer boots.
t is up1 - up0 on each stage's run-0 @@SPEC-END line; imagick's val line is the drift control.
  - Q_s = max - min of t over POL0..POL5. B_s = |t(LSHOFFL2) - t(LSHOFFL)|.
  - Drift: every boot's imagick val time within [min - q, max + q] of the two LSHOFFL boots, with q = 0.0005 x max
    + 0.02 s. If it fires, every verdict is UNDECIDED.
  - Pass rule: perlbench Q <= 5.69 s and nab Q <= 1.10 s.
  - Cost: mean t over POL0..POL5 against the mean of the two LSHOFFL boots.
A missing boot, file or line is an ERROR, and the verdict is INCOMPLETE (exit 2). Exit 0 = PASS, 1 = FAIL or UNDECIDED."""
import os, re, sys, statistics
PAY = {'LSHOFFL': '21d18193b86359a8', 'POL0': '7df701c0390448a6', 'POL1': '890ed175af860abe', 'POL2': 'f945c441d22df257',
       'POL3': '691c7e3a8f27eba0', 'POL4': '555a0842c3b45c4d', 'POL5': 'c0b6108189292149', 'LSHOFFL2': '21d18193b86359a8'}
ORDER = ['LSHOFFL', 'POL0', 'POL1', 'POL2', 'POL3', 'POL4', 'POL5', 'LSHOFFL2']
STAGES = ['502.gcc_r', '538.imagick_r', '500.perlbench_r', '544.nab_r']
RULE = {'500.perlbench_r': 5.69, '544.nab_r': 1.10}
args = dict(a.split('=', 1) for a in sys.argv[1:])
err = []; B = {}
for lab in ORDER:
    d = args.get(lab)
    if not d: err.append(f'{lab}: no boot given'); continue
    try:
        u = open(d + '/uart.txt', 'rb').read().decode(errors='replace').replace('\r', '')
        rl = open(d + '/run.log', 'rb').read().decode(errors='replace')
        g = open(d + '.grade.txt', 'rb').read().decode(errors='replace').strip().split('\n')[-1]
    except OSError as e: err.append(f'{lab}: {e}'); continue
    m = re.search(r'image fw_payload\.bin sha256 ([0-9a-f]{16})', rl)
    r = re.findall(r"resident NV bitstream = '[^']*_([0-9a-f]{9})\.bit'", rl)
    b = {'image': m[1] if m else None, 'resident': r, 'smoke': 'smoke.dom rc=7' in u, 't': {}, 'val': None, 'h': {},
         'grade': {s: f'B5TL1-{s}=PASS' in g for s in STAGES}, 'done': 'done=yes' in g and 'C=ok' in g}
    for q in re.finditer(r'@@QSTEP-BEGIN B5TL1-(\S+)\n(.*?)@@QSTEP-END B5TL1-\1 rc=(\d+)', u, re.S):
        s, body = q[1], q[2]
        x = re.search(r'@@SPEC-END 0 run \S+ 0 rc=0 up0=([\d.]+) up1=([\d.]+)', body)
        if x: b['t'][s] = float(x[2]) - float(x[1])
        v = re.search(r'@@SPEC-END \d+ val \S+ 0 rc=0 up0=([\d.]+) up1=([\d.]+)', body)
        if v and s == '538.imagick_r': b['val'] = float(v[2]) - float(v[1])
        h = re.search(r'@@SPEC-HASH-BEGIN \S+\n(.*?)@@SPEC-HASH-END', body, re.S)
        if h: b['h'][s] = sorted(l for l in h[1].split('\n') if l and not l.startswith('TRAPTEST: tick '))
    if b['image'] != PAY[lab]: err.append(f'{lab}: image {b["image"]}, expected {PAY[lab]}')
    if not r or any(x != 'b42c8c644' for x in r): err.append(f'{lab}: resident {r}')
    if not b['smoke']: err.append(f'{lab}: no smoke.dom rc=7')
    if not b['done']: err.append(f'{lab}: grade not done: {g}')
    for s in STAGES:
        if s not in b['t'] or s not in b['h']: err.append(f'{lab}: {s} has no run line or hash block')
    if b['val'] is None: err.append(f'{lab}: no imagick val line')
    B[lab] = b
for e in err: print('ERROR', e)
ok = lambda lab, s: lab in B and B[lab]['grade'][s] and 'LSHOFFL' in B and B[lab]['h'].get(s) == B['LSHOFFL']['h'].get(s)
print('boot      ' + ''.join(f'{s:>18}' for s in STAGES) + '   imagick-val')
for lab in ORDER:
    if lab not in B: print(f'{lab:9s} (missing)'); continue
    T = B[lab]['t']; cells = ''.join(f'{(f"{T[s]:.2f}" if s in T else "-") + ("" if ok(lab, s) else " UNDEC"):>18}' for s in STAGES)
    print(f'{lab:9s} {cells}   {B[lab]["val"] if B[lab]["val"] is not None else "-"}')
if err: print('PLACE4 INCOMPLETE'); sys.exit(2)
L = [B['LSHOFFL']['val'], B['LSHOFFL2']['val']]; q = 0.0005 * max(L) + 0.02; lo, hi = min(L) - q, max(L) + q
drift = [lab for lab in ORDER if not lo <= B[lab]['val'] <= hi]
print(f'drift window [{lo:.3f}, {hi:.3f}] s: {"FIRES on " + ", ".join(drift) if drift else "holds"}')
verdict = True
for s in STAGES:
    pol = [B[f'POL{i}']['t'][s] for i in range(6) if ok(f'POL{i}', s)]
    und = 6 - len(pol)
    Q = max(pol) - min(pol) if len(pol) >= 2 else None
    Bs = abs(B['LSHOFFL2']['t'][s] - B['LSHOFFL']['t'][s]) if ok('LSHOFFL2', s) else None
    base = statistics.mean([B['LSHOFFL']['t'][s], B['LSHOFFL2']['t'][s]]); mp = statistics.mean(pol) if pol else None
    rule = RULE.get(s)
    v = ('no rule' if rule is None else 'UNDECIDED' if (drift or Q is None or und) else ('PASS' if Q <= rule else 'FAIL'))
    if rule is not None and v != 'PASS': verdict = False
    print(f'{s}: Q {Q if Q is None else f"{Q:.2f}"} s over {len(pol)} POL boots, B {Bs if Bs is None else f"{Bs:.2f}"} s'
          f'{f", rule Q <= {rule}" if rule else ""}: {v}; cost mean(POL) {mp:.2f} against mean(LSHOFFL) {base:.2f}: '
          f'{mp - base:+.2f} s ({(mp - base) / base * 100:+.2f} %)')
print('PLACE4', 'PASS' if verdict else 'FAIL or UNDECIDED')
sys.exit(0 if verdict else 1)
