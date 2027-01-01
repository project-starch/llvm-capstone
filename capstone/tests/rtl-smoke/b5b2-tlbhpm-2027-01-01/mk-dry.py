#!/usr/bin/env python3
"""mk-dry.py SRC_UART EVLIST OUT: a dry-run console log for the tlbhpm orchestrator (nbhpm's, plus the /pstat lines): a real campaign capture with the lines
the nbhpm image adds injected where /init prints them (HPMFW after the OpenSBI banner, idle0/idle1 before the control,
stage0 after a stage's QSTEP-BEGIN, stage1 before its QSTEP-END). Counter values are synthetic and increasing."""
import re, sys
src, ev, out = sys.argv[1:]
L = open(src, errors='replace').read().split('\n')
o, c, k = [], [1000, 500] + [10] * 6, 0
def snap(lab):
    global c
    c = [x + 100000 * (i + 1) for i, x in enumerate(c)]
    return '@@HPM ' + lab + ' ' + ' '.join(map(str, c))
q = 0
def pst(lab):
    global q; q += 1
    return [f'@@PSTAT {lab} cpu {1000*q} 0 {100*q} {50*q} 0 0 {5*q} 0 0 0', f'@@PSTAT {lab} ctxt {9*q}', f'@@PSTAT {lab} processes {7*q}', f'@@PSTAT {lab} pgfault {300*q}', f'@@PSTAT {lab} pgmajfault 0']
fw = ctl = 0
for l in L:
    m = re.search(r'@@QSTEP-END (\S+)', l)
    if m: o.append(snap('stage1-' + m.group(1))); o += pst('stage1-' + m.group(1))
    if 'TRAPTEST: control' in l and not ctl:  # /init prints the idle pair before the control runs, so before plain-smoke's 'ok' line
        k = len(o) - 1 if o and o[-1].strip() == 'ok' else len(o)
        o[k:k] = [snap('idle0'), snap('idle1')]; ctl = 1
    o.append(l)
    if 'OpenSBI v' in l and not fw: o.append(f'HPMFW ev={ev} inh=0x0 scen=0x1ff trap=0'); fw = 1
    m = re.search(r'@@QSTEP-BEGIN (\S+)', l)
    if m: o += pst('stage0-' + m.group(1)); o.append(snap('stage0-' + m.group(1)))
assert fw and ctl, (fw, ctl)
open(out, 'w').write('\n'.join(o))
print(out, 'stages', sum('stage0-' in x for x in o))
