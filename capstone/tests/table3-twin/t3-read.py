#!/usr/bin/env python3
"""t3-read.py CAPTURE READER [--icount-shift S] [--fw-fixed F] [--k-entry K] [--opcount FILE] (nested lane, 2026-11-30):
the per-command readings of a Table 3 boot (make-t3.py) from the tick log it dumps.

The table is decoded by the runtime lane's read-ticklog.py (its table(), loaded without the file's final main()
call; the file is not touched), so an unreadable table exits 2 there. Interrupt j's boot time is t0 + (cycles since
the first recorded interrupt) / f, with f calibrated from the header's first and freeze snapshots, as that reader
does. A command's window is the interrupts whose time lies in [up0, up1] of its own @@SPEC-END line, and its
records are the deltas between the first and the last of them (read-ticklog.py's window()).

Per command: rc, run time (up1 - up0), ticks, cycles (total), cycles outside the kernel (cycle - Kcycle: the paper's
"cycles the program spends outside the kernel"), program instructions (the reader's formula: instret - Kinstret -
fw MTI instret - fw other instret, minus F per MTI from U and K per kernel entry from U), and hpm3.
Per stage: the pair's change, protected against stock, on the means of u1/u2 and of p1/p2, for run time and cycles
outside the kernel, and the repeat spread within each arm.
--opcount: the key-match, the sum of every command window's program instructions against the plugin's image-region
count (graded only on the -icount twin; the image region also holds /smoke.dom's few instructions).
A command with no @@SPEC-END, or fewer than two interrupts in its window, is an error (exit 2)."""
import re, sys, types


def opt(a, name, default, kind=float):
    return kind(a[a.index(name) + 1]) if name in a else default


a = sys.argv[1:]
if len(a) < 2:
    sys.exit(__doc__)
src = open(a[1]).read()
if not src.rstrip().endswith('\nmain()'):
    sys.exit(f'{a[1]}: does not end in a bare main() call')
R = types.ModuleType('rd'); exec(compile(src.rstrip()[:-len('main()')], a[1], 'exec'), R.__dict__)
U = 1 << opt(a, '--icount-shift', 0, int); FWF = opt(a, '--fw-fixed', 251.0); KE = opt(a, '--k-entry', 170.0)
log = open(a[0], 'rb').read().decode(errors='replace').replace('\r', '')
hd, recs, sha = R.table(log)
f = (hd['cf'] - hd['c0']) / ((hd['tf'] - hd['t0']) / 1e9)
times, c = [hd['t0'] / 1e9], 0
for dc, *_ in recs:
    c += dc; times.append(hd['t0'] / 1e9 + c / f)
prog = lambda r: (r[1] - r[4] - r[8] - r[10]) / U - FWF * r[7] - KE * r[6]
print(f'TABLE sha256 {sha} n={hd["n"]} lost={hd["lost"]} fw_ok={hd["fw_ok"]} f={f:,.0f} unit 1/{U} fw_fixed {FWF} k_entry {KE}')
stage = None; rows = []
for ln in log.split('\n'):
    m = re.match(r'@@SPEC-STAGE (\S+)', ln)
    if m:
        stage = m.group(1)
    m = re.match(r'@@SPEC-END (\d+) run (\S+) 0 rc=(\d+) up0=([0-9.]+) up1=([0-9.]+)', ln)
    if m:
        i, name, rc, u0, u1 = int(m.group(1)), m.group(2), int(m.group(3)), float(m.group(4)), float(m.group(5))
        W = R.window(times, u0, u1)
        if len(W) < 2:
            print(f'ERROR {stage} {name}: {len(W)} interrupts in [{u0}, {u1}]'); sys.exit(2)
        wr = recs[W[0]:W[-1]]
        d = dict(stage=stage, name=name, rc=rc, run=u1 - u0, ticks=len(wr), cyc=sum(r[0] for r in wr) / U,
                 pcyc=sum(r[0] - r[3] for r in wr) / U, prog=sum(prog(r) for r in wr), hpm3=sum(r[2] for r in wr),
                 kent=sum(r[6] for r in wr), mti=sum(r[7] for r in wr))
        rows.append(d)
        print(f'CMD {stage} {name} rc={rc} run {d["run"]:.2f} s ticks {d["ticks"]} cycles {d["cyc"]:,.0f} '
              f'outside-kernel {d["pcyc"]:,.0f} program {d["prog"]:,.0f} hpm3 {d["hpm3"]:,} K-entries {d["kent"]:,} MTI {d["mti"]:,}')
if not rows:
    print('ERROR no @@SPEC-END line'); sys.exit(2)
for st in dict.fromkeys(r['stage'] for r in rows):
    S = {r['name']: r for r in rows if r['stage'] == st}
    if not all(k in S for k in ('u1', 'u2', 'p1', 'p2')):
        print(f'PAIR {st}: not a u1 p1 p2 u2 stage ({sorted(S)})'); continue
    for q, lab in (('run', 'run time'), ('pcyc', 'cycles outside the kernel'), ('prog', 'program instructions')):
        u = (S['u1'][q] + S['u2'][q]) / 2; p = (S['p1'][q] + S['p2'][q]) / 2
        su = abs(S['u1'][q] - S['u2'][q]) / u if u else 0; sp = abs(S['p1'][q] - S['p2'][q]) / p if p else 0
        print(f'PAIR {st} {lab}: stock {u:,.2f} protected {p:,.2f} change {100 * (p / u - 1):+.3f} % '
              f'(repeat spread stock {100 * su:.3f} %, protected {100 * sp:.3f} %)')
oc = opt(a, '--opcount', None, str)
if oc:
    img = [int(l.split()[2]) for l in open(oc) if l.startswith('ALL image ')]
    tot = sum(r['prog'] for r in rows)
    if len(img) != 1:
        print(f'ERROR {oc}: no ALL image line'); sys.exit(2)
    off = tot - img[0]
    print(f'KEY-MATCH program in every window {tot:,.0f} against the image region {img[0]:,}: {off:+,.0f} = '
          f'{100 * off / img[0]:+.4f} % ({"MATCH" if abs(off) <= 0.001 * img[0] else "NO MATCH"} at 0.1 %)')
print('END')
