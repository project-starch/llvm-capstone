#!/usr/bin/env python3
"""ft-tick-read.py CAPTURE [--icount-shift S] [--expect-delta D] (nested lane, 2026-12-26): the reader and grader of one
perl full-test tick boot, TK-SC-LPF-ft22 (tests/t3lpf/tick/ft22): SPEC run.sh's 500.perlbench_r test workload in two
stages, B5TL1 (stock) and B5TL1P (heads), in either order, then the ZZ-TICK-dump stage that prints the 2^22-record table.

It is t3-read-board.py's arithmetic (49a75ffd39bc187c) on the full test's own markers:
- **The table.** Decoded by the pinned read-ticklog.py (502e7573da1e8adb) table() from the raw capture, which removes
  foreign lines, checks the sha256 and size against @@TICKLOG-SHA, and exits 2 on any mismatch. This reader then
  requires the header's cap to be 4,194,304, lost = 0 and n < cap. A table that overflowed is not read (exit 2).
- **Splices.** Before any marker is matched, every foreign fragment is cut out with the same two rules as
  t3-read-board.py: a kernel "[ t]" line through its newline, and a "TRAPTEST: tick t" line.
- **The windows.** Each stage is the block from its @@QSTEP-BEGIN <stage> line. It must carry one @@SPEC-STAGE line
  declaring commands=2, and exactly one @@SPEC-END line for each of commands 0 (makerand) and 1 (test.pl), with the
  iteration equal to the command index. The window is the ticks whose boot time lies in [up0, up1] of that line,
  as read-ticklog.py's window() defines it. Both stages, and nothing else named B5TL1*, or exit 2.
- **Per command:**
  - run time is up1 - up0;
  - cycles, cycles outside the kernel (cycle - Kcycle) and program instructions use t3-read-board.py's formula, with
    --fw-fixed 251 and --k-entry 170;
  - a command whose rc is not 0 is FAILED;
  - a window ending after the last recorded tick is TRUNCATED: its run time is read, its cycles are not.
- **Tier 1 part 2, per command** (t3tick-grade.py's (ii) and (iii)):
  - (ii) M-path machine-timer interrupts from U at most 1 % of the window's ticks;
  - (iii) the median per-record cycle delta within D +- 1 % (D = 250,000, HZ=100 at 25 MHz; --expect-delta for twin
    controls only).
- **Pairs.** Heads against stock, for makerand, for test.pl, and for the stage (run0 + run1): run time, cycles
  outside the kernel and program instructions. Each PAIR line names the stage that ran first.
The outputs are not graded here. The full test's output and PSEL gate is grade-spec-chain-v2.py + results-ft.py +
ft-read-gate.py, which the session runs on the same capture.
Exit 0 with every command read, rc 0, untruncated and Tier 1 part 2 holding; 1 if any of those fails; 2 if the capture
cannot be read."""
import hashlib, re, statistics, sys, types

RD = '<hdd>/capstone/nested/b5b2/t3/read-ticklog.py'
RD_PIN = '502e7573da1e8adb'
STOCK, HEADS = 'B5TL1-500.perlbench_r', 'B5TL1P-500.perlbench_r'
CMDS = {0: 'makerand', 1: 'test.pl'}
CAP = 1 << 22
FWF, KE = 251.0, 170.0


def opt(a, name, default, kind):
    if name in a:
        i = a.index(name); v = kind(a[i + 1]); del a[i:i + 2]; return v
    return default


def die(msg):
    print(f'ERROR {msg}'); print('GRADE: the capture is unreadable'); sys.exit(2)


a = sys.argv[1:]
SH = opt(a, '--icount-shift', 0, int); DELTA = opt(a, '--expect-delta', 250000.0, float)
if len(a) != 1:
    sys.exit(__doc__)
cap = a[0]
got = hashlib.sha256(open(RD, 'rb').read()).hexdigest()[:16]
if got != RD_PIN:
    die(f'{RD} is {got}, pinned {RD_PIN}')
src = open(RD).read()
R = types.ModuleType('rd'); exec(compile(src.rstrip()[:-len('main()')], RD, 'exec'), R.__dict__)

raw = open(cap, 'rb').read().decode(errors='replace').replace('\r', '')
log = raw
for p in (re.compile(r'\[\s*\d+\.\d+\][^\n]*\n?'), re.compile(r'TRAPTEST: tick [0-9.]+\n?')):
    log = p.sub('', log)

hd, recs, sha = R.table(raw)  # exits 2 itself on an unreadable table
U = 1 << SH
f = (hd['cf'] - hd['c0']) / ((hd['tf'] - hd['t0']) / 1e9)
times, c = [hd['t0'] / 1e9], 0
for dc, *_ in recs:
    c += dc; times.append(hd['t0'] / 1e9 + c / f)
print(f'CAPTURE {cap} TABLE sha256 {sha} n={hd["n"]} cap={hd["cap"]} lost={hd["lost"]} fw_ok={hd["fw_ok"]} '
      f'f={f:,.0f} last-interrupt {times[-1]:.2f} s unit 1/{U}')
if hd['cap'] != CAP:
    die(f'the table cap is {hd["cap"]}, not {CAP} (not a TK-SC-LPF-ft22 table)')
if hd['lost'] != 0 or hd['n'] >= hd['cap']:
    die(f'the table is full or lost records: n={hd["n"]} lost={hd["lost"]}; no window can be trusted')

# stages, by @@QSTEP-BEGIN name
st, order, cur = {}, [], None
for ln in log.split('\n'):
    m = re.search(r'@@QSTEP-BEGIN (\S+)', ln)
    if m:
        cur = m.group(1)
        if cur.startswith('B5TL1'):
            if cur in st:
                die(f'stage {cur} begins twice')
            st[cur] = dict(n=[], cmds={}); order.append(cur)
        continue
    if cur not in st:
        continue
    m = re.search(r'@@SPEC-STAGE 500\.perlbench_r test arms=\S+ commands=(\d+)', ln)
    if m:
        st[cur]['n'].append(int(m.group(1))); continue
    m = re.search(r'@@SPEC-END (\d+) run (\S+) (\d+) rc=(\d+) up0=([0-9.]+) up1=([0-9.]+)', ln)
    if m:
        i = int(m.group(1))
        if int(m.group(3)) != i or i not in CMDS:
            die(f'{cur}: unexpected @@SPEC-END line: {ln.strip()[:120]}')
        if i in st[cur]['cmds']:
            die(f'{cur}: command {i} ends twice')
        st[cur]['cmds'][i] = (int(m.group(4)), float(m.group(5)), float(m.group(6)))
if sorted(st) != sorted([STOCK, HEADS]):
    die(f'stages {sorted(st)}, expected {STOCK} and {HEADS}')
for s in order:
    if st[s]['n'] != [2]:
        die(f'{s}: @@SPEC-STAGE commands {st[s]["n"]}, expected one line declaring 2')
    if sorted(st[s]['cmds']) != [0, 1]:
        die(f'{s}: @@SPEC-END for commands {sorted(st[s]["cmds"])}, expected 0 and 1')

prog = lambda r: (r[1] - r[4] - r[8] - r[10]) / U - FWF * r[7] - KE * r[6]
bad, rows = [], {}
for s in order:
    arm = 'stock' if s == STOCK else 'heads'
    for i, (rc, u0, u1) in sorted(st[s]['cmds'].items()):
        name = CMDS[i]
        if rc != 0:
            print(f'FAILED {s} {name} rc={rc}'); bad.append(f'FAILED {s} {name}')
        if u1 > times[-1]:
            print(f'CMD {s} {name} rc={rc} run {u1 - u0:.2f} s TRUNCATED: the table ends at {times[-1]:.2f} s, before up1')
            bad.append(f'TRUNCATED {s} {name}'); rows[(arm, name)] = dict(run=u1 - u0, pcyc=None, prog=None); continue
        W = R.window(times, u0, u1)
        if len(W) < 2:
            die(f'{s} {name}: {len(W)} interrupts in [{u0}, {u1}]')
        wr = recs[W[0]:W[-1]]
        r = dict(run=u1 - u0, cyc=sum(x[0] for x in wr) / U, pcyc=sum(x[0] - x[3] for x in wr) / U,
                 prog=sum(prog(x) for x in wr), ticks=len(wr))
        rows[(arm, name)] = r
        print(f'CMD {s} {name} rc={rc} up0={u0:.2f} up1={u1:.2f} run {r["run"]:.2f} s ticks {r["ticks"]} '
              f'({r["ticks"] / r["run"]:.2f}/s) cycles {r["cyc"]:,.0f} outside-kernel {r["pcyc"]:,.0f} '
              f'program {r["prog"]:,.0f}')
        mti = sum(x[7] for x in wr); share = mti / len(wr)
        med = statistics.median(x[0] / U for x in wr)
        ok2, ok3 = share <= 0.01, abs(med / DELTA - 1) <= 0.01
        print(f'TIER1 {s} {name}: (ii) MTI from U {mti:,} of {len(wr):,} ticks = {100 * share:.3f} % '
              f'{"ok" if ok2 else "FAIL"}; (iii) median record delta {med:,.1f} (expected {DELTA:,.0f}) '
              f'{"ok" if ok3 else "FAIL"}')
        if not (ok2 and ok3):
            bad.append(f'TIER1 FAIL {s} {name}')

first = 'stock' if order[0] == STOCK else 'heads'
for name in ('makerand', 'test.pl', 'stage'):
    for q, lab in (('run', 'run time'), ('pcyc', 'cycles outside the kernel'), ('prog', 'program instructions')):
        get = lambda arm: (rows[(arm, 'makerand')][q] + rows[(arm, 'test.pl')][q]
                           if None not in (rows[(arm, 'makerand')][q], rows[(arm, 'test.pl')][q]) else None) \
            if name == 'stage' else rows[(arm, name)][q]
        u, p = get('stock'), get('heads')
        if u is None or p is None:
            print(f'PAIR {name} {lab}: not read (a TRUNCATED window)'); continue
        print(f'PAIR {name} {lab}: stock {u:,.2f} heads {p:,.2f} change {100 * (p / u - 1):+.3f} % (first in boot: {first})')
if bad:
    print(f'GRADE BAD ({len(bad)}): ' + ' | '.join(b[:120] for b in bad[:6])); sys.exit(1)
print('GRADE OK'); sys.exit(0)
