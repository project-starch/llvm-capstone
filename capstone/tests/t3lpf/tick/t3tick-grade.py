#!/usr/bin/env python3
"""t3tick-grade.py CAPTURE TWIN [--tier1] [--icount-shift S] (nested lane, 2026-12-18): the grader of one Table 3 tick-log
board boot on the Optimized footing (tests/t3lpf/tick), called by the session as GRADER OUT/uart.txt ARGS.

1. Runs the pinned board reader t3-read-board.py (49a75ffd39bc187c) with read-ticklog.py (502e7573da1e8adb),
   --fw-fixed 251 --k-entry 170, CAPTURE:TWIN, and prints its output whole. TWIN is the payload's own tick twin
   (tktwin/<g>-on/boot.log, Sstc on). The reader's exit 2 (unreadable) is exit 2 here.
2. Reads the reader's lines: any OUTPUT ... DIFFERS, FAILED, TRUNCATED or ERROR line is exit 1. A "PAIR <x>: incomplete"
   line is accepted only for a PHP/CPython half (every stage of the capture ends in -a or -b and its commands are
   exactly u1,p1 or p2,u2); the pair is joined across the two half boots afterwards, as Line B did.
3. With --tier1, the pre-registered part 2 of the positive control (lane doc, 2026-12-15 13:00 +08), per command:
   (i)   program instructions within 0.2 % of the twin's same command (the twin read with the pinned t3-read.py
         aace56c94f341197, --icount-shift 7, the same arithmetic);
   (ii)  M-path machine-timer interrupts from U at most 1 % of the window's ticks (timer (c) live on silicon);
   (iii) the median per-record cycle delta over the command's window within 250,000 +- 1 % (HZ=100 at 25 MHz).
   Any failure is exit 1, with the line TIER1 FAIL.
Exit 0 only when everything above holds. --icount-shift and --expect-delta are for the controls and dry runs only (a twin
given as CAPTURE, whose record delta is 78,125)."""
import re, statistics, subprocess, sys, types, hashlib

T = '<hdd>/capstone/nested/b5b2/t3'
RB, RT, RD = f'{T}/t3-read-board.py', f'{T}/t3-read.py', f'{T}/read-ticklog.py'
PIN = {RB: '49a75ffd39bc187c', RT: 'aace56c94f341197', RD: '502e7573da1e8adb'}
a = sys.argv[1:]
tier1 = '--tier1' in a
if tier1:
    a.remove('--tier1')
SH = 0; DELTA = 250000.0
if '--expect-delta' in a:  # controls and dry runs only; the real session never passes it
    i = a.index('--expect-delta'); DELTA = float(a[i + 1]); del a[i:i + 2]
if '--icount-shift' in a:
    i = a.index('--icount-shift'); SH = int(a[i + 1]); del a[i:i + 2]
if len(a) != 2:
    sys.exit(__doc__)
cap, twin = a
for p, h in PIN.items():
    got = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    if got != h:
        print(f'ERROR {p} is {got}, pinned {h}'); sys.exit(2)

cmd = ['python3', '-I', RB, RD, '--fw-fixed', '251', '--k-entry', '170']
if SH:
    cmd += ['--icount-shift', str(SH)]
r = subprocess.run(cmd + [f'{cap}:{twin}'], capture_output=True, text=True)
print(r.stdout, end=''); print(r.stderr, end='', file=sys.stderr)
print(f'READER rc={r.returncode}')
if r.returncode == 2 or 'CAPTURE ' not in r.stdout:
    print('GRADE: the capture is unreadable'); sys.exit(2)

bad = []
cmds = {}
for ln in r.stdout.split('\n'):
    if re.match(r'(OUTPUT \S+ \S+ DIFFERS|FAILED |ERROR )', ln) or 'TRUNCATED' in ln:
        bad.append(ln)
    m = re.match(r'CMD (\S+) (\S+) rc=\d+ run [0-9.]+ s .* program ([0-9,]+)$', ln)
    if m:
        cmds[(m.group(1), m.group(2))] = float(m.group(3).replace(',', ''))
for ln in r.stdout.split('\n'):
    m = re.match(r'PAIR (\S+): incomplete \((.*)\)', ln)
    if m:
        st = {k[0] for k in cmds}
        arms = sorted(k[1] for k in cmds)
        half = st and all(re.search(r'-[ab]$', s) for s in st) and arms in (['p1', 'u1'], ['p2', 'u2'])
        if not half:
            bad.append(ln)
        else:
            print(f'HALF {sorted(st)} {arms}: the pair is joined across the two half boots')
if r.returncode not in (0, 1):
    bad.append(f'reader exit {r.returncode}')
if r.returncode == 1 and not bad:
    # the reader's own bad flag came only from an accepted half-pair line
    pass

if tier1:
    src = open(RD).read()
    R = types.ModuleType('rd'); exec(compile(src.rstrip()[:-len('main()')], RD, 'exec'), R.__dict__)
    raw = open(cap, 'rb').read().decode(errors='replace').replace('\r', '')
    FOREIGN = (re.compile(r'\[\s*\d+\.\d+\][^\n]*\n?'), re.compile(r'TRAPTEST: tick [0-9.]+\n?'))
    log = raw
    for p in FOREIGN:
        log = p.sub('', log)
    hd, recs, _ = R.table(raw)
    U = 1 << SH
    f = (hd['cf'] - hd['c0']) / ((hd['tf'] - hd['t0']) / 1e9)
    times, c = [hd['t0'] / 1e9], 0
    for dc, *_ in recs:
        c += dc; times.append(hd['t0'] / 1e9 + c / f)
    tw = subprocess.run(['python3', '-I', RT, twin, RD, '--icount-shift', '7'], capture_output=True, text=True).stdout
    twp = {}
    for ln in tw.split('\n'):
        m = re.match(r'CMD (\S+) (\S+) rc=\d+ run .* program ([0-9,]+) hpm3', ln)
        if m:
            twp[(re.sub(r'-[ab]$', '', m.group(1)), m.group(2))] = float(m.group(3).replace(',', ''))
    st = None; n = 0; t1 = []
    for ln in log.split('\n'):
        ms = re.search(r'@@SPEC-STAGE (\S+)', ln)
        if ms:
            st = ms.group(1)
        m = re.search(r'@@SPEC-END \d+ run (\S+) 0 rc=\d+ up0=([0-9.]+) up1=([0-9.]+)', ln)
        if not m:
            continue
        arm = m.group(1); W = R.window(times, float(m.group(2)), float(m.group(3)))
        wr = recs[W[0]:W[-1]]
        if not wr:
            t1.append(f'TIER1 FAIL {st} {arm}: no records in the window'); continue
        n += 1
        mti = sum(x[7] for x in wr); share = mti / len(wr)
        med = statistics.median(x[0] / U for x in wr)
        bp = cmds.get((st, arm)); tp = twp.get((re.sub(r'-[ab]$', '', st), arm))
        dp = None if bp is None or tp is None else 100 * (bp / tp - 1)
        ok1 = dp is not None and abs(dp) <= 0.2
        ok2 = share <= 0.01
        ok3 = abs(med / DELTA - 1) <= 0.01
        print(f'TIER1 {st} {arm}: (i) program board/twin '
              f'{"n/a" if dp is None else f"{dp:+.4f} %"} {"ok" if ok1 else "FAIL"}; '
              f'(ii) MTI from U {mti:,} of {len(wr):,} ticks = {100 * share:.3f} % {"ok" if ok2 else "FAIL"}; '
              f'(iii) median record delta {med:,.1f} (expected {DELTA:,.0f}) {"ok" if ok3 else "FAIL"}')
        if not (ok1 and ok2 and ok3):
            t1.append(f'TIER1 FAIL {st} {arm}')
    if n == 0:
        t1.append('TIER1 FAIL: no command read')
    bad += t1
    print('TIER1 PASS' if not t1 else f'TIER1 FAIL ({len(t1)})')

if bad:
    print(f'GRADE BAD ({len(bad)}): ' + ' | '.join(b[:120] for b in bad[:6])); sys.exit(1)
print('GRADE OK'); sys.exit(0)
