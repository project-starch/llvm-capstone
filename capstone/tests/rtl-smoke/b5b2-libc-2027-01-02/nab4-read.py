#!/usr/bin/env python3
"""nab4-read.py GRADE_TXT UART : the nab counter boot PLM-HPM-nab4 (b5b2-libc Amendment 9): stages OLD1 NEW1 NEW2 OLD2. Seconds from the grade (each stage
PASS required), cycles/instret/six events from the '@@HPM stage0-/stage1-' pairs. Rule 1 (reproduction): both NEW slower than both OLD and mean(NEW)-mean(OLD)
in [5, 10] s, else NOT REPRODUCED. Rule 2 (instret): |NEW-OLD| mean <= 0.1 %, else DIFFERENT WORK. Rule 3: an event is NAMED when both NEW exceed both OLD and
(mean difference x its ceiling price) >= half the cycle difference; ceilings (cycles per event): ev10 mispredict 8, ev1 L1I miss 60, ev2 L1D miss 60, ev3/ev4
TLB miss 100; ev15 (front-end empty cycles, price 1) is shown, never named: it is where a front-end cause shows, not the cause. None named = UNRESOLVED.
Exit 0 a verdict was reached, 1 a stage did not PASS, 2 data missing."""
import re, sys
S = ['OLD1', 'NEW1', 'NEW2', 'OLD2']; EV = ['ev1', 'ev2', 'ev3', 'ev4', 'ev10', 'ev15']; NM = ['L1I miss', 'L1D miss', 'ITLB miss', 'DTLB miss', 'mispredict', 'fetch empty']
PRICE = {'ev1': 60, 'ev2': 60, 'ev3': 100, 'ev4': 100, 'ev10': 8}
g = open(sys.argv[1]).read(); u = open(sys.argv[2], errors='replace').read()
if not re.search(r'HPMFW ev=1,2,3,4,10,15 ', u): print('NO DATA: the HPMFW line with ev=1,2,3,4,10,15 is absent'); sys.exit(2)
sec, d = {}, {}
for s in S:
    n = f'{s}-544.nab_r'
    m = re.search(rf'^S {re.escape(n)} (\S+):.*?\n(.*?)(?=^S |\Z|^  TRAPTEST)', g, re.M | re.S)
    if not m: print(f'NO DATA: {n} is not in the grade'); sys.exit(2)
    if m.group(1) != 'PASS': print(f'{n}: {m.group(1)}, no comparison'); sys.exit(1)
    r = re.search(r'run0: rc 0 ([\d.]+) s', m.group(2)); a = [re.findall(rf'@@HPM stage{k}-{re.escape(n)}((?: \d+){{8}})', u) for k in (0, 1)]
    if not r or any(len(x) != 1 for x in a): print(f'NO DATA: {n}: seconds or a counter bracket missing'); sys.exit(2)
    sec[s] = float(r.group(1)); v = [[int(x) for x in y[0].split()] for y in a]; d[s] = [(q - p) % (1 << 64) for p, q in zip(*v)]
    print(f'{s}: {sec[s]:.2f} s cycles {d[s][0]} instret {d[s][1]} ' + ' '.join(f'{e}={x}' for e, x in zip(EV, d[s][2:])))
mean = lambda f, k: sum(f(s) for s in S if s.startswith(k)) / 2
up = lambda f: min(f('NEW1'), f('NEW2')) > max(f('OLD1'), f('OLD2'))
ds = mean(lambda s: sec[s], 'NEW') - mean(lambda s: sec[s], 'OLD'); dc = mean(lambda s: d[s][0], 'NEW') - mean(lambda s: d[s][0], 'OLD')
oi = mean(lambda s: d[s][1], 'OLD'); di = mean(lambda s: d[s][1], 'NEW') - oi
print(f'NEW - OLD: {ds:+.2f} s, {dc:+.0f} cycles, instret {di:+.0f} ({100 * di / oi:+.4f} %)')
named = []
for i, (e, n) in enumerate(zip(EV, NM), 2):
    f = lambda s: d[s][i]; x = mean(f, 'NEW') - mean(f, 'OLD'); c = PRICE.get(e)
    hit = bool(c and up(f) and dc > 0 and x * c >= dc / 2); named += [n] * hit
    print(f'  {e} {n}: {x:+.0f} (OLD mean {mean(f, "OLD"):.0f}), both NEW above both OLD: {up(f)}' + (f', at {c} cycles at most {x * c / dc:+.2f} of the cycle difference' if c and dc else '') + (' <- NAMED' if hit else ''))
if not (up(lambda s: sec[s]) and 5 <= ds <= 10): print('VERDICT: NOT REPRODUCED in this image; the counters explain nothing about the 7.4 s')
elif abs(di) > 0.001 * oi: print('VERDICT: DIFFERENT WORK: instret differs by more than 0.1 %')
else: print('VERDICT: ' + ('CONSISTENT WITH ' + ', '.join(named) if named else 'UNRESOLVED: no counted event covers half of the cycle difference'))
